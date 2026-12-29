import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
import tifffile
import torch
from pycocotools import mask as coco_mask

from roof3d import evaluate as evaluation
from roof3d.config import TrainConfig
from roof3d.data.tiles import Region
from roof3d.evaluate import turn, turn_back
from roof3d.models.unet import RoofUnet
from roof3d.training.trainer import Trainer


def write_split(folder):
    """One patch with one house, stored like the real dataset."""
    for name in ("rgb", "dsm", "ids"):
        (folder / name).mkdir(parents=True)
    house = np.zeros((512, 512), np.uint8)
    house[100:200, 100:300] = 1
    tifffile.imwrite(folder / "rgb" / "0.tif", np.stack([house * 200] * 3, -1))
    tifffile.imwrite(folder / "dsm" / "0.tif", house.astype(np.float32) * 5)
    np.savez(folder / "ids" / "0.npz", section=house, plane=house)
    rle = coco_mask.encode(np.asfortranarray(house))
    truth = [{"size": rle["size"], "counts": rle["counts"].decode()}]
    (folder / "region_truth.json").write_text(json.dumps({"section": truth, "plane": truth}))


@pytest.fixture
def places(tmp_path, monkeypatch):
    """A run folder with an untrained model, and a dataset without test images."""
    monkeypatch.setattr(evaluation, "DEV_REGION", Region(0, 1, 1))
    monkeypatch.setattr(evaluation, "TEST_REGION", Region(0, 1, 1))
    monkeypatch.setattr(evaluation, "WORKERS", 2)
    write_split(tmp_path / "data" / "train")
    run = tmp_path / "run"
    run.mkdir()
    config = TrainConfig(run_dir=str(run), encoder="resnet34", topo_loss=False)
    Trainer(RoofUnet("resnet34"), config, torch.device("cpu")).save(run / "best.pt")
    return run, tmp_path / "data"


def test_scoring_does_not_need_or_report_the_test_images(places):
    run, data = places
    evaluation.evaluate(run, data)
    results = json.loads((run / "metrics.json").read_text())
    assert results["dev_pixel_iou"].keys() == {"background", "segment", "plane line", "section line"}
    for task in ("plane", "section"):
        assert results[task]["dev_tuned_radius"]["true"] == 1
        assert results[task]["dev_tuned_radius"]["AP"] == max(results[task]["dev_AP_by_radius"].values())
    assert "test" not in json.dumps(results)
    assert (run / "prediction.png").exists()


def test_test_images_are_scored_on_request(places):
    run, data = places
    write_split(data / "val")
    evaluation.evaluate(run, data, test=True)
    results = json.loads((run / "metrics.json").read_text())
    assert results["test_pixel_iou"].keys() == results["dev_pixel_iou"].keys()
    for task in ("plane", "section"):
        assert {"dev_tuned_radius", "test_tuned_radius", "test_paper_radius"} <= results[task].keys()


def test_scores_of_an_epoch(places):
    _, data = places
    house = np.load(data / "train" / "ids" / "0.npz")["plane"]
    perfect = np.stack([house == 0, house == 1, house == 2, house == 3]).astype(np.float32)
    with ProcessPoolExecutor(2) as pool:
        right = evaluation.score_dev([perfect], data / "train", pool)
        nothing = evaluation.score_dev(
            [np.stack([np.ones((512, 512), np.float32)] + [house * 0.0] * 3)], data / "train", pool
        )
    groups = ("", "plane_", "section_")  # "" is the mean of planes and sections
    names = {f"dev_{group}{metric}" for group in groups for metric in ("F1", "AP", "AP50", "AP75", "AR")}
    names |= {"dev_IoU_background", "dev_IoU_segment", "dev_IoU_plane_line", "dev_IoU_section_line"}
    assert right.keys() == nothing.keys() == names
    assert right["dev_F1"] == (right["dev_plane_F1"] + right["dev_section_F1"]) / 2 > 0.7
    assert right["dev_IoU_segment"] > 0.9
    assert nothing["dev_F1"] == nothing["dev_plane_AP"] == nothing["dev_IoU_segment"] == 0


def test_views_are_turned_back_and_all_different():
    image = torch.arange(16.0).view(1, 1, 4, 4)
    views = [turn(image, view) for view in range(8)]
    assert all(torch.equal(turn_back(view, number), image) for number, view in enumerate(views))
    assert len({tuple(view.flatten().tolist()) for view in views}) == 8
