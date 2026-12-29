"""Mask2Former: targets, merging of crops, and one training step. Needs `transformers` and downloads its weights."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pytest
import torch
from test_evaluate import write_split
from torch.utils.data import DataLoader

pytest.importorskip("transformers")

from roof3d import evaluate as evaluation
from roof3d.config import TrainConfig
from roof3d.data.dataset import Roof3DDataset
from roof3d.data.labels import IGNORE
from roof3d.data.tiles import DEV_REGION, Region
from roof3d.eval.masks import crops, describe, paint
from roof3d.models.mask_former import RoofMaskFormer, answers, roof_targets
from roof3d.training import mask_trainer
from roof3d.training.mask_trainer import MaskTrainer

REGION = Region(0, 1, 1)  # one patch of 512 x 512


def test_targets_are_one_mask_per_roof_without_tiny_pieces():
    ids = torch.zeros(2, 2, 32, 32, dtype=torch.long)
    ids[0, 0, :8, :8] = 5
    ids[0, 0, 20:22, 20:22] = 6  # 4 pixels, smaller than a cell
    ids[0, 1, :8, :16] = 9
    masks, classes = roof_targets(ids)
    assert classes[0].tolist() == [0, 1]
    assert masks[0].sum((1, 2)).tolist() == [64, 128]
    assert masks[1].shape == (0, 32, 32)  # an image without roofs


def test_crops_cover_the_dev_region_and_none_comes_twice():
    places, seen = set(), np.zeros(DEV_REGION.shape, bool)
    for patch, top, left in crops(DEV_REGION, 2):
        rows, cols = DEV_REGION.window(patch)
        place = rows.start + top, cols.start + left
        assert place not in places
        places.add(place)
        seen[place[0] : place[0] + 256, place[1] : place[1] + 256] = True
    assert seen.all()


def box(top, left, bottom, right, score, crop=(0, 0)):
    mask = np.zeros((1, 256, 256), bool)
    mask[0, top:bottom, left:right] = True
    return describe(mask, np.array([score]), "plane", *crop, REGION)


def test_a_whole_roof_wins_over_a_cut_copy_with_a_higher_score():
    found = box(100, 120, 140, 160, 0.6, crop=(0, 0)) + box(100, 0, 140, 32, 0.9, crop=(0, 128))
    numbers, scores = paint(found, "plane", REGION.shape, 0.05, 0.5)
    assert list(scores.values()) == [0.6]
    assert (numbers > 0).sum() == 40 * 40


def test_a_neighbour_that_overlaps_a_little_keeps_its_free_part():
    found = box(100, 100, 140, 140, 0.9) + box(100, 130, 140, 180, 0.8) + box(10, 10, 50, 50, 0.1)
    numbers, scores = paint(found, "plane", REGION.shape, 0.2, 0.5)
    assert sorted(scores.values()) == [0.8, 0.9]
    assert sorted(np.unique(numbers, return_counts=True)[1][1:]) == [1600, 1600]


def test_a_mask_at_the_side_of_the_region_is_not_cut():
    assert not box(0, 0, 40, 40, 0.9)[0]["cut"]
    assert box(0, 0, 40, 40, 0.9, crop=(0, 128))[0]["cut"]


def test_one_training_step_and_the_answers(tmp_path):
    model = RoofMaskFormer(120)
    trainer = MaskTrainer(model, TrainConfig(run_dir=str(tmp_path), model="mask2former", grad_clip=0.01))
    image = torch.rand(2, 5, 128, 128, device=trainer.device) * 2 - 1
    ids = torch.zeros(2, 2, 128, 128, dtype=torch.long, device=trainer.device)
    ids[0, :, 20:60, 20:60] = 3  # the second image has no roofs
    label = torch.zeros(2, 128, 128, dtype=torch.long, device=trainer.device)
    label[:, :10] = IGNORE
    loss, output = trainer.compute_loss(image, label, ids)
    trainer.scaler.scale(loss).backward()
    trainer.update_weights()
    trained = {id(weight) for group in trainer.optimizer.param_groups for weight in group["params"]}
    assert trained == {id(weight) for weight in model.parameters()}
    (masks, scores), _ = answers(output, 64)[0]
    assert masks.shape == (120, 64, 64) and scores.shape == (120,)


@pytest.fixture
def split_dir(tmp_path, monkeypatch):
    """A dev region of one patch with one house."""
    monkeypatch.setattr(evaluation, "DEV_REGION", REGION)
    monkeypatch.setattr(mask_trainer, "DEV_REGION", REGION)
    write_split(tmp_path / "train")
    return tmp_path / "train"


def test_scores_of_perfect_masks(split_dir):
    house = np.load(split_dir / "ids" / "0.npz")["plane"][None].astype(bool)
    found = [record for task in ("plane", "section") for record in describe(house, np.ones(1), task, 0, 0, REGION)]
    with ProcessPoolExecutor(2) as pool:
        right = evaluation.score_dev_masks(found, split_dir, pool)
        nothing = evaluation.score_dev_masks([], split_dir, pool)
    assert [right[name] for name in ("dev_F1", "dev_plane_AP", "dev_section_AR")] == pytest.approx([1, 1, 1])
    assert right["dev_IoU_background"] == right["dev_IoU_segment"] == 1
    assert nothing["dev_F1"] == nothing["dev_IoU_segment"] == 0


def test_every_epoch_is_logged_with_all_scores(split_dir, tmp_path):
    config = TrainConfig(run_dir=str(tmp_path / "run"), model="mask2former", zoom=2, epochs=1, grad_clip=0.01)
    loader = DataLoader(Roof3DDataset(split_dir, [0]))
    with ProcessPoolExecutor(2) as pool:
        score = partial(evaluation.score_dev_masks, split_dir=split_dir, pool=pool)
        MaskTrainer(RoofMaskFormer(120), config).fit(loader, loader, score)
    (row,) = map(json.loads, (tmp_path / "run" / "log.jsonl").read_text().splitlines())
    wanted = {f"dev_{group}{metric}" for group in ("", "plane_", "section_") for metric in ("F1", "AP", "AR")}
    assert row["dev_loss"] > 0 and wanted | {"dev_IoU_segment"} <= row.keys()
