"""Zoom: the network sees enlarged images, but labels and scores keep their size on the ground."""

import numpy as np
import pytest
import torch

from roof3d import evaluate as evaluation
from roof3d.config import TrainConfig
from roof3d.data.augment import augment, rotate
from roof3d.data.labels import BACKGROUND, IGNORE, LINE_RADIUS, PLANE_LINE, make_labels
from roof3d.models.unet import RoofUnet
from roof3d.training.trainer import Trainer
from roof3d.zoom import enlarge_ids, enlarge_image, predict
from test_data import two_houses
from test_evaluate import places  # noqa: F401  (a fixture)

HALF = 0.5  # the centre of the bottom right quarter, in the -1..1 coordinates of a patch


def random_batch(size=64):
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 5, (2, size // 8, size // 8), generator=generator)
    ids = ids.repeat_interleave(8, 1).repeat_interleave(8, 2)
    return {"image": torch.randn(2, 4, size, size, generator=generator), "section": ids, "plane": ids}


def scene():
    """A batch whose image shows its own plane numbers in every channel."""
    section, plane = two_houses()
    return {"image": plane.float()[:, None].repeat(1, 4, 1, 1), "section": section, "plane": plane}


def test_zoom_is_off_by_default_and_then_uses_the_same_random_numbers():
    assert TrainConfig().zoom == 1
    results = []
    for options in ({}, {"zoom": 1}):
        torch.manual_seed(3)
        out = augment(random_batch(), **options)
        results.append((out["image"], out["label"], torch.rand(1)))
    for a, b in zip(*results, strict=True):
        assert torch.equal(a, b)
    # The recipe of the earlier runs: one angle per patch, then the colours.
    torch.manual_seed(3)
    angles = torch.rand(2) * 2 * torch.pi
    assert torch.equal(rotate(random_batch(), angles)["label"], results[0][1])


def test_prediction_without_zoom_is_one_plain_run_of_the_network():
    image = random_batch()["image"]
    model = torch.nn.Conv2d(4, 4, 3, padding=1)
    assert torch.equal(predict(lambda crop, _: model(crop), image), model(image).softmax(1))


def test_lines_keep_their_width_on_the_ground():
    section, plane = random_batch()["section"], random_batch()["plane"]
    small = make_labels(section, plane)
    large = make_labels(enlarge_ids(section, 2), enlarge_ids(plane, 2), 2 * LINE_RADIUS)
    assert torch.equal(large, enlarge_ids(small, 2))
    plain = make_labels(*two_houses())[0, 16]
    zoomed = make_labels(*(enlarge_ids(ids, 2) for ids in two_houses()), 2 * LINE_RADIUS)[0, 32]
    assert (plain == PLANE_LINE).sum() == 2 and (zoomed == PLANE_LINE).sum() == 4


@pytest.mark.parametrize("corner", [(-HALF, -HALF), (HALF, -HALF), (HALF, HALF)])
def test_training_crop_is_a_window_of_the_enlarged_patch(corner):
    batch = random_batch()
    out = rotate(batch, torch.zeros(2), zoom=2, centres=torch.tensor([corner] * 2))
    x, y = (0 if c < 0 else 64 for c in corner)
    window = (..., slice(y, y + 64), slice(x, x + 64))
    assert out["image"].shape == batch["image"].shape  # same input size, so the same GPU memory
    ids = enlarge_ids(batch["plane"], 2)
    inner = (..., slice(2, -2), slice(2, -2))  # near its edge a crop cannot see the instance next to it
    assert torch.equal(out["label"][inner], make_labels(ids, ids, 2 * LINE_RADIUS)[window][inner])
    # RGB and height alike, and exactly the enlargement that is used for scoring.
    assert torch.allclose(out["image"], enlarge_image(batch["image"], 2)[window], atol=1e-4)


def test_image_height_and_labels_stay_together_when_turned_and_zoomed():
    angles, centres = torch.tensor([0.7]), torch.tensor([[0.2, -0.3]])
    out = rotate(scene(), angles, zoom=2, centres=centres)
    known = out["label"][0] != IGNORE
    for channel in (0, 3):
        roof = out["image"][0, channel] > 0.5
        assert (roof == (out["label"][0] != BACKGROUND))[known].float().mean() > 0.97


def test_random_crops_reach_the_whole_patch_and_rarely_leave_it():
    torch.manual_seed(0)
    ones = torch.ones(400, 32, 32, dtype=torch.long)
    row, column = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    place = torch.stack([row, column, row, column])[None].repeat(400, 1, 1, 1)
    out = augment({"image": place, "section": ones, "plane": ones}, zoom=2)
    assert (out["label"] == IGNORE).float().mean() < 0.1
    heights = out["image"][:, 3]  # not changed by the colour jitter; holds the column
    assert heights.min() < 1 and heights.max() > 30


def test_missing_heights_do_not_spread_when_enlarged():
    from roof3d.data.dataset import normalize_dsm

    dsm = np.linspace(40, 70, 64 * 64, dtype=np.float32).reshape(64, 64)
    dsm[30, 30:33] = np.nan
    clean = torch.from_numpy(normalize_dsm(np.nan_to_num(dsm, nan=55.0)))[None]
    holes = enlarge_image(torch.from_numpy(normalize_dsm(dsm))[None], 2)
    assert holes.isfinite().all() and holes.min() >= -1 and holes.max() <= 1
    changed = ((holes - enlarge_image(clean, 2)).abs() > 0.05)[0, 0].nonzero()
    assert changed.min(0).values.tolist() >= [58, 58] and changed.max(0).values.tolist() <= [64, 68]


def test_zoomed_predictions_return_to_their_place():
    """A "network" that reads the class from its input must find it where it was, to the pixel."""
    _, plane = two_houses()
    image = torch.nn.functional.one_hot(plane, 4).permute(0, 3, 1, 2).float()  # one channel per plane
    sizes = []

    def recognise(crop, window):
        sizes.append(crop.shape[-2:])
        return 100 * crop

    probability = predict(recognise, image, 2)
    assert set(sizes) == {(32, 32)}  # crops as large as in training, so the same context and memory
    assert probability.shape == (1, 4, 32, 32)
    assert torch.allclose(probability.sum(1), torch.ones(1, 32, 32), atol=1e-5)
    assert torch.equal(probability.argmax(1), plane)


def test_window_tells_where_the_crop_was_taken():
    image = random_batch()["image"]
    large = enlarge_image(image, 2)
    covered = torch.zeros(128, 128)

    def check(crop, window):
        assert torch.equal(crop, large[window])
        covered[window[1:]] += 1
        return crop

    predict(check, image, 2)
    assert covered.min() >= 1


def zoomed_trainer(folder, **settings):
    config = TrainConfig(run_dir=str(folder), encoder="resnet34", topo_loss=False, zoom=2, **settings)
    return Trainer(RoofUnet("resnet34"), config, torch.device("cpu"))


def test_training_and_validation_use_the_zoom(tmp_path):
    trainer = zoomed_trainer(tmp_path, epochs=1)
    batch, seen = random_batch(), []
    compute = trainer.compute_loss
    trainer.compute_loss = lambda image, label, ids=None: seen.append((image, label)) or compute(image, label, ids)
    trainer.train_epoch([batch])
    image, _ = seen.pop()
    assert image.shape == (2, 4, 64, 64)
    loss, patches = trainer.validate([batch])
    ids = enlarge_ids(batch["plane"], 2)
    assert torch.equal(seen[0][1], make_labels(ids, ids, 2)[:, :64, :64])
    assert np.isfinite(loss) and len(patches) == 2 and patches[0].shape == (4, 64, 64)


def test_final_scoring_uses_the_zoom_of_the_checkpoint_and_the_same_truth(places):  # noqa: F811
    run, data = places
    plain = evaluation.evaluate(run, data)
    zoomed_trainer(run).save(run / "best.pt")
    model = RoofUnet("resnet34")
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True)["model"])
    zoomed = evaluation.evaluate(run, data)
    for task in ("plane", "section"):
        assert zoomed[task]["dev_paper_radius"]["true"] == plain[task]["dev_paper_radius"]["true"]
    model.eval()
    region = evaluation.DEV_REGION
    one = evaluation.predict_region(model, data / "train", region)
    two = evaluation.predict_region(model, data / "train", region, 2)
    assert one.shape == two.shape == (4, 512, 512) and not np.allclose(one, two)
    iou = evaluation.pixel_iou(two.argmax(0), data / "train", region)
    assert iou == pytest.approx(zoomed["dev_pixel_iou"], abs=1e-3, nan_ok=True)
