import numpy as np
import pytest
import tifffile
import torch
from pycocotools import mask as coco_mask

from roof3d.data.annotations import id_map, merge_across_patches
from roof3d.data.augment import augment, rotate
from roof3d.data.dataset import Roof3DDataset, normalize_dsm, normalize_rgb
from roof3d.data.labels import BACKGROUND, IGNORE, PLANE_LINE, SECTION_LINE, SEGMENT, make_labels
from roof3d.data.tiles import DEV_REGION, TRAIN_REGIONS, Region, stitch_mean, train_patches


def rle(mask):
    return coco_mask.encode(np.asfortranarray(mask.astype(np.uint8)))


def two_houses():
    """Section 1 has planes 1 and 2; its neighbour, section 2, is plane 3."""
    section, plane = torch.zeros(1, 32, 32, dtype=torch.long), torch.zeros(1, 32, 32, dtype=torch.long)
    section[0, 4:28, 4:20], section[0, 4:28, 20:28] = 1, 2
    plane[0, 4:28, 4:12], plane[0, 4:28, 12:20], plane[0, 4:28, 20:28] = 1, 2, 3
    return section, plane


def test_labels_mark_lines_only_between_instances():
    labels = make_labels(*two_houses())[0]
    assert labels[16].tolist() == (
        [BACKGROUND] * 4 + [SEGMENT] * 7 + [PLANE_LINE] * 2 + [SEGMENT] * 6 + [SECTION_LINE] * 2
        + [SEGMENT] * 7 + [BACKGROUND] * 4
    )


def test_regions_cover_every_training_patch_once():
    assert [p for r in TRAIN_REGIONS for p in r.patches] == list(range(3337))
    assert not set(train_patches()) & set(DEV_REGION.patches)
    assert len(train_patches()) + len(DEV_REGION.patches) == 3337


def test_stitching_restores_the_image():
    region = Region(5, 2, 3)
    image = np.random.default_rng(0).random((2, *region.shape), np.float32)
    patches = {n: image[(slice(None), *region.window(n))] for n in region.patches}
    np.testing.assert_allclose(stitch_mean(region, patches), image, rtol=1e-5)


def test_merge_joins_a_cut_instance_and_keeps_neighbours_apart():
    region = Region(0, 1, 2)
    long, small = np.zeros(region.shape, bool), np.zeros(region.shape, bool)
    long[10:50, 100:700], small[50:80, 300:400] = True, True
    masks = {n: [rle(m[region.window(n)]) for m in (long, small)] for n in region.patches}
    merged = [coco_mask.decode(m).astype(bool) for m in merge_across_patches(region, masks)]
    assert len(merged) == 2
    assert any((m == long).all() for m in merged) and any((m == small).all() for m in merged)


def test_id_map_keeps_small_mask_on_top_and_accepts_empty_patch():
    big, small = np.zeros((512, 512), bool), np.zeros((512, 512), bool)
    big[:100, :100], small[10:20, 10:20] = True, True
    ids = id_map([rle(small), rle(big)])
    assert ids[15, 15] != ids[50, 50] and ids[15, 15] > 0
    assert id_map([]).sum() == 0


@pytest.mark.parametrize("bad", [np.nan, -9999, -np.inf])
def test_dsm_normalisation_survives_missing_heights(bad):
    dsm = np.linspace(40, 70, 64 * 64, dtype=np.float32).reshape(64, 64)
    dsm[0, :5] = bad
    out = normalize_dsm(dsm)
    assert out.shape == (1, 64, 64) and np.isfinite(out).all()
    assert out.min() == -1 and out.max() == 1 and (out[0, 0, :5] == -1).all()
    assert np.isfinite(normalize_dsm(np.full((8, 8), bad))).all()
    assert np.isfinite(normalize_dsm(np.full((8, 8), 50.0))).all()


def test_dataset_rejects_mismatched_sizes(tmp_path):
    for name in ("rgb", "dsm", "ids"):
        (tmp_path / name).mkdir()
    tifffile.imwrite(tmp_path / "rgb/0.tif", np.zeros((512, 512, 3), np.uint8))
    tifffile.imwrite(tmp_path / "dsm/0.tif", np.zeros((256, 256), np.float32))
    with pytest.raises(ValueError, match="patch 0"):
        Roof3DDataset(tmp_path, [0])[0]


def test_rotation_moves_image_and_labels_together():
    section, plane = two_houses()
    image = torch.cat([(section > 0).float()[None]] * 4, 1)
    quarter = rotate({"image": image, "section": section, "plane": plane}, torch.tensor([torch.pi / 2]))
    assert ((quarter["image"][0, 0] > 0.5) == (quarter["label"][0] != BACKGROUND)).float().mean() > 0.99
    assert torch.equal(rotate({"image": image, "section": section, "plane": plane}, torch.zeros(1))["label"], make_labels(section, plane))
    eighth = rotate({"image": image, "section": section, "plane": plane}, torch.tensor([torch.pi / 4]))
    assert eighth["label"][0, 0, 0] == IGNORE and eighth["label"][0, 16, 16] != IGNORE


def test_colour_jitter_never_touches_heights():
    section, plane = two_houses()
    image = torch.full((1, 4, 32, 32), 0.3)
    out = augment({"image": image, "section": section, "plane": plane})["image"]
    assert torch.allclose(out[:, 3], image[:, 3]) and out[:, :3].abs().max() <= 1
    assert normalize_rgb(np.full((2, 2, 3), 255, np.uint8)).max() == 1
