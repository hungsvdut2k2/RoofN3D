"""Load patches as tensors."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from roof3d.data.tiles import DEV_REGION, TRAIN_REGIONS



def quarter_patches() -> list[int]:
    """A fixed quarter of the training patches: every second row and column of each region.

    Neighbouring patches overlap by half, so these ones show almost every roof once and none twice.
    """
    regions = [region for region in TRAIN_REGIONS if region != DEV_REGION]
    return [r.start + row * r.cols + col for r in regions for row in range(0, r.rows, 2) for col in range(0, r.cols, 2)]


def normalize_rgb(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) values 0..255 -> (3, H, W) values -1..1."""
    return rgb.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1


def normalize_dsm(dsm: np.ndarray) -> np.ndarray:
    """(H, W) heights in metres -> (1, H, W) values -1..1, relative to this patch.

    A DSM (digital surface model) is an image whose pixels hold height above sea level. What matters
    is which pixels are higher than their surroundings, so each patch is stretched between its own
    2nd and 95th percentile, as in the paper. Missing heights count as the lowest value.
    """
    valid = np.isfinite(dsm) & (dsm > -1000)
    if not valid.any():
        return np.full((1, *dsm.shape), -1, np.float32)
    low, high = np.percentile(dsm[valid], (2, 95))
    if high <= low:
        return np.full((1, *dsm.shape), -1, np.float32)
    scaled = (np.where(valid, dsm, low) - low) / (high - low)
    return (np.clip(scaled, 0, 1) * 2 - 1).astype(np.float32)[None]


def relative_height(dsm: np.ndarray) -> np.ndarray:
    """(H, W) heights in metres -> (1, H, W) height above the patch's 2nd percentile, in units of 10 m.

    normalize_dsm cuts off everything above the 95th percentile, which flattens the highest roofs. Here
    nothing is cut, so slopes and steps stay as they are.
    """
    valid = np.isfinite(dsm) & (dsm > -1000)
    if not valid.any():
        return np.zeros((1, *dsm.shape), np.float32)
    low = np.percentile(dsm[valid], 2)
    return ((np.where(valid, dsm, low) - low) / 10).astype(np.float32)[None]


class Roof3DDataset(Dataset):
    """One item: `image` (5, 512, 512), plus `section` and `plane` numbers.

    The image channels are R, G, B, height stretched to -1..1, and height in units of 10 m.
    """

    def __init__(self, split_dir: str | Path, patches: Sequence[int]):
        self.split_dir = Path(split_dir)
        self.patches = list(patches)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        number = self.patches[index]
        rgb = tifffile.imread(self.split_dir / "rgb" / f"{number}.tif")
        dsm = tifffile.imread(self.split_dir / "dsm" / f"{number}.tif")
        if rgb.shape[:2] != dsm.shape:
            raise ValueError(f"patch {number}: RGB is {rgb.shape[:2]} but DSM is {dsm.shape}")
        with np.load(self.split_dir / "ids" / f"{number}.npz") as ids:
            section, plane = ids["section"], ids["plane"]
        return {
            "image": torch.from_numpy(np.concatenate([normalize_rgb(rgb), normalize_dsm(dsm), relative_height(dsm)])),
            "section": torch.from_numpy(section.astype(np.int64)),
            "plane": torch.from_numpy(plane.astype(np.int64)),
        }
