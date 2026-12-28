"""How the 512x512 patches fit together.

Each region of the dataset was cut row by row into patches that overlap by half (256 px). The files
do not say so: this layout was recovered by comparing the pixels of neighbouring patches.
"""

from typing import NamedTuple

import numpy as np

PATCH = 512
STEP = 256


class Region(NamedTuple):
    start: int  # number of the first patch
    rows: int
    cols: int

    @property
    def patches(self) -> range:
        return range(self.start, self.start + self.rows * self.cols)

    @property
    def shape(self) -> tuple[int, int]:
        """Height and width in pixels of the stitched region."""
        return (self.rows + 1) * STEP, (self.cols + 1) * STEP

    def window(self, patch: int) -> tuple[slice, slice]:
        """Where a patch sits inside the stitched region."""
        row, col = divmod(patch - self.start, self.cols)
        return slice(row * STEP, row * STEP + PATCH), slice(col * STEP, col * STEP + PATCH)


# The `val` folder is the test tile of the papers: 3 x 12 patches.
TEST_REGION = Region(0, 3, 12)

TRAIN_REGIONS = (
    Region(0, 6, 12),
    Region(72, 3, 5),
    Region(87, 5, 9),
    Region(132, 21, 27),
    Region(699, 10, 17),
    Region(869, 6, 19),
    Region(983, 24, 14),
    Region(1319, 9, 9),
    Region(1400, 18, 9),
    Region(1562, 25, 25),
    Region(2187, 25, 25),
    Region(2812, 21, 25),
)

# Held out from training to choose the best checkpoint. It is a whole region because neighbouring
# patches share pixels: a random split would put the same roofs in both sets.
DEV_REGION = TRAIN_REGIONS[7]


def train_patches() -> list[int]:
    return [p for region in TRAIN_REGIONS if region != DEV_REGION for p in region.patches]


def stitch_mean(region: Region, patches: dict[int, np.ndarray]) -> np.ndarray:
    """Average overlapping (C, 512, 512) patches into one (C, H, W) array."""
    channels = next(iter(patches.values())).shape[0]
    total = np.zeros((channels, *region.shape), np.float32)
    count = np.zeros(region.shape, np.float32)
    for number, values in patches.items():
        rows, cols = region.window(number)
        total[:, rows, cols] += values
        count[rows, cols] += 1
    return total / count
