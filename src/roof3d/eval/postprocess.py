"""From a class per pixel to separate instances."""

import numpy as np
from skimage.measure import label
from skimage.morphology import isotropic_dilation
from skimage.segmentation import watershed

from roof3d.data.labels import BACKGROUND, PLANE_LINE, SECTION_LINE, SEGMENT

PIXEL_AREA = 0.3**2  # square metres
MIN_SECTION_AREA = 4.0  # square metres, from the paper


def split_instances(classes: np.ndarray, task: str, line_radius: int = 6) -> np.ndarray:
    """(H, W) class numbers -> (H, W) instance numbers (0 = background) for one task.

    1. Thicken the separation lines, which closes small gaps in them.
    2. What is left of each roof is a safe core ("seed"): one seed = one instance.
    3. Watershed: let all seeds grow at the same time until they meet or reach the background.
    """
    if task == "section":  # lines between planes of the same section do not separate anything here
        lines = classes == SECTION_LINE
        roof = (classes == SEGMENT) | (classes == PLANE_LINE)
    elif task == "plane":
        lines = (classes == SECTION_LINE) | (classes == PLANE_LINE)
        roof = classes == SEGMENT
    else:
        raise ValueError(f"unknown task {task!r}")

    thick_lines = isotropic_dilation(lines, line_radius) if lines.any() else lines
    seeds = label(roof & ~thick_lines, connectivity=1)
    surface = roof.astype(np.uint8) + 2 * lines.astype(np.uint8)
    instances = watershed(surface, seeds, mask=classes != BACKGROUND)
    if task == "section":
        too_small = np.bincount(instances.ravel()) * PIXEL_AREA < MIN_SECTION_AREA
        instances[too_small[instances]] = 0
    return instances


def instance_scores(instances: np.ndarray, confidence: np.ndarray) -> dict[int, float]:
    """Mean confidence inside each instance. COCO AP needs this to rank the predictions."""
    size = np.bincount(instances.ravel())
    total = np.bincount(instances.ravel(), weights=confidence.ravel())
    return {i: float(total[i] / size[i]) for i in range(1, len(size)) if size[i]}
