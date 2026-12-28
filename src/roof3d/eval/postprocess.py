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
    return drop_small_sections(instances) if task == "section" else instances


def drop_small_sections(instances: np.ndarray) -> np.ndarray:
    too_small = np.bincount(instances.ravel()) * PIXEL_AREA < MIN_SECTION_AREA
    instances[too_small[instances]] = 0
    return instances


def split_by_probability(
    prob: np.ndarray, task: str, threshold: float, line_radius: int, line: np.ndarray | None = None
) -> np.ndarray:
    """(4, H, W) class probabilities -> (H, W) instance numbers. Not in the papers.

    split_instances only sees the most likely class, so a line with probability .4 on a roof with .6 is
    lost and two roofs become one. Here a pixel belongs to a line from `threshold` on, and the roofs then
    grow back until they meet where a line is most likely. `line` replaces the line probability by another map.
    """
    if task not in ("section", "plane"):
        raise ValueError(f"unknown task {task!r}")
    if line is None:
        line = prob[SECTION_LINE] + (prob[PLANE_LINE] if task == "plane" else 0)
    roof = prob.argmax(0) != BACKGROUND
    lines = line >= threshold
    thick_lines = isotropic_dilation(lines, line_radius) if lines.any() else lines
    seeds = label(roof & ~thick_lines, connectivity=1)
    instances = watershed((255 * line.clip(0, 1)).astype(np.uint8), seeds, mask=roof)
    return drop_small_sections(instances) if task == "section" else instances


def instance_scores(instances: np.ndarray, confidence: np.ndarray) -> dict[int, float]:
    """Mean confidence inside each instance. COCO AP needs this to rank the predictions."""
    size = np.bincount(instances.ravel())
    total = np.bincount(instances.ravel(), weights=confidence.ravel())
    return {i: float(total[i] / size[i]) for i in range(1, len(size)) if size[i]}
