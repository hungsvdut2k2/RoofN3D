"""Show the network enlarged images, and bring its predictions back to the original pixels.

With zoom 2 a roof of 13 x 13 pixels covers 26 x 26. The network still gets inputs of the original patch
size (512 x 512), cut from the enlarged patch, so it needs no more memory but sees half as far around.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from roof3d.data.labels import CLASS_NAMES


def enlarge_image(image: torch.Tensor, zoom: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, C, zoom * H, zoom * W), smooth. Missing heights were already filled in."""
    return F.interpolate(image, scale_factor=zoom, mode="bilinear", align_corners=False)


def enlarge_ids(ids: torch.Tensor, zoom: int) -> torch.Tensor:
    """(B, H, W) instance or class numbers -> (B, zoom * H, zoom * W): each pixel becomes a small square."""
    return ids.repeat_interleave(zoom, -2).repeat_interleave(zoom, -1)


def class_probabilities(output: torch.Tensor) -> torch.Tensor:
    """The network's output without extra channels -> probabilities."""
    return output[:, : len(CLASS_NAMES)].softmax(1)


def predict(
    network: Callable[[torch.Tensor, tuple], torch.Tensor],
    image: torch.Tensor,
    zoom: int = 1,
    finish: Callable[[torch.Tensor], torch.Tensor] = class_probabilities,
) -> torch.Tensor:
    """Class probabilities (B, classes, H, W) for whole patches (B, C, H, W).

    `network` gets a crop and its window, the place of the crop in the enlarged patch, and returns class
    scores; `finish` turns these into the maps to average. Crops are as large as in training and overlap by half; their predictions are averaged.
    """
    if zoom == 1:
        return finish(network(image, (...,)).float())
    height, width = image.shape[-2:]
    large = enlarge_image(image, zoom)
    total, count = None, torch.zeros(large.shape[-2:], device=image.device)
    for top in range(0, (zoom - 1) * height + 1, height // 2):
        for left in range(0, (zoom - 1) * width + 1, width // 2):
            window = (..., slice(top, top + height), slice(left, left + width))
            probability = finish(network(large[window], window).float())
            if total is None:
                total = probability.new_zeros(*probability.shape[:2], *large.shape[-2:])
            total[window] += probability
            count[window] += 1
    return F.avg_pool2d(total / count, zoom)  # the mean of the zoom x zoom pixels that were one pixel
