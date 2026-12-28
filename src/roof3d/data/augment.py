"""Random changes to training batches, done on the GPU: any rotation, plus colour jitter.
With zoom, also a random crop of the enlarged patch."""

import math

import torch
import torch.nn.functional as F

from roof3d.data.labels import IGNORE, LINE_RADIUS, make_labels


def rotate(
    batch: dict[str, torch.Tensor], angles: torch.Tensor, zoom: int = 1, centres: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """Rotate each patch by its own angle (radians) and make the class labels afterwards.

    Making labels after the rotation keeps the separation lines equally thin at every angle.
    With zoom, the output shows a part of the patch, enlarged to the size of the whole patch, around
    `centres` (x, y from -1 to 1). Lines get `zoom` times as many pixels, so they stay 0.6 m wide.
    """
    image = batch["image"]
    cos, sin, zero = angles.cos(), angles.sin(), torch.zeros_like(angles)
    matrix = torch.stack([cos, -sin, zero, sin, cos, zero], 1).view(-1, 2, 3)
    if zoom > 1:
        matrix = torch.cat([matrix[:, :, :2] / zoom, centres.unsqueeze(-1)], 2)
    grid = F.affine_grid(matrix, list(image.shape), align_corners=False)

    def nearest(ids: torch.Tensor) -> torch.Tensor:
        # Blending instance 3 and 5 into "4" would be wrong, so copy the nearest pixel.
        moved = F.grid_sample(ids.float().unsqueeze(1), grid, mode="nearest", align_corners=False)
        return moved.squeeze(1).round().long()

    section, plane = nearest(batch["section"]), nearest(batch["plane"])
    labels = make_labels(section, plane, zoom * LINE_RADIUS)
    labels[(grid.abs() > 1).any(-1)] = IGNORE  # corners that fell outside the patch
    turned = F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return {"image": turned, "label": labels, "ids": torch.stack([plane, section], 1)}


def jitter_colour(image: torch.Tensor, strength: float = 0.2) -> torch.Tensor:
    """Change brightness, contrast and saturation of the RGB channels; heights stay as they are."""
    rgb = image[:, :3]
    factor = 1 + strength * (2 * torch.rand(3, len(image), 1, 1, 1, device=image.device) - 1)
    rgb = (rgb + 1) * factor[0] - 1
    mean = rgb.mean((1, 2, 3), keepdim=True)
    rgb = (rgb - mean) * factor[1] + mean
    grey = rgb.mean(1, keepdim=True)
    rgb = (rgb - grey) * factor[2] + grey
    return torch.cat([rgb.clamp(-1, 1), image[:, 3:]], 1)


def augment(batch: dict[str, torch.Tensor], zoom: int = 1) -> dict[str, torch.Tensor]:
    count, device = len(batch["image"]), batch["image"].device
    angles = torch.rand(count, device=device) * 2 * math.pi
    centres = None
    if zoom > 1:  # anywhere, as long as the crop would stay inside the patch without the rotation
        centres = (2 * torch.rand(count, 2, device=device) - 1) * (1 - 1 / zoom)
    out = rotate(batch, angles, zoom, centres)
    out["image"] = jitter_colour(out["image"])
    return out
