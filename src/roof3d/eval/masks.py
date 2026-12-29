"""From masks found in many overlapping crops to one map of roofs for a whole region (for Mask2Former)."""

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as coco_mask

from roof3d.data.dataset import Roof3DDataset
from roof3d.data.tiles import PATCH, STEP, Region
from roof3d.eval.postprocess import drop_small_sections
from roof3d.models.mask_former import TASKS, answers
from roof3d.training.trainer import pick_precision
from roof3d.zoom import enlarge_ids, enlarge_image

LOWEST_SCORE = 0.05


def crops(region: Region, zoom: int) -> Iterator[tuple[int, int, int]]:
    """(patch, top, left) of crops that overlap by half; top and left are pixels inside the patch.

    Patches overlap too, so a crop that the next patch also contains is left to that patch.
    """
    size = PATCH // zoom
    for patch in region.patches:
        row, col = divmod(patch - region.start, region.cols)
        for top in range(0, PATCH - size + 1, size // 2):
            for left in range(0, PATCH - size + 1, size // 2):
                if (top < STEP or row == region.rows - 1) and (left < STEP or col == region.cols - 1):
                    yield patch, top, left


def describe(masks: np.ndarray, scores: np.ndarray, task: str, top: int, left: int, region: Region) -> list[dict]:
    """Masks (N, h, w) of a crop at (top, left) of the region -> records that can be saved as JSON.

    `cut` means that the mask touches the side of its crop, so the roof probably continues outside.
    """
    _, height, width = masks.shape
    cut = np.zeros(len(masks), bool)
    if top > 0:
        cut |= masks[:, 0].any(1)
    if left > 0:
        cut |= masks[:, :, 0].any(1)
    if top + height < region.shape[0]:
        cut |= masks[:, -1].any(1)
    if left + width < region.shape[1]:
        cut |= masks[:, :, -1].any(1)
    rles = coco_mask.encode(np.asfortranarray(masks.transpose(1, 2, 0).astype(np.uint8)))
    return [
        {"task": task, "score": float(s), "cut": bool(c), "top": top, "left": left,
         "size": r["size"], "counts": r["counts"].decode()}
        for s, c, r in zip(scores, cut, rles, strict=True)
    ]  # fmt: skip


@torch.no_grad()
def find_roofs(network: Callable, device: torch.device, split_dir: Path, region: Region, zoom: int) -> list[dict]:
    """Everything the network finds in a region, crop by crop. The same roof is usually found several times.

    `network` gets a batch of crops and their true roofs (`ids` as in training) and returns the model's output.
    Only the dev loss needs the true roofs.
    """
    size = PATCH // zoom
    by_patch: dict[int, list] = {}
    for patch, top, left in crops(region, zoom):
        by_patch.setdefault(patch, []).append((top, left))
    found = []
    for (patch, places), item in zip(by_patch.items(), Roof3DDataset(split_dir, list(by_patch)), strict=True):
        large = enlarge_image(item["image"][None].to(device), zoom)[0]
        batch = torch.stack([large[:, zoom * y : zoom * y + PATCH, zoom * x : zoom * x + PATCH] for y, x in places])
        true = torch.stack([item[task] for task in TASKS]).to(device)
        ids = torch.stack([enlarge_ids(true[:, y : y + size, x : x + size], zoom) for y, x in places])
        with torch.autocast("cuda", pick_precision(device), enabled=device.type == "cuda"):
            output = network(batch, ids)
        rows, cols = region.window(patch)
        for (top, left), result in zip(places, answers(output, size), strict=True):
            for task, (masks, scores) in zip(TASKS, result, strict=True):
                keep = (scores >= LOWEST_SCORE) & masks.any(-1).any(-1)
                if keep.any():
                    parts = masks[keep].cpu().numpy(), scores[keep].cpu().numpy()
                    found += describe(*parts, task, rows.start + top, cols.start + left, region)
    return found


def paint(
    found: list[dict], task: str, shape: tuple[int, int], lowest_score: float, free: float
) -> tuple[np.ndarray, dict[int, float]]:
    """One map (H, W) of roof numbers, in which each pixel belongs to at most one roof, and each roof's score.

    Whole roofs are painted first, then those cut by the side of their crop, each group from the highest
    score down. A mask only gets pixels that are still free. If less than the share `free` of it is free,
    it is taken for a roof that is already there and left out.
    """
    roofs = [roof for roof in found if roof["task"] == task and roof["score"] >= lowest_score]
    roofs.sort(key=lambda roof: (roof["cut"], -roof["score"]))
    numbers, scores = np.zeros(shape, np.int32), {}
    for number, roof in enumerate(roofs, start=1):
        mask = coco_mask.decode({"size": roof["size"], "counts": roof["counts"].encode()}).astype(bool)
        height, width = mask.shape
        place = numbers[roof["top"] : roof["top"] + height, roof["left"] : roof["left"] + width]
        open_pixels = mask & (place == 0)
        if open_pixels.sum() >= free * mask.sum():
            place[open_pixels] = number
            scores[number] = roof["score"]
    return (drop_small_sections(numbers) if task == "section" else numbers), scores
