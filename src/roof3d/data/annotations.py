"""Read the COCO annotation files and turn them into arrays."""

import json
from pathlib import Path

import numpy as np
from pycocotools import mask as coco_mask

from roof3d.data.tiles import PATCH, STEP, Region

TASKS = {"section": "annotation_sec.json", "plane": "annotation_plane.json"}


def load_masks(split_dir: Path, task: str) -> dict[int, list[dict]]:
    """Return {patch number: [compressed RLE mask, ...]}; masks without any pixel are dropped.

    RLE (run-length encoding) stores a mask as the lengths of its runs of 0s and 1s.
    The `area` values in the files are wrong, so nothing here uses them.
    """
    content = json.loads((split_dir / TASKS[task]).read_text())
    number = {image["id"]: int(Path(image["file_name"]).stem) for image in content["images"]}
    masks: dict[int, list[dict]] = {n: [] for n in number.values()}
    for annotation in content["annotations"]:
        rle = coco_mask.frPyObjects(annotation["segmentation"][0], PATCH, PATCH)
        if coco_mask.area(rle) > 0:
            masks[number[annotation["image_id"]]].append(rle)
    return masks


def id_map(rles: list[dict]) -> np.ndarray:
    """Draw masks into one image of the same size: 0 = background, 1..N = instance number.

    Larger masks are drawn first, so a small roof part lying on a big one stays visible.
    """
    ids = np.zeros(rles[0]["size"] if rles else (PATCH, PATCH), np.uint16)
    areas = [int(coco_mask.area(rle)) for rle in rles]
    for number, index in enumerate(np.argsort(areas)[::-1], start=1):
        ids[coco_mask.decode(rles[index]).astype(bool)] = number
    return ids


def merge_across_patches(region: Region, masks: dict[int, list[dict]]) -> list[dict]:
    """Join the pieces of each instance that was cut by patch borders; one RLE mask per instance.

    Two pieces from neighbouring patches are the same instance when they agree (IoU > 0.5) inside
    the strip that both patches show. IoU = shared area / combined area.
    """
    pieces = [(number, rle) for number in region.patches for rle in masks[number]]
    first = {}  # patch number -> position of its first piece in `pieces`
    for index, (number, _) in enumerate(pieces):
        first.setdefault(number, index)
    stacks = {n: coco_mask.decode(masks[n]).transpose(2, 0, 1) for n in first}  # (pieces, 512, 512)

    parent = list(range(len(pieces)))

    def root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    for number in first:
        row, col = divmod(number - region.start, region.cols)
        for down, right in ((0, 1), (1, 0)):
            neighbour = number + down * region.cols + right
            if row + down >= region.rows or col + right >= region.cols or neighbour not in first:
                continue
            here = stacks[number][:, down * STEP :, right * STEP :]
            there = stacks[neighbour][:, : PATCH - down * STEP, : PATCH - right * STEP]
            here = here.reshape(len(here), -1).astype(np.float32)
            there = there.reshape(len(there), -1).astype(np.float32)
            shared = here @ there.T  # pixels in common, for every pair of pieces at once
            combined = here.sum(1)[:, None] + there.sum(1)[None] - shared
            for a, b in np.argwhere(shared > 0.5 * combined):
                parent[root(first[number] + a)] = root(first[neighbour] + b)

    groups: dict[int, list[int]] = {}
    for index in range(len(pieces)):
        groups.setdefault(root(index), []).append(index)
    merged = []
    for group in groups.values():
        full = np.zeros(region.shape, np.uint8, order="F")
        for index in group:
            number, rle = pieces[index]
            full[region.window(number)] |= coco_mask.decode(rle)
        merged.append(coco_mask.encode(full))
    return merged
