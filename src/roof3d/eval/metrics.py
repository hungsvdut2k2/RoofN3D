"""Scores for instances (COCO AP / AR) and for pixels (IoU)."""

import contextlib
import io

import numpy as np
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.ndimage import find_objects
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

LOWEST_IOU = 0.5  # COCO's thresholds run from 0.50 to 0.95


def encode_instances(instances: np.ndarray) -> dict[int, dict]:
    """(H, W) instance numbers -> {number: RLE mask}."""
    height, width = instances.shape
    rles = {}
    for number, box in enumerate(find_objects(instances), start=1):
        if box is not None:
            # RLE stores the lengths of the runs 0, 1, 0, ... column by column. Only the columns that
            # contain the instance are read; the empty ones just make the first and last run longer.
            columns = box[1]
            mask = (instances[:, columns] == number).ravel(order="F")
            changes = np.flatnonzero(np.diff(mask, prepend=False, append=False)) + columns.start * height
            changes = changes[changes < width * height]  # nothing follows the last pixel of the tile
            runs = np.diff(changes, prepend=0, append=width * height)
            rles[number] = coco_mask.frPyObjects({"counts": runs.tolist(), "size": [height, width]}, height, width)
    return rles


def match_groups(predicted: list[dict], truth: list[dict]) -> tuple[list[int], list[int]]:
    """Group numbers for predictions and truths. All that could match, also through others, share a group."""
    overlap = coco_mask.iou(predicted, truth, [0] * len(truth))
    rows, columns = np.nonzero(overlap >= LOWEST_IOU)
    total = len(predicted) + len(truth)
    links = coo_array((np.ones(len(rows)), (rows, len(predicted) + columns)), shape=(total, total))
    groups = connected_components(links, directed=False)[1].tolist()
    return groups[: len(predicted)], groups[len(predicted) :]


def instance_metrics(predicted: list[dict], scores: list[float], truth: list[dict]) -> dict[str, float]:
    """COCO metrics for one image, given RLE masks.

    A prediction is correct if its IoU with a true instance is above a threshold. AP averages the
    precision over thresholds 0.50..0.95; AP50 and AP75 use one threshold; AR is the average share of
    true instances that were found. Standard COCO looks at the best 100 predictions only, far too few
    for a tile with 1700 roofs, so here all of them count (as in the paper).
    """
    zero = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR": 0.0, "F1": 0.0}
    if not truth:
        raise ValueError("no ground truth instances to compare with")
    if not predicted:
        return zero

    # COCO compares every prediction with every truth of the same image, which is slow for a tile with
    # thousands of roofs. Below an IoU of 0.5 nothing can match, so each group of possible matches is given
    # to COCO as its own "image". Precision and recall are still calculated over all groups together.
    predicted_groups, truth_groups = match_groups(predicted, truth)

    def entries(rles: list[dict], groups: list[int], extra: list[dict]) -> list[dict]:
        return [
            {"id": i, "image_id": group, "category_id": 1, "iscrowd": 0, "segmentation": rle,
             "area": float(coco_mask.area(rle)), "bbox": coco_mask.toBbox(rle).tolist(), **more}
            for i, (rle, group, more) in enumerate(zip(rles, groups, extra, strict=True), start=1)
        ]

    height, width = truth[0]["size"]
    images = [{"id": group, "height": height, "width": width} for group in {*predicted_groups, *truth_groups}]

    def dataset(annotations: list[dict]) -> COCO:
        coco = COCO()
        coco.dataset = {"images": images, "categories": [{"id": 1}], "annotations": annotations}
        coco.createIndex()
        return coco

    with contextlib.redirect_stdout(io.StringIO()):
        evaluation = COCOeval(
            dataset(entries(truth, truth_groups, [{}] * len(truth))),
            dataset(entries(predicted, predicted_groups, [{"score": s} for s in scores])),
            "segm",
        )
        evaluation.params.maxDets = [len(predicted)]
        evaluation.params.areaRng = evaluation.params.areaRng[:1]  # all sizes together
        evaluation.params.areaRngLbl = evaluation.params.areaRngLbl[:1]
        evaluation.evaluate()
        evaluation.accumulate()
    precision = evaluation.eval["precision"][:, :, 0, 0, 0].mean(1)  # one value per IoU threshold
    ap, ar = float(precision.mean()), float(evaluation.eval["recall"].mean())
    return {
        "AP": ap,
        "AP50": float(precision[0]),
        "AP75": float(precision[5]),
        "AR": ar,
        "F1": 2 * ap * ar / (ap + ar) if ap + ar else 0.0,
    }


def confusion(predicted: np.ndarray, truth: np.ndarray, classes: int) -> np.ndarray:
    """(classes, classes) table: rows = true class, columns = predicted class, values = pixels."""
    return np.bincount(classes * truth.ravel() + predicted.ravel(), minlength=classes**2).reshape(classes, classes)


def iou_per_class(table: np.ndarray) -> np.ndarray:
    """IoU of each class; NaN for a class that occurs in neither prediction nor truth."""
    union = table.sum(0) + table.sum(1) - np.diag(table)
    return np.divide(np.diag(table), union, out=np.full(len(table), np.nan), where=union > 0)
