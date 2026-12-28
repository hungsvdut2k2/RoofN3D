import numpy as np
import pytest
from pycocotools import mask as coco_mask

from roof3d.data.labels import PLANE_LINE, SECTION_LINE, SEGMENT
from roof3d.eval.metrics import confusion, encode_instances, instance_metrics, iou_per_class
from roof3d.eval.postprocess import instance_scores, split_by_probability, split_instances


def row_of_houses():
    classes = np.zeros((60, 100), np.int64)
    classes[10:50, 10:90] = SEGMENT
    classes[10:50, 29:31] = PLANE_LINE
    classes[10:50, 59:61] = SECTION_LINE
    return classes


def test_lines_split_planes_and_sections():
    classes = row_of_houses()
    planes, sections = split_instances(classes, "plane"), split_instances(classes, "section")
    assert planes.max() == 3 and sections.max() == 2
    assert ((planes > 0) == (classes > 0)).all()  # line pixels are given back to the instances
    assert sections[30, 15] == sections[30, 45] != sections[30, 75]


def test_thickening_closes_a_gap_in_a_line():
    classes = row_of_houses()
    classes[28:32, 59:61] = SEGMENT
    assert split_instances(classes, "section", 0).max() == 1
    assert split_instances(classes, "section", 6).max() == 2


def test_empty_tile():
    empty = split_instances(np.zeros((40, 40), np.int64), "plane")
    assert empty.max() == 0 and encode_instances(empty) == {} and instance_scores(empty, empty) == {}


def test_perfect_prediction_scores_one_even_with_many_instances():
    ids = np.arange(1, 226).reshape(15, 15).repeat(6, 0).repeat(6, 1)  # 225 > COCO's usual limit of 100
    truth = list(encode_instances(ids).values())
    result = instance_metrics(truth, [0.5] * len(truth), truth)
    assert result == pytest.approx({"AP": 1, "AP50": 1, "AP75": 1, "AR": 1, "F1": 1})


def test_half_found_and_nothing_found():
    ids = np.arange(1, 5).reshape(2, 2).repeat(10, 0).repeat(10, 1)
    truth = list(encode_instances(ids).values())
    assert instance_metrics(truth[:2], [0.9, 0.8], truth)["AR"] == pytest.approx(0.5)
    assert instance_metrics([], [], truth)["AP"] == 0


def test_pixel_iou():
    table = confusion(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 3)
    assert iou_per_class(table)[:2] == pytest.approx([1 / 2, 2 / 3]) and np.isnan(iou_per_class(table)[2])


def test_instances_are_encoded_like_full_masks():
    ids = np.zeros((40, 50), np.int32)
    ids[0:7, 0:9] = 1  # touches the first corner
    ids[33:, 41:] = 2  # touches the last corner
    ids[10:20, 10:20] = 4  # number 3 does not exist
    ids[12:15, 12:15] = 5  # a hole in number 4
    ids[35:, 20:25] = 6  # touches only the bottom edge
    full = {i: coco_mask.encode(np.asfortranarray(ids == i).astype(np.uint8)) for i in (1, 2, 4, 5, 6)}
    assert encode_instances(ids) == full


def test_far_apart_groups_are_scored_together():
    """Matching happens per group of touching roofs, but precision is over the whole tile."""
    ids = np.zeros((100, 100), np.int32)
    for number, corner in enumerate((0, 30, 60), start=1):
        ids[corner : corner + 10, corner : corner + 10] = number
    roofs = encode_instances(ids)
    # The surest prediction is wrong, the next two are perfect, the third roof is missed.
    invented = encode_instances((np.indices((100, 100)).sum(0) > 180).astype(np.int32))[1]
    result = instance_metrics([invented, roofs[1], roofs[2]], [0.9, 0.8, 0.7], list(roofs.values()))
    assert result["AR"] == pytest.approx(2 / 3)
    assert result["AP"] == pytest.approx(2 / 3 * 67 / 101, abs=1e-6)  # precision 2/3 up to recall 2/3


def test_a_faint_line_still_splits_two_roofs():
    prob = np.zeros((4, 20, 40), np.float32)
    prob[SEGMENT] = 1
    prob[SEGMENT, :, 19:21], prob[SECTION_LINE, :, 19:21] = 0.7, 0.3  # never the most likely class
    assert split_instances(prob.argmax(0), "section", 0).max() == 1
    for task in ("plane", "section"):
        found = split_by_probability(prob, task, 0.2, 1)
        assert found.max() == 2 and (found > 0).all() and found[0, 0] != found[0, -1]
        assert split_by_probability(prob, task, 0.4, 1).max() == 1
