"""The faster parts of Mask2Former give the same numbers as the originals. Needs `transformers`."""

from unittest import mock

import pytest
import torch

pytest.importorskip("transformers")

from transformers import Mask2FormerConfig
from transformers.models.mask2former.modeling_mask2former import Mask2FormerAttention, Mask2FormerLoss, sample_point

from roof3d.models.faster import FasterCrossAttention, FasterLoss, FasterSelfAttention, read_points

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS = {"loss_cross_entropy": 2.0, "loss_mask": 5.0, "loss_dice": 5.0}


def same_points(*shape, device=None):
    """Instead of torch.rand: the same points for every mask, image and stage, whatever the order of the calls."""
    points = torch.randn(shape[-2:], generator=torch.Generator().manual_seed(shape[-2])).sigmoid()
    return points.expand(shape).clone().to(device)


def test_the_loss_and_its_gradients_are_the_same():
    torch.manual_seed(0)
    config = Mask2FormerConfig(num_labels=2)
    roofs = [7, 0, 12]
    masks = [torch.zeros(n, 64, 64, dtype=torch.bool, device=DEVICE) for n in roofs]
    for image in masks:
        for mask in image:
            top, left = torch.randint(0, 40, (2,)).tolist()
            mask[top : top + 20, left : left + 15] = True
    classes = [torch.randint(0, 2, (n,), device=DEVICE) for n in roofs]
    results = []
    start = [(torch.randn(3, 30, 16, 16, device=DEVICE) * 3, torch.randn(3, 30, 3, device=DEVICE)) for _ in range(4)]
    for kind, targets in ((Mask2FormerLoss, [m.float() for m in masks]), (FasterLoss, masks)):
        stages = [(m.clone().requires_grad_(), c.clone().requires_grad_()) for m, c in start]
        names = ("masks_queries_logits", "class_queries_logits")
        later = [dict(zip(names, stage, strict=True)) for stage in stages[1:]]
        with mock.patch("torch.rand", same_points):
            parts = kind(config, WEIGHTS).to(DEVICE)(*stages[0], targets, classes, later)
        sum(parts.values()).backward()
        results.append((parts, [x.grad for stage in stages for x in stage]))
    (old, old_grads), (new, new_grads) = results
    assert old.keys() == new.keys()
    for name in old:
        torch.testing.assert_close(new[name], old[name], rtol=1e-4, atol=1e-5)
    for a, b in zip(new_grads, old_grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-6)


def test_points_are_read_as_grid_sample_does():
    masks = torch.rand(5, 24, 32) > 0.5
    which, points = torch.tensor([4, 0, 4]), torch.rand(3, 500, 2)
    expected = sample_point(masks[which][:, None].float(), points, align_corners=False)[:, 0]
    torch.testing.assert_close(read_points(masks, which, points), expected, rtol=1e-4, atol=1e-4)


def test_attention_gives_the_same_output():
    queries, places = torch.randn(30, 2, 64), torch.randn(30, 2, 64)
    old = Mask2FormerAttention(64, 8)
    expected = old(queries, position_embeddings=places, output_attentions=True)[0]
    old.__class__ = FasterSelfAttention
    torch.testing.assert_close(old(queries, position_embeddings=places)[0], expected, rtol=1e-4, atol=1e-5)

    memory, hidden = torch.randn(100, 2, 64), torch.rand(16, 30, 100) > 0.5
    old = torch.nn.MultiheadAttention(64, 8)
    expected = old(queries, memory, memory, attn_mask=hidden)[0]
    old.__class__ = FasterCrossAttention
    torch.testing.assert_close(old(queries, memory, memory, attn_mask=hidden)[0], expected, rtol=1e-4, atol=1e-5)
