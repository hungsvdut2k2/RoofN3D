"""Faster versions of slow parts of Mask2Former in `transformers`. They calculate the same as the originals.

tests/test_faster.py compares them with the originals; scripts/profile_training.py measures the time.
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from transformers.models.mask2former.modeling_mask2former import (
    Mask2FormerAttention,
    Mask2FormerLoss,
    dice_loss,
    pair_wise_dice_loss,
    sample_point,
    sigmoid_cross_entropy_loss,
)


class FasterLoss(Mask2FormerLoss):
    """The loss is calculated for the answers after each of the 10 stages of the network, for every image.

    The original pairs roofs with queries one stage and one image at a time (80 times per step), and the GPU has
    to wait for the CPU each time. Here the GPU prepares everything, and the CPU then finds all pairs at once.
    The original also copies every true mask in full for each stage; here only the sampled points are read.
    """

    def forward(self, masks_queries_logits, class_queries_logits, mask_labels, class_labels, auxiliary_predictions=()):
        stages = [(masks_queries_logits, class_queries_logits)]
        stages += [(s["masks_queries_logits"], s["class_queries_logits"]) for s in auxiliary_predictions or ()]
        count = self.get_num_masks(class_labels, class_labels[0].device)
        targets = torch.cat(mask_labels)
        starts = [0]
        for labels in class_labels:
            starts.append(starts[-1] + len(labels))

        losses = {}
        pairs = self.find_pairs(stages, mask_labels, class_labels)
        for number, ((masks, classes), found) in enumerate(zip(stages, pairs, strict=True)):
            end = f"_{number - 1}" if number else ""  # the names that get_loss_dict expects
            image, query = self._get_predictions_permutation_indices(found)
            target = torch.cat([start + roof for start, (_, roof) in zip(starts, found)])
            image, query, target = (x.to(masks.device, non_blocking=True) for x in (image, query, target))
            predicted = masks[image, query][:, None]
            with torch.no_grad():
                points = self.sample_points_using_uncertainty(
                    predicted, self.calculate_uncertainty, self.num_points, self.oversample_ratio, self.importance_sample_ratio
                )
                wanted = read_points(targets, target, points)
            logits = sample_point(predicted, points, align_corners=False).squeeze(1)
            losses["loss_mask" + end] = sigmoid_cross_entropy_loss(logits, wanted, count)
            losses["loss_dice" + end] = dice_loss(logits, wanted, count)
            losses["loss_cross_entropy" + end] = self.loss_labels(classes, class_labels, found)["loss_cross_entropy"]
        return losses

    @torch.no_grad()
    def find_pairs(self, stages: list, mask_labels: list, class_labels: list) -> list[list[tuple]]:
        """For each stage and image: the numbers of the chosen queries and of their roofs."""
        matcher, device = self.matcher, stages[0][0].device
        points = torch.rand(len(stages), len(mask_labels), matcher.num_points, 2, device=device)
        # (roofs, stages, points): all masks of an image share their points, so they can be read together.
        wanted = [
            sample_point(masks[None].float(), points[:, i].reshape(1, -1, 2), align_corners=False)[0]
            .view(len(masks), len(stages), matcher.num_points)
            for i, masks in enumerate(mask_labels)
        ]
        costs = []
        for number, (masks, classes) in enumerate(stages):
            predicted = sample_point(masks, points[number], align_corners=False)
            chances = classes.softmax(-1)
            for i, labels in enumerate(class_labels):
                cost = matcher.cost_mask * pair_costs(predicted[i], wanted[i][:, number])
                cost = cost + matcher.cost_dice * pair_wise_dice_loss(predicted[i], wanted[i][:, number])
                costs.append(cost - matcher.cost_class * chances[i][:, labels])
        worst = torch.finfo(costs[0].dtype).max
        together = torch.cat([cost.flatten() for cost in costs]).nan_to_num(worst, worst, worst).cpu()
        parts = together.split([cost.numel() for cost in costs])
        pairs = [linear_sum_assignment(part.view(cost.shape).numpy()) for part, cost in zip(parts, costs, strict=True)]
        pairs = [(torch.as_tensor(query), torch.as_tensor(roof)) for query, roof in pairs]
        size = len(mask_labels)
        return [pairs[start : start + size] for start in range(0, len(pairs), size)]


def pair_costs(logits: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    """(Q, P) and (N, P) -> (Q, N): the mean binary cross-entropy of every pair.

    It is softplus(x) - x * t, so one matrix product is enough; the original needs two and more memory.
    """
    return (F.softplus(logits).sum(-1, keepdim=True) - logits @ wanted.T) / logits.shape[-1]


def read_points(masks: torch.Tensor, which: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """The values of masks[which] at the points (M, P, 2), without copying the masks. As grid_sample: bilinear,
    zero outside."""
    height, width = masks.shape[-2:]
    x, y = points[..., 0] * width - 0.5, points[..., 1] * height - 0.5
    left, top = x.floor(), y.floor()
    right_share, bottom_share = x - left, y - top
    which = which[:, None]
    total = torch.zeros_like(x)
    for down, row_share in ((0, 1 - bottom_share), (1, bottom_share)):
        for right, column_share in ((0, 1 - right_share), (1, right_share)):
            row, column = (top + down).long(), (left + right).long()
            inside = (row >= 0) & (row < height) & (column >= 0) & (column < width)
            value = masks[which, row.clamp(0, height - 1), column.clamp(0, width - 1)]
            total += value * inside * row_share * column_share
    return total


class FasterSelfAttention(Mask2FormerAttention):
    """The same attention with PyTorch's built-in function, which has a faster and smaller GPU version."""

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, output_attentions=False):
        if attention_mask is not None:
            raise ValueError("the original decoder never passes a mask here")
        values = hidden_states.transpose(0, 1)
        placed = self.with_pos_embed(hidden_states, position_embeddings).transpose(0, 1)
        size, length, width = values.shape
        query, key, value = (
            layer(x).view(size, length, self.num_heads, self.head_dim).transpose(1, 2)
            for layer, x in ((self.q_proj, placed), (self.k_proj, placed), (self.v_proj, values))
        )
        out = F.scaled_dot_product_attention(query, key, value, dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(out.transpose(1, 2).reshape(size, length, width)).transpose(0, 1), None


class FasterCrossAttention(nn.MultiheadAttention):
    """Without asking for the attention weights, which nobody reads, PyTorch can use its faster function."""

    def forward(self, *args, **options):
        return super().forward(*args, **{**options, "need_weights": False})


def use_faster_attention(network: nn.Module) -> None:
    """Exchange the attention in the decoder. The weights and their names stay the same."""
    for layer in network.model.transformer_module.decoder.layers:
        layer.self_attn.__class__ = FasterSelfAttention
        layer.cross_attn.__class__ = FasterCrossAttention
