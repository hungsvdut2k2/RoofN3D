"""Mask2Former (Cheng et al. 2022): the network answers with a list of roofs instead of a class per pixel.

It has a fixed number of "queries". Each query answers with one mask (which pixels?) and one class: roof plane,
building section, or "nothing". So neighbouring roofs are separate from the start and no lines have to be drawn.
A building with one plane is found twice, once as a plane and once as a section.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Mask2FormerForUniversalSegmentation

from roof3d.models.faster import FasterLoss, use_faster_attention
from roof3d.models.unet import HeightDetail

WEIGHTS = "facebook/mask2former-swin-tiny-coco-instance"  # learned to find 80 kinds of objects in photos
TASKS = ("plane", "section")  # the classes, in the order of `ids` from data/augment.py
CELL = 4  # masks are predicted on a grid that is 4 times coarser than the input


class WithHeight(nn.Module):
    """The first layer, which also reads heights. The new part starts at zero, so nothing changes at first."""

    def __init__(self, rgb: nn.Conv2d):
        super().__init__()
        self.rgb = rgb
        self.height = nn.Conv2d(4, rgb.out_channels, rgb.kernel_size, rgb.stride)
        nn.init.zeros_(self.height.weight)
        nn.init.zeros_(self.height.bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.rgb(image[:, :3]) + self.height(image[:, 3:])


class RoofMaskFormer(nn.Module):
    """(B, 5, H, W) image -> for each query its class scores (B, Q, 3) and its mask (B, Q, H / 4, W / 4)."""

    def __init__(self, queries: int):
        super().__init__()
        self.net = net = Mask2FormerForUniversalSegmentation.from_pretrained(WEIGHTS)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), persistent=False)

        patches = net.model.pixel_level_module.encoder.swin.embeddings.patch_embeddings
        patches.projection = WithHeight(patches.projection)
        patches.num_channels = 7

        # The weights come with 100 queries. Repeat them, with a little noise: equal queries would always give
        # equal answers.
        decoder = net.model.transformer_module
        for name in ("queries_embedder", "queries_features"):
            old = getattr(decoder, name).weight.detach()
            new = old.repeat(-(-queries // len(old)), 1)[:queries]
            new[len(old) :] += 0.1 * old.std() * torch.randn_like(new[len(old) :])
            setattr(decoder, name, nn.Embedding.from_pretrained(new, freeze=False))
        net.config.num_queries = queries
        net.config.num_labels = len(TASKS)
        net.class_predictor = nn.Linear(net.config.hidden_dim, len(TASKS) + 1)
        net.criterion = FasterLoss(net.config, net.weight_dict)
        use_faster_attention(net)

    def forward(self, image: torch.Tensor):
        rgb = ((image[:, :3] + 1) / 2 - self.mean) / self.std
        height = torch.cat([image[:, 3:4], HeightDetail.describe(image[:, 4:5])], 1)
        return self.net(torch.cat([rgb, height], 1), output_auxiliary_logits=True)

    def loss(self, output, masks: list[torch.Tensor], classes: list[torch.Tensor]) -> torch.Tensor:
        """Each true roof is paired with the query that fits it best; the other queries should say "nothing"."""
        names = ("masks_queries_logits", "class_queries_logits")
        earlier = [{name: layer[name].float() for name in names} for layer in output.auxiliary_logits]
        final = {name: output[name].float() for name in names}
        parts = self.net.get_loss_dict(**final, mask_labels=masks, class_labels=classes, auxiliary_predictions=earlier)
        return self.net.get_loss(parts)

    def parameter_groups(self) -> list[dict]:
        """The pretrained image encoder learns 10 times slower than the rest, as in the paper."""
        slow, fast = [], []
        for name, weight in self.named_parameters():
            old_encoder = "pixel_level_module.encoder" in name and "projection.height" not in name
            (slow if old_encoder else fast).append(weight)
        return [{"params": fast, "scale": 1.0}, {"params": slow, "scale": 0.1}]


def roof_targets(ids: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """(B, 2, H, W) numbers of planes and sections -> for each image all masks (N, H, W) and classes (N,).

    Pieces smaller than one cell of the predicted masks are left out: the network cannot draw them.
    """
    masks, classes = [], []
    for image in ids:
        parts, kinds = [], []
        for task, numbers in enumerate(image):
            found, pixels = numbers.unique(return_counts=True)
            found = found[(found > 0) & (pixels >= CELL**2)]
            parts.append(numbers[None] == found[:, None, None])
            kinds.append(torch.full_like(found, task))
        masks.append(torch.cat(parts))
        classes.append(torch.cat(kinds))
    return masks, classes


@torch.no_grad()
def answers(output, size: int) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
    """For each image and task: masks (N, size, size) and their scores (N,), for all queries.

    As in the paper, a score is the class probability times the mean mask probability inside the mask.
    """
    results = []
    kinds = output.class_queries_logits.float().softmax(-1)[..., : len(TASKS)]
    for kind, logits in zip(kinds, output.masks_queries_logits.float(), strict=True):
        soft = F.interpolate(logits[None], (size, size), mode="bilinear", align_corners=False)[0].sigmoid()
        masks = soft > 0.5
        sure = (soft * masks).sum((1, 2)) / masks.sum((1, 2)).clamp(min=1)
        results.append([(masks, kind[:, task] * sure) for task in range(len(TASKS))])
    return results
