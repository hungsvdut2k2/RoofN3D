"""What the network is punished for."""

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from roof3d.data.labels import IGNORE, PLANE_LINE, SECTION_LINE, SEGMENT

# Lines are rare, so mistakes on them cost more (weights from the 2024 paper).
# Order: background, segment, plane line, section line.
CLASS_WEIGHTS = (1.0, 1.5, 6.0, 6.2)


def generalized_dice(prob: torch.Tensor, onehot: torch.Tensor) -> torch.Tensor:
    """1 - overlap of prediction and truth, where rare classes count more (Sudre et al. 2017).

    Classes that do not occur in the batch have no overlap to measure and are left out.
    """
    size = onehot.sum((0, 2, 3))
    weight = torch.where(size > 0, 1 / size.clamp(min=1) ** 2, 0)
    shared = (weight * (prob * onehot).sum((0, 2, 3))).sum()
    total = (weight * (prob + onehot).sum((0, 2, 3))).sum()
    return 1 - 2 * shared / total.clamp(min=1e-12)


class TopologyLoss(nn.Module):
    """Compare how prediction and truth "look" to a pretrained network (Mosinska et al. 2018).

    A small gap in a line is only a few wrong pixels, yet it merges two roofs. The features of a
    VGG19 network react to such gaps much more than a pixel-by-pixel loss does.
    """

    LAYERS = (3, 8, 17)  # after the activations relu1_2, relu2_2 and relu3_4

    def __init__(self):
        super().__init__()
        weights = torchvision.models.VGG19_Weights.IMAGENET1K_V1
        self.vgg = torchvision.models.vgg19(weights=weights).features[: self.LAYERS[-1] + 1].eval()
        for layer in self.vgg:
            if isinstance(layer, nn.ReLU):
                layer.inplace = False
        self.requires_grad_(False)

    def look(self, maps: torch.Tensor) -> list[torch.Tensor]:
        x = maps.unsqueeze(1).expand(-1, 3, -1, -1)
        features = []
        for index, layer in enumerate(self.vgg):
            x = layer(x)
            if index in self.LAYERS:
                features.append(x)
        return features

    def forward(self, prob: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        """Both inputs are (B, H, W) maps with values 0..1."""
        with torch.no_grad():
            wanted = self.look(truth)
        pairs = zip(self.look(prob), wanted, strict=True)
        return sum(F.mse_loss(p.float(), w.float()) for p, w in pairs)


class RoofLoss(nn.Module):
    def __init__(self, topo: bool):
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(CLASS_WEIGHTS))
        self.topology = TopologyLoss() if topo else None

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = logits.float()  # half precision is too coarse for the sums below
        known = labels != IGNORE
        loss = F.cross_entropy(logits, labels, self.class_weights, ignore_index=IGNORE)

        onehot = F.one_hot(labels.where(known, 0), logits.shape[1]).permute(0, 3, 1, 2)
        onehot = onehot * known.unsqueeze(1).float()
        prob = logits.softmax(1) * known.unsqueeze(1)
        loss = loss + generalized_dice(prob, onehot)

        if self.topology is not None:
            lines = [PLANE_LINE, SECTION_LINE]
            loss = loss + 0.05 * self.topology(prob[:, SEGMENT], onehot[:, SEGMENT])
            loss = loss + 0.1 * self.topology(prob[:, lines].sum(1), onehot[:, lines].sum(1))
        return loss
