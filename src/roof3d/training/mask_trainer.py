"""Training of Mask2Former: the same loop as for the U-Net, with another loss."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from roof3d.data.labels import BACKGROUND, IGNORE
from roof3d.data.tiles import DEV_REGION
from roof3d.eval.masks import find_roofs
from roof3d.models.mask_former import roof_targets
from roof3d.training.trainer import Trainer


class MaskTrainer(Trainer):
    def parameter_groups(self) -> list:
        return self.model.parameter_groups()

    def forward_loss(self, image: torch.Tensor, label: torch.Tensor, ids: torch.Tensor) -> tuple:
        # Pixels outside the patch have no known roofs. This loss cannot skip pixels, so make them blank:
        # then "no roof here" is the right answer.
        output = self.model(image * (label != IGNORE)[:, None])
        with torch.autocast("cuda", enabled=False):
            return self.model.loss(output, *roof_targets(ids)), output

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> tuple[float, list[dict]]:
        """The dev loss per crop, and all masks found in the dev region, for evaluate.score_dev_masks."""
        self.model.eval()
        losses = []

        def network(crops: torch.Tensor, ids: torch.Tensor):
            known = torch.full_like(ids[:, 0], BACKGROUND)  # no pixel is IGNORE here
            loss, output = self.compute_loss(crops, known, ids)
            losses.extend([loss.item()] * len(crops))
            return output

        split_dir = Path(loader.dataset.split_dir)
        found = find_roofs(network, self.device, split_dir, DEV_REGION, self.config.zoom)
        return sum(losses) / len(losses), found
