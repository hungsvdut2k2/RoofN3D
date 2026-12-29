"""Training of Mask2Former: the same loop as for the U-Net, with another loss."""

import torch

from roof3d.data.labels import IGNORE
from roof3d.models.mask_former import roof_targets
from roof3d.training.trainer import Trainer


class MaskTrainer(Trainer):
    """It has no scores during training (config.score_from must be after the last epoch): scripts/compare_ideas.py
    scores the last epoch."""

    def parameter_groups(self) -> list:
        return self.model.parameter_groups()

    def forward_loss(self, image: torch.Tensor, label: torch.Tensor, ids: torch.Tensor) -> tuple:
        # Pixels outside the patch have no known roofs. This loss cannot skip pixels, so make them blank:
        # then "no roof here" is the right answer.
        output = self.model(image * (label != IGNORE)[:, None])
        with torch.autocast("cuda", enabled=False):
            return self.model.loss(output, *roof_targets(ids)), output
