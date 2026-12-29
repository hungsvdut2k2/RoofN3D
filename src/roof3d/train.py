"""Train the baseline. Run the same command again to continue after an interruption.

python -m roof3d.train --run-dir runs/baseline
python -m roof3d.train --run-dir runs/rgb --no-use-dsm --no-topo-loss
"""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from roof3d.config import TrainConfig
from roof3d.data.dataset import Roof3DDataset, quarter_patches
from roof3d.data.tiles import DEV_REGION, train_patches
from roof3d.evaluate import score_dev, score_dev_masks
from roof3d.models.unet import RoofUnet
from roof3d.training.ideas import OUTPUTS
from roof3d.training.trainer import Trainer


def parse_config() -> TrainConfig:
    """One command-line option for every field of TrainConfig."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for field in fields(TrainConfig):
        kind = {"action": argparse.BooleanOptionalAction} if field.type is bool else {"type": field.type}
        parser.add_argument("--" + field.name.replace("_", "-"), default=field.default, **kind)
    return TrainConfig(**vars(parser.parse_args()))


def main() -> None:
    config = parse_config()
    torch.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = True

    split_dir = Path(config.data_dir) / "train"
    options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": config.num_workers > 0,
    }
    patches = quarter_patches() if config.quarter else train_patches()
    train_loader = DataLoader(Roof3DDataset(split_dir, patches), shuffle=True, drop_last=True, **options)
    dev_loader = DataLoader(Roof3DDataset(split_dir, DEV_REGION.patches), **options)

    if config.model == "mask2former":
        from roof3d.models.mask_former import RoofMaskFormer  # needs `transformers`, which the U-Net does not
        from roof3d.training.mask_trainer import MaskTrainer

        trainer = MaskTrainer(RoofMaskFormer(config.queries), config)
        score = score_dev_masks
    else:
        model = (config.encoder, config.use_dsm, config.pretrained, config.height_detail, OUTPUTS[config.idea])
        trainer = Trainer(RoofUnet(*model), config)
        score = score_dev
    checkpoint = Path(config.run_dir) / "last.pt"
    if checkpoint.exists():
        trainer.load(checkpoint)
        print(f"continuing after epoch {trainer.epoch}")
    print(f"{len(train_loader.dataset)} training and {len(dev_loader.dataset)} dev patches on {trainer.device}")
    # Planes and sections are scored at the same time, in two clean processes ("spawn"): copying this
    # process, which already uses the GPU, can hang.
    with ProcessPoolExecutor(2, multiprocessing.get_context("spawn")) as pool:
        trainer.fit(train_loader, dev_loader, partial(score, split_dir=split_dir, pool=pool))


if __name__ == "__main__":
    main()
