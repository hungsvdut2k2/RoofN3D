"""Sanity check: can the model memorise 8 small images? If not, more training cannot help.

    uv run python scripts/overfit.py --steps 300
    uv run python scripts/overfit.py --crop 128 --zoom 2 --run-dir runs/overfit-zoom2    the same, enlarged

It uses the real network, loss and optimiser, but repeats the same 8 crops without random changes.
Every row shows the loss, the gradient norm (how hard this step pulls on the weights) and the IoU
(overlap with the truth, 1 = perfect) of each class on those same 8 crops, in original pixels.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from roof3d.config import TrainConfig
from roof3d.data.dataset import Roof3DDataset
from roof3d.data.labels import CLASS_NAMES, make_labels
from roof3d.data.tiles import train_patches
from roof3d.eval.metrics import confusion, iou_per_class
from roof3d.models.unet import RoofUnet
from roof3d.training.ideas import OUTPUTS
from roof3d.training.trainer import Trainer
from roof3d.zoom import class_probabilities, enlarge_ids, enlarge_image


def pick_crops(split_dir: Path, count: int, size: int) -> tuple[torch.Tensor, ...]:
    """Middle crops, spread over the training area, that contain all four classes."""
    patches = list(train_patches())
    images, labels, ids = [], [], []
    for number in patches[:: len(patches) // (count * 4)]:
        item = Roof3DDataset(split_dir, [number])[0]
        start = (item["image"].shape[-1] - size) // 2
        window = (..., slice(start, start + size), slice(start, start + size))
        label = make_labels(item["section"][None], item["plane"][None])[window]
        if (torch.bincount(label.flatten(), minlength=4) > 200).all():
            images.append(item["image"][window])
            labels.append(label[0])
            ids.append(torch.stack([item["plane"][window], item["section"][window]]))
        if len(images) == count:
            return torch.stack(images), torch.stack(labels), torch.stack(ids)
    raise ValueError(f"found only {len(images)} suitable crops")


@torch.no_grad()
def overlap(trainer: Trainer, image: torch.Tensor, label: torch.Tensor, zoom: int) -> dict[str, float]:
    trainer.model.eval()
    predicted = F.avg_pool2d(class_probabilities(trainer.model(image)), zoom).argmax(1).cpu().numpy()
    trainer.model.train()
    ious = iou_per_class(confusion(predicted, label.cpu().numpy(), len(CLASS_NAMES)))
    return {name: round(float(iou), 3) for name, iou in zip(CLASS_NAMES, ious, strict=True)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--every", type=int, default=25, help="steps between two IoU checks")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/overfit"))
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--crop", type=int, default=256, help="original pixels; whole 512 patches need more memory than a laptop has")
    parser.add_argument("--zoom", type=int, default=1, help="enlarge the crops this many times")
    parser.add_argument("--idea", choices=OUTPUTS, default="none")
    parser.add_argument("--data-dir", default="data/ROOF3D")
    args = parser.parse_args()

    config = TrainConfig(run_dir=str(args.run_dir), pretrained=args.pretrained, zoom=args.zoom, idea=args.idea, data_dir=args.data_dir)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    trainer = Trainer(RoofUnet(config.encoder, config.use_dsm, config.pretrained, extra=OUTPUTS[args.idea]), config)
    crops = pick_crops(Path(config.data_dir) / "train", config.batch_size, args.crop)
    image, truth, ids = (x.to(trainer.device) for x in crops)
    image, label = enlarge_image(image, args.zoom), enlarge_ids(truth, args.zoom)
    ids = enlarge_ids(ids, args.zoom)
    print(f"{len(image)} crops of {args.crop} x {args.crop}, enlarged {args.zoom} times, on {trainer.device}", flush=True)

    trainer.model.train()
    start = time.time()
    with (args.run_dir / "log.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            plain = None
            if args.idea != "none" and (step == 1 or step % args.every == 0):  # how much does the idea add?
                with torch.no_grad():
                    plain = trainer.compute_loss(image, label)[0].item()
            loss, _ = trainer.compute_loss(image, label, ids)
            loss.backward()
            # An infinite limit changes nothing; the function is only used to measure the norm.
            norm = torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), float("inf"))
            trainer.optimizer.step()
            trainer.optimizer.zero_grad(set_to_none=True)
            row = {"step": step, "loss": round(loss.item(), 4), "grad_norm": round(norm.item(), 3)}
            if plain is not None:
                row["loss_without_idea"] = round(plain, 4)
            if step % args.every == 0:
                row |= {"iou": overlap(trainer, image, truth, args.zoom), "seconds": round(time.time() - start)}
                print(row, flush=True)
            log.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
