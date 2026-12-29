"""Checks for Mask2Former before a real training. Results go into docs/experiments/exp04-mask2former.md.

    python scripts/check_masks.py --data-dir ../data/ROOF3D --run-dir ../runs/check-masks

1. How many true roofs does a training crop have? The network must have more queries than that.
2. What would the scores be if every crop were answered perfectly? The limit of cutting and merging crops.
3. Can the network memorise 8 crops, and how much time and memory does a step need?
"""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from overfit import pick_crops
from torch.utils.data import DataLoader
from tune_decoding import MASKS, TASKS, score_masks

from roof3d.config import TrainConfig
from roof3d.data.augment import augment
from roof3d.data.dataset import Roof3DDataset, quarter_patches
from roof3d.data.tiles import DEV_REGION, PATCH
from roof3d.eval.masks import crops, describe
from roof3d.models.mask_former import CELL, RoofMaskFormer, answers, roof_targets
from roof3d.training.mask_trainer import MaskTrainer
from roof3d.zoom import enlarge_ids, enlarge_image

ZOOM = 2


def count_roofs(split_dir: Path, device: torch.device) -> dict:
    """Planes and sections together, in random crops made exactly as in training."""
    torch.manual_seed(0)
    loader = DataLoader(Roof3DDataset(split_dir, quarter_patches()), 8, num_workers=4)
    counts = []
    for batch in loader:
        batch = augment({name: value.to(device) for name, value in batch.items()}, ZOOM)
        counts += [len(classes) for classes in roof_targets(batch["ids"])[1]]
    return {"crops": len(counts), "median": float(np.median(counts)), "99%": float(np.quantile(counts, 0.99)), "max": max(counts)}


def perfect_answers(split_dir: Path) -> list[dict]:
    """What find_roofs would return if the network drew every true roof exactly, with score 1."""
    size, found = PATCH // ZOOM, []
    data = dict(zip(DEV_REGION.patches, Roof3DDataset(split_dir, list(DEV_REGION.patches)), strict=True))
    for patch, top, left in crops(DEV_REGION, ZOOM):
        rows, cols = DEV_REGION.window(patch)
        for task in TASKS:
            ids = data[patch][task][top : top + size, left : left + size].numpy()
            numbers = np.unique(ids[ids > 0])
            if len(numbers):
                masks = ids[None] == numbers[:, None, None]
                found += describe(masks, np.ones(len(masks)), task, rows.start + top, cols.start + left, DEV_REGION)
    return found


def ious(truth: torch.Tensor, found: torch.Tensor) -> torch.Tensor:
    """For each true mask the IoU of the found mask that covers it best; 0 if nothing was found."""
    if not len(truth) or not len(found):
        return torch.zeros(len(truth), device=truth.device)
    truth, found = truth.flatten(1).float(), found.flatten(1).float()
    both = truth @ found.T
    return (both / (truth.sum(1)[:, None] + found.sum(1)[None] - both)).amax(1)


@torch.no_grad()
def roofs_found(trainer: MaskTrainer, image: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """One row per true roof: its size in enlarged pixels, and the best IoU of three kinds of masks: those of
    queries with class score above .5; those of all queries; and the true mask itself drawn on the coarse grid."""
    trainer.model.eval()
    with torch.autocast("cuda", trainer.amp_dtype, enabled=trainer.amp_dtype is not None):
        output = trainer.model(image)
    results = answers(output, image.shape[-1])
    trainer.model.train()
    rows = []
    for result, true_masks, classes in zip(results, *roof_targets(ids), strict=True):
        for task, (masks, scores) in enumerate(result):
            truth = true_masks[classes == task]
            if len(truth):
                coarse = F.avg_pool2d(truth[None], CELL)
                drawn = F.interpolate(coarse, truth.shape[-2:], mode="bilinear", align_corners=False)[0] > 0.5
                own = (truth * drawn).sum((1, 2)) / (truth.bool() | drawn).sum((1, 2))
                rows.append(torch.stack([truth.sum((1, 2)), ious(truth, masks[scores > 0.5]), ious(truth, masks), own], 1))
    return torch.cat(rows)


def by_size(rows: torch.Tensor) -> list[dict]:
    """Share of roofs with IoU above .5, for small to large roofs (sizes in enlarged pixels)."""
    groups = []
    for low, high in ((0, 64), (64, 256), (256, 1024), (1024, float("inf"))):
        group = rows[(rows[:, 0] >= low) & (rows[:, 0] < high)]
        shares = [round(x, 3) for x in (group[:, 1:] > 0.5).float().mean(0).tolist()] if len(group) else [None] * 3
        groups.append({"from": low, "roofs": len(group), **dict(zip(("found", "any query", "limit"), shares, strict=True))})
    return groups


def memorise(split_dir: Path, run_dir: Path, steps: int) -> list[dict]:
    config = TrainConfig(run_dir=str(run_dir), model="mask2former", zoom=ZOOM, lr=1e-4, weight_decay=0.05, grad_clip=0.01)
    torch.manual_seed(config.seed)
    trainer = MaskTrainer(RoofMaskFormer(config.queries), config)
    for group in trainer.optimizer.param_groups:
        group["lr"] = config.lr * group["scale"]
    image, label, ids = (x.to(trainer.device) for x in pick_crops(split_dir, 8, PATCH // ZOOM))
    image, label, ids = enlarge_image(image, ZOOM), enlarge_ids(label, ZOOM), enlarge_ids(ids, ZOOM)
    trainer.model.train()
    rows, start = [], time.time()
    for step in range(1, steps + 1):
        loss, _ = trainer.compute_loss(image, label, ids)
        trainer.scaler.scale(loss).backward()
        norm = trainer.update_weights()
        if step == 1 or step % 50 == 0:
            rows.append({"step": step, "loss": round(loss.item(), 3), "grad_norm": round(norm.item(), 2),
                         "found": round((roofs_found(trainer, image, ids)[:, 1] > 0.5).float().mean().item(), 3), "seconds": round(time.time() - start),
                         "GB": round(torch.cuda.max_memory_allocated() / 1e9, 1)})  # fmt: skip
            print(rows[-1], flush=True)
    rows.append(by_size(roofs_found(trainer, image, ids)))
    print(rows[-1], flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ROOF3D"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/check-masks"))
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    split_dir = args.data_dir / "train"

    result = {"roofs per crop": count_roofs(split_dir, torch.device("cuda"))}
    print(result, flush=True)
    file = args.run_dir / "perfect.json"
    file.write_text(json.dumps(perfect_answers(split_dir)))
    with ProcessPoolExecutor(6, multiprocessing.get_context("spawn")) as pool:
        for task in TASKS:
            jobs = {s: pool.submit(score_masks, file, split_dir / "region_truth.json", task, s) for s in MASKS if s[0] == 0.5}
            result[f"perfect {task}"] = {str(s): job.result()["all"] for s, job in jobs.items()}
            print(task, result[f"perfect {task}"], flush=True)
    result["memorise"] = memorise(split_dir, args.run_dir, args.steps)
    (args.run_dir / "metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
