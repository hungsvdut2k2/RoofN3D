"""Score a trained model on a whole region, the way the papers do.

    python -m roof3d.evaluate --run-dir runs/baseline          dev region: use this to make decisions
    python -m roof3d.evaluate --run-dir runs/baseline --test   also the test tile: only for the final score

Every decision made after looking at the test score makes that score less honest, so it is not computed
unless asked for. Writes metrics.json and prediction.png into the run folder.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from roof3d.data.dataset import Roof3DDataset
from roof3d.data.labels import BACKGROUND, CLASS_NAMES, make_labels
from roof3d.data.tiles import DEV_REGION, TEST_REGION, Region, stitch_mean
from roof3d.eval.metrics import confusion, encode_instances, instance_metrics, iou_per_class
from roof3d.eval.postprocess import instance_scores, split_instances
from roof3d.models.unet import RoofUnet
from roof3d.training.ideas import OUTPUTS
from roof3d.training.trainer import pick_device
from roof3d.zoom import class_probabilities, predict

PAPER_RADIUS = 6  # how far the 2024 paper thickens separation lines, in pixels
RADII = (0, 1, 2, 3, PAPER_RADIUS)
TASKS = ("plane", "section")
# Lowest score and free share for eval/masks.py paint, the same after every epoch. It was the best of 15 settings
# for the first run (mask2former-42), so these scores are a little optimistic; decisions use the honest F1.
MASK_SETTING = (0.05, 0.5)
WORKERS = 6  # scorings that run at the same time; each needs about 0.5 GB of memory


def turn(image: torch.Tensor, view: int) -> torch.Tensor:
    """View 0 to 3: turned by 0, 90, 180, 270 degrees. View 4 to 7: the same, mirrored first."""
    return torch.rot90(image.flip(-1) if view >= 4 else image, view % 4, (-2, -1))


def turn_back(image: torch.Tensor, view: int) -> torch.Tensor:
    image = torch.rot90(image, -(view % 4), (-2, -1))
    return image.flip(-1) if view >= 4 else image


@torch.no_grad()
def predict_region(
    model: torch.nn.Module, split_dir: Path, region: Region, zoom: int = 1, views: int = 1, finish=class_probabilities
) -> np.ndarray:
    """Class probabilities (4, H, W) of a whole region in original pixels, averaged where patches overlap.

    With 8 views the network also sees every patch turned and mirrored, and the 8 answers are averaged.
    """
    device = next(model.parameters()).device
    dataset = Roof3DDataset(split_dir, region.patches)
    patches = {}
    for number, item in zip(region.patches, dataset, strict=True):
        image = item["image"][None].to(device)
        total = 0
        for view in range(views):
            turned = turn(image, view)
            with torch.autocast("cuda", enabled=device.type == "cuda" and views > 1):
                total = total + turn_back(predict(lambda crop, _: model(crop), turned, zoom, finish), view)
        patches[number] = (total / views)[0].cpu().numpy()
    return stitch_mean(region, patches)


def score(prob: np.ndarray, truth: list[dict], task: str, radius: int) -> dict[str, float]:
    instances = split_instances(prob.argmax(0), task, radius)
    # The papers do not say how predictions are ranked; we use the mean probability of "not background".
    return score_instances(instances, instance_scores(instances, 1 - prob[BACKGROUND]), truth)


def score_instances(instances: np.ndarray, confidence: dict[int, float], truth: list[dict]) -> dict[str, float]:
    masks = encode_instances(instances)
    metrics = instance_metrics(list(masks.values()), [confidence[i] for i in masks], truth)
    return {**metrics, "predicted": len(masks), "true": len(truth)}


def score_masks(found: list[dict], truth: list[dict], task: str) -> tuple[dict[str, float], np.ndarray]:
    """The same for the masks of Mask2Former, and the map of roof numbers."""
    from roof3d.eval.masks import paint  # needs `transformers`, which the other networks do not

    instances, confidence = paint(found, task, DEV_REGION.shape, *MASK_SETTING)
    return score_instances(instances, confidence, truth), instances


def pixel_iou(classes: np.ndarray, split_dir: Path, region: Region) -> dict[str, float]:
    """IoU per class, from a map (H, W) of class numbers. Pixels in overlapping patches count once per patch."""
    table = np.zeros((len(CLASS_NAMES),) * 2, np.int64)
    for number, item in zip(region.patches, Roof3DDataset(split_dir, region.patches), strict=True):
        labels = make_labels(item["section"][None], item["plane"][None])[0].numpy()
        table += confusion(classes[region.window(number)], labels, len(CLASS_NAMES))
    return dict(zip(CLASS_NAMES, iou_per_class(table).tolist(), strict=True))


def score_dev(patches: list[np.ndarray], split_dir: Path, pool: Executor) -> dict[str, float]:
    """Scores after each training epoch, from the class probabilities of every dev patch.

    The lines are always thickened as in the paper, so that epochs can be compared with each other.
    dev_F1 is the one number that chooses the best epoch: F1 combines AP and AR, and roof planes and
    building sections count equally.
    """
    prob = stitch_mean(DEV_REGION, dict(zip(DEV_REGION.patches, patches, strict=True)))
    truth = json.loads((split_dir / "region_truth.json").read_text())
    jobs = {task: pool.submit(score, prob, truth[task], task, PAPER_RADIUS) for task in TASKS}
    iou = pixel_iou(prob.argmax(0), split_dir, DEV_REGION)
    return epoch_scores({task: job.result() for task, job in jobs.items()}, iou)


def score_dev_masks(found: list[dict], split_dir: Path, pool: Executor) -> dict[str, float]:
    """The same scores for Mask2Former, from all masks it finds in the dev region.

    It draws no lines. For the IoU they are drawn around its roofs, as they are around the true roofs.
    """
    truth = json.loads((split_dir / "region_truth.json").read_text())
    jobs = {task: pool.submit(score_masks, found, truth[task], task) for task in TASKS}
    results = {task: job.result() for task, job in jobs.items()}
    planes, sections = (torch.from_numpy(results[task][1])[None] for task in TASKS)
    iou = pixel_iou(make_labels(sections, planes)[0].numpy(), split_dir, DEV_REGION)
    return epoch_scores({task: metrics for task, (metrics, _) in results.items()}, iou)


def epoch_scores(metrics: dict[str, dict], iou: dict[str, float]) -> dict[str, float]:
    """One flat row for the log: every metric for planes, for sections and their mean, then the IoU per class."""
    names = ("F1", "AP", "AP50", "AP75", "AR")
    scores = {f"dev_{name}": sum(metrics[task][name] for task in TASKS) / 2 for name in names}
    scores |= {f"dev_{task}_{name}": metrics[task][name] for task in TASKS for name in names}
    return scores | {f"dev_IoU_{name.replace(' ', '_')}": value for name, value in iou.items()}


def draw(prob: np.ndarray, split_dir: Path, region: Region, radius: int, path: Path) -> None:
    """Image with the RGB tile on top and the predicted roof planes in random colours below."""
    images = {
        n: item["image"][:3].numpy()
        for n, item in zip(region.patches, Roof3DDataset(split_dir, region.patches), strict=True)
    }
    rgb = ((stitch_mean(region, images).transpose(1, 2, 0) + 1) * 127.5).astype(np.uint8)
    planes = split_instances(prob.argmax(0), "plane", radius)
    colours = np.random.default_rng(0).integers(60, 256, (planes.max() + 1, 3), dtype=np.uint8)
    colours[0] = 0
    Image.fromarray(np.concatenate([rgb, colours[planes]])).save(path)


def load_model(path: Path) -> tuple[dict, RoofUnet]:
    """A saved checkpoint and its network, ready to predict."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    options = (config.get(name, False) for name in ("pretrained", "height_detail"))  # older runs lack them
    model = RoofUnet(config["encoder"], config["use_dsm"], *options, OUTPUTS[config.get("idea", "none")])
    model.load_state_dict(checkpoint["model"])
    return checkpoint, model.to(pick_device()).eval()


def evaluate(run_dir: Path, data_dir: Path, test: bool = False) -> dict:
    checkpoint, model = load_model(run_dir / "best.pt")
    config = checkpoint["config"]

    places = {"dev": (data_dir / "train", DEV_REGION)}
    if test:
        places["test"] = (data_dir / "val", TEST_REGION)
    truth = {name: json.loads((folder / "region_truth.json").read_text()) for name, (folder, _) in places.items()}
    prob = {name: predict_region(model, *place, config.get("zoom", 1)) for name, place in places.items()}

    results = {"epoch": checkpoint["epoch"]}
    for name, place in places.items():
        results[f"{name}_pixel_iou"] = pixel_iou(prob[name].argmax(0), *place)
    # "spawn" starts clean processes; copying one that already uses the GPU can hang.
    with ProcessPoolExecutor(WORKERS, multiprocessing.get_context("spawn")) as pool:
        jobs = {
            (task, name, radius): pool.submit(score, prob[name], truth[name][task], task, radius)
            for task in ("plane", "section")
            for name in places
            for radius in RADII
        }
        scores = {key: job.result() for key, job in jobs.items()}
    for task in ("plane", "section"):
        # Choose the radius on the dev region; choosing it on the test tile would flatter the result.
        dev = {radius: scores[task, "dev", radius]["AP"] for radius in RADII}
        tuned = max(dev, key=dev.get)
        results[task] = {"dev_AP_by_radius": dev, "tuned_radius": tuned}
        for name in places:
            results[task][f"{name}_tuned_radius"] = scores[task, name, tuned]
            results[task][f"{name}_paper_radius"] = scores[task, name, PAPER_RADIUS]
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    shown = "test" if test else "dev"
    draw(prob[shown], *places[shown], results["plane"]["tuned_radius"], run_dir / "prediction.png")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ROOF3D"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--test", action="store_true", help="also score the test tile (only for the final score)")
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
