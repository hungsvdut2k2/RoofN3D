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
    confidence = instance_scores(instances, 1 - prob[BACKGROUND])
    masks = encode_instances(instances)
    metrics = instance_metrics(list(masks.values()), [confidence[i] for i in masks], truth)
    return {**metrics, "predicted": len(masks), "true": len(truth)}


def pixel_iou(prob: np.ndarray, split_dir: Path, region: Region) -> dict[str, float]:
    """IoU per class. Pixels in overlapping patches are counted once per patch."""
    classes = prob.argmax(0)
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
    tasks = ("plane", "section")
    jobs = {task: pool.submit(score, prob, truth[task], task, PAPER_RADIUS) for task in tasks}
    iou = pixel_iou(prob, split_dir, DEV_REGION)
    scores = {f"dev_{task}_{name}": jobs[task].result()[name] for task in tasks for name in ("AP", "AR", "F1")}
    scores |= {f"dev_IoU_{name.replace(' ', '_')}": value for name, value in iou.items()}
    return {"dev_F1": sum(scores[f"dev_{task}_F1"] for task in tasks) / 2, **scores}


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
        results[f"{name}_pixel_iou"] = pixel_iou(prob[name], *place)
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
