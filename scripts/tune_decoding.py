"""Get more out of trained models without training: several views, several models, better roof splitting.

    python scripts/tune_decoding.py --out ../runs/decoding ../runs/pretrained-b3-zoom2 ../runs/pretrained-b3-lrdrop

Uses the dev region only. It tries every setting for every model, seen from 1 and from 8 sides, and for the
average of all models. The best of many settings on the same images looks better than it is. So the settings
are also chosen on the left half of the region and scored on the right half, and the other way round. The mean
of these two scores ("honest") tells how much of the gain is left on roofs that did not choose the settings.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pycocotools import mask as coco_mask

from roof3d.data.labels import BACKGROUND, CLASS_NAMES
from roof3d.data.tiles import DEV_REGION
from roof3d.eval.metrics import encode_instances, instance_metrics
from roof3d.eval.postprocess import instance_scores, split_by_probability, split_instances
from roof3d.evaluate import WORKERS, load_model, predict_region

TASKS = ("plane", "section")
# (line threshold, line radius). Without a threshold: the papers' way, where the most likely class wins.
PLAIN = [(None, radius) for radius in (3, 6)]
SOFT = [(threshold, radius) for threshold in (0.03, 0.05, 0.07, 0.1, 0.15, 0.2) for radius in (0, 1, 2, 3)]
# For networks with extra outputs (training/ideas.py); their maps rise from 0 inside a roof to 1 on its edge.
OWN = [("own", threshold, radius) for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) for radius in (0, 1, 2)]
# For Mask2Former: (lowest score, share of a mask that must still be free), see paint in eval/masks.py.
MASKS = [(lowest, free) for lowest in (0.05, 0.1, 0.2, 0.3, 0.5) for free in (0.3, 0.5, 0.7)]
PLACES = ("all", "left", "right")


def split(prob: np.ndarray, task: str, setting: tuple) -> np.ndarray:
    if setting[0] == "own":  # the edge map of the network's extra outputs instead of the line probability
        _, threshold, radius = setting
        edges = prob[len(CLASS_NAMES) + TASKS.index(task)]
        return split_by_probability(prob[: len(CLASS_NAMES)], task, threshold, radius, edges)
    prob = prob[: len(CLASS_NAMES)]
    threshold, radius = setting
    if threshold is None:
        return split_instances(prob.argmax(0), task, radius)
    return split_by_probability(prob, task, threshold, radius)


def keep_place(masks: list[dict], place: str) -> list[tuple[int, dict]]:
    """The masks (with their position in the list) inside one half of the region. Masks on the border are cut."""
    if place == "all":
        return list(enumerate(masks))
    middle = DEV_REGION.shape[1] // 2
    kept = []
    for index, mask in enumerate(masks):
        x, _, width, _ = coco_mask.toBbox(mask)
        inside = x + width <= middle if place == "left" else x >= middle
        outside = x >= middle if place == "left" else x + width <= middle
        if inside:
            kept.append((index, mask))
        elif not outside:
            pixels = coco_mask.decode(mask)
            pixels[:, slice(middle, None) if place == "left" else slice(0, middle)] = 0
            kept.append((index, coco_mask.encode(np.asfortranarray(pixels))))
    return kept


def score(prob_file: Path, truth_file: Path, task: str, setting: tuple) -> dict[str, dict]:
    """The metrics on the whole region and on both halves."""
    prob = np.load(prob_file).astype(np.float32)
    instances = split(prob, task, setting)
    return score_instances(instances, instance_scores(instances, 1 - prob[BACKGROUND]), truth_file, task)


def score_masks(found_file: Path, truth_file: Path, task: str, setting: tuple) -> dict[str, dict]:
    """The same for a network that finds masks itself (Mask2Former)."""
    from roof3d.eval.masks import paint  # needs `transformers`, which the other networks do not

    return score_instances(*paint(json.loads(found_file.read_text()), task, DEV_REGION.shape, *setting), truth_file, task)


def score_instances(instances: np.ndarray, confidence: dict[int, float], truth_file: Path, task: str) -> dict[str, dict]:
    masks = encode_instances(instances)
    scores = [confidence[number] for number in masks]
    truth = json.loads(truth_file.read_text())[task]
    results = {}
    for place in PLACES:
        found = keep_place(list(masks.values()), place)
        real = [mask for _, mask in keep_place(truth, place)]
        metrics = instance_metrics([mask for _, mask in found], [scores[index] for index, _ in found], real)
        results[place] = {**metrics, "predicted": len(found), "true": len(real)}
    return results


def honest(results: dict[tuple, dict]) -> float:
    """F1 of each half with the setting that is best on the other half, averaged."""
    total = 0.0
    for chosen_on, scored_on in (("left", "right"), ("right", "left")):
        best = max(results, key=lambda setting: results[setting][chosen_on]["F1"])
        total += results[best][scored_on]["F1"]
    return total / 2


def summarise(results: dict[tuple, dict]) -> dict:
    """The best setting on the whole region, and what the choice is worth on roofs that did not make it."""
    best = max(results, key=lambda setting: results[setting]["all"]["F1"])
    return {"setting": best, **results[best]["all"], "honest_F1": honest(results)}


def predict_all(runs: list[Path], data_dir: Path, out: Path) -> dict[str, Path]:
    """Save the class probabilities of the dev region for every model and for their average."""
    files, together = {}, []
    for run in runs:
        for views in (1, 8):
            files[f"{run.name} x{views}"] = file = out / f"{run.name}-{views}.npy"
            if not file.exists():
                checkpoint, model = load_model(run / "best.pt")
                zoom = checkpoint["config"].get("zoom", 1)
                np.save(file, predict_region(model, data_dir / "train", DEV_REGION, zoom, views).astype(np.float16))
                print("predicted", file.name, flush=True)
        together.append(np.load(file).astype(np.float32))
    if len(runs) > 1:
        files["average x8"] = file = out / f"average-{'-'.join(run.name for run in runs)}.npy"
        np.save(file, np.mean(together, 0).astype(np.float16))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/ROOF3D"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = predict_all(args.runs, args.data_dir, args.out)

    truth = args.data_dir / "train" / "region_truth.json"
    report = {}
    # "spawn" starts clean processes; copying one that already uses the GPU can hang.
    with ProcessPoolExecutor(WORKERS, multiprocessing.get_context("spawn")) as pool:
        jobs = {
            (name, task, setting): pool.submit(score, file, truth, task, setting)
            for name, file in files.items()
            for task in TASKS
            for setting in PLAIN + SOFT
        }
        for name in files:
            results = {task: {s: jobs[name, task, s].result() for s in PLAIN + SOFT} for task in TASKS}
            report[name] = {
                "radius 3": sum(results[task][None, 3]["all"]["F1"] for task in TASKS) / 2,
                "plain": {task: summarise({s: results[task][s] for s in PLAIN}) for task in TASKS},
                "soft": {task: summarise({s: results[task][s] for s in SOFT}) for task in TASKS},
                "every setting": {task: {str(s): r["all"]["F1"] for s, r in results[task].items()} for task in TASKS},
            }
            for kind in ("plain", "soft"):
                parts = [report[name][kind][task] for task in TASKS]
                report[name][kind]["F1"] = sum(part["F1"] for part in parts) / 2
                report[name][kind]["honest_F1"] = sum(part["honest_F1"] for part in parts) / 2
            print(name, json.dumps({k: v for k, v in report[name].items() if k != "every setting"}), flush=True)
            (args.out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
