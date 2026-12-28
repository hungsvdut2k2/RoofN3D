"""Score finished models with settings that were fixed before. The test tile is meant to be scored once.

    python scripts/final_score.py --region test --out ../runs/final \\
        --model ../runs/zoom2 1 0.1 1 0.1 2 --model ../runs/baseline-f1 1 none 6 none 6

--model takes: run folder, number of views, then line threshold and line radius for planes, and the same two for
sections. Threshold "none" is the papers' way: the most likely class wins. Nothing is chosen here.
Try the command with --region dev first: it must repeat the dev scores that are already known.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tune_decoding import TASKS, split

from roof3d.data.labels import BACKGROUND
from roof3d.data.tiles import DEV_REGION, TEST_REGION
from roof3d.eval.metrics import encode_instances, instance_metrics
from roof3d.eval.postprocess import instance_scores
from roof3d.evaluate import load_model, predict_region

PLACES = {"dev": ("train", DEV_REGION), "test": ("val", TEST_REGION)}


def read_model(words: list[str]) -> tuple[Path, int, dict[str, tuple]]:
    """The words after --model -> run folder, views, and (threshold, radius) per task."""
    run, views, *numbers = words
    pairs = zip(numbers[::2], numbers[1::2], strict=True)
    settings = [(None if threshold == "none" else float(threshold), int(radius)) for threshold, radius in pairs]
    return Path(run), int(views), dict(zip(TASKS, settings, strict=True))


def score(prob: np.ndarray, truth: list[dict], task: str, setting: tuple) -> dict:
    instances = split(prob, task, setting)
    confidence = instance_scores(instances, 1 - prob[BACKGROUND])
    masks = encode_instances(instances)
    metrics = instance_metrics(list(masks.values()), [confidence[number] for number in masks], truth)
    return {"setting": setting, **metrics, "predicted": len(masks), "true": len(truth)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--region", choices=PLACES, required=True)
    parser.add_argument("--model", nargs=6, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/ROOF3D"))
    args = parser.parse_args()
    report_file = args.out / "metrics.json"
    if report_file.exists():
        parser.error(f"{report_file} exists: this was already scored")
    args.out.mkdir(parents=True, exist_ok=True)

    folder, region = PLACES[args.region]
    truth = json.loads((args.data_dir / folder / "region_truth.json").read_text())
    report = {}
    # "spawn" starts clean processes; copying one that already uses the GPU can hang.
    with ProcessPoolExecutor(len(TASKS), multiprocessing.get_context("spawn")) as pool:
        for run, views, settings in map(read_model, args.model):
            checkpoint, model = load_model(run / "best.pt")
            zoom = checkpoint["config"].get("zoom", 1)
            # float16 because the settings were chosen on probabilities saved like that
            prob = predict_region(model, args.data_dir / folder, region, zoom, views)
            prob = prob.astype(np.float16).astype(np.float32)
            jobs = {task: pool.submit(score, prob, truth[task], task, settings[task]) for task in TASKS}
            scores = {task: job.result() for task, job in jobs.items()}
            mean = sum(scores[task]["F1"] for task in TASKS) / len(TASKS)
            name = f"{run.name} x{views} {list(settings.values())}"
            report[name] = {"region": args.region, "epoch": checkpoint["epoch"], "mean_F1": mean, **scores}
            print(name, json.dumps(report[name]), flush=True)
    report_file.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
