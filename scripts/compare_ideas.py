"""Train short runs that differ in one thing, and score them all the same way, on the dev region only.

    scripts/colab.sh job ideas scripts/compare_ideas.py --out ../runs/ideas control-42 control-7 cldice-42

A run's name is <what>-<seed>: control, random (random start instead of ImageNet weights) or an idea from
training/ideas.py. With "full-" in front (full-control-42) it trains on all patches for 35 epochs, see
docs/experiments/exp03-distance-full.md. With "long-" in front it trains on the quarter for 48 epochs instead of 16,
and with "all-" on all patches for 16 epochs.
"mask2former" is another network, see docs/experiments/exp04-mask2former.md.
Runs train one after another (--at-once 2 if the GPU has room for two) and are scored while the next one trains. The settings and the rule for judging are in docs/experiments/exp02-ideas.md.
Runs that are already in metrics.json are skipped. To see them in Weights & Biases, run this at the same time:

    uv run python -m roof3d.track runs/ideas/control-42 runs/ideas/control-7 runs/ideas/cldice-42 --follow roof3d
"""

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from roof3d.data.tiles import DEV_REGION
from roof3d.evaluate import load_model, predict_region
from roof3d.training.ideas import OUTPUTS, edge_evidence
from roof3d.training.trainer import pick_device
from roof3d.zoom import class_probabilities
from tune_decoding import MASKS, OWN, SOFT, TASKS, score, score_masks, summarise

SHORT = "--quarter --zoom 2 --height-detail --epochs 16 --lr-drop-after 12".split()
# As many epochs as the best model so far. The patience is as long as the training: no run may stop early.
FULL = "--zoom 2 --height-detail --epochs 35 --lr-drop-after 29 --patience 35".split()

# As SHORT, but on all patches: 3.7 times as many steps.
ALL = [option for option in SHORT if option != "--quarter"]

# Three times as long as SHORT, with the drop at the same share of the training.
LONG = "--quarter --zoom 2 --height-detail --epochs 48 --lr-drop-after 36 --patience 48".split()
# Learning rate, weight decay and clipping of the Mask2Former paper.
MASK2FORMER = "--model mask2former --lr 1e-4 --weight-decay 0.05 --grad-clip 0.01".split()


def options(name: str, quick: bool) -> list[str]:
    length = next((word for word in ("full-", "long-", "all-") if name.startswith(word)), "")
    common = {"full-": FULL, "long-": LONG, "all-": ALL, "": SHORT}[length]
    what, seed = name.removeprefix(length).rsplit("-", 1)
    special = {"control": ["--pretrained"], "random": [], "mask2former": MASK2FORMER}
    changed = ["--epochs", "1"] if quick else []
    return [*common, *changed, "--seed", seed, *special.get(what, ["--pretrained", "--idea", what])]


def train(name: str, out: Path, data_dir: Path, quick: bool, extra: list[str]) -> None:
    """In its own process. Its output goes to <out>/<name>.log; every epoch is also shown here."""
    command = [sys.executable, "-u", "-m", "roof3d.train", "--data-dir", str(data_dir)]
    command += ["--run-dir", str(out / name), *options(name, quick), *extra]
    with (out / f"{name}.log").open("w") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            log.flush()
            if line.startswith("{'epoch'") or "Error" in line:
                print(name, line.rstrip(), flush=True)
        if process.wait():
            raise RuntimeError(f"{name} failed; see {name}.log")


def predict(run: Path, data_dir: Path) -> tuple[Path, str]:
    """Class probabilities of the dev region from the last epoch, plus the edge maps of the extra outputs."""
    checkpoint, model = load_model(run / "last.pt")
    config = checkpoint["config"]
    zoom, idea = config["zoom"], config["idea"]

    def finish(output: torch.Tensor) -> torch.Tensor:
        parts = [class_probabilities(output)]
        if OUTPUTS[idea]:
            parts.append(edge_evidence(idea, output[:, parts[0].shape[1] :], zoom))
        return torch.cat(parts, 1)

    file = run / "dev.npy"
    np.save(file, predict_region(model, data_dir / "train", DEV_REGION, zoom, finish=finish).astype(np.float16))
    return file, idea


def predict_masks(run: Path, data_dir: Path) -> Path:
    """All masks that Mask2Former finds in the dev region after the last epoch."""
    from roof3d.eval.masks import find_roofs  # needs `transformers`, which the other networks do not
    from roof3d.models.mask_former import RoofMaskFormer

    checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    model = RoofMaskFormer(checkpoint["config"]["queries"])
    model.load_state_dict(checkpoint["model"])
    device = pick_device()
    model.to(device).eval()
    file, zoom = run / "dev.json", checkpoint["config"]["zoom"]
    found = find_roofs(lambda crops, ids: model(crops), device, data_dir / "train", DEV_REGION, zoom)
    file.write_text(json.dumps(found))
    return file


def judge(run: Path, data_dir: Path, pool: ProcessPoolExecutor) -> dict:
    """The shared way of splitting roofs for every run; the idea's own way too, if it has one.

    Mask2Former has only its own way, because it draws no lines. The scoring after it is the same.
    """
    if json.loads((run / "config.json").read_text())["model"] == "mask2former":
        file, ways = predict_masks(run, data_dir), {"own": (score_masks, MASKS)}
    else:
        file, idea = predict(run, data_dir)
        ways = {"shared": (score, SOFT), **({"own": (score, OWN)} if OUTPUTS[idea] else {})}
    truth = data_dir / "train" / "region_truth.json"
    result = {}
    for way, (scorer, settings) in ways.items():
        jobs = {(task, s): pool.submit(scorer, file, truth, task, s) for task in TASKS for s in settings}
        best = {task: summarise({s: jobs[task, s].result() for s in settings}) for task in TASKS}
        result[way] = {key: sum(best[task][key] for task in TASKS) / 2 for key in ("honest_F1", "F1")} | best
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/ROOF3D"))
    parser.add_argument("--at-once", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="one epoch per run, only to check that everything works")
    small = "more options for roof3d.train, for example for a GPU with less memory: --extra='--batch-size 4 --grad-accum-steps 2'"
    parser.add_argument("--extra", default="", help=small)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report_file = args.out / "metrics.json"
    report = json.loads(report_file.read_text()) if report_file.exists() else {}

    # "spawn" starts clean processes; copying one that already uses the GPU can hang.
    workers = max(1, os.cpu_count() - 1)
    with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) as pool:

        def finish(name: str, minutes: float) -> None:
            report[name] = {"minutes": minutes, **judge(args.out / name, args.data_dir, pool)}
            report_file.write_text(json.dumps(report, indent=2))
            (args.out / name / "metrics.json").write_text(json.dumps(report[name], indent=2))  # for roof3d.track
            short = {way: report[name][way]["honest_F1"] for way in ("shared", "own") if way in report[name]}
            print("RESULT", name, json.dumps(short), flush=True)

        with ThreadPoolExecutor(args.at_once) as trainings, ThreadPoolExecutor(1) as scorings:

            def one(name: str):
                start = time.time()
                train(name, args.out, args.data_dir, args.quick, args.extra.split())
                return scorings.submit(finish, name, round((time.time() - start) / 60, 1))

            jobs = {name: trainings.submit(one, name) for name in args.names if name not in report}
            failed = []
            for name, job in jobs.items():  # one failed run must not stop the others
                try:
                    job.result().result()
                except Exception as error:
                    failed.append(name)
                    print("FAILED", name, repr(error), flush=True)
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
