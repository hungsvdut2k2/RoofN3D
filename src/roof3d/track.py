"""Send a run's settings, losses and results to Weights & Biases (wandb.ai), to compare experiments.

    python -m roof3d.track runs/baseline                   upload what is in the folder
    python -m roof3d.track runs/baseline --follow roof3d   upload each epoch while Colab trains
    python -m roof3d.track runs/ideas/control-42 runs/ideas/cldice-42 --follow roof3d
                                                           several runs; each one ends when its scores are there

A run inside another folder, such as runs/ideas/control-42, gets that folder as its group in W&B.

It runs on your own computer: the W&B key never goes to the Colab machine, and a problem with W&B
cannot stop the training. Running it again only adds what is new.
"""

import argparse
import json
import signal
import subprocess
import threading
from pathlib import Path

import wandb

SECONDS_BETWEEN_CHECKS = 60


def fetch(session: str, run_dir: Path) -> None:
    """Copy the small progress files from the Colab machine. A missing file is normal at the start."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir.resolve()
    folder = path.relative_to(next(parent for parent in path.parents if parent.name == "runs"))
    for name in ("config.json", "log.jsonl", "metrics.json"):
        part = run_dir / f"{name}.live"
        command = ["colab", "download", "-s", session, f"/content/runs/{folder}/{name}", str(part)]
        try:
            done = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
        except subprocess.TimeoutExpired:  # a broken connection; the next check tries again
            return
        if done.returncode:
            return  # the files are written in this order, so the next ones are missing too
        part.replace(run_dir / name)


def upload(run: wandb.Run, run_dir: Path) -> None:
    config, log = run_dir / "config.json", run_dir / "log.jsonl"
    if config.exists():
        run.config.update(json.loads(config.read_text()), allow_val_change=True)
    sent = run.summary.get("epoch", 0)  # W&B remembers this when we continue an earlier upload
    for line in log.read_text().splitlines() if log.exists() else []:
        row = json.loads(line)
        if row["epoch"] > sent:
            run.log(row, step=row["epoch"], commit=True)  # without commit, W&B holds it until the next epoch


def upload_results(run: wandb.Run, run_dir: Path) -> None:
    metrics, picture = run_dir / "metrics.json", run_dir / "prediction.png"
    if metrics.exists():
        run.summary.update({"results": json.loads(metrics.read_text())})
    if picture.exists():
        run.summary["prediction"] = wandb.Image(str(picture))


def start(run_dir: Path, project: str) -> wandb.Run:
    path = run_dir.resolve()
    group = None if path.parent.name == "runs" else path.parent.name
    # "create_new": two runs can be open, because one is scored while the next one trains
    return wandb.init(
        project=project, id=path.name, name=path.name, group=group, resume="allow", dir=run_dir, reinit="create_new"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--project", default="roof3d")
    parser.add_argument("--follow", metavar="SESSION", help="Colab session to follow until this program is stopped")
    args = parser.parse_args()

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    waiting, runs = list(args.run_dirs), {}
    while waiting:
        last_check = stop.is_set() or not args.follow
        for run_dir in list(waiting):
            if args.follow:
                fetch(args.follow, run_dir)
            if not (run_dir / "log.jsonl").exists():
                continue  # not started yet
            if run_dir not in runs:
                runs[run_dir] = start(run_dir, args.project)
            run = runs[run_dir]
            upload(run, run_dir)
            # A single run is followed until this program is stopped: its picture comes after its scores.
            if last_check or (len(args.run_dirs) > 1 and (run_dir / "metrics.json").exists()):
                upload_results(run, run_dir)
                run.finish()
                waiting.remove(run_dir)
        if last_check:
            break
        stop.wait(SECONDS_BETWEEN_CHECKS)


if __name__ == "__main__":
    main()
