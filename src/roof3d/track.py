"""Send a run's settings, losses and results to Weights & Biases (wandb.ai), to compare experiments.

    python -m roof3d.track runs/baseline                   upload what is in the folder
    python -m roof3d.track runs/baseline --follow roof3d   upload each epoch while Colab trains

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
    for name in ("config.json", "log.jsonl"):
        part = run_dir / f"{name}.live"
        remote = f"/content/runs/{run_dir.name}/{name}"
        command = ["colab", "download", "-s", session, remote, str(part)]
        if subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL).returncode == 0:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--project", default="roof3d")
    parser.add_argument("--follow", metavar="SESSION", help="Colab session to follow until this program is stopped")
    args = parser.parse_args()

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    name = args.run_dir.resolve().name
    with wandb.init(project=args.project, id=name, name=name, resume="allow", dir=args.run_dir) as run:
        while args.follow and not stop.is_set():
            fetch(args.follow, args.run_dir)
            upload(run, args.run_dir)
            stop.wait(SECONDS_BETWEEN_CHECKS)
        if args.follow:
            fetch(args.follow, args.run_dir)  # epochs finished since the last check
        upload(run, args.run_dir)
        upload_results(run, args.run_dir)


if __name__ == "__main__":
    main()
