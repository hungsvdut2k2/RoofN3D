"""Start a new run from the last epoch of an earlier one, to compare two ways of continuing.

    uv run python scripts/branch_run.py runs/pretrained-b3 runs/zoom2

Then train the new run as usual. The new run forgets the earlier best score. Otherwise, when no new epoch
beats that score, best.pt would stay the old model, and the final evaluation would score the wrong one.
"""

import argparse
import shutil
from pathlib import Path

import torch


def branch(source: Path, target: Path) -> None:
    state = torch.load(source / "last.pt", map_location="cpu", weights_only=True)
    state |= {"best_score": float("-inf"), "best_epoch": state["epoch"]}
    target.mkdir(parents=True)  # stops here if the run already exists
    for name in ("best.pt", "last.pt"):
        torch.save(state, target / name)
    shutil.copyfile(source / "log.jsonl", target / "log.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    branch(**vars(parser.parse_args()))
