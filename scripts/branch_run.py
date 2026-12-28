"""Start a new run from the last epoch of an earlier one, to compare two ways of continuing.

    uv run python scripts/branch_run.py runs/pretrained-b3 runs/zoom2

    uv run python scripts/branch_run.py runs/zoom2 runs/zoom2-height --height-detail     adds that part

Then train the new run as usual. The new run forgets the earlier best score. Otherwise, when no new epoch
beats that score, best.pt would stay the old model, and the final evaluation would score the wrong one.
"""

import argparse
import shutil
from pathlib import Path

import torch

from roof3d.models.unet import RoofUnet


def add_height_detail(state: dict) -> None:
    """Add the new branch of the network. The old weights and what the optimiser knows about them stay."""
    torch.manual_seed(state["config"]["seed"])
    model = RoofUnet(state["config"]["encoder"], state["config"]["use_dsm"], height_detail=True)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or not all(name.startswith("detail.") for name in missing):
        raise ValueError(f"the networks differ in more than the new branch: {missing}, {unexpected}")
    state["model"] = model.state_dict()
    state["optimizer"]["param_groups"][0]["params"] = list(range(len(list(model.parameters()))))
    state["config"]["height_detail"] = True


def branch(source: Path, target: Path, height_detail: bool = False) -> None:
    state = torch.load(source / "last.pt", map_location="cpu", weights_only=True)
    state |= {"best_score": float("-inf"), "best_epoch": state["epoch"]}
    if height_detail:
        add_height_detail(state)
    target.mkdir(parents=True)  # stops here if the run already exists
    for name in ("best.pt", "last.pt"):
        torch.save(state, target / name)
    shutil.copyfile(source / "log.jsonl", target / "log.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--height-detail", action="store_true", help="add the full-size height branch")
    branch(**vars(parser.parse_args()))
