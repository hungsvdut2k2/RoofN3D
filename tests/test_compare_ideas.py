import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from compare_ideas import options

from roof3d.train import parse_config


def config(name: str, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", *options(name, quick=False)])
    return parse_config()


@pytest.mark.parametrize("prefix, quarter, epochs", [("", True, 16), ("long-", True, 48), ("full-", False, 35), ("all-", False, 16)])
def test_an_idea_differs_from_its_control_only_in_the_idea(prefix, quarter, epochs, monkeypatch):
    control, idea = (vars(config(f"{prefix}{what}-7", monkeypatch)) for what in ("control", "distance"))
    assert {key for key in control if control[key] != idea[key]} == {"idea"}
    assert (idea["idea"], idea["quarter"], idea["epochs"], idea["seed"]) == ("distance", quarter, epochs, 7)
    assert idea["patience"] >= idea["epochs"]  # no run may stop early


def test_mask2former_trains_as_long_as_its_control_on_the_same_data(monkeypatch):
    control, other = (vars(config(f"long-{what}-7", monkeypatch)) for what in ("control", "mask2former"))
    assert other["model"] == "mask2former"
    assert all(control[key] == other[key] for key in ("quarter", "zoom", "epochs", "lr_drop_after", "batch_size", "seed"))
    assert control["score_from"] == other["score_from"] == 1  # every epoch is scored
    assert other["patience"] >= other["epochs"]
