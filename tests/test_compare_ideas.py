import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from compare_ideas import options

from roof3d.train import parse_config


def config(name: str, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", *options(name, quick=False)])
    return parse_config()


@pytest.mark.parametrize("prefix, quarter, epochs", [("", True, 16), ("full-", False, 35)])
def test_an_idea_differs_from_its_control_only_in_the_idea(prefix, quarter, epochs, monkeypatch):
    control, idea = (vars(config(f"{prefix}{what}-7", monkeypatch)) for what in ("control", "distance"))
    assert {key for key in control if control[key] != idea[key]} == {"idea"}
    assert (idea["idea"], idea["quarter"], idea["epochs"], idea["seed"]) == ("distance", quarter, epochs, 7)
    assert idea["patience"] >= idea["epochs"]  # no run may stop early
