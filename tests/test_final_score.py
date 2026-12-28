"""Tests how the final scoring reads its settings."""

import runpy
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))  # as when Python runs the script itself
    return runpy.run_path(str(SCRIPTS / "final_score.py"))


def test_reads_a_model_and_its_settings(script):
    run, views, settings = script["read_model"](["runs/a", "8", "0.1", "1", "none", "6"])
    assert (run, views) == (Path("runs/a"), 8)
    assert settings == {"plane": (0.1, 1), "section": (None, 6)}


def test_never_scores_twice(script, monkeypatch, tmp_path):
    (tmp_path / "metrics.json").write_text("{}")
    model = ["runs/a", "1", "0.1", "1", "0.1", "2"]
    monkeypatch.setattr(sys, "argv", ["x", "--region", "test", "--out", str(tmp_path), "--model", *model])
    with pytest.raises(SystemExit):
        script["main"]()
