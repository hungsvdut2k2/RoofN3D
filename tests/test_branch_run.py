"""Tests the start of a new run from an earlier run's last epoch, on a tiny model."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from roof3d.config import TrainConfig
from roof3d.training.trainer import Trainer

spec = importlib.util.spec_from_file_location("branch_run", Path(__file__).parent.parent / "scripts" / "branch_run.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def trainer(folder):
    return Trainer(nn.Conv2d(4, 4, 1), TrainConfig(run_dir=str(folder), topo_loss=False), torch.device("cpu"))


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "old"
    folder.mkdir()
    old = trainer(folder)
    old.epoch, old.best_epoch, old.best_score = 13, 9, 0.182
    old.save(folder / "last.pt")
    (folder / "best.pt").write_text("the model of epoch 9")
    (folder / "log.jsonl").write_text('{"epoch": 13}\n')
    return folder


def test_branch_has_the_last_weights_but_not_the_old_best_score(source, tmp_path):
    script.branch(source, tmp_path / "new")
    for name in ("last.pt", "best.pt"):
        new = trainer(tmp_path / "new")
        new.load(tmp_path / "new" / name)
        assert (new.epoch, new.best_epoch, new.best_score) == (13, 13, float("-inf"))
        old = torch.load(source / "last.pt", weights_only=True)["model"]
        assert all(torch.equal(value, old[key]) for key, value in new.model.state_dict().items())
    assert (tmp_path / "new" / "log.jsonl").read_text() == '{"epoch": 13}\n'


def test_branch_never_touches_an_existing_run(source, tmp_path):
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    with pytest.raises(FileExistsError):
        script.branch(source, source)
    script.branch(source, tmp_path / "new")
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
