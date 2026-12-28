"""Tests the start of a new run from an earlier run's last epoch, on a tiny model."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from roof3d.config import TrainConfig
from roof3d.models.unet import RoofUnet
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


def test_height_branch_can_be_added_without_changing_the_predictions(tmp_path):
    def roof_trainer(folder, height_detail):
        config = TrainConfig(run_dir=str(folder), encoder="resnet34", topo_loss=False, height_detail=height_detail)
        return Trainer(RoofUnet("resnet34", height_detail=height_detail), config, torch.device("cpu"))

    image, label = torch.randn(2, 5, 64, 64), torch.randint(0, 4, (2, 64, 64))
    (tmp_path / "old").mkdir()
    old = roof_trainer(tmp_path / "old", False)
    old.compute_loss(image, label)[0].backward()
    old.update_weights()
    old.save(tmp_path / "old" / "last.pt")
    (tmp_path / "old" / "log.jsonl").touch()
    script.branch(tmp_path / "old", tmp_path / "new", height_detail=True)
    new = roof_trainer(tmp_path / "new", True)
    new.load(tmp_path / "new" / "last.pt")
    assert torch.allclose(new.model.eval()(image), old.model.eval()(image), atol=1e-5)
    before = new.model.detail.add[0].weight.clone()
    new.model.train()
    new.compute_loss(image, label)[0].backward()
    new.update_weights()  # the optimiser accepts the old state and also trains the new branch
    assert not torch.equal(new.model.detail.add[0].weight, before)
