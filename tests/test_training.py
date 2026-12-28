import json

import numpy as np
import pytest
import torch

from roof3d.config import TrainConfig
from roof3d.data.labels import IGNORE
from roof3d.models.unet import RoofUnet
from roof3d.track import upload
from roof3d.training.losses import RoofLoss
from roof3d.training.trainer import Trainer


def fake_scores(patches):
    """Any number that depends on the predictions; the real scoring is tested in test_evaluate.py."""
    return {"dev_F1": float(np.mean([patch[0].mean() for patch in patches]))}


@pytest.mark.parametrize("encoder", ["efficientnet-b3", "resnet34"])
@pytest.mark.parametrize("use_dsm", [True, False])
def test_model_shape_and_use_of_heights(encoder, use_dsm):
    image = torch.randn(2, 4, 64, 64, requires_grad=True)
    out = RoofUnet(encoder, use_dsm)(image)
    assert out.shape == (2, 4, 64, 64)
    out.square().sum().backward()
    # Heights must influence the output exactly when they are switched on.
    assert (image.grad[:, 3].abs().sum() > 0) == use_dsm


def test_loss_is_low_when_right_and_skips_ignored_pixels():
    labels = torch.randint(0, 4, (2, 32, 32))
    right = torch.nn.functional.one_hot(labels, 4).permute(0, 3, 1, 2).float() * 40
    loss = RoofLoss(topo=False)
    assert loss(right, labels) < 1e-3 < loss(-right, labels)
    hidden = labels.clone()
    hidden[:, :8] = IGNORE
    wrong_there = right.clone()
    wrong_there[:, :, :8] = -right[:, :, :8]
    assert loss(wrong_there, hidden) < 1e-3


def test_loss_is_finite_on_a_patch_without_buildings():
    assert torch.isfinite(RoofLoss(topo=False)(torch.randn(1, 4, 16, 16), torch.zeros(1, 16, 16, dtype=torch.long)))


def test_checkpoint_restores_everything(tmp_path):
    config = TrainConfig(run_dir=str(tmp_path), topo_loss=False, epochs=1, batch_size=2)
    batch = {
        "image": torch.randn(2, 4, 64, 64),
        "section": torch.randint(0, 3, (2, 64, 64)),
        "plane": torch.randint(0, 3, (2, 64, 64)),
    }
    first = Trainer(RoofUnet("resnet34"), config, torch.device("cpu"))
    first.fit([batch], [batch], fake_scores)
    second = Trainer(RoofUnet("resnet34"), config, torch.device("cpu"))
    second.load(tmp_path / "last.pt")
    assert (second.epoch, second.best_score) == (1, first.best_score)
    for a, b in zip(first.model.state_dict().values(), second.model.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert len(second.optimizer.state) == len(first.optimizer.state) > 0
    second.fit([batch], [batch], fake_scores)  # already finished: must not train further
    assert second.epoch == 1


def test_tracking_sends_only_new_epochs(tmp_path):
    class FakeRun:
        def __init__(self):
            self.config, self.summary, self.sent = {}, {}, []

        def log(self, row, step, commit=False):
            assert commit, "W&B would hold this epoch back until the next one"
            self.sent.append(step)
            self.summary.update(row)

    run = FakeRun()
    log = tmp_path / "log.jsonl"
    log.write_text('{"epoch": 1}\n{"epoch": 2}\n')
    upload(run, tmp_path)
    log.write_text('{"epoch": 1}\n{"epoch": 2}\n{"epoch": 3}\n')
    upload(run, tmp_path)
    assert run.sent == [1, 2, 3]


def test_invalid_loss_stops_training_and_keeps_the_evidence(tmp_path):
    config = TrainConfig(run_dir=str(tmp_path), topo_loss=False)
    trainer = Trainer(RoofUnet("resnet34"), config, torch.device("cpu"))
    image = torch.full((2, 4, 64, 64), float("nan"))
    with pytest.raises(FloatingPointError, match="training loss became nan"):
        trainer.compute_loss(image, torch.zeros(2, 64, 64, dtype=torch.long))
    evidence = torch.load(tmp_path / "failed.pt", weights_only=True)
    assert evidence["image"].isnan().all() and evidence["training"]


def small_loader(patches=4):
    """Random patches, shuffled like the real training data."""
    generator = torch.Generator().manual_seed(0)
    items = [
        {
            "image": torch.randn(4, 64, 64, generator=generator),
            "section": torch.randint(0, 3, (64, 64), generator=generator),
            "plane": torch.randint(0, 3, (64, 64), generator=generator),
        }
        for _ in range(patches)
    ]
    return torch.utils.data.DataLoader(items, batch_size=2, shuffle=True)


def small_trainer(run_dir, **settings):
    torch.manual_seed(0)
    config = TrainConfig(run_dir=str(run_dir), topo_loss=False, **settings)
    return Trainer(RoofUnet("resnet34"), config, torch.device("cpu"))


def read_log(run_dir):
    return [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]


def test_learning_rate_shrinks_slowly_then_drops_also_when_continuing_a_run_without_a_drop(tmp_path):
    small_trainer(tmp_path, epochs=2).fit(small_loader(), small_loader(), fake_scores)
    continued = small_trainer(tmp_path, epochs=4, lr_drop_after=2)
    continued.load(tmp_path / "last.pt")
    used = []
    continued.optimizer.register_step_pre_hook(lambda optimizer, *_: used.append(optimizer.param_groups[0]["lr"]))
    continued.fit(small_loader(), small_loader(), fake_scores)
    expected = [1e-3, 1e-3 * 0.99, 1e-4 * 0.99**2, 1e-4 * 0.99**3]
    assert [row["lr"] for row in read_log(tmp_path)] == pytest.approx(expected, rel=1e-3)
    assert used == pytest.approx([expected[2]] * 2 + [expected[3]] * 2)


def test_large_gradients_are_clipped_and_their_real_size_is_logged(tmp_path):
    trainer = small_trainer(tmp_path, epochs=1, grad_clip=0.01)
    used = []
    trainer.optimizer.register_step_pre_hook(
        lambda *_: used.append(torch.nn.utils.get_total_norm(p.grad for p in trainer.model.parameters()).item())
    )
    trainer.fit(small_loader(), small_loader(), fake_scores)
    assert used == pytest.approx([0.01, 0.01], rel=1e-3)
    row = read_log(tmp_path)[0]
    assert row["grad_norm_max"] >= row["grad_norm"] > 0.01  # measured before clipping
    assert row["skipped_steps"] == 0


def test_training_stops_when_dev_f1_no_longer_improves(tmp_path):
    def fit(trainer, scores):
        trainer.fit(small_loader(2), small_loader(2), lambda patches: {"dev_F1": scores.pop(0)})

    trainer = small_trainer(tmp_path, epochs=10, patience=2)
    fit(trainer, [0.1, 0.3, 0.2, 0.3, 0.9])
    assert trainer.epoch == 4  # best in epoch 2, then two epochs without improvement
    assert torch.load(tmp_path / "best.pt", weights_only=True)["epoch"] == 2
    assert [row["best"] for row in read_log(tmp_path)] == [True, True, False, False]

    # Starting the same command again must not train on.
    again = small_trainer(tmp_path, epochs=10, patience=2)
    again.load(tmp_path / "last.pt")
    fit(again, [0.9])
    assert again.epoch == 4


def test_every_epoch_logs_the_scores_of_the_dev_predictions(tmp_path):
    seen = []

    def score(patches):
        seen.extend(patches)
        return {"dev_F1": 0.25, "dev_plane_AP": 0.123456}

    trainer = small_trainer(tmp_path, epochs=1)
    dev = torch.utils.data.DataLoader(small_loader().dataset, batch_size=3)
    trainer.fit(small_loader(), dev, score)
    row = read_log(tmp_path)[0]
    assert (row["dev_F1"], row["dev_plane_AP"]) == (0.25, 0.1235) and row["dev_loss"] > 0
    # One array of class probabilities per dev patch, in the order of the patches.
    trainer.model.eval()
    with torch.no_grad():
        expected = trainer.model(torch.stack([item["image"] for item in dev.dataset])).softmax(1).numpy()
    assert np.stack(seen) == pytest.approx(expected, abs=1e-5)


def test_interrupted_training_ends_exactly_like_uninterrupted_training(tmp_path):
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    straight = small_trainer(whole, epochs=3)
    straight.fit(small_loader(), small_loader(), fake_scores)

    small_trainer(cut, epochs=1).fit(small_loader(), small_loader(), fake_scores)
    # The log may be newer than the checkpoint that survived: its extra epochs are trained again.
    with (cut / "log.jsonl").open("a") as log:
        log.write('{"epoch": 2}\n')
    resumed = small_trainer(cut, epochs=3)
    resumed.load(cut / "last.pt")
    resumed.fit(small_loader(), small_loader(), fake_scores)

    for a, b in zip(straight.model.state_dict().values(), resumed.model.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    without_time = [[{**row, "seconds": 0} for row in read_log(run)] for run in (whole, cut)]
    assert without_time[0] == without_time[1]


def test_interruption_while_saving_does_not_lose_a_log_row(tmp_path):
    trainer = small_trainer(tmp_path, epochs=1)
    save = trainer.save

    def interrupted(path):
        save(path)
        if path.name == "last.pt":
            raise KeyboardInterrupt

    trainer.save = interrupted
    with pytest.raises(KeyboardInterrupt):
        trainer.fit(small_loader(2), small_loader(2), fake_scores)
    assert [row["epoch"] for row in read_log(tmp_path)] == [1]


def test_pretrained_encoder_starts_from_the_same_learned_weights_and_gets_its_own_colour_scale():
    torch.manual_seed(1)
    first = RoofUnet(pretrained=True)
    torch.manual_seed(2)
    second = RoofUnet(pretrained=True)
    for one, other in zip(first.encoder.parameters(), second.encoder.parameters(), strict=True):
        assert torch.equal(one, other)
    seen = []
    first.encoder.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    first.eval()(torch.ones(1, 4, 64, 64))  # 1 is white in our scale of -1..1
    white = (1 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    assert torch.allclose(seen[0][0, :, 0, 0], white, atol=1e-4)
