"""The three ideas for thin lines: each loss must be low for the right answer and high for the mistake it targets."""

import pytest
import torch

from roof3d.config import TrainConfig
from roof3d.data.augment import augment
from roof3d.data.dataset import quarter_patches
from roof3d.data.labels import IGNORE, SECTION_LINE, SEGMENT, make_labels
from roof3d.data.tiles import DEV_REGION, train_patches
from roof3d.eval.postprocess import split_by_probability
from roof3d.models.unet import RoofUnet
from roof3d.training import ideas
from roof3d.training.trainer import Trainer


def two_roofs(size=64):
    """Two touching roofs, 1 left and 2 right, with background around them."""
    ids = torch.zeros(1, size, size, dtype=torch.long)
    ids[:, 8:-8, 8 : size // 2] = 1
    ids[:, 8:-8, size // 2 : -8] = 2
    return ids


def test_quarter_is_a_fixed_part_of_the_training_patches():
    chosen = quarter_patches()
    assert chosen == quarter_patches() and len(set(chosen)) == len(chosen)
    assert set(chosen) <= set(train_patches()) and not set(chosen) & set(DEV_REGION.patches)
    assert 0.24 < len(chosen) / len(train_patches()) < 0.30


def test_skeleton_is_the_middle_of_a_line():
    line = torch.zeros(1, 1, 21, 21)
    line[..., 3:18, 9:12] = 1  # 3 pixels wide
    skeleton = ideas.soft_skeleton(line, 3)[0, 0]
    assert (skeleton[5:16, 10] == 1).all() and skeleton[5:16, [9, 11]].sum() == 0


def test_cldice_punishes_a_gap_more_than_a_thinner_line():
    ids = two_roofs()
    labels = make_labels(ids, ids, 2)
    right = torch.nn.functional.one_hot(labels, 4).permute(0, 3, 1, 2).float() * 30
    line = labels == SECTION_LINE

    def without(pixels):
        changed = labels.clone()
        changed[pixels] = SEGMENT
        return ideas.cldice_loss(torch.nn.functional.one_hot(changed, 4).permute(0, 3, 1, 2).float() * 30, labels, 3)

    gap, side = line.clone(), line.clone()
    gap[:, :28] = gap[:, 36:] = False  # 8 rows of 4 pixels
    side[..., :33] = False  # one of the 4 columns
    assert ideas.cldice_loss(right, labels, 3) < 0.02
    assert without(gap) > without(side) + 0.03


@pytest.mark.parametrize("zoom", [1, 2])
def test_distance_counts_original_pixels_from_the_nearest_edge(zoom):
    ids = two_roofs(64 * zoom)[:, None].expand(-1, 2, -1, -1)
    known = torch.ones_like(ids[:, 0], dtype=torch.bool)
    distance, certain = ideas.true_distance(ids, known, zoom)
    row = distance[0, 0, 32 * zoom]
    assert row[32 * zoom] == 0 and row[0] == 0  # where the roofs meet, and the background
    middle = (8 + 32 * zoom) // 2
    assert row[middle] == 1 and row[36 * zoom] == 0.5
    assert certain[0, 0, 32 * zoom, middle]
    # Right: the wanted distances as scores. Wrong: the same everywhere.
    scores = torch.logit(distance.clamp(1e-4, 1 - 1e-4))
    assert ideas.distance_loss(scores, ids, known, zoom) < 1e-3 < 0.1 < ideas.distance_loss(-scores, ids, known, zoom)


def test_distances_near_the_border_of_the_crop_are_not_used():
    ids = torch.ones(1, 2, 40, 40, dtype=torch.long)  # one roof that fills the crop: its edges are outside
    _, certain = ideas.true_distance(ids, torch.ones(1, 40, 40, dtype=torch.bool), 1)
    assert not certain[..., 0, :].any() and certain[..., 20, 20].all()


def test_embedding_wants_one_code_per_roof_and_different_neighbours():
    roofs = two_roofs()
    known = torch.ones_like(roofs, dtype=torch.bool)
    code = torch.zeros(1, ideas.CODE, 64, 64)
    code[:, 0] = torch.where(roofs == 1, 1.5, -1.5)
    apart = ideas.embedding_loss(code, roofs, known, 1)
    same = ideas.embedding_loss(torch.zeros_like(code), roofs, known, 1)
    mixed = ideas.embedding_loss(3 * torch.randn_like(code), roofs, known, 1)
    assert apart < 0.01 < 5 < same and mixed > 5
    # Roofs that do not touch may look the same.
    far = roofs.clone()
    far[..., 28:36] = 0
    assert ideas.embedding_loss(torch.zeros_like(code), far, known, 1) < 0.01


def test_embedding_ignores_unknown_pixels_and_images_without_roofs():
    roofs = two_roofs()
    code = torch.randn(1, ideas.CODE, 64, 64, requires_grad=True)
    loss = ideas.embedding_loss(code, roofs, torch.zeros_like(roofs, dtype=torch.bool), 1)
    loss.backward()
    assert loss == 0 and code.grad.abs().sum() == 0


@pytest.mark.parametrize("idea", ["distance", "embedding"])
def test_right_extra_outputs_split_two_roofs_whose_line_was_missed(idea):
    ids = two_roofs()
    both = ids[:, None].expand(-1, 2, -1, -1)
    if idea == "distance":
        wanted, _ = ideas.true_distance(both, torch.ones_like(ids, dtype=torch.bool), 1)
        extra = torch.logit(wanted.clamp(1e-4, 1 - 1e-4))
    else:
        extra = torch.zeros(1, 2 * ideas.CODE, 64, 64)
        extra[:, [0, ideas.CODE]] = torch.where(both == 1, 1.5, -1.5)
    edges = ideas.edge_evidence(idea, extra, 1)[0].numpy()
    prob = torch.nn.functional.one_hot((ids[0] > 0).long(), 4).permute(2, 0, 1).float().numpy()
    assert split_by_probability(prob, "plane", 0.5, 0).max() == 1
    assert split_by_probability(prob, "plane", 0.5, 0, edges[0]).max() == 2


@pytest.mark.parametrize("idea", list(ideas.OUTPUTS))
def test_every_idea_trains_and_keeps_the_start_of_the_control(idea, tmp_path):
    torch.manual_seed(0)
    control = RoofUnet("resnet34")
    torch.manual_seed(0)
    model = RoofUnet("resnet34", extra=ideas.OUTPUTS[idea])
    for name, value in control.state_dict().items():
        assert torch.equal(value, model.state_dict()[name])

    trainer = Trainer(model, TrainConfig(run_dir=str(tmp_path), topo_loss=False, zoom=2, idea=idea), torch.device("cpu"))
    ids = two_roofs()
    batch = augment({"image": torch.randn(2, 4, 64, 64), "section": ids.repeat(2, 1, 1), "plane": ids.repeat(2, 1, 1)}, 2)
    assert (batch["label"] != IGNORE).any()
    plain, _ = trainer.compute_loss(batch["image"], batch["label"])
    loss, _ = trainer.compute_loss(batch["image"], batch["label"], batch["ids"])
    assert (loss == plain) == (idea == "none")
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.head.parameters())
    if model.extra is not None:
        assert model.extra.weight.grad.abs().sum() > 0


def test_epochs_before_score_from_are_not_scored(tmp_path):
    config = TrainConfig(run_dir=str(tmp_path), topo_loss=False, epochs=2, score_from=2)
    trainer = Trainer(RoofUnet("resnet34"), config, torch.device("cpu"))
    batch = {"image": torch.randn(2, 4, 64, 64), "section": two_roofs().repeat(2, 1, 1), "plane": two_roofs().repeat(2, 1, 1)}
    calls = []
    trainer.fit([batch], [batch], lambda patches: calls.append(1) or {"dev_F1": 0.5})
    assert len(calls) == 1 and trainer.best_epoch == 2 and (tmp_path / "last.pt").exists()
