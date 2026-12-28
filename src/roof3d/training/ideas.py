"""Three ideas for finding thin lines between roofs, tried one at a time (docs/experiments/exp02-ideas.md).

`cldice`     an extra loss that punishes gaps in a line, not missing pixels at its sides
`distance`   an extra output: how far is this pixel from the nearest roof edge?
`embedding`  an extra output: a code of 8 numbers per pixel, alike within a roof, different for neighbours

The two extra outputs can also split roofs themselves. `edge_evidence` turns them into maps with values
from 0 (inside a roof) to 1 (on an edge), which can be averaged over crops like a line probability.
Both have one part for planes and one for sections, in this order.
"""

import torch
import torch.nn.functional as F

from roof3d.data.labels import IGNORE, PLANE_LINE, SECTION_LINE, separation_lines

CODE = 8  # numbers per pixel in an embedding
OUTPUTS = {"none": 0, "cldice": 0, "distance": 2, "embedding": 2 * CODE}  # extra channels of the network

# So that each adds 10 to 30 % to the main loss in the first 80 steps of scripts/overfit.py. Not tuned on scores.
WEIGHTS = {"cldice": 1.0, "distance": 3.0, "embedding": 0.2}

REACH = 8  # original pixels (2.4 m); a distance beyond this counts as this
PULL, PUSH = 0.5, 1.5  # codes within .5 of their roof's mean are fine, and means 2 x 1.5 apart (De Brabandere 2017)
SMALLEST = 16  # pixels; smaller pieces of a roof have no reliable mean


def extra_loss(
    idea: str, scores: torch.Tensor, extra: torch.Tensor | None, labels: torch.Tensor, ids: torch.Tensor, zoom: int
) -> torch.Tensor:
    """scores (B, 4, H, W), extra (B, OUTPUTS[idea], H, W), labels (B, H, W), ids (B, 2, H, W): plane, section."""
    if idea == "cldice":
        loss = cldice_loss(scores.float(), labels, 1 + zoom)
    elif idea == "distance":
        loss = distance_loss(extra.float(), ids, labels != IGNORE, zoom)
    elif idea == "embedding":
        parts = zip(extra.float().split(CODE, 1), ids.unbind(1), strict=True)
        loss = sum(embedding_loss(code, roofs, labels != IGNORE, zoom) for code, roofs in parts) / 2
    else:
        raise ValueError(f"unknown idea {idea!r}")
    return WEIGHTS[idea] * loss


# --- clDice (Shit et al. 2021) ---


def soft_skeleton(maps: torch.Tensor, steps: int) -> torch.Tensor:
    """Thin the lines in (B, C, H, W) maps with values 0..1 to their middle, `steps` pixels from each side."""

    def shrink(x: torch.Tensor) -> torch.Tensor:
        return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))

    def tips(x: torch.Tensor) -> torch.Tensor:  # what disappears when x is shrunk and grown again
        return F.relu(x - F.max_pool2d(shrink(x), 3, 1, 1))

    skeleton = tips(maps)
    for _ in range(steps):
        maps = shrink(maps)
        new = tips(maps)
        skeleton = skeleton + F.relu(new - skeleton * new)
    return skeleton


def cldice_loss(scores: torch.Tensor, labels: torch.Tensor, steps: int) -> torch.Tensor:
    """0 when each predicted line runs inside the true one and the other way round.

    Two maps count equally: all lines (they split planes) and section lines.
    """
    known = (labels != IGNORE).unsqueeze(1)
    prob = scores.softmax(1) * known
    found = torch.stack([prob[:, PLANE_LINE] + prob[:, SECTION_LINE], prob[:, SECTION_LINE]], 1)
    section = labels == SECTION_LINE
    true = torch.stack([section | (labels == PLANE_LINE), section], 1).float()
    found_middle, true_middle = soft_skeleton(found, steps), soft_skeleton(true, steps)

    def total(x: torch.Tensor) -> torch.Tensor:
        return x.sum((0, 2, 3)) + 1

    correct = total(found_middle * true) / total(found_middle)  # how much of the found middle is a true line
    covered = total(true_middle * found) / total(true_middle)  # how much of the true middle was found: gaps
    return 1 - (2 * correct * covered / (correct + covered)).mean()


# --- distance to the nearest edge ---


def steps_to(places: torch.Tensor, reach: int) -> torch.Tensor:
    """(B, C, H, W) with 1 at some places -> distance in pixels to the nearest of them, at most `reach`.

    Grows the places one pixel at a time, alternately as a cross and as a square: close to a circle.
    """
    distance = torch.zeros_like(places)
    for step in range(reach):
        distance += 1 - places
        if step % 2:
            places = F.max_pool2d(places, 3, 1, 1)
        else:
            places = torch.maximum(F.max_pool2d(places, (3, 1), 1, (1, 0)), F.max_pool2d(places, (1, 3), 1, (0, 1)))
    return distance


def true_distance(ids: torch.Tensor, known: torch.Tensor, zoom: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The distance to the nearest edge, 0..1 (1 = REACH or more), and where it is certain.

    An edge is a place where two roofs meet, or the background. Close to the border of the crop a nearer
    edge may lie outside, so only distances that end before the border are certain.
    """
    reach = REACH * zoom
    edges = torch.stack([separation_lines(part) for part in ids.unbind(1)], 1) | (ids == 0)
    distance = steps_to(edges.float(), reach)
    outside = F.pad(1 - known.float().unsqueeze(1), (1, 1, 1, 1), value=1)
    border = steps_to(outside, reach)[:, :, 1:-1, 1:-1]
    return distance / reach, known.unsqueeze(1) & (distance <= border)


def distance_loss(extra: torch.Tensor, ids: torch.Tensor, known: torch.Tensor, zoom: int) -> torch.Tensor:
    """Mean error on roofs; the background needs no distances."""
    wanted, certain = true_distance(ids, known, zoom)
    certain = certain & (ids > 0)
    return ((extra.sigmoid() - wanted).abs() * certain).sum() / certain.sum().clamp(min=1)


# --- embedding (De Brabandere et al. 2017, but only neighbours push each other away) ---


def embedding_loss(code: torch.Tensor, roofs: torch.Tensor, known: torch.Tensor, zoom: int) -> torch.Tensor:
    """code (B, CODE, H, W), roofs (B, H, W): the instance number of each pixel."""
    image = torch.arange(len(roofs), device=roofs.device).view(-1, 1, 1)
    numbers = torch.where((roofs > 0) & known, roofs * len(roofs) + image, -1)  # different in every image
    names, position, size = numbers.unique(return_inverse=True, return_counts=True)
    usable = (names >= 0) & (size >= SMALLEST)
    if not usable.any():
        return 0 * code.sum()
    flat, position = code.movedim(1, -1).flatten(0, 2), position.flatten()

    def mean(values: torch.Tensor) -> torch.Tensor:
        total = torch.zeros((len(names), *values.shape[1:]), device=values.device)
        return total.index_add(0, position, values) / size.view(-1, *[1] * (values.dim() - 1))

    centre = mean(flat)
    # 1e-8 inside the root: the slope of a plain length is infinite at 0.
    far = ((flat - centre[position]).square().sum(1) + 1e-8).sqrt()
    pull = mean(F.relu(far - PULL).square())[usable].mean()

    position = position.view(roofs.shape)
    pairs = []
    gap = 2 * zoom
    for a, b in ((position[:, gap:], position[:, :-gap]), (position[:, :, gap:], position[:, :, :-gap])):
        meet = (a != b) & usable[a] & usable[b]
        pairs.append(torch.stack([torch.minimum(a[meet], b[meet]), torch.maximum(a[meet], b[meet])], 1))
    pairs = torch.cat(pairs).unique(dim=0)
    push = 0 * code.sum()
    if len(pairs):
        apart = ((centre[pairs[:, 0]] - centre[pairs[:, 1]]).square().sum(1) + 1e-8).sqrt()
        push = F.relu(2 * PUSH - apart).square().mean()
    return pull + push + 0.001 * centre[usable].norm(dim=1).mean()


# --- use the extra outputs to split roofs ---


def edge_evidence(idea: str, extra: torch.Tensor, zoom: int) -> torch.Tensor:
    """(B, OUTPUTS[idea], H, W) -> (B, 2, H, W), 0 inside a roof to 1 on an edge, for planes and sections."""
    if idea == "distance":
        return 1 - extra.float().sigmoid()
    # How different are the codes on two opposite sides of the pixel? Means of neighbours are 2 x PUSH apart.
    results = []
    for code in extra.float().split(CODE, 1):
        padded = F.pad(code, (zoom,) * 4, mode="replicate")
        across = padded[:, :, zoom:-zoom, 2 * zoom :] - padded[:, :, zoom:-zoom, : -2 * zoom]
        down = padded[:, :, 2 * zoom :, zoom:-zoom] - padded[:, :, : -2 * zoom, zoom:-zoom]
        results.append(torch.maximum(across.norm(dim=1), down.norm(dim=1)) / (2 * PUSH))
    return torch.stack(results, 1).clamp(max=1)
