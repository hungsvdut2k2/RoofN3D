"""Turn instance numbers into the 4 classes the network predicts.

Touching roofs would melt into one blob if the network only said "roof / no roof". So the thin line
between two neighbours gets a class of its own, and cutting along those lines gives instances back.
"""

import torch
import torch.nn.functional as F

BACKGROUND, SEGMENT, PLANE_LINE, SECTION_LINE = range(4)
CLASS_NAMES = ("background", "segment", "plane line", "section line")
IGNORE = 255  # pixels without a known label (corners after rotation); the loss skips them

# A pixel is on a line if two different instances lie within this many pixels. 1 gives lines about
# 2 px (0.6 m) wide. The papers do not state their width.
LINE_RADIUS = 1


def separation_lines(ids: torch.Tensor, radius: int = LINE_RADIUS) -> torch.Tensor:
    """(B, H, W) instance numbers -> (B, H, W) bool, True where two instances meet."""
    x = ids.float().unsqueeze(1)
    size = 2 * radius + 1
    highest = F.max_pool2d(x, size, stride=1, padding=radius)
    # Lowest number that is not background: hide the zeros behind a huge value first.
    hidden = torch.where(x == 0, torch.full_like(x, 1e9), x)
    lowest = -F.max_pool2d(-hidden, size, stride=1, padding=radius)
    return ((highest > 0) & (lowest < highest)).squeeze(1)


def make_labels(sections: torch.Tensor, planes: torch.Tensor, line_radius: int = LINE_RADIUS) -> torch.Tensor:
    """(B, H, W) section and plane numbers -> (B, H, W) class numbers."""
    labels = torch.full_like(sections, BACKGROUND, dtype=torch.long)
    labels[(sections > 0) | (planes > 0)] = SEGMENT
    labels[separation_lines(planes, line_radius)] = PLANE_LINE
    labels[separation_lines(sections, line_radius)] = SECTION_LINE  # a section border is also a plane border
    return labels
