import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from render_regions import fates


def test_every_fate():
    true, found = np.zeros((2, 12, 60), np.int64)
    for roof in range(5):
        true[1:11, 10 * roof : 10 * roof + 10] = roof + 1  # five touching roofs; number 6 has no pixels
    true[0, 59] = 7
    found[1:11, 0:10] = 1  # roof 1 is found
    found[1:11, 10:30] = 2  # roofs 2 and 3 are one piece, too large for IoU above .5 with both
    found[1:11, 20:24] = 0
    found[1:4, 30:40] = 3  # roof 4 is mostly ground
    found[1:5, 40:50], found[5:9, 40:50] = 4, 5  # roof 5 is cut into pieces
    assert fates(true, found).tolist() == ["found", "found", "merged", "ground", "outline", "hidden", "ground"]
