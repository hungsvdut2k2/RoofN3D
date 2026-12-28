"""Do training areas show the same place as the test tile or the dev region?

    python scripts/find_overlap.py --data-dir data/ROOF3D --out runs/overlap

The files have no map coordinates, so this searches for the same content. It cuts the test tile and the dev
region into squares of 256 px and slides each one over every other region, once with the brightness of the
picture and once with the edges in the height image. The match score is a correlation: 1 = the same up to
brightness and contrast, 0 = unrelated. A real overlap gives high scores for neighbouring squares with the
same shift. As a control, a changed copy of a piece of a training region is searched in the same way.

The test tile is also searched turned, mirrored and resized (half to double size), in case an area was stored
differently. Strips narrower than about 380 px are not found.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from scipy import fft, ndimage

from roof3d.data.tiles import DEV_REGION, STEP, TEST_REGION, TRAIN_REGIONS, Region

SMALL = 4  # work on pictures that are this many times smaller
SIDE = 256 // SMALL
CHANNELS = ("picture", "height edges")


def shrink(image: np.ndarray, by: int = SMALL) -> np.ndarray:
    height, width = (size // by * by for size in image.shape)
    return image[:height, :width].reshape(height // by, by, width // by, by).mean((1, 3))


def edges(height: np.ndarray) -> np.ndarray:
    """Steepness, limited to 2 m per small pixel so that a few high trees or towers do not decide."""
    return np.minimum(np.hypot(*np.gradient(height)), 2)


def load_region(folder: Path, region: Region) -> np.ndarray:
    """(2, H, W): small grey picture and small height image of a whole region."""
    whole = np.zeros((2, *region.shape), np.float32)

    def place(patch: int) -> None:
        rows, cols = region.window(patch)
        whole[0, rows, cols] = tifffile.imread(folder / "rgb" / f"{patch}.tif").mean(-1)
        whole[1, rows, cols] = np.nan_to_num(tifffile.imread(folder / "dsm" / f"{patch}.tif"))

    with ThreadPoolExecutor() as pool:
        list(pool.map(place, region.patches))
    return np.stack([shrink(image) for image in whole])


def features(small: np.ndarray) -> np.ndarray:
    return np.stack([small[0], edges(small[1])])


class Haystack:
    """One region, prepared so that many squares can be searched in it quickly."""

    def __init__(self, layers: np.ndarray):
        self.shape = layers.shape[1:]
        self.size = [fft.next_fast_len(n + SIDE, real=True) for n in self.shape]
        layers = layers - layers.mean((1, 2), keepdims=True)
        self.spectrum = fft.rfft2(layers, self.size)
        box = np.ones((SIDE, SIDE), np.float32)
        mean = self.slide(box, self.spectrum) / SIDE**2
        square = self.slide(box, fft.rfft2(layers**2, self.size)) / SIDE**2
        self.spread = np.sqrt(np.maximum(square - mean**2, 0))
        self.floor = 0.1 * layers.std((1, 2))[:, None, None]  # do not divide by almost nothing on plain ground

    def slide(self, needle: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
        product = spectrum * np.conj(fft.rfft2(needle, self.size))
        rows, cols = (n - SIDE + 1 for n in self.shape)
        return fft.irfft2(product, self.size)[:, :rows, :cols]

    def best(self, square: np.ndarray) -> tuple[float, list[float], tuple[int, int]]:
        """Best mean score of both channels, the score of each, and its place in full-size pixels."""
        needle = square - square.mean((1, 2), keepdims=True)
        spread = np.maximum(needle.std((1, 2))[:, None, None], self.floor)
        scores = self.slide(needle, self.spectrum) / SIDE**2 / (np.maximum(self.spread, self.floor) * spread)
        mean = scores.mean(0)
        row, col = np.unravel_index(mean.argmax(), mean.shape)
        return float(mean[row, col]), [float(s) for s in scores[:, row, col]], (int(row * SMALL), int(col * SMALL))


def search(query: np.ndarray, stacks: dict[str, Haystack], step: int) -> list[dict]:
    """The best match of every square of the query, over all regions in `stacks`."""
    step //= SMALL
    rows, cols = query.shape[1:]
    places = [(r, c) for r in range(0, rows - SIDE + 1, step) for c in range(0, cols - SIDE + 1, step)]

    def one(place: tuple[int, int]) -> dict:
        row, col = place
        square = query[:, row : row + SIDE, col : col + SIDE]
        found = {name: stack.best(square) for name, stack in stacks.items()}
        name = max(found, key=lambda key: found[key][0])
        score, parts, (y, x) = found[name]
        at = (row * SMALL, col * SMALL)
        shift = (y - at[0], x - at[1])
        return {"at": at, "region": name, "score": score, **dict(zip(CHANNELS, parts, strict=True)), "shift": shift}

    with ThreadPoolExecutor() as pool:
        return list(pool.map(one, places))


def summary(matches: list[dict]) -> dict:
    """Also: the largest group of squares that agree on region and shift (within 8 px)."""

    def agree(a: dict, b: dict) -> bool:
        return a["region"] == b["region"] and all(abs(i - j) <= 8 for i, j in zip(a["shift"], b["shift"], strict=True))

    groups = [[b for b in matches if agree(a, b)] for a in matches]
    scores = np.array([match["score"] for match in matches])
    return {
        "squares": len(matches),
        "median": float(np.median(scores)),
        "highest": float(scores.max()),
        "score .6 or more": int((scores >= 0.6).sum()),
        "largest group with one shift": max(map(len, groups)),
        "that group": max(groups, key=len)[0],
        "top 3": sorted(matches, key=lambda match: -match["score"])[:3],
    }


def changed_copy(small_source: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Another photo of the same place, roughly: other contrast and noise."""
    grey = 255 * (small_source[0] / 255) ** 0.7 + rng.normal(0, 12, small_source.shape[1:])
    height = small_source[1] + rng.normal(0, 0.15, small_source.shape[1:]) + 40
    return features(np.stack([grey, height]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/ROOF3D"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    small = {f"train {r.start}-{r.patches[-1]}": load_region(args.data_dir / "train", r) for r in TRAIN_REGIONS}
    dev_name = f"train {DEV_REGION.start}-{DEV_REGION.patches[-1]}"
    test = load_region(args.data_dir / "val", TEST_REGION)
    stacks = {name: Haystack(features(layers)) for name, layers in small.items()}
    used = {name: stack for name, stack in stacks.items() if name != dev_name}

    # The control: a piece of 1024 x 1536 px of the largest region, cut 2 px off the small grid.
    region = TRAIN_REGIONS[9]
    piece = {}
    for kind, folder in (("rgb", "rgb"), ("dsm", "dsm")):
        whole = np.zeros(region.shape, np.float32)
        for patch in region.patches:
            image = tifffile.imread(args.data_dir / "train" / folder / f"{patch}.tif")
            whole[region.window(patch)] = image.mean(-1) if kind == "rgb" else np.nan_to_num(image)
        piece[kind] = shrink(whole[4 * STEP + 2 : 8 * STEP + 2, 5 * STEP + 2 : 11 * STEP + 2])
    control = changed_copy(np.stack([piece["rgb"], piece["dsm"]]), np.random.default_rng(0))

    tests = {
        "control: changed copy of training": (control, used, 256),
        "test tile in training": (features(test), used, 128),
        "test tile in dev": (features(test), {dev_name: stacks[dev_name]}, 128),
        "dev in training": (features(small[dev_name]), used, 256),
    }
    report = {}
    tests |= {
        f"test tile, turned {90 * turns}{', mirrored' * flip}, in training": (
            features(np.rot90(test[..., ::-1] if flip else test, turns, (1, 2))),
            stacks,
            256,
        )
        for turns in range(4)
        for flip in (False, True)
        if turns or flip
    }
    sizes = np.geomspace(0.5, 2, 19)  # steps of 8 %; the middle one is the original size
    resized = {f"{s:.2f}": ndimage.zoom(test, (1, s, s), order=1) for s in sizes if abs(s - 1) > 0.01}
    resized_control = ndimage.zoom(np.stack([piece["rgb"], piece["dsm"]]), (1, 1.12, 1.12), order=1)
    tests["control: 1.12 times larger, searched after shrinking by 1.08"] = (
        changed_copy(ndimage.zoom(resized_control, (1, 1 / 1.08, 1 / 1.08), order=1), np.random.default_rng(0)),
        used,
        256,
    )
    tests |= {f"test tile, size x{s}, in training": (features(image), stacks, 256) for s, image in resized.items()}
    for name, (query, where, step) in tests.items():
        matches = search(query, where, step)
        report[name] = summary(matches) | {"matches": matches}
        print(name, json.dumps(summary(matches), indent=1), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
