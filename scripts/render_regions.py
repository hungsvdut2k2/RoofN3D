"""Save what finished models predict for a whole region, to draw it next to the truth. Nothing is chosen or scored.

    python scripts/render_regions.py --region dev --out ../runs/slides --model ../runs/zoom2 8 0.1 0 0.07 1

--model takes the same words as in scripts/final_score.py. For every model it writes <region>-<run>.npz with
  plane, section   (H, W) roof numbers as predicted, 0 = no roof
  classes          (H, W) the most likely class of each pixel
  prob             (4, H, W) class probabilities, only with --prob <run>
and <region>-truth.npz with the true plane and section. For the dev region, <region>-<run>.json says what
happened to each true roof; see `fates`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from final_score import PLACES, read_model
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_array
from tune_decoding import TASKS, split

from roof3d.data.annotations import id_map
from roof3d.evaluate import load_model, predict_region


def fates(true: np.ndarray, found: np.ndarray) -> np.ndarray:
    """What happened to each true roof, from two maps of roof numbers. The first case that fits counts:

    found    matched one to one with a predicted roof, IoU (shared area / combined area) at least .5
    ground   more than half of its pixels are in no predicted roof
    merged   more than half of it is in one predicted roof, which also holds more than half of another true roof
    outline  anything else: cut into pieces, or the right roof with a poor outline
    hidden   no pixel of it is visible, because other true roofs cover it
    """
    shape = true.max() + 1, found.max() + 1
    shared = coo_array((np.ones(true.size), (true.ravel(), found.ravel())), shape=shape).toarray()
    true_area, found_area = shared.sum(1), shared.sum(0)
    iou = shared / np.maximum(true_area[:, None] + found_area[None] - shared, 1)
    good = np.where(iou[1:, 1:] >= 0.5, iou[1:, 1:], 0)
    rows, cols = linear_sum_assignment(-good)
    matched = set((rows[good[rows, cols] > 0] + 1).tolist())
    part = shared / np.maximum(true_area[:, None], 1)

    result = []
    for roof in range(1, len(true_area)):
        if true_area[roof] == 0:
            result.append("hidden")
        elif roof in matched:
            result.append("found")
        elif part[roof, 0] > 0.5:
            result.append("ground")
        else:
            home = shared[roof, 1:].argmax() + 1
            company = (part[1:, home] > 0.5).sum()
            result.append("merged" if part[roof, home] > 0.5 and company > 1 else "outline")
    return np.array(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--region", choices=PLACES, required=True)
    parser.add_argument("--model", nargs=6, action="append", required=True)
    parser.add_argument("--prob", nargs="*", default=[], help="names of the runs whose probabilities are kept")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/ROOF3D"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    folder, region = PLACES[args.region]
    masks = json.loads((args.data_dir / folder / "region_truth.json").read_text())
    truth = {
        task: id_map([{**mask, "counts": mask["counts"].encode()} for mask in masks[task]]).astype(np.int64)
        for task in TASKS
    }
    np.savez_compressed(args.out / f"{args.region}-truth.npz", **{t: ids.astype(np.uint16) for t, ids in truth.items()})

    for run, views, settings in map(read_model, args.model):
        checkpoint, model = load_model(run / "best.pt")
        prob = predict_region(model, args.data_dir / folder, region, checkpoint["config"].get("zoom", 1), views)
        saved = prob.astype(np.float16)  # as in final_score.py
        prob = saved.astype(np.float32)
        roofs = {task: split(prob, task, settings[task]).astype(np.int64) for task in TASKS}
        arrays = {task: ids.astype(np.uint16) for task, ids in roofs.items()}
        if run.name in args.prob:
            arrays["prob"] = saved
        name = f"{args.region}-{run.name}"
        np.savez_compressed(args.out / f"{name}.npz", classes=prob.argmax(0).astype(np.uint8), **arrays)
        print("PIECES", name, views, settings, {t: len(np.unique(ids[ids > 0])) for t, ids in roofs.items()}, flush=True)
        if args.region == "dev":
            report = {}
            for task in TASKS:
                kinds, counts = np.unique(fates(truth[task], roofs[task]), return_counts=True)
                report[task] = dict(zip(kinds.tolist(), counts.tolist(), strict=True))
            (args.out / f"{name}.json").write_text(json.dumps(report, indent=2))
            print("FATES", name, json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
