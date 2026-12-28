"""Run once: convert the slow JSON annotations into small files that load quickly.

    python -m roof3d.data.prepare --data-dir data/ROOF3D
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from roof3d.data.annotations import TASKS, id_map, load_masks, merge_across_patches
from roof3d.data.tiles import DEV_REGION, TEST_REGION, Region


def write_ids(path: Path, masks: dict[str, list[dict]]) -> None:
    np.savez_compressed(path, **{task: id_map(rles) for task, rles in masks.items()})


def prepare_split(split_dir: Path, region: Region) -> None:
    """Write the instance numbers of every patch, and the true instances of one stitched region.

    ids/<patch>.npz holds the arrays `section` and `plane`. region_truth.json holds one mask per
    instance, not one per patch, because evaluation runs on the whole stitched region.
    """
    masks = {task: load_masks(split_dir, task) for task in TASKS}
    out = split_dir / "ids"
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        jobs = [
            pool.submit(write_ids, out / f"{number}.npz", {task: masks[task][number] for task in TASKS})
            for number in masks["section"]
        ]
        for job in jobs:
            job.result()  # raises if the job failed

    truth = {}
    for task in TASKS:
        merged = merge_across_patches(region, masks[task])
        truth[task] = [{"size": r["size"], "counts": r["counts"].decode()} for r in merged]
        print(f"{split_dir.name}: {len(jobs)} patches; stitched region has {len(merged)} {task} instances")
    (split_dir / "region_truth.json").write_text(json.dumps(truth))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ROOF3D"))
    data_dir = parser.parse_args().data_dir
    prepare_split(data_dir / "val", TEST_REGION)
    prepare_split(data_dir / "train", DEV_REGION)


if __name__ == "__main__":
    main()
