"""Runs on the Colab machine (started by scripts/colab.sh): set up, train, evaluate.

Every step that is already done is skipped, so the job can be started again after a problem.
The environment variables RUN_NAME and TRAIN_ARGS hold the run's name and options for roof3d.train.

If Google Drive is connected (`colab drivemount -s roof3d`, before this job starts), the results are
copied to the Drive folder roof3d/runs/<name> after every epoch, and a new machine continues from there.
With the variable JOB, those Python arguments run instead of the training, for example
"scripts/tune_decoding.py ..." or "-m pytest". The dataset is kept in roof3d/data, so that a new machine
need not download and prepare it again.
"""

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(os.environ.get("ROOF3D_ROOT", "/content"))
CODE = ROOT / "roof3d"
DATA = ROOT / "data" / "ROOF3D"
DRIVE = ROOT / "drive" / "MyDrive"
URL = "https://zenodo.org/api/records/8300629/files/roof3d_newest.zip/content"
MD5 = "61e4d4091e319c0caab1574b4477559d"
ARCHIVE = ROOT / "roof3d.zip"
PAUSE = 30  # seconds before a broken download continues


def show(text: str) -> None:
    """Print, and write to a file as well: nobody may be connected to see the printed text."""
    print(text, end="", flush=True)
    log = ROOT / "runs" / os.environ["RUN_NAME"] / "machine.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as file:
        file.write(text)


def run(*command: str) -> None:
    """Run a program, show its output live and keep it in the run's machine.log; stop the job if it fails."""
    show("$ " + shlex.join(command) + "\n")
    process = subprocess.Popen(command, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        show(line)
    if process.wait():
        raise SystemExit(f"failed with exit code {process.returncode}")


def setup() -> None:
    CODE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ROOT / "code.tgz") as archive:
        archive.extractall(CODE, filter="data")
    run(sys.executable, "-m", "pip", "install", "-q", "-e", ".")

    if not (DATA / "val" / "rgb").exists():
        if not ARCHIVE.exists():
            download()
        with zipfile.ZipFile(ARCHIVE) as file:
            file.extractall(DATA.parent)
    if not (DATA / "train" / "region_truth.json").exists():  # the last file that prepare writes
        if prepared_on_drive().exists():
            with tarfile.open(prepared_on_drive()) as file:
                file.extractall(DATA, filter="data")
        else:
            run(sys.executable, "-m", "roof3d.data.prepare", "--data-dir", str(DATA))
    save_dataset_to_drive()


def intact(archive: Path) -> bool:
    with archive.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest() == MD5


def download() -> None:
    """Get the dataset from Drive, or from Zenodo if Drive has no good copy (that took 36 to 100 minutes)."""
    part = Path(f"{ARCHIVE}.part")
    on_drive = dataset_folder() / ARCHIVE.name
    if on_drive.exists():
        show("taking the dataset from Drive\n")
        try:
            shutil.copyfile(on_drive, part)
            if intact(part):
                part.replace(ARCHIVE)
                return
            show("the copy on Drive is damaged\n")
        except OSError as error:
            show(f"cannot read the copy on Drive: {error}\n")
        part.unlink(missing_ok=True)  # so that the download does not continue from it
    for attempt in range(10):  # Zenodo sometimes drops the connection; continue where it stopped
        try:
            run("curl", "-fsSL", "-C", "-", "-o", str(part), URL)
            break
        except SystemExit:
            if attempt == 9:
                raise
            time.sleep(PAUSE)
    if not intact(part):
        part.unlink()
        raise SystemExit("the downloaded dataset is damaged; start again")
    part.replace(ARCHIVE)


def dataset_folder() -> Path:
    return DRIVE / "roof3d" / "data"


def prepared_on_drive() -> Path:
    """The prepared files. The name depends on the code that makes them, so changed code never gets old files."""
    code = b"".join((CODE / "src/roof3d/data" / f"{name}.py").read_bytes() for name in ("prepare", "annotations", "tiles"))
    return dataset_folder() / f"prepared-{hashlib.md5(code).hexdigest()[:8]}.tar"


def save_dataset_to_drive() -> None:
    """Keep the dataset on Drive for the next machine. A file gets its real name only when it is complete."""
    if not DRIVE.is_dir():
        return
    archive, prepared = dataset_folder() / ARCHIVE.name, prepared_on_drive()
    try:
        dataset_folder().mkdir(parents=True, exist_ok=True)
        if not prepared.exists():
            part = prepared.with_suffix(".part")
            with tarfile.open(part, "w") as file:
                for split in ("train", "val"):
                    for name in ("ids", "region_truth.json"):
                        file.add(DATA / split / name, f"{split}/{name}")
            part.replace(prepared)
            show(f"saved {prepared.name} to Drive\n")
        if ARCHIVE.exists() and not archive.exists():
            size, free = ARCHIVE.stat().st_size, shutil.disk_usage(DRIVE).free
            if free < size + 2e9:  # leave room for the runs
                show(f"no room on Drive for the dataset: it needs {size / 1e9:.1f} GB, {free / 1e9:.1f} GB are free\n")
                return
            part = archive.with_suffix(".part")
            shutil.copyfile(ARCHIVE, part)
            part.replace(archive)
            show("saved the dataset to Drive\n")
    except OSError as error:  # training is worth more than the copy
        show(f"copying the dataset to Drive failed: {error}\n")


def drive_folder(name: str) -> Path:
    return DRIVE / "roof3d" / "runs" / name


def copy_run(source: Path, target: Path) -> None:
    """Copy a run's results. last.pt comes first, so that the other files are never older than it.

    Existing files are overwritten in place: replacing them would fill the Drive trash.
    """
    target.mkdir(parents=True, exist_ok=True)
    results = (
        "last.pt",
        "best.pt",
        "log.jsonl",
        "config.json",
        "metrics.json",
        "prediction.png",
    )
    for name in (*results, "failed.pt", "machine.log"):
        if (source / name).exists():
            shutil.copyfile(source / name, target / name)


def runs_inside(folder: Path) -> list[str]:
    """A comparison such as runs/ideas has a folder for each of its runs."""
    return sorted(checkpoint.parent.name for checkpoint in folder.glob("*/last.pt"))


def finished_epochs(run_dir: Path) -> int:
    import torch  # here, because only this function needs it

    checkpoint = run_dir / "last.pt"
    return torch.load(checkpoint, map_location="cpu", weights_only=True)["epoch"] if checkpoint.exists() else 0


def restore_from_drive(name: str) -> None:
    """Continue from the copy on Drive if it is newer than what this machine has. Also the runs inside this one."""
    for inner in runs_inside(drive_folder(name)):
        restore_from_drive(f"{name}/{inner}")
    on_drive, on_machine = drive_folder(name), ROOT / "runs" / name
    if finished_epochs(on_drive) > finished_epochs(on_machine):
        copy_run(on_drive, on_machine)
        print(f"took epoch {finished_epochs(on_machine)} from Drive", flush=True)


@contextmanager
def copying_to_drive(name: str, seconds: float = 60):
    """Copy the results to Drive after every epoch and once more at the end, also after an error.

    An epoch has ended when last.pt is new; we look for that every `seconds`.
    """
    if not DRIVE.is_dir():
        print("Drive is not connected: no copies are made there", flush=True)
        yield
        return
    finished = threading.Event()

    def copy() -> None:
        try:
            copy_run(ROOT / "runs" / name, drive_folder(name))
            for inner in runs_inside(ROOT / "runs" / name):
                copy_run(ROOT / "runs" / name / inner, drive_folder(f"{name}/{inner}"))
            free = shutil.disk_usage(DRIVE).free / 1e9
            show(f"copied the results to Drive ({free:.1f} GB free)\n")
        except OSError as error:  # for example a full Drive: training is worth more than the copy
            show(f"copy to Drive failed: {error}\n")

    def newest() -> int:
        folder = ROOT / "runs" / name
        checkpoints = [path for path in (folder / "last.pt", *folder.glob("*/last.pt")) if path.exists()]
        return max((path.stat().st_mtime_ns for path in checkpoints), default=0)

    def repeat() -> None:
        copied = 0
        while not finished.wait(seconds):
            if (latest := newest()) > copied:
                copy()
                copied = latest

    thread = threading.Thread(target=repeat, daemon=True)
    thread.start()
    try:
        yield
    except BaseException as error:
        show(f"stopped: {error!r}\n")
        raise
    finally:
        finished.set()
        thread.join()
        copy()


def main() -> None:
    name = os.environ["RUN_NAME"]
    places = ["--run-dir", str(ROOT / "runs" / name), "--data-dir", str(DATA)]
    restore_from_drive(name)  # before the first copy, which would otherwise replace a newer one
    with copying_to_drive(name):
        setup()
        run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
        if os.environ.get("JOB"):
            run(sys.executable, *shlex.split(os.environ["JOB"]))
            return
        run(
            sys.executable,
            "-m",
            "roof3d.train",
            *places,
            *shlex.split(os.environ.get("TRAIN_ARGS", "")),
        )
        run(sys.executable, "-m", "roof3d.evaluate", *places)


def give_back() -> None:
    from google.colab import runtime

    runtime.unassign()


if __name__ == "__main__":
    # A rented machine costs units until it is given back. If no new job arrives in time after this one,
    # for example because our own computer went offline, the machine gives itself back.
    # The clock lives in sys because the next job runs in the same Python process and must stop it.
    if hasattr(sys, "give_back_clock"):
        sys.give_back_clock.cancel()
    try:
        main()
    finally:
        sys.give_back_clock = threading.Timer(60 * float(os.environ.get("KEEP_MINUTES", 45)), give_back)
        sys.give_back_clock.daemon = True
        sys.give_back_clock.start()
