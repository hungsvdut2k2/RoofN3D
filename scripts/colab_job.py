"""Runs on the Colab machine (started by scripts/colab.sh): set up, train, evaluate.

Every step that is already done is skipped, so the job can be started again after a problem.
The environment variables RUN_NAME and TRAIN_ARGS hold the run's name and options for roof3d.train.

If Google Drive is connected (`colab drivemount -s roof3d`, before this job starts), the results are
copied to the Drive folder roof3d/runs/<name> every hour, and a new machine continues from there.
"""

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(os.environ.get("ROOF3D_ROOT", "/content"))
CODE = ROOT / "roof3d"
DATA = ROOT / "data" / "ROOF3D"
DRIVE = ROOT / "drive" / "MyDrive"
URL = "https://zenodo.org/api/records/8300629/files/roof3d_newest.zip/content"
MD5 = "61e4d4091e319c0caab1574b4477559d"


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
        archive = ROOT / "roof3d.zip"
        if not archive.exists():
            run("curl", "-fsSL", "--retry", "3", "-o", f"{archive}.part", URL)
            os.replace(f"{archive}.part", archive)
        with archive.open("rb") as file:
            if hashlib.file_digest(file, "md5").hexdigest() != MD5:
                raise SystemExit("the downloaded dataset is damaged; delete it and start again")
        with zipfile.ZipFile(archive) as file:
            file.extractall(DATA.parent)
    if not (DATA / "train" / "region_truth.json").exists():  # the last file that prepare writes
        run(sys.executable, "-m", "roof3d.data.prepare", "--data-dir", str(DATA))


def drive_folder(name: str) -> Path:
    return DRIVE / "roof3d" / "runs" / name


def copy_run(source: Path, target: Path) -> None:
    """Copy a run's results. last.pt comes first, so that the other files are never older than it.

    Existing files are overwritten in place: replacing them would fill the Drive trash.
    """
    target.mkdir(parents=True, exist_ok=True)
    results = ("last.pt", "best.pt", "log.jsonl", "config.json", "metrics.json", "prediction.png")
    for name in (*results, "failed.pt", "machine.log"):
        if (source / name).exists():
            shutil.copyfile(source / name, target / name)


def finished_epochs(run_dir: Path) -> int:
    import torch  # here, because only this function needs it

    checkpoint = run_dir / "last.pt"
    return torch.load(checkpoint, map_location="cpu", weights_only=True)["epoch"] if checkpoint.exists() else 0


def restore_from_drive(name: str) -> None:
    """Continue from the copy on Drive if it is newer than what this machine has."""
    on_drive, on_machine = drive_folder(name), ROOT / "runs" / name
    if finished_epochs(on_drive) > finished_epochs(on_machine):
        copy_run(on_drive, on_machine)
        print(f"took epoch {finished_epochs(on_machine)} from Drive", flush=True)


@contextmanager
def copying_to_drive(name: str, seconds: float = 3600):
    """Copy the results to Drive regularly and once more at the end, also after an error."""
    if not DRIVE.is_dir():
        print("Drive is not connected: no copies are made there", flush=True)
        yield
        return
    finished = threading.Event()

    def copy() -> None:
        try:
            copy_run(ROOT / "runs" / name, drive_folder(name))
            free = shutil.disk_usage(DRIVE).free / 1e9
            show(f"copied the results to Drive ({free:.1f} GB free)\n")
        except OSError as error:  # for example a full Drive: training is worth more than the copy
            show(f"copy to Drive failed: {error}\n")

    def repeat() -> None:
        while not finished.wait(seconds):
            copy()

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
        run(sys.executable, "-m", "roof3d.train", *places, *shlex.split(os.environ.get("TRAIN_ARGS", "")))
        run(sys.executable, "-m", "roof3d.evaluate", *places)


if __name__ == "__main__":
    main()
