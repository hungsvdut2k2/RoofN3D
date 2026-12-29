"""Tests the copies between the Colab machine and Google Drive, with ordinary folders in their place."""

import hashlib
import importlib.util
import shutil
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import pytest
import torch

JOB = Path(__file__).parent.parent / "scripts" / "colab_job.py"


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOF3D_ROOT", str(tmp_path))
    monkeypatch.setenv("RUN_NAME", "test")
    spec = importlib.util.spec_from_file_location("colab_job", JOB)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_run(folder, epoch):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("last.pt", "best.pt"):
        torch.save({"epoch": epoch}, folder / name)
    (folder / "log.jsonl").write_text(f"{epoch}\n")


def epoch(folder):
    return torch.load(folder / "last.pt", weights_only=True)["epoch"]


def test_run_is_copied_to_drive_while_training(job, tmp_path):
    (tmp_path / "drive" / "MyDrive").mkdir(parents=True)
    write_run(tmp_path / "runs" / "test", 3)
    with job.copying_to_drive("test", seconds=0.05):
        time.sleep(0.5)
        assert epoch(job.drive_folder("test")) == 3
        write_run(tmp_path / "runs" / "test", 4)
        time.sleep(0.5)
        assert epoch(job.drive_folder("test")) == 4  # a new epoch is copied without waiting for the end
        (tmp_path / "runs" / "test" / "log.jsonl").write_text("scored\n")
    assert (job.drive_folder("test") / "log.jsonl").read_text() == "scored\n"  # the last copy is made at the end
    assert threading.active_count() == 1


@pytest.mark.parametrize(("on_machine", "on_drive", "expected"), [(None, 7, 7), (5, 7, 7), (9, 7, 9)])
def test_training_continues_from_the_newest_copy(job, tmp_path, on_machine, on_drive, expected):
    (tmp_path / "drive" / "MyDrive").mkdir(parents=True)
    write_run(job.drive_folder("test"), on_drive)
    if on_machine:
        write_run(tmp_path / "runs" / "test", on_machine)
    job.restore_from_drive("test")
    assert epoch(tmp_path / "runs" / "test") == expected
    assert (tmp_path / "runs" / "test" / "log.jsonl").read_text() == f"{expected}\n"


def test_a_drive_problem_does_not_stop_training(job, tmp_path, capsys):
    (tmp_path / "drive" / "MyDrive").mkdir(parents=True)
    (tmp_path / "drive" / "MyDrive" / "roof3d").write_text("a file where the folder should be")
    write_run(tmp_path / "runs" / "test", 3)
    with job.copying_to_drive("test", seconds=0.05):
        time.sleep(0.2)
    assert "copy to Drive failed" in capsys.readouterr().out


def test_without_drive_nothing_is_copied(job, tmp_path, capsys):
    write_run(tmp_path / "runs" / "test", 3)
    job.restore_from_drive("test")
    with job.copying_to_drive("test", seconds=0.05):
        pass
    assert not (tmp_path / "drive").exists()
    assert "Drive is not connected" in capsys.readouterr().out


def test_error_messages_reach_drive_when_nobody_is_connected(job, tmp_path, monkeypatch):
    (tmp_path / "drive" / "MyDrive").mkdir(parents=True)
    monkeypatch.setattr(job, "setup", lambda: job.CODE.mkdir())
    program = tmp_path / "false-python"
    program.write_text("#!/bin/bash\necho the reason; echo broken >&2; exit 1\n")
    program.chmod(0o755)
    monkeypatch.setattr(job.sys, "executable", str(program))
    (tmp_path / "nvidia-smi").symlink_to("/usr/bin/true")
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    (tmp_path / "runs" / "test").mkdir(parents=True)
    (tmp_path / "runs" / "test" / "failed.pt").write_bytes(b"weights")
    with pytest.raises(SystemExit):
        job.main()
    assert "the reason\nbroken" in (job.drive_folder("test") / "machine.log").read_text()
    assert "stopped: SystemExit('failed with exit code 1')" in (job.drive_folder("test") / "machine.log").read_text()
    assert (job.drive_folder("test") / "failed.pt").exists()


@pytest.fixture
def machine(job, tmp_path, monkeypatch):
    """A machine with Drive connected and the dataset downloaded and prepared."""
    (tmp_path / "drive" / "MyDrive").mkdir(parents=True)
    source = job.CODE / "src" / "roof3d" / "data"
    source.mkdir(parents=True)
    for name in ("prepare", "annotations", "tiles"):
        (source / f"{name}.py").write_text(name)
    with zipfile.ZipFile(job.ARCHIVE, "w") as file:
        for split in ("train", "val"):
            file.writestr(f"ROOF3D/{split}/rgb/1.tif", "image")
    with tarfile.open(tmp_path / "code.tgz", "w:gz") as file:
        file.add(job.CODE, ".")
    monkeypatch.setattr(job, "MD5", hashlib.md5(job.ARCHIVE.read_bytes()).hexdigest())
    for split in ("train", "val"):
        (job.DATA / split / "ids").mkdir(parents=True)
        (job.DATA / split / "ids" / "1.npz").write_text("numbers")
        (job.DATA / split / "region_truth.json").write_text("truth")
    return job


def empty(job):
    """The next machine: only Drive and the code are left."""
    shutil.rmtree(job.DATA)
    job.ARCHIVE.unlink()


def test_the_next_machine_takes_the_dataset_from_drive(machine, monkeypatch):
    machine.save_dataset_to_drive()
    empty(machine)
    commands = []
    monkeypatch.setattr(machine, "run", lambda *command: commands.append(command))
    machine.setup()
    assert (machine.DATA / "val" / "rgb" / "1.tif").read_text() == "image"
    assert (machine.DATA / "train" / "ids" / "1.npz").read_text() == "numbers"
    assert ["pip" in command for command in commands] == [True]  # no download, no preparation


def test_a_damaged_copy_on_drive_is_not_used(machine, monkeypatch):
    good = machine.ARCHIVE.read_bytes()
    machine.save_dataset_to_drive()
    (machine.dataset_folder() / "roof3d.zip").write_bytes(b"damaged")
    empty(machine)
    monkeypatch.setattr(machine, "run", lambda *command: Path(command[-2]).write_bytes(good))
    machine.download()
    assert machine.ARCHIVE.read_bytes() == good


def test_changed_preparation_code_does_not_get_old_files(machine):
    machine.save_dataset_to_drive()
    (machine.CODE / "src" / "roof3d" / "data" / "tiles.py").write_text("changed")
    assert not machine.prepared_on_drive().exists()


def test_a_full_drive_does_not_stop_training(machine, monkeypatch, capsys):
    monkeypatch.setattr(machine.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(1, 1, 0))
    machine.save_dataset_to_drive()
    assert "no room on Drive" in capsys.readouterr().out
    assert not (machine.dataset_folder() / "roof3d.zip").exists()


def test_a_broken_download_continues(machine, monkeypatch):
    good = machine.ARCHIVE.read_bytes()
    machine.ARCHIVE.unlink()
    monkeypatch.setattr(machine, "PAUSE", 0)

    def curl(*command):
        assert "-C" in command
        part = Path(command[-2])
        have = part.read_bytes() if part.exists() else b""
        part.write_bytes(good[: len(have) + len(good) // 2 + 1])
        if not have:
            raise SystemExit("failed with exit code 18")

    monkeypatch.setattr(machine, "run", curl)
    machine.download()
    assert machine.ARCHIVE.read_bytes() == good


def test_the_runs_of_a_comparison_are_copied_and_continued_too(job, tmp_path):
    (tmp_path / "drive" / "MyDrive").mkdir(parents=True)
    run = tmp_path / "runs" / "ideas" / "long-control-42"
    write_run(run, 20)
    with job.copying_to_drive("ideas"):
        pass
    assert epoch(job.drive_folder("ideas/long-control-42")) == 20
    write_run(run, 5)  # another machine, which is behind
    job.restore_from_drive("ideas")
    assert epoch(run) == 20
