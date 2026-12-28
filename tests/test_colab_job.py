"""Tests the copies between the Colab machine and Google Drive, with ordinary folders in their place."""

import importlib.util
import threading
import time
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
    assert epoch(job.drive_folder("test")) == 4  # the last copy is made at the end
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
