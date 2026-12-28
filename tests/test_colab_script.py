"""Runs scripts/colab.sh with stand-ins for the `colab` and `uv` programs, so it costs no Colab units."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "colab.sh"

# $MACHINE is a folder that plays the Colab machine; the number in each file is the epoch it is from.
FAKE_COLAB = """#!/bin/bash
folder=$MACHINE
case $1 in
download)
    file=$(basename "$4")
    [[ -f $folder/$file && $file != "$BROKEN" ]] || exit 1
    cp "$folder/$file" "$5"
    # Worst case: another epoch finishes right after every copied file.
    epoch=$(($(cat "$folder/last.pt") + 1))
    for file in log.jsonl best.pt last.pt; do echo $epoch >"$folder/$file"; done ;;
exec)
    for file in log.jsonl best.pt last.pt; do echo 1 >"$folder/$file"; done
    sleep 3
    rm -r "$folder"  # Colab takes the machine away
    exit 1 ;;
esac
"""


@pytest.fixture
def project(tmp_path):
    for folder in ("scripts", "bin", "machine", "src/roof3d"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "pyproject.toml").touch()
    shutil.copy(SCRIPT, tmp_path / "scripts")
    for name, text in {"colab": FAKE_COLAB, "uv": "#!/bin/bash\n"}.items():
        (tmp_path / "bin" / name).write_text(text)
        (tmp_path / "bin" / name).chmod(0o755)
    return tmp_path


def run_script(project, *arguments, **variables):
    environment = {
        **os.environ,
        "PATH": f"{project / 'bin'}:{os.environ['PATH']}",
        "MACHINE": str(project / "machine"),
        "BROKEN": "",
        **variables,
    }
    command = [str(project / "scripts" / "colab.sh"), *arguments]
    return subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)


def epochs(project):
    return {file.name: int(file.read_text()) for file in (project / "runs" / "test").iterdir() if file.suffix != ".log"}


def test_checkpoints_are_copied_while_training_runs(project):
    result = run_script(project, "train", "test", SAVE_EVERY="1")
    assert result.returncode != 0  # the machine disappeared, so there was no copy at the end
    assert {"last.pt", "best.pt", "log.jsonl"} <= epochs(project).keys()


def test_copied_files_are_never_older_than_the_checkpoint(project):
    for file in ("log.jsonl", "best.pt", "last.pt"):
        (project / "machine" / file).write_text("1")
    run_script(project, "save", "test")
    saved = epochs(project)
    # Newer is harmless: training continues from last.pt and writes the others again.
    assert saved["best.pt"] >= saved["last.pt"]
    assert saved["log.jsonl"] >= saved["last.pt"]


def test_checkpoint_is_not_replaced_when_its_best_model_cannot_be_copied(project):
    for file in ("log.jsonl", "best.pt", "last.pt"):
        (project / "machine" / file).write_text("5")
    (project / "runs" / "test").mkdir(parents=True)
    for file in ("best.pt", "last.pt"):
        (project / "runs" / "test" / file).write_text("2")
    run_script(project, "save", "test", BROKEN="best.pt")
    saved = epochs(project)
    assert (saved["best.pt"], saved["last.pt"]) == (2, 2)


# Colab gives an upload 30 seconds in total, so a big file fails on a normal home connection.
FAKE_COLAB_WITH_SMALL_UPLOADS = """#!/bin/bash
case $1 in
upload)
    [[ $(wc -c <"$4") -le 20000 ]] || { echo "Upload failed: timed out"; exit 1; }
    cp "$4" "${5/#\\/content/$MACHINE}" ;;
exec)
    [[ " $* " != *" -f "* ]] || exit 0  # the training itself
    tail -n +2 | sed "s#/content#$MACHINE#g" | bash ;;
download) exit 1 ;;
esac
"""


def test_big_checkpoints_reach_a_new_machine_in_pieces(project):
    (project / "bin" / "colab").write_text(FAKE_COLAB_WITH_SMALL_UPLOADS)
    run = project / "runs" / "test"
    run.mkdir(parents=True)
    contents = {"log.jsonl": b"{}\n", "best.pt": os.urandom(90000), "last.pt": os.urandom(90000)}
    for file, content in contents.items():
        (run / file).write_bytes(content)
    (project / "machine" / "piece-zzz").write_text("left over from an upload that broke off")
    result = run_script(project, "train", "test", PIECE_BYTES="20000")
    assert result.returncode == 0, result.stdout + result.stderr
    received = project / "machine" / "runs" / "test"
    assert {file.name: file.read_bytes() for file in received.iterdir()} == contents


# The first connection to the machine breaks, and then the colab program hangs instead of exiting.
FAKE_COLAB_WITH_A_LOST_CONNECTION = """#!/bin/bash
[[ $1 != download ]] || exit 1
[[ $1 == exec ]] || exit 0
input=$(cat)
echo "try" >>"$MACHINE/tries"
if [[ $(wc -l <"$MACHINE/tries") -eq 1 ]]; then
    echo "RuntimeError: Connection was lost."
    exec sleep 60
fi
if [[ " $* " == *" -f "* ]]; then echo "trained"; else echo "HAS_CHECKPOINT $input"; fi
"""


@pytest.mark.parametrize("has_checkpoint", [True, False])  # the first command is a small one, or the training
def test_connects_again_when_the_connection_is_lost(project, has_checkpoint):
    (project / "bin" / "colab").write_text(FAKE_COLAB_WITH_A_LOST_CONNECTION)
    run = project / "runs" / "test"
    run.mkdir(parents=True)
    if has_checkpoint:
        (run / "last.pt").touch()
    result = run_script(project, "train", "test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "trained" in (run / "job.log").read_text()
