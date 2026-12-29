"""Run idea tests on Kaggle: a free machine with two T4 GPUs, about 30 GPU hours a week.

    python scripts/kaggle_run.py data                                          once: get and prepare the dataset (no GPU)
    python scripts/kaggle_run.py ideas-a "control-7 control-42" "random-42"    one list of runs for each GPU
    uvx kaggle kernels status <user>/roof3d-ideas-a                            is it still running?
    uvx kaggle kernels logs <user>/roof3d-ideas-a                              what it printed
    uvx kaggle kernels output <user>/roof3d-ideas-a -p runs/kaggle/ideas-a     get the results when it has ended

It needs a Kaggle account that is set up on this computer. Everything on Kaggle is private. The "data" job keeps
the dataset as its output, and the other jobs read it from there. See scripts/compare_ideas.py for the runs.
"""

import argparse
import base64
import io
import json
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KAGGLE = ["uvx", "kaggle"]

# This part runs on Kaggle. It prepares the machine with scripts/colab_job.py: what is Google Drive there,
# is here the output of the "data" job.
ON_KAGGLE = '''
import base64, io, os, subprocess, sys, tarfile, time
from pathlib import Path

ROOT, OUTPUT, GROUPS = Path("/tmp/roof3d"), Path("/kaggle/working"), {groups!r}
CODE = base64.b64decode("{code}")
os.environ.update(ROOF3D_ROOT=str(ROOT), RUN_NAME="kaggle", PYTHONUNBUFFERED="1")
ROOT.mkdir()
(ROOT / "code.tgz").write_bytes(CODE)
tarfile.open(fileobj=io.BytesIO(CODE)).extractall(ROOT / "roof3d", filter="data")
sys.path.insert(0, str(ROOT / "roof3d" / "scripts"))
import colab_job

if GROUPS:
    subprocess.run(["nvidia-smi", "-L"], check=True)
    stored = next(Path("/kaggle/input").rglob(colab_job.ARCHIVE.name)).parent
    colab_job.ARCHIVE.symlink_to(stored / colab_job.ARCHIVE.name)
else:
    stored = OUTPUT
colab_job.dataset_folder().parent.mkdir(parents=True)
colab_job.dataset_folder().symlink_to(stored)
colab_job.setup()

jobs = []
for gpu, names in enumerate(GROUPS):
    command = [sys.executable, "{script}", "--out", str(ROOT / "runs" / str(gpu)), *names]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    jobs.append(subprocess.Popen(command, cwd=colab_job.CODE, env=environment))

copied = {{}}
def copy_new_epochs(also_unchanged=False):
    for run in (ROOT / "runs" / str(gpu) / name for gpu, names in enumerate(GROUPS) for name in names):
        checkpoint = run / "last.pt"
        changed = checkpoint.stat().st_mtime_ns if checkpoint.exists() else None
        if run.is_dir() and (also_unchanged or changed != copied.get(run)):
            colab_job.copy_run(run, OUTPUT / run.name)
            copied[run] = changed

while any(job.poll() is None for job in jobs):
    time.sleep(30)
    copy_new_epochs()
copy_new_epochs(also_unchanged=True)
codes = [job.wait() for job in jobs]
if any(codes):
    raise SystemExit(f"exit codes {{codes}}")
'''


def packed_code() -> str:
    def wanted(item: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if "__pycache__" in item.name else item

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in ("pyproject.toml", "src/roof3d", "scripts", "tests"):
            archive.add(REPO / name, name, filter=wanted)
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("groups", nargs="*", help="the runs for one GPU, separated by spaces, and options for the script")
    parser.add_argument("--script", default="scripts/compare_ideas.py", help="another script with the same arguments")
    args = parser.parse_args()

    view = subprocess.run([*KAGGLE, "config", "view"], capture_output=True, text=True, check=True).stdout
    user = next(line.split(":")[1].strip() for line in view.splitlines() if "username" in line)
    slug = f"roof3d-{args.name}"
    settings = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_internet": True,
        "enable_gpu": bool(args.groups),
        "machine_shape": "NvidiaTeslaT4" if args.groups else "",
        "kernel_sources": [f"{user}/roof3d-data"] if args.groups else [],
    }
    with tempfile.TemporaryDirectory() as folder:
        groups = [shlex.split(group) for group in args.groups]
        Path(folder, "job.py").write_text(ON_KAGGLE.format(groups=groups, script=args.script, code=packed_code()))
        Path(folder, "kernel-metadata.json").write_text(json.dumps(settings))
        subprocess.run([*KAGGLE, "kernels", "push", "-p", folder], check=True)


if __name__ == "__main__":
    main()
