"""Where does the time of a Mask2Former training step go, and what do the changes in models/faster.py save?

    python scripts/kaggle_run.py speed "steps-4" "tests train-4" --script scripts/profile_training.py

steps-<batch>   time per step with the original parts, then with one change after the other
train-<batch>   the same 100 steps with the original and with the faster parts: is the loss the same?
tests           all tests
"""

import argparse
import gc
import os
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers.models.mask2former.modeling_mask2former import Mask2FormerAttention, Mask2FormerLoss

from roof3d.config import TrainConfig
from roof3d.data.augment import augment
from roof3d.data.dataset import Roof3DDataset, quarter_patches
from roof3d.models.faster import use_faster_attention
from roof3d.models.mask_former import RoofMaskFormer, roof_targets
from roof3d.training import mask_trainer
from roof3d.training.mask_trainer import MaskTrainer


def say(*parts) -> None:
    print("SPEED", *parts, flush=True)


def loader(data: Path, batch: int, workers: int = 4) -> DataLoader:
    dataset = Roof3DDataset(data / "train", quarter_patches())
    return DataLoader(dataset, batch, shuffle=True, drop_last=True, num_workers=workers, pin_memory=True)


def new_trainer(folder: Path, batch: int) -> MaskTrainer:
    torch.manual_seed(42)
    folder.mkdir(parents=True, exist_ok=True)
    options = {"lr": 1e-4, "weight_decay": 0.05, "grad_clip": 0.01, "zoom": 2, "batch_size": batch}
    trainer = MaskTrainer(RoofMaskFormer(300), TrainConfig(run_dir=str(folder), model="mask2former", **options))
    trainer.model.train()
    return trainer


def original_loss(trainer: MaskTrainer) -> None:
    net = trainer.model.net
    net.criterion = Mask2FormerLoss(net.config, net.weight_dict).to(trainer.device)
    # The original needs numbers instead of yes/no, and made them in roof_targets.
    def numbers(ids):
        masks, classes = roof_targets(ids)
        return [m.float() for m in masks], classes

    mask_trainer.roof_targets = numbers


def original_attention(trainer: MaskTrainer) -> None:
    for layer in trainer.model.net.model.transformer_module.decoder.layers:
        layer.self_attn.__class__ = Mask2FormerAttention
        layer.cross_attn.__class__ = torch.nn.MultiheadAttention


def adamw(trainer: MaskTrainer, fused: bool) -> None:
    trainer.optimizer = torch.optim.AdamW(trainer.parameter_groups(), 1e-4, weight_decay=0.05, fused=fused)


def step(trainer: MaskTrainer, batch: dict, watch=None) -> torch.Tensor:
    part = watch or (lambda name: nullcontext())
    with part("augment"):
        batch = augment(trainer.to_device(batch), 2)
    with part("forward and loss"):
        loss, _ = trainer.compute_loss(batch["image"], batch["label"], batch["ids"])
    with part("backward"):
        trainer.scaler.scale(loss).backward()
    with part("update"):
        trainer.update_weights()
    return loss.detach()


def seconds_per_step(trainer: MaskTrainer, batches: list, warm: int = 4) -> float:
    for batch in batches[:warm]:
        step(trainer, batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for batch in batches:
        step(trainer, batch)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / len(batches)


def parts_of_a_step(trainer: MaskTrainer, batches: list) -> dict:
    """Milliseconds per part. Waiting for the GPU after each part makes the sum a little larger than a real step."""
    times = {}

    @contextmanager
    def watch(name):
        torch.cuda.synchronize()
        start = time.perf_counter()
        yield
        torch.cuda.synchronize()
        times[name] = times.get(name, 0) + (time.perf_counter() - start) * 1000 / len(batches)

    def watched(name, function):
        def run(*args, **options):
            with watch(name):
                return function(*args, **options)

        return run

    net, criterion = trainer.model.net, trainer.model.net.criterion
    places = [(net.model.pixel_level_module.encoder, "forward", "- image encoder")]
    places += [(net.model.pixel_level_module.decoder, "forward", "- pixel decoder")]
    places += [(net.model.transformer_module, "forward", "- query decoder")]
    places += [(criterion.matcher, "forward", "- pairing"), (trainer.model, "loss", "- loss with pairing")]
    if hasattr(criterion, "find_pairs"):
        places += [(criterion, "find_pairs", "- pairing")]
    for owner, name, title in places:
        setattr(owner, name, watched(title, getattr(owner, name)))
    for batch in batches:
        step(trainer, batch, watch)
    for owner, name, _ in places:
        delattr(owner, name)
    return {name: round(value) for name, value in times.items()}


def steps(data: Path, out: Path, size: int) -> None:
    for workers in (4, os.cpu_count()):
        start, seen = time.perf_counter(), 0
        for index, batch in enumerate(loader(data, 8, workers)):
            if index == 9:  # after the start of the workers and the batches they had prepared
                start = time.perf_counter()
            seen += index > 9
        say(f"loading alone, {workers} workers: {seen * 8 / (time.perf_counter() - start):.0f} patches per second")

    source = iter(loader(data, size))
    batches = [next(source) for _ in range(12)]
    trainer = new_trainer(out, size)
    faster = trainer.model.net.criterion

    def report(name: str) -> None:
        time_needed = seconds_per_step(trainer, batches)
        memory = torch.cuda.max_memory_allocated() / 1e9
        say(f"batch {size}, {name}: {time_needed:.3f} s per step, {memory:.1f} GB")

    original_loss(trainer)
    original_attention(trainer)
    adamw(trainer, fused=False)
    report("original")
    say("parts, original:", parts_of_a_step(trainer, batches))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        step(trainer, batches[0])
    print(profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), flush=True)
    trainer.model.net.criterion = faster
    mask_trainer.roof_targets = roof_targets
    report("+ faster loss")
    use_faster_attention(trainer.model.net)
    report("+ faster attention")
    adamw(trainer, fused=True)
    report("+ fused AdamW")
    say("parts, faster:", parts_of_a_step(trainer, batches))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        step(trainer, batches[0])
    print(profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), flush=True)
    module = trainer.model.net.model.pixel_level_module
    for name in ("decoder", "encoder"):
        start = time.perf_counter()
        getattr(module, name).compile()
        step(trainer, batches[0])
        say(f"compiling the pixel-level {name}: {time.perf_counter() - start:.0f} s")
        report(f"+ compiled {name}")


def train(data: Path, out: Path, size: int) -> None:
    for name in ("original", "faster"):
        trainer = None  # free the memory of the one before
        gc.collect()
        torch.cuda.empty_cache()
        trainer = new_trainer(out, size)
        mask_trainer.roof_targets = roof_targets
        if name == "original":
            original_loss(trainer)
            original_attention(trainer)
            adamw(trainer, fused=False)
        torch.manual_seed(1)  # the same patches in the same order
        losses, start = [], time.perf_counter()
        for batch, _ in zip(loader(data, size), range(100)):
            losses.append(step(trainer, batch))
        blocks = [round(block.mean().item(), 2) for block in torch.stack(losses).split(20)]
        say(f"train {name}: mean loss of every 20 steps {blocks}, {time.perf_counter() - start:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/ROOF3D"))
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True
    say(torch.cuda.get_device_name(), torch.__version__, os.cpu_count(), "CPU cores")
    failed = False
    for name in args.names:
        what, _, size = name.partition("-")
        try:
            if what == "tests":
                subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], check=True)
            else:
                {"steps": steps, "train": train}[what](args.data_dir, args.out / name, int(size))
        except Exception:  # one failed part must not stop the others
            traceback.print_exc()
            failed = True
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
