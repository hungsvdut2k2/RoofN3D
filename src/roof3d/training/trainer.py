"""The training loop. It can stop at any time and continue later, because Colab may disconnect."""

import contextlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from roof3d.config import TrainConfig
from roof3d.data.augment import augment
from roof3d.data.labels import CLASS_NAMES, LINE_RADIUS, make_labels
from roof3d.training.ideas import extra_loss
from roof3d.training.losses import RoofLoss
from roof3d.zoom import enlarge_ids, predict


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def pick_precision(device: torch.device) -> torch.dtype | None:
    """Mixed precision: calculate in 16 instead of 32 bits where that is safe. Faster, less memory.

    Older GPUs (T4) only have float16, whose tiny gradients vanish unless a scaler enlarges them.
    """
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


class Trainer:
    def __init__(self, model: torch.nn.Module, config: TrainConfig, device: torch.device | None = None):
        self.config = config
        self.device = device or pick_device()
        self.model = model.to(self.device)
        self.loss = RoofLoss(config.topo_loss).to(self.device)
        options = {"weight_decay": config.weight_decay, "fused": self.device.type == "cuda"}  # one GPU call for all
        self.optimizer = torch.optim.AdamW(self.parameter_groups(), config.lr, **options)
        self.epoch = 0  # finished epochs
        self.best_score = float("-inf")  # highest dev_F1
        self.best_epoch = 0

        self.amp_dtype = pick_precision(self.device)
        self.scaler = torch.amp.GradScaler(enabled=self.amp_dtype == torch.float16)

    def parameter_groups(self) -> list:
        """What the optimiser trains. A group with a "scale" learns with that share of the learning rate."""
        return list(self.model.parameters())

    def forward_loss(self, image: torch.Tensor, label: torch.Tensor, ids: torch.Tensor | None) -> tuple:
        output = self.model(image)
        scores, extra = output[:, : len(CLASS_NAMES)], output[:, len(CLASS_NAMES) :]
        loss = self.loss(scores, label)
        if ids is not None and self.config.idea != "none":
            loss = loss + extra_loss(self.config.idea, scores, extra, label, ids, self.config.zoom)
        return loss, output

    def compute_loss(
        self, image: torch.Tensor, label: torch.Tensor, ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The loss and the network's output. The loss of config.idea is included only if `ids` are given."""
        amp = torch.autocast("cuda", self.amp_dtype) if self.amp_dtype else contextlib.nullcontext()
        with amp:
            loss, output = self.forward_loss(image, label, ids)
        if not torch.isfinite(loss):
            # Keep the evidence: with these weights and images the failure can be repeated and examined.
            evidence = Path(self.config.run_dir) / "failed.pt"
            state = {"model": self.model.state_dict(), "training": self.model.training, "scaler": self.scaler.state_dict()}
            torch.save({**state, "image": image, "label": label}, evidence)
            mode = "training" if self.model.training else "dev"
            raise FloatingPointError(f"{mode} loss became {loss.item()} in epoch {self.epoch + 1}; see {evidence}")
        return loss, output

    def to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: value.to(self.device, non_blocking=True) for name, value in batch.items()}

    def update_weights(self) -> torch.Tensor:
        """One optimiser step. Returns the gradient norm: the size of all gradients together, before clipping."""
        self.scaler.unscale_(self.optimizer)
        # In float16 a gradient can overflow; the scaler then skips the step. Without a scaler nothing
        # protects the weights, so stop before they are damaged.
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.grad_clip, error_if_nonfinite=not self.scaler.is_enabled()
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    def learning_rate(self) -> float:
        """The step size for the next epoch: a little smaller every epoch, with one large drop if configured."""
        rate = self.config.lr * self.config.lr_decay**self.epoch
        dropped = 0 < self.config.lr_drop_after <= self.epoch
        return rate / 10 if dropped else rate

    def train_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        rate = self.learning_rate()
        for group in self.optimizer.param_groups:
            group["lr"] = rate * group.get("scale", 1)
        total = torch.zeros((), device=self.device)
        norms = []
        steps = self.config.grad_accum_steps
        for index, batch in enumerate(loader, start=1):
            batch = augment(self.to_device(batch), self.config.zoom)
            loss, _ = self.compute_loss(batch["image"], batch["label"], batch["ids"])
            self.scaler.scale(loss / steps).backward()
            if index % steps == 0 or index == len(loader):
                norms.append(self.update_weights())
            total += loss.detach()
        norms = torch.stack(norms)
        valid = norms[norms.isfinite()]
        return {
            "lr": float(f"{rate:.4g}"),
            "train_loss": round(total.item() / len(loader), 4),
            "grad_norm": round(valid.median().item(), 3) if len(valid) else None,  # a typical step
            "grad_norm_max": round(valid.max().item(), 3) if len(valid) else None,
            "skipped_steps": len(norms) - len(valid),
        }

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> tuple[float, list[np.ndarray]]:
        """The dev loss, and the class probabilities (4, H, W) of every dev patch."""
        self.model.eval()
        zoom = self.config.zoom
        total = 0.0
        patches = []
        for batch in loader:
            batch = self.to_device(batch)
            ids = (enlarge_ids(batch[name], zoom) for name in ("section", "plane"))
            labels = make_labels(*ids, zoom * LINE_RADIUS)
            losses = []

            def network(crop: torch.Tensor, window: tuple) -> torch.Tensor:
                loss, output = self.compute_loss(crop, labels[window])
                losses.append(loss.item())
                return output

            patches.extend(predict(network, batch["image"], zoom).cpu().numpy())
            total += sum(losses) / len(losses)
        return total / len(loader), patches

    def fit(
        self,
        train_loader: DataLoader,
        dev_loader: DataLoader,
        score_dev: Callable[[list[np.ndarray]], dict[str, float]],
    ) -> None:
        """Train up to config.epochs, or until dev_F1 has not improved for config.patience epochs.

        score_dev turns the predictions for the dev patches into scores; one of them must be "dev_F1".
        Keeps last.pt (to continue) and best.pt (highest dev_F1).
        """
        run_dir = Path(self.config.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(asdict(self.config), indent=2))
        self.trim_log(run_dir / "log.jsonl")
        while self.epoch < self.config.epochs:
            if self.epoch - self.best_epoch >= self.config.patience:
                print(f"stopping early: the best dev F1 is from epoch {self.best_epoch}", flush=True)
                break
            start = time.time()
            # Each epoch has its own random order and rotations, also when training was interrupted.
            torch.manual_seed(self.config.seed + self.epoch)
            training = self.train_epoch(train_loader)
            scored = self.epoch + 1 >= self.config.score_from
            if scored:
                dev_loss, predictions = self.validate(dev_loader)
                scores = {"dev_loss": dev_loss, **score_dev(predictions)}
            else:
                scores = {}
            self.epoch += 1
            improved = scored and scores["dev_F1"] > self.best_score
            if improved:
                self.best_score, self.best_epoch = scores["dev_F1"], self.epoch
                self.save(run_dir / "best.pt")
            row = {
                "epoch": self.epoch,
                **training,
                **{name: round(value, 4) for name, value in scores.items()},
                "best": improved,
                "seconds": round(time.time() - start, 1),
            }
            with (run_dir / "log.jsonl").open("a") as log:
                log.write(json.dumps(row) + "\n")
            # last.pt goes last: an epoch counts as finished only when everything else is on disk.
            self.save(run_dir / "last.pt")
            print(row, flush=True)

    def trim_log(self, path: Path) -> None:
        """Remove epochs that are newer than the loaded checkpoint; they are trained again."""
        if path.exists():
            rows = path.read_text().splitlines(keepends=True)
            path.write_text("".join(row for row in rows if json.loads(row)["epoch"] <= self.epoch))

    def save(self, path: Path) -> None:
        state = {
            "config": asdict(self.config),
            "epoch": self.epoch,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        # Write to a second file first: a disconnect while saving must not destroy the good one.
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        for part in ("model", "optimizer", "scaler"):
            getattr(self, part).load_state_dict(state[part])
        self.epoch, self.best_score, self.best_epoch = state["epoch"], state["best_score"], state["best_epoch"]
