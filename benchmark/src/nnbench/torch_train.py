"""PyTorch version of the original network with production-style training mechanics.

Mechanics (each is covered by a test):
  * mini-batch training through a configurable DataLoader (workers, pin_memory,
    persistent_workers, prefetch_factor) fed by a sampler that reproduces the original
    NumPy shuffle order, so framework comparisons see identical batches;
  * gradient accumulation that is exactly equivalent to the larger batch, including a
    short final group;
  * automatic mixed precision: bfloat16 autocast on CPU (executed when the CPU supports it),
    float16 autocast + GradScaler on CUDA (implemented; executed only when a GPU is present);
  * atomic checkpoints every N epochs with full resume (model, optimizer, scaler, epoch, step).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler, TensorDataset

from nnbench import numpy_ref
from nnbench.data import Dataset, epoch_permutations


class MLP(nn.Module):
    """input -> sigmoid(hidden1) -> sigmoid(hidden2) -> logits (softmax in the loss)."""

    def __init__(self, num_features: int, hidden1: int, hidden2: int, num_classes: int):
        super().__init__()
        self.layer1 = nn.Linear(num_features, hidden1)
        self.layer2 = nn.Linear(hidden1, hidden2)
        self.layer3 = nn.Linear(hidden2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(self.layer1(x))
        x = torch.sigmoid(self.layer2(x))
        return self.layer3(x)

    def load_numpy_weights(self, w: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            for i in (1, 2, 3):
                layer = getattr(self, f"layer{i}")
                layer.weight.copy_(torch.from_numpy(w[f"W{i}"].T.copy()))
                layer.bias.copy_(torch.from_numpy(w[f"b{i}"].copy()))


class OrderedSampler(Sampler[int]):
    """Yields a precomputed permutation per epoch; with world_size > 1 each rank takes an
    interleaved shard (rank::world_size), so a step across all ranks covers exactly the rows a
    single process would see in one batch of batch_size * world_size."""

    def __init__(self, perms: list[np.ndarray], rank: int = 0, world_size: int = 1):
        self.perms, self.rank, self.world_size, self.epoch = perms, rank, world_size, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        return iter(self.perms[self.epoch][self.rank :: self.world_size].tolist())

    def __len__(self) -> int:
        return len(self.perms[self.epoch][self.rank :: self.world_size])


@dataclass
class TrainConfig:
    dataset: str = "digits"
    hidden1: int = 64
    hidden2: int = 32
    lr: float = 0.5
    epochs: int = 15
    batch_size: int = 16
    grad_accum_steps: int = 1
    seed: int = 0
    dtype: str = "float32"  # float64 is used by the exact-parity tests
    device: str = "auto"  # auto | cpu | cuda
    amp: str = "off"  # off | auto | bf16 | fp16
    num_workers: int = 0
    pin_memory: str = "auto"  # auto -> True only when training on CUDA
    persistent_workers: bool = False
    prefetch_factor: int | None = None
    train_n: int | None = None
    checkpoint_dir: str | None = None
    checkpoint_every: int = 1
    resume: bool = False
    stop_after_epoch: int | None = None  # simulate an interruption (tests)
    init: str = "original"  # original: same initial weights as the NumPy net; torch: default init
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_original(cls, dataset: str, hp: dict[str, Any], **kw: Any) -> TrainConfig:
        return cls(
            dataset=dataset,
            **{k: hp[k] for k in ("hidden1", "hidden2", "lr", "epochs", "batch_size")},
            **kw,
        )

    def hash(self) -> str:
        keys = {
            k: v
            for k, v in dataclasses.asdict(self).items()
            if k
            not in (
                "checkpoint_dir",
                "resume",
                "stop_after_epoch",
                "num_workers",
                "pin_memory",
                "persistent_workers",
                "prefetch_factor",
                "extra",
            )
        }
        return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


def resolve_device(cfg: TrainConfig) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but no CUDA device is available")
    return torch.device(cfg.device)


def cpu_supports_bf16() -> bool:
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return "avx512_bf16" in flags or "amx_bf16" in flags


def resolve_amp(cfg: TrainConfig, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """(autocast dtype or None, use GradScaler)."""
    if cfg.amp == "off":
        return None, False
    if cfg.amp == "auto":
        if device.type == "cuda":
            return torch.float16, True
        return (torch.bfloat16, False) if cpu_supports_bf16() else (None, False)
    if cfg.amp == "bf16":
        return torch.bfloat16, False
    if cfg.amp == "fp16":
        if device.type != "cuda":
            raise RuntimeError("fp16 autocast with GradScaler needs CUDA; use bf16 on CPU")
        return torch.float16, True
    raise ValueError(f"unknown amp mode {cfg.amp!r}")


def build_model(ds: Dataset, cfg: TrainConfig) -> MLP:
    torch.manual_seed(cfg.seed)
    model = MLP(ds.num_features, cfg.hidden1, cfg.hidden2, ds.num_classes)
    model = model.to(dtype=getattr(torch, cfg.dtype))  # cast BEFORE copying float64 weights in
    if cfg.init == "original":
        hp = {k: getattr(cfg, k) for k in ("hidden1", "hidden2", "lr", "epochs", "batch_size")}
        model.load_numpy_weights(numpy_ref.initial_weights(ds, hp, cfg.seed))
    return model


def make_loader(
    x: np.ndarray, y: np.ndarray, sampler: Sampler[int], cfg: TrainConfig, device: torch.device
) -> DataLoader:
    dt = getattr(torch, cfg.dtype)
    ds = TensorDataset(
        torch.tensor(np.array(x), dtype=dt), torch.tensor(np.array(y), dtype=torch.long)
    )
    pin = device.type == "cuda" if cfg.pin_memory == "auto" else cfg.pin_memory == "true"
    kw: dict[str, Any] = {
        "batch_size": cfg.batch_size,
        "sampler": sampler,
        "num_workers": cfg.num_workers,
        "pin_memory": pin,
        "drop_last": False,
    }
    if cfg.num_workers > 0:
        kw["persistent_workers"] = cfg.persistent_workers
        if cfg.prefetch_factor:
            kw["prefetch_factor"] = cfg.prefetch_factor
        g = torch.Generator()
        g.manual_seed(cfg.seed)
        kw["generator"] = g
    return DataLoader(ds, **kw)


def accumulation_groups(n_rows: int, batch_size: int, k: int) -> list[int]:
    """Rows in each optimizer step's accumulation group (last group may be short)."""
    sizes = [min(batch_size, n_rows - s) for s in range(0, n_rows, batch_size)]
    return [sum(sizes[i : i + k]) for i in range(0, len(sizes), k)]


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written checkpoint


def load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


@dataclass
class TrainResult:
    model: MLP
    config: TrainConfig
    device: str
    amp_dtype: str | None
    grad_scaler: bool
    epochs_run: list[int]
    epoch_times: list[float]
    epoch_losses: list[float]
    train_seconds: float
    resumed_from_epoch: int | None
    rows_per_epoch: int

    @property
    def samples_per_second(self) -> float:
        return (
            self.rows_per_epoch * len(self.epochs_run) / self.train_seconds
            if self.train_seconds
            else 0.0
        )


def train(
    ds: Dataset,
    cfg: TrainConfig,
    rank: int = 0,
    world_size: int = 1,
    wrap: Any = None,
) -> TrainResult:
    """Train on ds.train. `wrap` lets the DDP entry point wrap the model after construction."""
    device = resolve_device(cfg)
    amp_dtype, use_scaler = resolve_amp(cfg, device)
    x, y = ds.train.x, ds.train.y
    if cfg.train_n:
        x, y = x[: cfg.train_n], y[: cfg.train_n]
    n = len(y)
    perms = epoch_permutations(n, cfg.epochs, cfg.seed)
    sampler = OrderedSampler(perms, rank, world_size)
    loader = make_loader(x, y, sampler, cfg, device)

    model = build_model(ds, cfg).to(device)
    net: nn.Module = wrap(model) if wrap else model
    opt = torch.optim.SGD(net.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    start_epoch, step, resumed = 0, 0, None
    ckpt_path = Path(cfg.checkpoint_dir) / "last.pt" if cfg.checkpoint_dir else None
    if cfg.resume and ckpt_path and ckpt_path.exists():
        state = load_checkpoint(ckpt_path)
        if state["config_hash"] != cfg.hash():
            raise RuntimeError("checkpoint was written by a different training configuration")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, step, resumed = state["epoch"] + 1, state["global_step"], state["epoch"]

    local_rows = len(sampler)
    groups = accumulation_groups(local_rows, cfg.batch_size, cfg.grad_accum_steps)
    epochs_run, epoch_times, epoch_losses = [], [], []
    t_start = time.perf_counter()
    for epoch in range(start_epoch, cfg.epochs):
        sampler.set_epoch(epoch)
        net.train()
        t0 = time.perf_counter()
        total_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for micro, (xb, yb) in enumerate(loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            group_rows = groups[micro // cfg.grad_accum_steps]
            last_in_group = (micro + 1) % cfg.grad_accum_steps == 0 or micro + 1 == len(loader)
            ctx = (
                torch.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else torch.autocast(device_type=device.type, enabled=False)
            )
            no_sync = getattr(net, "no_sync", None)
            sync_ctx = no_sync() if (no_sync and not last_in_group) else _null()
            with sync_ctx:
                with ctx:
                    logits = net(xb)
                    # under autocast the loss is computed in float32; otherwise in the model's dtype
                    logits = logits.float() if amp_dtype is not None else logits
                    loss = loss_fn(logits, yb) / group_rows
                scaler.scale(loss).backward()
            total_loss += float(loss.detach()) * group_rows
            if last_in_group:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
        epoch_times.append(time.perf_counter() - t0)
        epoch_losses.append(total_loss / local_rows)
        epochs_run.append(epoch)
        if (
            ckpt_path
            and rank == 0
            and ((epoch + 1) % cfg.checkpoint_every == 0 or epoch + 1 == cfg.epochs)
        ):
            save_checkpoint(
                ckpt_path,
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "global_step": step,
                    "config_hash": cfg.hash(),
                },
            )
        if cfg.stop_after_epoch is not None and epoch >= cfg.stop_after_epoch:
            break
    return TrainResult(
        model=model,
        config=cfg,
        device=str(device),
        amp_dtype=str(amp_dtype).replace("torch.", "") if amp_dtype else None,
        grad_scaler=use_scaler,
        epochs_run=epochs_run,
        epoch_times=epoch_times,
        epoch_losses=epoch_losses,
        train_seconds=time.perf_counter() - t_start,
        resumed_from_epoch=resumed,
        rows_per_epoch=local_rows,
    )


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: object) -> None:
        return None


@torch.inference_mode()
def probabilities(model: nn.Module, x: np.ndarray, dtype: str = "float32") -> np.ndarray:
    model.eval()
    p = next(model.parameters())
    t = torch.tensor(np.array(x), dtype=getattr(torch, dtype), device=p.device)
    logits = model(t)
    if logits.dtype not in (torch.float32, torch.float64):
        logits = logits.float()
    return torch.softmax(logits, dim=1).cpu().numpy()


def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray, dtype: str = "float32") -> float:
    return float((probabilities(model, x, dtype).argmax(1) == np.asarray(y)).mean())
