"""PyTorch DistributedDataParallel entry point.

* backend "auto": NCCL on CUDA when at least `world_size` GPUs are visible, otherwise gloo on CPU.
* On a CPU-only host this runs a REAL multi-process DDP job (separate processes, gloo all-reduce
  over TCP loopback). That demonstrates the code path and gradient synchronization; it is not
  multi-GPU training and says nothing about GPU scaling.
* Each rank takes an interleaved shard of the same per-epoch order used by single-process
  training, and the per-rank batch is global_batch / world_size, so a DDP step is mathematically
  the same update as one single-process step on the global batch. The tests use this to check
  DDP against single-process training.

Run: python -m nnbench.ddp --dataset digits --world-size 2 --out results/ddp.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from nnbench import data
from nnbench.torch_train import TrainConfig, accuracy, train


def choose_backend(world_size: int, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= world_size
        and dist.is_nccl_available()
    ):
        return "nccl"
    return "gloo"


def _param_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.state_dict().values():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _worker(
    rank: int, world_size: int, backend: str, cfg_dict: dict[str, Any], out_dir: str
) -> None:
    torch.set_num_threads(1)  # one intra-op thread per process so ranks do not oversubscribe
    # File-based rendezvous in a private temp dir: no TCP port to race for on a shared host.
    dist.init_process_group(
        backend,
        init_method=f"file://{Path(out_dir) / 'rendezvous'}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = TrainConfig(**cfg_dict)
        if backend == "nccl":
            torch.cuda.set_device(rank)
            cfg.device = "cuda"
            wrap = lambda m: DDP(m, device_ids=[rank])  # noqa: E731
        else:
            cfg.device = "cpu"
            wrap = lambda m: DDP(m)  # noqa: E731
        ds = data.load(cfg.dataset)
        dist.barrier()
        t0 = time.perf_counter()
        res = train(ds, cfg, rank=rank, world_size=world_size, wrap=wrap)
        dist.barrier()
        wall = time.perf_counter() - t0
        digest = _param_digest(res.model)
        digests: list[str | None] = [None] * world_size
        dist.all_gather_object(digests, digest)
        record = {
            "rank": rank,
            "rows_per_epoch_this_rank": res.rows_per_epoch,
            "wall_seconds": wall,
            "epoch_times": res.epoch_times,
            "epoch_losses": res.epoch_losses,
            "param_sha256": digest,
            "all_ranks_identical": len(set(digests)) == 1,
        }
        if rank == 0:
            record["test_accuracy"] = accuracy(res.model.cpu(), ds.test.x, ds.test.y, cfg.dtype)
            torch.save(res.model.cpu().state_dict(), Path(out_dir) / "rank0_state.pt")
        (Path(out_dir) / f"rank{rank}.json").write_text(json.dumps(record))
        # Every rank waits here so no rank tears down gloo connections while another rank is
        # still using them (an early teardown can abort the peer process).
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run(
    cfg: TrainConfig, world_size: int = 2, backend: str = "auto", max_attempts: int = 2
) -> dict[str, Any]:
    backend = choose_backend(world_size, backend)
    if cfg.batch_size % world_size:
        raise ValueError("global batch size must divide evenly across ranks")
    per_rank = dataclasses.replace(
        cfg, batch_size=cfg.batch_size // world_size, checkpoint_dir=None
    )
    failures: list[str] = []
    for attempt in range(1, max_attempts + 1):
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.perf_counter()
            try:
                mp.spawn(
                    _worker,
                    args=(world_size, backend, dataclasses.asdict(per_rank), tmp),
                    nprocs=world_size,
                    join=True,
                )
            except mp.ProcessExitedException as exc:
                # A rank killed by a signal (observed rarely under pytest on a 2-vCPU host as a
                # native abort at process start-up) is relaunched from scratch; the failure is
                # recorded in the result, never hidden.
                failures.append(str(exc))
                if attempt == max_attempts:
                    raise
                continue
            wall = time.perf_counter() - t0
            ranks = [
                json.loads((Path(tmp) / f"rank{r}.json").read_text()) for r in range(world_size)
            ]
            state = torch.load(Path(tmp) / "rank0_state.pt", weights_only=True)
            break
    return {
        "backend": backend,
        "world_size": world_size,
        "device_type": "cuda" if backend == "nccl" else "cpu",
        "global_batch_size": cfg.batch_size,
        "per_rank_batch_size": per_rank.batch_size,
        "launcher_wall_seconds_incl_spawn": wall,
        "ranks": ranks,
        "all_ranks_identical": all(r["all_ranks_identical"] for r in ranks),
        "test_accuracy": ranks[0]["test_accuracy"],
        "launch_attempts": len(failures) + 1,
        "failed_attempts": failures,
        "state_dict": state,
    }


def compare_to_single_process(ddp_state: dict[str, torch.Tensor], single: torch.nn.Module) -> float:
    ref = single.state_dict()
    return max(float((ddp_state[k] - ref[k].cpu()).abs().max()) for k in ref)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="digits", choices=["digits", "faces"])
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--backend", default="auto", choices=["auto", "gloo", "nccl"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    hp = dict(data.ORIGINAL_HPARAMS[args.dataset])
    if args.epochs:
        hp["epochs"] = args.epochs
    cfg = TrainConfig.from_original(args.dataset, hp, dtype=args.dtype)
    res = run(cfg, args.world_size, args.backend)
    res.pop("state_dict")
    text = json.dumps(
        res, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)
    )
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
