"""Benchmark orchestrator: training comparison, exactness checks, checkpoint recovery, DDP,
MirroredStrategy, ONNX, and single-record / batch / concurrent inference.

Every number written by this module is measured in the current run on the detected hardware.
GPU-only paths are listed in `execution_status` as implemented but not executed when no GPU is
visible; nothing is extrapolated.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from nnbench import data, env, numpy_ref

PROFILES: dict[str, dict[str, Any]] = {
    "full": {
        "datasets": ["digits", "faces"],
        "seeds": [0, 1, 2],
        "train_n": None,
        "epochs": None,  # None = original epochs (15 digits, 25 faces)
        "parity_rows": 1000,
        "parity_epochs": 2,
        "single_iters": 1000,
        "batch_sizes": [1, 16, 128, 1000],
        "batch_min_seconds": 0.5,
        "concurrency": [1, 2, 4, 8],
        "concurrent_requests": 2000,
        "ddp_world_size": 2,
        "mirrored_replicas": 2,
    },
    "smoke": {
        "datasets": ["digits", "faces"],
        "seeds": [0],
        "train_n": 300,
        "epochs": 2,
        "parity_rows": 300,
        "parity_epochs": 1,
        "single_iters": 50,
        "batch_sizes": [1, 64],
        "batch_min_seconds": 0.05,
        "concurrency": [1, 2],
        "concurrent_requests": 100,
        "ddp_world_size": 2,
        "mirrored_replicas": 2,
    },
}


def _hp(dataset: str, prof: dict[str, Any]) -> dict[str, Any]:
    hp = dict(data.ORIGINAL_HPARAMS[dataset])
    if prof["epochs"]:
        hp["epochs"] = prof["epochs"]
    return hp


def _quiet_tf() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


# ----------------------------------------------------------------------------- training
def training(
    prof: dict[str, Any], log: Callable[[str], None]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    from nnbench import keras_model
    from nnbench import torch_train as tt

    cuda = torch.cuda.is_available()
    bf16 = tt.cpu_supports_bf16() or cuda
    rows: list[dict[str, Any]] = []
    keep: dict[str, Any] = {}
    for name in prof["datasets"]:
        ds = data.load(name)
        hp = _hp(name, prof)
        n = prof["train_n"]
        x, y = (ds.train.x[:n], ds.train.y[:n]) if n else (ds.train.x, ds.train.y)
        for seed in prof["seeds"]:

            def record(
                framework: str,
                variant: str,
                seconds: float,
                val: float,
                test: float,
                _name: str = name,
                _seed: int = seed,
                _rows: int = len(y),
                _epochs: int = hp["epochs"],
                **extra: Any,
            ) -> None:
                rows.append(
                    {
                        "dataset": _name,
                        "framework": framework,
                        "variant": variant,
                        "seed": _seed,
                        "train_rows": _rows,
                        "epochs": _epochs,
                        "train_seconds": seconds,
                        "samples_per_second": _rows * _epochs / seconds,
                        "val_accuracy": val,
                        "test_accuracy": test,
                        **extra,
                    }
                )
                log(f"  {_name} seed={_seed} {framework}/{variant}: test={test:.4f} {seconds:.2f}s")

            net, secs = numpy_ref.train(ds, hp, seed, x, y)
            record(
                "numpy",
                "original_from_scratch",
                secs,
                net.score(ds.validation.x, ds.validation.y),
                net.score(ds.test.x, ds.test.y),
                batch_size=hp["batch_size"],
                device="cpu",
                dtype="float64",
            )
            if seed == 0:
                keep[f"numpy_{name}"] = net

            variants: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
                ("fp32", {}, {}),
                (
                    "fp32_grad_accum_x2",
                    {"batch_size": hp["batch_size"] // 2},
                    {"grad_accum_steps": 2},
                ),
                (
                    "fp32_dataloader_workers2",
                    {},
                    {"num_workers": 2, "persistent_workers": True, "prefetch_factor": 4},
                ),
            ]
            if bf16:
                variants.append(
                    (
                        "bf16_autocast" if not cuda else "fp16_autocast_gradscaler",
                        {},
                        {"amp": "auto"},
                    )
                )
            for variant, hp_over, cfg_over in variants:
                h = {**hp, **hp_over}
                cfg = tt.TrainConfig.from_original(name, h, seed=seed, train_n=n, **cfg_over)
                res = tt.train(ds, cfg)
                record(
                    "pytorch",
                    variant,
                    res.train_seconds,
                    tt.accuracy(res.model, ds.validation.x, ds.validation.y),
                    tt.accuracy(res.model, ds.test.x, ds.test.y),
                    batch_size=h["batch_size"],
                    grad_accum_steps=cfg.grad_accum_steps,
                    effective_batch_size=h["batch_size"] * cfg.grad_accum_steps,
                    amp_dtype=res.amp_dtype,
                    grad_scaler=res.grad_scaler,
                    device=res.device,
                    num_workers=cfg.num_workers,
                    dtype=cfg.dtype,
                )
                if seed == 0 and variant == "fp32":
                    keep[f"torch_{name}"] = res.model

            _quiet_tf()
            km, secs = keras_model.train(ds, hp, seed, "float32", train_n=n)
            record(
                "keras",
                "fp32",
                secs,
                keras_model.accuracy(km, ds.validation.x, ds.validation.y),
                keras_model.accuracy(km, ds.test.x, ds.test.y),
                batch_size=hp["batch_size"],
                device="cpu",
                dtype="float32",
            )
            if seed == 0:
                keep[f"keras_{name}"] = km
    return rows, keep


# ----------------------------------------------------------------------------- exactness
def parity(prof: dict[str, Any]) -> dict[str, Any]:
    """float64 runs on the same data, init, and batch order must agree to rounding error."""
    import torch

    from nnbench import keras_model
    from nnbench import torch_train as tt

    ds = data.load("digits")
    hp = dict(data.ORIGINAL_HPARAMS["digits"], epochs=prof["parity_epochs"])
    n = prof["parity_rows"]
    ref, _ = numpy_ref.train(ds, hp, 0, ds.train.x[:n], ds.train.y[:n])
    ref_w = {k: getattr(ref, k) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}

    def torch_w(model: torch.nn.Module) -> dict[str, np.ndarray]:
        return {
            **{
                f"W{i}": getattr(model, f"layer{i}").weight.detach().cpu().numpy().T
                for i in (1, 2, 3)
            },
            **{f"b{i}": getattr(model, f"layer{i}").bias.detach().cpu().numpy() for i in (1, 2, 3)},
        }

    def maxdiff(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
        return max(float(np.abs(a[k] - b[k]).max()) for k in a)

    base = tt.TrainConfig.from_original("digits", hp, dtype="float64", train_n=n, device="cpu")
    t_plain = tt.train(ds, base)
    t_accum = tt.train(ds, dataclasses.replace(base, batch_size=8, grad_accum_steps=2))
    t_workers = tt.train(
        ds, dataclasses.replace(base, num_workers=2, persistent_workers=True, prefetch_factor=4)
    )
    _quiet_tf()
    k64, _ = keras_model.train(ds, hp, 0, "float64", train_n=n)
    k_w = keras_model.weights(k64)
    import keras

    keras.backend.set_floatx("float32")
    return {
        "description": "max |weight difference| after identical float64 training runs "
        "(same data, initial weights, and batch order)",
        "rows": n,
        "epochs": hp["epochs"],
        "numpy_vs_pytorch": maxdiff(ref_w, torch_w(t_plain.model)),
        "numpy_vs_keras": maxdiff(ref_w, k_w),
        "grad_accum_8x2_vs_batch16": maxdiff(torch_w(t_plain.model), torch_w(t_accum.model)),
        "dataloader_workers2_vs_workers0": maxdiff(
            torch_w(t_plain.model), torch_w(t_workers.model)
        ),
        "tolerance": 1e-9,
    }


def checkpoint_recovery(prof: dict[str, Any]) -> dict[str, Any]:
    import torch

    from nnbench import torch_train as tt

    ds = data.load("digits")
    hp = _hp("digits", prof)
    epochs = hp["epochs"]
    with tempfile.TemporaryDirectory() as tmp:
        straight = tt.train(ds, tt.TrainConfig.from_original("digits", hp, train_n=prof["train_n"]))
        ck = Path(tmp) / "ck"
        stop = max(0, epochs // 2 - 1)
        cfg = tt.TrainConfig.from_original(
            "digits", hp, train_n=prof["train_n"], checkpoint_dir=str(ck)
        )
        first = tt.train(ds, dataclasses.replace(cfg, stop_after_epoch=stop))
        state = tt.load_checkpoint(ck / "last.pt")
        t0 = time.perf_counter()
        resumed = tt.train(ds, dataclasses.replace(cfg, resume=True))
        a, b = straight.model.state_dict(), resumed.model.state_dict()
        return {
            "epochs_total": epochs,
            "interrupted_after_epoch": stop,
            "checkpoint_epoch": state["epoch"],
            "checkpoint_bytes": (ck / "last.pt").stat().st_size,
            "resumed_from_epoch": resumed.resumed_from_epoch,
            "epochs_run_before_interrupt": first.epochs_run,
            "epochs_run_after_resume": resumed.epochs_run,
            "resume_seconds": time.perf_counter() - t0,
            "max_abs_diff_vs_uninterrupted": max(float((a[k] - b[k]).abs().max()) for k in a),
            "bitwise_identical": all(torch.equal(a[k], b[k]) for k in a),
        }


def ddp(prof: dict[str, Any]) -> dict[str, Any]:
    from nnbench import ddp as ddp_mod
    from nnbench import torch_train as tt

    ds = data.load("digits")
    hp = _hp("digits", prof)
    out: dict[str, Any] = {}
    # exactness: float64, small slice
    hp_small = dict(hp, epochs=prof["parity_epochs"])
    cfg64 = tt.TrainConfig.from_original(
        "digits", hp_small, dtype="float64", train_n=prof["parity_rows"], device="cpu"
    )
    r64 = ddp_mod.run(cfg64, prof["ddp_world_size"], "auto")
    single64 = tt.train(ds, cfg64)
    out["exactness_float64"] = {
        "rows": prof["parity_rows"],
        "epochs": hp_small["epochs"],
        "backend": r64["backend"],
        "max_abs_diff_vs_single_process": ddp_mod.compare_to_single_process(
            r64.pop("state_dict"), single64.model
        ),
        "all_ranks_identical": r64["all_ranks_identical"],
        "launch_attempts": r64["launch_attempts"],
    }
    # full-size float32 run for timing and accuracy
    cfg = tt.TrainConfig.from_original("digits", hp, train_n=prof["train_n"])
    r = ddp_mod.run(cfg, prof["ddp_world_size"], "auto")
    r.pop("state_dict")
    single = tt.train(ds, dataclasses.replace(cfg, device="cpu"))
    r["single_process_train_seconds"] = single.train_seconds
    r["single_process_test_accuracy"] = tt.accuracy(single.model, ds.test.x, ds.test.y)
    r["rank_train_seconds"] = [x["wall_seconds"] for x in r["ranks"]]
    for x in r["ranks"]:
        x.pop("epoch_times", None)
    r["note"] = (
        "Separate processes with gloo all-reduce on one CPU host: validates DDP code and gradient "
        "sync; not multi-GPU training"
        if r["backend"] == "gloo"
        else "NCCL on CUDA devices"
    )
    out["run"] = r
    return out


def mirrored(prof: dict[str, Any]) -> dict[str, Any]:
    """Runs in a subprocess because logical devices must be configured before TF starts."""
    args = [
        sys.executable,
        "-m",
        "nnbench.mirrored",
        "--dataset",
        "digits",
        "--replicas",
        str(prof["mirrored_replicas"]),
    ]
    out = {}
    for label, extra in (
        (
            "exactness_float64",
            [
                "--floatx",
                "float64",
                "--epochs",
                str(prof["parity_epochs"]),
                "--train-n",
                str(prof["parity_rows"]),
            ],
        ),
        (
            "run",
            ["--floatx", "float32"]
            + (["--epochs", str(prof["epochs"])] if prof["epochs"] else [])
            + (["--train-n", str(prof["train_n"])] if prof["train_n"] else []),
        ),
    ):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
            path = fh.name
        subprocess.run(
            [*args, *extra, "--out", path],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2"},
        )
        out[label] = json.loads(Path(path).read_text())
        Path(path).unlink()
    return out


# ----------------------------------------------------------------------------- inference
def _latency_stats(samples_s: list[float]) -> dict[str, float]:
    a = np.asarray(samples_s) * 1e6
    return {
        "p50_us": float(np.percentile(a, 50)),
        "p95_us": float(np.percentile(a, 95)),
        "p99_us": float(np.percentile(a, 99)),
        "mean_us": float(a.mean()),
    }


def inference_backends(
    keep: dict[str, Any], name: str, onnx_path: Path
) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    import tensorflow as tf
    import torch

    from nnbench import onnx_io

    tmodel = keep[f"torch_{name}"].float().cpu().eval()
    net = keep[f"numpy_{name}"]
    km = keep[f"keras_{name}"]
    sess = onnx_io.session(onnx_path)
    nf = data.load(name).num_features
    kfn = tf.function(
        lambda t: tf.nn.softmax(km(t, training=False)),
        input_signature=[tf.TensorSpec([None, nf], tf.float32)],
    )

    def torch_fn(x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return torch.softmax(tmodel(torch.from_numpy(x)), dim=1).numpy()

    return {
        "numpy_original": lambda x: net.forward(x)[2],
        "pytorch_eager": torch_fn,
        "onnxruntime": lambda x: onnx_io.probabilities(sess, x),
        "keras_tf_function": lambda x: kfn(tf.constant(x)).numpy(),
    }


def inference(
    prof: dict[str, Any],
    keep: dict[str, Any],
    onnx_paths: dict[str, Path],
    log: Callable[[str], None],
) -> dict[str, list[dict[str, Any]]]:
    single, batch, conc = [], [], []
    for name in prof["datasets"]:
        ds = data.load(name)
        x_all = np.array(ds.test.x, dtype=np.float32)  # writable copy
        for backend, fn in inference_backends(keep, name, onnx_paths[name]).items():
            for i in range(30):  # warm-up (also triggers tf.function tracing)
                fn(x_all[i : i + 1])
            fn(x_all[:16])
            lat = []
            for i in range(prof["single_iters"]):
                row = x_all[i % len(x_all)][None, :]
                t0 = time.perf_counter()
                fn(row)
                lat.append(time.perf_counter() - t0)
            single.append(
                {"dataset": name, "backend": backend, "iterations": len(lat), **_latency_stats(lat)}
            )
            for bs in prof["batch_sizes"]:
                xb = np.ascontiguousarray(np.resize(x_all, (bs, x_all.shape[1])))
                fn(xb)
                calls, t0 = 0, time.perf_counter()
                while True:
                    fn(xb)
                    calls += 1
                    el = time.perf_counter() - t0
                    if el >= prof["batch_min_seconds"] and calls >= 3:
                        break
                batch.append(
                    {
                        "dataset": name,
                        "backend": backend,
                        "batch_size": bs,
                        "calls": calls,
                        "rows_per_second": bs * calls / el,
                        "ms_per_call": el / calls * 1e3,
                    }
                )
            for workers in prof["concurrency"]:
                lat2: list[float] = []

                def one(
                    i: int, _fn: Callable = fn, _lat: list[float] = lat2, _x: np.ndarray = x_all
                ) -> None:
                    t0 = time.perf_counter()
                    _fn(_x[i % len(_x)][None, :])
                    _lat.append(time.perf_counter() - t0)

                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    list(ex.map(one, range(prof["concurrent_requests"])))
                wall = time.perf_counter() - t0
                conc.append(
                    {
                        "dataset": name,
                        "backend": backend,
                        "threads": workers,
                        "requests": prof["concurrent_requests"],
                        "requests_per_second": prof["concurrent_requests"] / wall,
                        **_latency_stats(lat2),
                    }
                )
            log(f"  inference {name}/{backend}: single p50 {single[-1]['p50_us']:.0f} us")
    return {"single_record": single, "batch": batch, "concurrent": conc}


# ----------------------------------------------------------------------------- status
def execution_status(hw: dict[str, Any], results: dict[str, Any]) -> list[dict[str, Any]]:
    cuda = hw["cuda_available"]
    ngpu = hw["cuda_device_count"]
    backend = results["ddp"]["run"]["backend"]
    bf16 = hw["cpu_bf16_support"]["avx512_bf16"] or hw["cpu_bf16_support"]["amx_bf16"]
    no_gpu = "no CUDA device detected on this host"
    return [
        {
            "capability": "NumPy from-scratch network (original code, unmodified)",
            "implemented": True,
            "executed": True,
            "where": "code/neural_net_*.py via nnbench.numpy_ref",
        },
        {
            "capability": "PyTorch mini-batch training, configurable DataLoader",
            "implemented": True,
            "executed": True,
            "where": "nnbench.torch_train",
        },
        {
            "capability": "Keras training",
            "implemented": True,
            "executed": True,
            "where": "nnbench.keras_model",
        },
        {
            "capability": "Gradient accumulation",
            "implemented": True,
            "executed": True,
            "where": "nnbench.torch_train (parity.grad_accum_8x2_vs_batch16)",
        },
        {
            "capability": "Checkpoint save and resume",
            "implemented": True,
            "executed": True,
            "where": "nnbench.torch_train (checkpoint_recovery)",
        },
        {
            "capability": "CPU bfloat16 autocast",
            "implemented": True,
            "executed": bool(bf16),
            "where": "nnbench.torch_train.resolve_amp",
            "note": "CPU reports AVX512_BF16/AMX_BF16" if bf16 else "CPU lacks bf16 support",
        },
        {
            "capability": "CUDA float16 autocast + GradScaler",
            "implemented": True,
            "executed": bool(cuda),
            "where": "nnbench.torch_train.resolve_amp",
            "note": None if cuda else no_gpu,
        },
        {
            "capability": "DDP, gloo backend, 2 CPU processes",
            "implemented": True,
            "executed": backend == "gloo",
            "where": "nnbench.ddp",
        },
        {
            "capability": "DDP, NCCL backend, multi-GPU",
            "implemented": True,
            "executed": backend == "nccl",
            "where": "nnbench.ddp.choose_backend",
            "note": None
            if backend == "nccl"
            else (no_gpu if not cuda else f"{ngpu} GPU(s) visible"),
        },
        {
            "capability": "TF MirroredStrategy (logical CPU devices)",
            "implemented": True,
            "executed": results["mirrored"]["run"]["device_kind"] == "logical-cpu",
            "where": "nnbench.mirrored",
        },
        {
            "capability": "TF MirroredStrategy on multiple GPUs",
            "implemented": True,
            "executed": results["mirrored"]["run"]["device_kind"] == "gpu",
            "where": "nnbench.mirrored.configure_devices",
            "note": None if results["mirrored"]["run"]["device_kind"] == "gpu" else no_gpu,
        },
        {
            "capability": "ONNX export + ONNX Runtime inference + parity",
            "implemented": True,
            "executed": True,
            "where": "nnbench.onnx_io",
        },
        {
            "capability": "Single-record, batch, and concurrent inference benchmarks",
            "implemented": True,
            "executed": True,
            "where": "nnbench.bench.inference",
        },
    ]


# ----------------------------------------------------------------------------- driver
def run(profile: str, out_dir: Path, log: Callable[[str], None] = print) -> dict[str, Any]:
    from nnbench import onnx_io, report

    prof = PROFILES[profile]
    out_dir.mkdir(parents=True, exist_ok=True)
    env.seed_everything(0)
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    environment = env.capture()
    log(
        f"profile={profile} cpus={environment['hardware']['logical_cpus']} cuda={environment['hardware']['cuda_available']}"
    )

    t0 = time.perf_counter()
    log("training comparison ...")
    train_rows, keep = training(prof, log)
    log("exactness checks ...")
    par = parity(prof)
    log("checkpoint recovery ...")
    ck = checkpoint_recovery(prof)
    log("DDP ...")
    dd = ddp(prof)
    log("MirroredStrategy ...")
    mi = mirrored(prof)
    log("ONNX ...")
    onnx_res, onnx_paths = {}, {}
    ds_x = {n: data.load(n) for n in prof["datasets"]}
    for name in prof["datasets"]:
        path = out_dir / "models" / f"{name}_mlp.onnx"
        meta = onnx_io.export(keep[f"torch_{name}"], ds_x[name].num_features, path)
        sess = onnx_io.session(path)
        onnx_res[name] = {
            **meta,
            "path": str(path.relative_to(out_dir)),
            "parity_test_split": onnx_io.parity(keep[f"torch_{name}"], sess, ds_x[name].test.x),
        }
        onnx_paths[name] = path
    log("inference ...")
    inf = inference(prof, keep, onnx_paths, log)

    results: dict[str, Any] = {
        "schema_version": 1,
        "profile": profile,
        "started_at": started,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "total_seconds": time.perf_counter() - t0,
        "environment": environment,
        "data": {
            n: {**d.fingerprint(), "num_features": d.num_features, "num_classes": d.num_classes}
            for n, d in ds_x.items()
        },
        "hyperparameters": {n: _hp(n, prof) for n in prof["datasets"]},
        "profile_settings": prof,
        "training": train_rows,
        "parity": par,
        "checkpoint_recovery": ck,
        "ddp": dd,
        "mirrored": mi,
        "onnx": onnx_res,
        "inference": inf,
    }
    results["execution_status"] = execution_status(environment["hardware"], results)
    report.write(results, out_dir)
    log(f"done in {results['total_seconds']:.0f}s -> {out_dir}")
    return results


def summarize_training(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["framework"], r["variant"]), []).append(r)
    out = []
    for (d, f, v), rs in groups.items():
        acc = [r["test_accuracy"] for r in rs]
        secs = [r["train_seconds"] for r in rs]
        out.append(
            {
                "dataset": d,
                "framework": f,
                "variant": v,
                "runs": len(rs),
                "test_accuracy_mean": statistics.fmean(acc),
                "test_accuracy_std": statistics.pstdev(acc) if len(acc) > 1 else 0.0,
                "train_seconds_mean": statistics.fmean(secs),
                "train_seconds_std": statistics.pstdev(secs) if len(secs) > 1 else 0.0,
                "samples_per_second_mean": statistics.fmean(r["samples_per_second"] for r in rs),
            }
        )
    return out
