"""Write machine-readable results (JSON + CSV), comparison plots, and a Markdown summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _label(r: dict[str, Any]) -> str:
    return f"{r['framework']}\n{r['variant']}".replace("_", " ")


def plots(results: dict[str, Any], summary: list[dict[str, Any]], out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    datasets = list(results["hyperparameters"])
    # accuracy and training time
    for metric, fname, ylabel in (
        ("test_accuracy", "training_accuracy.png", "Test accuracy (mean +/- std over seeds)"),
        ("train_seconds", "training_time.png", "Training wall time, s (mean +/- std)"),
    ):
        fig, axes = plt.subplots(
            1, len(datasets), figsize=(6.5 * len(datasets), 4.2), squeeze=False
        )
        for ax, d in zip(axes[0], datasets, strict=True):
            rows = [r for r in summary if r["dataset"] == d]
            x = np.arange(len(rows))
            ax.bar(
                x,
                [r[f"{metric}_mean"] for r in rows],
                yerr=[r[f"{metric}_std"] for r in rows],
                capsize=3,
                color="#3b6ea5",
            )
            ax.set_xticks(x, [_label(r) for r in rows], fontsize=7, rotation=30, ha="right")
            ax.set_title(f"{d}", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=8)
            if metric == "test_accuracy":
                lo = min(r["test_accuracy_mean"] for r in rows)
                ax.set_ylim(max(0, lo - 0.05), 1.0)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=120)
        plt.close(fig)
        made.append(fname)
    inf = results["inference"]
    # single-record latency
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 3.8), squeeze=False)
    for ax, d in zip(axes[0], datasets, strict=True):
        rows = [r for r in inf["single_record"] if r["dataset"] == d]
        x = np.arange(len(rows))
        ax.bar(x - 0.2, [r["p50_us"] for r in rows], 0.4, label="p50")
        ax.bar(x + 0.2, [r["p95_us"] for r in rows], 0.4, label="p95")
        ax.set_xticks(x, [r["backend"].replace("_", "\n") for r in rows], fontsize=8)
        ax.set_ylabel("Single-record latency (microseconds)")
        ax.set_title(d)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "inference_single_latency.png", dpi=120)
    plt.close(fig)
    made.append("inference_single_latency.png")
    for key, xkey, ykey, fname, xlabel, ylabel in (
        (
            "batch",
            "batch_size",
            "rows_per_second",
            "inference_batch_throughput.png",
            "Batch size",
            "Rows per second",
        ),
        (
            "concurrent",
            "threads",
            "requests_per_second",
            "inference_concurrency.png",
            "Client threads",
            "Single-record requests per second",
        ),
    ):
        fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 3.8), squeeze=False)
        for ax, d in zip(axes[0], datasets, strict=True):
            for b in sorted({r["backend"] for r in inf[key]}):
                rows = sorted(
                    (r for r in inf[key] if r["dataset"] == d and r["backend"] == b),
                    key=lambda r: r[xkey],
                )
                ax.plot([r[xkey] for r in rows], [r[ykey] for r in rows], marker="o", label=b)
            ax.set_xscale("log", base=2 if key == "concurrent" else 10)
            ax.set_yscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(d)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=120)
        plt.close(fig)
        made.append(fname)
    return made


def markdown(results: dict[str, Any], summary: list[dict[str, Any]]) -> str:
    env = results["environment"]
    hw = env["hardware"]
    lines = [
        f"# Benchmark results ({results['profile']} profile)",
        "",
        f"Generated {results['finished_at']} by `nnbench run --profile {results['profile']}` in {results['total_seconds']:.0f} s.",
        f"Commit `{env['git']['commit']}` (branch `{env['git']['branch']}`, source dirty: {env['git']['dirty_source']}).",
        "",
        "## Hardware (detected)",
        "",
        f"- CPU: {hw['cpu_model']}, {hw['logical_cpus']} logical CPUs, {hw['memory_gb']} GB RAM",
        f"- CPU bf16 support: AVX512_BF16={hw['cpu_bf16_support']['avx512_bf16']}, AMX_BF16={hw['cpu_bf16_support']['amx_bf16']}",
        f"- CUDA available: {hw['cuda_available']} (devices: {hw['cuda_device_count']}); NCCL available in this torch build: {hw['nccl_available']}",
        f"- Container: {env['container']}; Python {env['python']}; "
        + ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v),
        "",
        "All numbers below were measured on this hardware in this run. No GPU numbers exist because no GPU was present.",
        "",
        "## Execution status",
        "",
        "| Capability | Implemented | Executed here | Note |",
        "|---|---|---|---|",
    ]
    for s in results["execution_status"]:
        lines.append(
            f"| {s['capability']} | {'yes' if s['implemented'] else 'no'} | {'yes' if s['executed'] else '**no**'} | {s.get('note') or ''} |"
        )
    lines += [
        "",
        "## Training (official train split; accuracy on the official test split)",
        "",
        "| Dataset | Framework | Variant | Runs | Test accuracy | Train time (s) | Samples/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            f"| {r['dataset']} | {r['framework']} | {r['variant']} | {r['runs']} | "
            f"{r['test_accuracy_mean']:.4f} +/- {r['test_accuracy_std']:.4f} | {r['train_seconds_mean']:.2f} +/- {r['train_seconds_std']:.2f} | {r['samples_per_second_mean']:,.0f} |"
        )
    p = results["parity"]
    ck = results["checkpoint_recovery"]
    dd = results["ddp"]
    mi = results["mirrored"]
    lines += [
        "",
        "## Exactness checks (float64, identical data, initial weights, and batch order)",
        "",
        f"- NumPy (manual backprop) vs PyTorch (autograd): max weight difference {p['numpy_vs_pytorch']:.2e}",
        f"- NumPy vs Keras: {p['numpy_vs_keras']:.2e}",
        f"- Gradient accumulation (8 x 2) vs batch 16: {p['grad_accum_8x2_vs_batch16']:.2e}",
        f"- DataLoader with 2 workers vs in-process loading: {p['dataloader_workers2_vs_workers0']:.2e}",
        f"- DDP ({dd['exactness_float64']['backend']}, {dd['run']['world_size']} processes) vs single process: {dd['exactness_float64']['max_abs_diff_vs_single_process']:.2e}",
        f"- MirroredStrategy ({mi['exactness_float64']['num_replicas_in_sync']} replicas on {mi['exactness_float64']['device_kind']}) vs single device: {mi['exactness_float64']['max_abs_weight_diff_vs_single_device']:.2e}",
        "",
        "## Checkpoint recovery",
        "",
        f"Training was interrupted after epoch {ck['interrupted_after_epoch']} of {ck['epochs_total']} and resumed from the checkpoint "
        f"({ck['checkpoint_bytes']:,} bytes). Final weights vs an uninterrupted run: max difference {ck['max_abs_diff_vs_uninterrupted']:.1e}, "
        f"bitwise identical: {ck['bitwise_identical']}.",
        "",
        "## Distributed runs (CPU only)",
        "",
        f"- PyTorch DDP, backend {dd['run']['backend']}, {dd['run']['world_size']} processes: test accuracy {dd['run']['test_accuracy']:.4f}; "
        f"per-rank training time {', '.join(f'{s:.1f}' for s in dd['run']['rank_train_seconds'])} s vs single process {dd['run']['single_process_train_seconds']:.1f} s. {dd['run']['note']}. "
        f"Launch attempts: {dd['run']['launch_attempts']} (timed run), {dd['exactness_float64']['launch_attempts']} (exactness run).",
        f"- TF MirroredStrategy, {mi['run']['num_replicas_in_sync']} replicas on {mi['run']['device_kind']}: test accuracy {mi['run']['mirrored_test_accuracy']:.4f}; "
        f"{mi['run']['mirrored_train_seconds']:.1f} s vs single device {mi['run']['single_device_train_seconds']:.1f} s. {mi['run']['note']}.",
        "",
        "Both distributed runs are slower than single-process training here: the model is tiny, the host has "
        f"{hw['logical_cpus']} logical CPUs, and every step pays inter-process or cross-replica synchronization.",
        "",
        "## ONNX",
        "",
    ]
    for d, o in results["onnx"].items():
        pt = o["parity_test_split"]
        lines.append(
            f"- {d}: opset {o['opset']}, {o['bytes']:,} bytes; PyTorch vs ONNX Runtime on {pt['rows']} test rows: max probability difference {pt['max_abs_prob_diff']:.2e}, argmax agreement {pt['argmax_agreement']:.1%}"
        )
    lines += [
        "",
        "## Inference",
        "",
        "Single-record latency (microseconds):",
        "",
        "| Dataset | Backend | p50 | p95 | p99 |",
        "|---|---|---|---|---|",
    ]
    for r in results["inference"]["single_record"]:
        lines.append(
            f"| {r['dataset']} | {r['backend']} | {r['p50_us']:.0f} | {r['p95_us']:.0f} | {r['p99_us']:.0f} |"
        )
    lines += [
        "",
        "Batch throughput (rows per second):",
        "",
        "| Dataset | Backend | "
        + " | ".join(f"batch={b}" for b in results["profile_settings"]["batch_sizes"])
        + " |",
        "|---|---|" + "---|" * len(results["profile_settings"]["batch_sizes"]),
    ]
    for d in results["hyperparameters"]:
        for b in sorted({r["backend"] for r in results["inference"]["batch"]}):
            vals = {
                r["batch_size"]: r["rows_per_second"]
                for r in results["inference"]["batch"]
                if r["dataset"] == d and r["backend"] == b
            }
            lines.append(
                f"| {d} | {b} | "
                + " | ".join(
                    f"{vals.get(s, float('nan')):,.0f}"
                    for s in results["profile_settings"]["batch_sizes"]
                )
                + " |"
            )
    lines += [
        "",
        "Concurrent single-record requests (requests per second, threads in one process):",
        "",
        "| Dataset | Backend | "
        + " | ".join(f"threads={t}" for t in results["profile_settings"]["concurrency"])
        + " |",
        "|---|---|" + "---|" * len(results["profile_settings"]["concurrency"]),
    ]
    for d in results["hyperparameters"]:
        for b in sorted({r["backend"] for r in results["inference"]["concurrent"]}):
            vals = {
                r["threads"]: r["requests_per_second"]
                for r in results["inference"]["concurrent"]
                if r["dataset"] == d and r["backend"] == b
            }
            lines.append(
                f"| {d} | {b} | "
                + " | ".join(
                    f"{vals.get(t, float('nan')):,.0f}"
                    for t in results["profile_settings"]["concurrency"]
                )
                + " |"
            )
    lines += [
        "",
        "Machine-readable files: `results.json`, `training_runs.csv`, `training_summary.csv`, `inference_*.csv`. Plots: `plots/`.",
        "",
    ]
    return "\n".join(lines)


def write(results: dict[str, Any], out: Path) -> None:
    from nnbench.bench import summarize_training

    summary = summarize_training(results["training"])
    results["training_summary"] = summary
    results["plots"] = plots(results, summary, out / "plots")
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    _csv(out / "training_runs.csv", results["training"])
    _csv(out / "training_summary.csv", summary)
    for k, v in results["inference"].items():
        _csv(out / f"inference_{k}.csv", v)
    _csv(out / "execution_status.csv", results["execution_status"])
    (out / "SUMMARY.md").write_text(markdown(results, summary))
