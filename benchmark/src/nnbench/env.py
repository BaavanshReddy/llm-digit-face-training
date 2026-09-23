"""Environment capture and hardware detection.

Everything here is DETECTED at run time. Nothing is assumed: if no CUDA device is visible the
record says so, and GPU-only code paths are reported as implemented-but-not-executed.
"""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from nnbench.data import REPO

PACKAGES = ["numpy", "torch", "tensorflow-cpu", "tensorflow", "keras", "onnx", "onnxruntime"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def _cpu_flags() -> set[str]:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return set()
    for line in text.splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return set()


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mem_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 / 1024, 2)
    except OSError:
        pass
    return None


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain", "--", "benchmark/src", "code")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_source": bool(status) if status is not None else None,
    }


def hardware() -> dict[str, Any]:
    flags = _cpu_flags()
    hw: dict[str, Any] = {
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "memory_gb": _mem_gb(),
        "cpu_bf16_support": {
            "avx512_bf16": "avx512_bf16" in flags,
            "amx_bf16": "amx_bf16" in flags,
        },
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_devices": [],
        "nccl_available": False,
        "tf_gpus": [],
    }
    try:
        import torch

        hw["cuda_available"] = bool(torch.cuda.is_available())
        hw["cuda_device_count"] = int(torch.cuda.device_count()) if hw["cuda_available"] else 0
        hw["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(hw["cuda_device_count"])]
        hw["torch_cuda_build"] = torch.version.cuda
        hw["nccl_available"] = bool(
            torch.distributed.is_available() and torch.distributed.is_nccl_available()
        )
        hw["gloo_available"] = bool(
            torch.distributed.is_available() and torch.distributed.is_gloo_available()
        )
        hw["torch_num_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return hw


def packages() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def capture() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware": hardware(),
        "packages": packages(),
        "git": git_info(),
        "env": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")
        },
        "container": Path("/.dockerenv").exists() or Path("/run/.containerenv").exists(),
    }
