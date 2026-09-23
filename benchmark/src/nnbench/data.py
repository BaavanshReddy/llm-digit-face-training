"""Shared data preparation for every framework.

All frameworks receive the SAME float32 arrays produced by the ORIGINAL project loader
(`code/data_loader.py`): each pixel is 0 (space) or 1 ('+' or '#'), flattened row-major.
Splits are the official train / validation / test files shipped with the dataset, so no
random split is involved. Each split is fingerprinted (SHA-256 of its bytes) so results can
be tied to the exact inputs.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
CODE_DIR = REPO / "code"

# Hyperparameters taken verbatim from the original NumPy scripts.
ORIGINAL_HPARAMS = {
    "digits": {"hidden1": 64, "hidden2": 32, "lr": 0.5, "epochs": 15, "batch_size": 16},
    "faces": {"hidden1": 32, "hidden2": 16, "lr": 0.5, "epochs": 25, "batch_size": 8},
}
NUM_CLASSES = {"digits": 10, "faces": 2}
IMAGE_SHAPE = {"digits": (28, 28), "faces": (70, 60)}


def original_module(name: str):
    """Import a module from the original `code/` folder without modifying it."""
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    return importlib.import_module(name)


@dataclass(frozen=True)
class Split:
    x: np.ndarray
    y: np.ndarray

    @property
    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.x).tobytes())
        h.update(np.ascontiguousarray(self.y.astype(np.int64)).tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class Dataset:
    name: str
    train: Split
    validation: Split
    test: Split

    @property
    def num_features(self) -> int:
        return int(self.train.x.shape[1])

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES[self.name]

    def fingerprint(self) -> dict[str, dict[str, object]]:
        return {
            s: {"rows": len(getattr(self, s).y), "sha256": getattr(self, s).sha256}
            for s in ("train", "validation", "test")
        }


def _files(name: str) -> tuple[Path, dict[str, tuple[str, str]]]:
    if name == "digits":
        return REPO / "digitdata", {
            "train": ("trainingimages", "traininglabels"),
            "validation": ("validationimages", "validationlabels"),
            "test": ("testimages", "testlabels"),
        }
    if name == "faces":
        return REPO / "facedata", {
            "train": ("facedatatrain", "facedatatrainlabels"),
            "validation": ("facedatavalidation", "facedatavalidationlabels"),
            "test": ("facedatatest", "facedatatestlabels"),
        }
    raise ValueError(f"unknown dataset {name!r}")


@lru_cache(maxsize=4)
def load(name: str, data_root: str | None = None) -> Dataset:
    loader = original_module("data_loader")
    folder, files = _files(name)
    if data_root:
        folder = Path(data_root) / folder.name
    rows, cols = IMAGE_SHAPE[name]
    splits = {}
    for split, (img, lab) in files.items():
        x = loader.read_images(str(folder / img), rows, cols).astype(np.float32)
        y = loader.read_labels(str(folder / lab)).astype(np.int64)
        if len(x) != len(y):
            raise ValueError(f"{name}/{split}: {len(x)} images but {len(y)} labels")
        x.setflags(write=False)
        y.setflags(write=False)
        splits[split] = Split(x, y)
    return Dataset(name, **splits)


def subset(split: Split, n: int | None) -> Split:
    """First n rows (deterministic) for smoke runs and tests."""
    if n is None or n >= len(split.y):
        return split
    return Split(split.x[:n], split.y[:n])


def epoch_permutations(n: int, epochs: int, seed: int) -> list[np.ndarray]:
    """The per-epoch shuffle order the ORIGINAL NumPy code draws after `np.random.seed(seed)`.

    The original `fit` calls `np.random.shuffle(order)` on a fresh `arange(n)` each epoch and then
    re-indexes the already-shuffled arrays, so epoch e sees the composition of all permutations
    drawn so far. This function reproduces exactly that sequence so every framework can be fed
    the identical batch order.
    """
    rs = np.random.RandomState(seed)
    current = np.arange(n)
    out = []
    for _ in range(epochs):
        order = np.arange(n)
        rs.shuffle(order)
        current = current[order]
        out.append(current.copy())
    return out
