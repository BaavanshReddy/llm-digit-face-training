"""The ORIGINAL from-scratch NumPy network, used unmodified as the reference implementation."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from nnbench.data import Dataset, original_module


def original_class(dataset: str):
    mod = original_module("neural_net_digits" if dataset == "digits" else "neural_net_faces")
    return mod.NeuralNet


def build(ds: Dataset, hp: dict[str, Any], seed: int):
    cls = original_class(ds.name)
    return cls(
        num_features=ds.num_features,
        hidden1=hp["hidden1"],
        hidden2=hp["hidden2"],
        lr=hp["lr"],
        epochs=hp["epochs"],
        batch_size=hp["batch_size"],
        seed=seed,
    )


def initial_weights(ds: Dataset, hp: dict[str, Any], seed: int) -> dict[str, np.ndarray]:
    """Exactly the weights the original class draws at construction (RandomState(seed))."""
    net = build(ds, hp, seed)
    return {k: getattr(net, k).copy() for k in ("W1", "b1", "W2", "b2", "W3", "b3")}


def train(ds: Dataset, hp: dict[str, Any], seed: int, x=None, y=None) -> tuple[Any, float]:
    """Train with the original `fit`. The original shuffles with the GLOBAL NumPy RNG, so it is
    seeded here (the original script never seeded it, which is why its reruns vary slightly)."""
    x = ds.train.x if x is None else x
    y = ds.train.y if y is None else y
    net = build(ds, hp, seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    net.fit(np.array(x), np.array(y))
    return net, time.perf_counter() - t0


def probabilities(net: Any, x: np.ndarray) -> np.ndarray:
    return net.forward(x)[2]
