"""TensorFlow/Keras version of the original network.

Same architecture, same initial weights (copied from the NumPy class), same loss (mean
cross-entropy on logits), same optimizer (plain SGD), and the same per-epoch batch order.
With `floatx="float64"` it matches the NumPy reference to float64 rounding error.
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf

from nnbench import numpy_ref
from nnbench.data import Dataset, epoch_permutations


def build(ds: Dataset, hp: dict[str, Any], seed: int, floatx: str = "float32") -> keras.Model:
    keras.backend.set_floatx(floatx)
    keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            keras.Input(shape=(ds.num_features,), dtype=floatx),
            keras.layers.Dense(hp["hidden1"], activation="sigmoid", dtype=floatx),
            keras.layers.Dense(hp["hidden2"], activation="sigmoid", dtype=floatx),
            keras.layers.Dense(ds.num_classes, dtype=floatx),
        ]
    )
    w = numpy_ref.initial_weights(ds, hp, seed)
    model.set_weights([w["W1"], w["b1"], w["W2"], w["b2"], w["W3"], w["b3"]])
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=hp["lr"]),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    return model


def train(
    ds: Dataset,
    hp: dict[str, Any],
    seed: int,
    floatx: str = "float32",
    train_n: int | None = None,
    model: keras.Model | None = None,
) -> tuple[keras.Model, float]:
    x, y = np.array(ds.train.x), np.array(ds.train.y)
    if train_n:
        x, y = x[:train_n], y[:train_n]
    model = model or build(ds, hp, seed, floatx)
    x = x.astype(floatx)
    perms = epoch_permutations(len(y), hp["epochs"], seed)
    t0 = time.perf_counter()
    for perm in perms:
        model.fit(x[perm], y[perm], batch_size=hp["batch_size"], epochs=1, shuffle=False, verbose=0)
    return model, time.perf_counter() - t0


def probabilities(model: keras.Model, x: np.ndarray) -> np.ndarray:
    dtype = model.inputs[0].dtype
    logits = model(tf.convert_to_tensor(np.asarray(x), dtype=dtype), training=False)
    return tf.nn.softmax(logits).numpy()


def accuracy(model: keras.Model, x: np.ndarray, y: np.ndarray) -> float:
    return float((probabilities(model, x).argmax(1) == np.asarray(y)).mean())


def weights(model: keras.Model) -> dict[str, np.ndarray]:
    w = model.get_weights()
    return dict(zip(["W1", "b1", "W2", "b2", "W3", "b3"], w, strict=True))
