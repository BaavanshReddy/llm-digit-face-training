"""TensorFlow MirroredStrategy example.

With GPUs present, MirroredStrategy mirrors the model on every visible GPU. On a CPU-only host
this script splits the physical CPU into N LOGICAL devices and mirrors across those, which
executes the real strategy code path (per-replica batches, cross-replica gradient all-reduce)
but is not multi-GPU training and is not expected to be faster.

The global batch equals the original batch size and is split evenly across replicas, so the
update is the same as single-device training; the result is compared to single-device Keras
trained on the same order.

Must run in a fresh process (logical devices can only be configured before TensorFlow
initializes): python -m nnbench.mirrored --dataset digits --replicas 2 --out results/mirrored.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf


def configure_devices(replicas: int) -> tuple[list[str], str]:
    gpus = tf.config.list_physical_devices("GPU")
    if len(gpus) >= replicas:
        return [f"/gpu:{i}" for i in range(replicas)], "gpu"
    cpu = tf.config.list_physical_devices("CPU")[0]
    tf.config.set_logical_device_configuration(
        cpu, [tf.config.LogicalDeviceConfiguration() for _ in range(replicas)]
    )
    return [f"/cpu:{i}" for i in range(replicas)], "logical-cpu"


def run(dataset: str, replicas: int, epochs: int | None, train_n: int | None, floatx: str) -> dict:
    devices, kind = configure_devices(replicas)
    import keras

    from nnbench import data, keras_model

    ds = data.load(dataset)
    hp = dict(data.ORIGINAL_HPARAMS[dataset])
    if epochs:
        hp["epochs"] = epochs
    if hp["batch_size"] % replicas:
        raise ValueError("global batch must divide evenly across replicas")
    strategy = tf.distribute.MirroredStrategy(
        devices=devices, cross_device_ops=tf.distribute.ReductionToOneDevice()
    )
    with strategy.scope():
        mirrored = keras_model.build(ds, hp, seed=0, floatx=floatx)
    t0 = time.perf_counter()
    mirrored, _ = keras_model.train(ds, hp, seed=0, floatx=floatx, train_n=train_n, model=mirrored)
    mirrored_s = time.perf_counter() - t0

    keras.backend.clear_session()
    t0 = time.perf_counter()
    single, _ = keras_model.train(ds, hp, seed=0, floatx=floatx, train_n=train_n)
    single_s = time.perf_counter() - t0
    wm, ws = keras_model.weights(mirrored), keras_model.weights(single)
    return {
        "dataset": dataset,
        "device_kind": kind,
        "devices": devices,
        "num_replicas_in_sync": strategy.num_replicas_in_sync,
        "global_batch_size": hp["batch_size"],
        "per_replica_batch_size": hp["batch_size"] // replicas,
        "epochs": hp["epochs"],
        "train_rows": train_n or len(ds.train.y),
        "floatx": floatx,
        "mirrored_train_seconds": mirrored_s,
        "single_device_train_seconds": single_s,
        "mirrored_test_accuracy": keras_model.accuracy(mirrored, ds.test.x, ds.test.y),
        "single_device_test_accuracy": keras_model.accuracy(single, ds.test.x, ds.test.y),
        "max_abs_weight_diff_vs_single_device": max(float(np.abs(wm[k] - ws[k]).max()) for k in wm),
        "note": "logical CPU devices on one host: exercises the strategy, not GPU scaling"
        if kind == "logical-cpu"
        else "physical GPUs",
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="digits", choices=["digits", "faces"])
    ap.add_argument("--replicas", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--train-n", type=int, default=None)
    ap.add_argument("--floatx", default="float32")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = run(args.dataset, args.replicas, args.epochs, args.train_n, args.floatx)
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
