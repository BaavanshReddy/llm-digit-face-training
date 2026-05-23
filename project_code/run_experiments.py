# run_experiments.py
# This is the script that does all the experiments and saves the numbers.
#
# For each algorithm and for each fraction (10%, 20%, ..., 100%), I train
# 5 times with different random subsets of the training data and record:
#   - how long training took
#   - the test accuracy
# Then I save the mean and standard deviation.

import os
import sys
import json
import time
import random
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_digits, load_faces
from perceptron import Perceptron
from neural_net import NeuralNet

# try to import the pytorch version (if torch is installed)
try:
    from pytorch_nn import PyTorchNN, HAS_TORCH
except ImportError:
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# settings

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "../../"
RESULTS_DIR = "../results"

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
NUM_REPEATS = 5


# ---------------------------------------------------------------------------
# helper to pick a random subset of the data

def pick_subset(X, y, fraction, seed):
    n = len(X)
    rng = random.Random(seed)

    # how many samples do we want?
    k = int(round(n * fraction))
    if k < 1:
        k = 1

    # shuffle indexes and take the first k
    idx = list(range(n))
    rng.shuffle(idx)
    idx = idx[:k]

    return X[idx], y[idx]


# ---------------------------------------------------------------------------
# main

print("loading digit data...")
Xd_tr, yd_tr, Xd_te, yd_te = load_digits(os.path.join(DATA_DIR, "digitdata"))
print("  train", Xd_tr.shape, "test", Xd_te.shape)

print("loading face data...")
Xf_tr, yf_tr, Xf_te, yf_te = load_faces(os.path.join(DATA_DIR, "facedata"))
print("  train", Xf_tr.shape, "test", Xf_te.shape)


# we will collect everything in this big dictionary
results = {"digits": {}, "faces": {}, "had_pytorch": bool(HAS_TORCH)}


# ===========================================================================
# DIGITS
# ===========================================================================

print("")
print("======= DIGITS =======")

# --- digits + perceptron ---
print("perceptron on digits")
acc_means, acc_stds, time_means = [], [], []
for fraction in FRACTIONS:
    accs = []
    times = []
    for r in range(NUM_REPEATS):
        Xs, ys = pick_subset(Xd_tr, yd_tr, fraction, seed=r * 1000 + int(fraction*100))
        model = Perceptron(num_classes=10, num_features=Xd_tr.shape[1], num_passes=5)
        t0 = time.time()
        model.fit(Xs, ys)
        times.append(time.time() - t0)
        accs.append(model.score(Xd_te, yd_te))
    acc_means.append(float(np.mean(accs)))
    acc_stds.append(float(np.std(accs)))
    time_means.append(float(np.mean(times)))
    print("  {:.0%}  acc {:.3f} +/- {:.3f}  time {:.2f}s".format(
        fraction, acc_means[-1], acc_stds[-1], time_means[-1]))
results["digits"]["perceptron"] = {"frac": FRACTIONS,
                                   "acc_mean": acc_means,
                                   "acc_std": acc_stds,
                                   "time_mean": time_means}

# --- digits + scratch NN ---
print("scratch neural net on digits")
acc_means, acc_stds, time_means = [], [], []
for fraction in FRACTIONS:
    accs = []
    times = []
    for r in range(NUM_REPEATS):
        Xs, ys = pick_subset(Xd_tr, yd_tr, fraction, seed=r * 1000 + int(fraction*100))
        model = NeuralNet(num_features=Xd_tr.shape[1], num_classes=10,
                          hidden1=64, hidden2=32, lr=0.5, epochs=15, batch_size=16)
        t0 = time.time()
        model.fit(Xs, ys)
        times.append(time.time() - t0)
        accs.append(model.score(Xd_te, yd_te))
    acc_means.append(float(np.mean(accs)))
    acc_stds.append(float(np.std(accs)))
    time_means.append(float(np.mean(times)))
    print("  {:.0%}  acc {:.3f} +/- {:.3f}  time {:.2f}s".format(
        fraction, acc_means[-1], acc_stds[-1], time_means[-1]))
results["digits"]["scratch_nn"] = {"frac": FRACTIONS,
                                   "acc_mean": acc_means,
                                   "acc_std": acc_stds,
                                   "time_mean": time_means}

# --- digits + pytorch NN (only if torch is installed) ---
if HAS_TORCH:
    print("pytorch neural net on digits")
    acc_means, acc_stds, time_means = [], [], []
    for fraction in FRACTIONS:
        accs = []
        times = []
        for r in range(NUM_REPEATS):
            Xs, ys = pick_subset(Xd_tr, yd_tr, fraction, seed=r * 1000 + int(fraction*100))
            model = PyTorchNN(num_features=Xd_tr.shape[1], num_classes=10,
                              hidden1=64, hidden2=32, lr=0.5, epochs=15, batch_size=16)
            t0 = time.time()
            model.fit(Xs, ys)
            times.append(time.time() - t0)
            accs.append(model.score(Xd_te, yd_te))
        acc_means.append(float(np.mean(accs)))
        acc_stds.append(float(np.std(accs)))
        time_means.append(float(np.mean(times)))
        print("  {:.0%}  acc {:.3f} +/- {:.3f}  time {:.2f}s".format(
            fraction, acc_means[-1], acc_stds[-1], time_means[-1]))
    results["digits"]["pytorch_nn"] = {"frac": FRACTIONS,
                                       "acc_mean": acc_means,
                                       "acc_std": acc_stds,
                                       "time_mean": time_means}


# ===========================================================================
# FACES
# ===========================================================================

print("")
print("======= FACES =======")

# --- faces + perceptron ---
print("perceptron on faces")
acc_means, acc_stds, time_means = [], [], []
for fraction in FRACTIONS:
    accs = []
    times = []
    for r in range(NUM_REPEATS):
        Xs, ys = pick_subset(Xf_tr, yf_tr, fraction, seed=r * 1000 + int(fraction*100))
        model = Perceptron(num_classes=2, num_features=Xf_tr.shape[1], num_passes=5)
        t0 = time.time()
        model.fit(Xs, ys)
        times.append(time.time() - t0)
        accs.append(model.score(Xf_te, yf_te))
    acc_means.append(float(np.mean(accs)))
    acc_stds.append(float(np.std(accs)))
    time_means.append(float(np.mean(times)))
    print("  {:.0%}  acc {:.3f} +/- {:.3f}  time {:.2f}s".format(
        fraction, acc_means[-1], acc_stds[-1], time_means[-1]))
results["faces"]["perceptron"] = {"frac": FRACTIONS,
                                  "acc_mean": acc_means,
                                  "acc_std": acc_stds,
                                  "time_mean": time_means}

# --- faces + scratch NN ---
print("scratch neural net on faces")
acc_means, acc_stds, time_means = [], [], []
for fraction in FRACTIONS:
    accs = []
    times = []
    for r in range(NUM_REPEATS):
        Xs, ys = pick_subset(Xf_tr, yf_tr, fraction, seed=r * 1000 + int(fraction*100))
        model = NeuralNet(num_features=Xf_tr.shape[1], num_classes=2,
                          hidden1=32, hidden2=16, lr=0.5, epochs=25, batch_size=8)
        t0 = time.time()
        model.fit(Xs, ys)
        times.append(time.time() - t0)
        accs.append(model.score(Xf_te, yf_te))
    acc_means.append(float(np.mean(accs)))
    acc_stds.append(float(np.std(accs)))
    time_means.append(float(np.mean(times)))
    print("  {:.0%}  acc {:.3f} +/- {:.3f}  time {:.2f}s".format(
        fraction, acc_means[-1], acc_stds[-1], time_means[-1]))
results["faces"]["scratch_nn"] = {"frac": FRACTIONS,
                                  "acc_mean": acc_means,
                                  "acc_std": acc_stds,
                                  "time_mean": time_means}

# --- faces + pytorch NN ---
if HAS_TORCH:
    print("pytorch neural net on faces")
    acc_means, acc_stds, time_means = [], [], []
    for fraction in FRACTIONS:
        accs = []
        times = []
        for r in range(NUM_REPEATS):
            Xs, ys = pick_subset(Xf_tr, yf_tr, fraction, seed=r * 1000 + int(fraction*100))
            model = PyTorchNN(num_features=Xf_tr.shape[1], num_classes=2,
                              hidden1=32, hidden2=16, lr=0.5, epochs=25, batch_size=8)
            t0 = time.time()
            model.fit(Xs, ys)
            times.append(time.time() - t0)
            accs.append(model.score(Xf_te, yf_te))
        acc_means.append(float(np.mean(accs)))
        acc_stds.append(float(np.std(accs)))
        time_means.append(float(np.mean(times)))
        print("  {:.0%}  acc {:.3f} +/- {:.3f}  time {:.2f}s".format(
            fraction, acc_means[-1], acc_stds[-1], time_means[-1]))
    results["faces"]["pytorch_nn"] = {"frac": FRACTIONS,
                                      "acc_mean": acc_means,
                                      "acc_std": acc_stds,
                                      "time_mean": time_means}


# ===========================================================================
# save the numbers and make the plots
# ===========================================================================

if not HAS_TORCH:
    print("(note) PyTorch was not installed - skipping it")

with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("saved results.json")


def make_plots(name, block):
    # accuracy plot
    plt.figure(figsize=(7, 5))
    for algo in block:
        d = block[algo]
        xs = [f * 100 for f in d["frac"]]
        plt.errorbar(xs, d["acc_mean"], yerr=d["acc_std"],
                     marker="o", capsize=3, label=algo)
    plt.xlabel("Training data used (%)")
    plt.ylabel("Test accuracy")
    plt.title("Accuracy vs training size: " + name)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    out = os.path.join(RESULTS_DIR, name + "_accuracy.png")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    print("saved", out)

    # time plot
    plt.figure(figsize=(7, 5))
    for algo in block:
        d = block[algo]
        xs = [f * 100 for f in d["frac"]]
        plt.plot(xs, d["time_mean"], marker="s", label=algo)
    plt.xlabel("Training data used (%)")
    plt.ylabel("Training time (seconds)")
    plt.title("Training time vs training size: " + name)
    plt.grid(True, alpha=0.3)
    plt.legend()
    out = os.path.join(RESULTS_DIR, name + "_time.png")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    print("saved", out)


print("")
print("making plots...")
make_plots("digits", results["digits"])
make_plots("faces", results["faces"])

print("")
print("DONE.")
