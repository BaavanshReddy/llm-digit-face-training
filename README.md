# Neural Networks From Scratch: Digits and Faces

A from scratch classification project I wrote for my Intro to AI class at Rutgers. The same two datasets (handwritten digits and face vs. not face images) get fed through three different classifiers, and the results all get rolled up into one PDF report.

The three classifiers are:

1. A perceptron I implemented by hand
2. A 3 layer neural network I implemented by hand (forward pass, backprop, and weight updates all written out in numpy)
3. The same 3 layer network rebuilt in PyTorch, as a sanity check on the from scratch version

Every algorithm gets trained on 10%, 20%, ..., 100% of the data so you can see the accuracy curve as the training set grows.

## What's in here

```
code/
├── data_loader.py            # Reads the digit and face text files into numpy
├── perceptron_digits.py      # Perceptron classifier, digits
├── perceptron_faces.py       # Perceptron classifier, faces
├── neural_net_digits.py      # Hand written 3 layer net, digits
├── neural_net_faces.py       # Hand written 3 layer net, faces
├── pytorch_nn_digits.py      # PyTorch 3 layer net, digits
├── pytorch_nn_faces.py       # PyTorch 3 layer net, faces
├── predict_one.py            # Trains, then predicts a single test image
├── run_experiments.py        # Runs everything at 10%..100%, writes results.json
└── make_report.py            # Reads results.json, writes report.pdf

digitdata/                    # The digit dataset (text format)
facedata/                     # The face dataset (text format)
results.json                  # Experiment results (rebuilt each run)
report.pdf                    # Final report with tables and plots
```

## Running individual classifiers

`PATH/TO/DATA` is the folder that holds the `digitdata/` and `facedata/` directories:

```bash
python perceptron_digits.py     PATH/TO/DATA
python perceptron_faces.py      PATH/TO/DATA
python neural_net_digits.py     PATH/TO/DATA
python neural_net_faces.py      PATH/TO/DATA
python pytorch_nn_digits.py     PATH/TO/DATA
python pytorch_nn_faces.py      PATH/TO/DATA
```

## Smoke test on one image

```bash
python predict_one.py digit 0   PATH/TO/DATA
python predict_one.py face 5    PATH/TO/DATA
```

That trains the relevant classifier and prints the prediction for a single test image, which is handy when you want to verify the pipeline is wired up before kicking off the full experiments.

## Full experiment sweep

```bash
python run_experiments.py       PATH/TO/DATA
python make_report.py
```

`run_experiments.py` walks each algorithm through every training fraction and writes the numbers into `results.json`. `make_report.py` then turns those numbers into the plots and tables in `report.pdf`.

## Requirements

* `numpy`
* `matplotlib`
* `reportlab` (only for `make_report.py`)
* `torch` (optional, only if you want the PyTorch results)

If PyTorch isn't installed, the PyTorch files will refuse to run and `run_experiments.py` quietly skips them. Install torch later and rerun the sweep to get the full set of numbers.

## What I actually learned writing this

Implementing backprop by hand is a useful kind of pain. It exposes the parts of training a network that get hidden when you call `loss.backward()`: weight initialization scale matters, the gradient signs are easy to flip, and one small bug in the chain rule shows up as "training accuracy is exactly random". Having the PyTorch version side by side made debugging much faster, because if the two implementations disagreed at the same training fraction, the bug was almost always in my numpy code, not PyTorch's.

## Benchmark extension (`benchmark/`)

The [`benchmark/`](benchmark/README.md) folder rebuilds the same network in PyTorch and
TensorFlow/Keras on identical data, initial weights, and batch order (they match the NumPy version
to within 5e-16 in float64), then adds mini-batch DataLoader training, gradient accumulation,
checkpoint resume, CPU bf16 mixed precision, 2-process PyTorch DDP (gloo), TensorFlow
MirroredStrategy, ONNX export with ONNX Runtime, and training, single-record, batch, and concurrent
inference benchmarks with machine-readable results. Everything was run on a 2-vCPU machine with no
GPU; GPU code paths exist but have not been executed. Nothing in `code/`, `results.json`,
`results/`, or `report.pdf` was changed.

## Which results file is which

- `results/results.json` is what `code/run_experiments.py` writes (NumPy and PyTorch, 10% to 100%
  of the training data). At 100%: NumPy 90.18% digits and 90.53% faces; PyTorch 89.80% and 90.67%.
  A fresh run of the same script in September 2026 gave 90.1% / 90.4% (NumPy) and 89.8% / 90.7%
  (PyTorch); small differences are expected because the original scripts do not seed the shuffle.
- `results.json` at the repository root has perceptron and NumPy results only (NumPy 86.66% digits,
  89.07% faces at 100%). The script that produced it is not in this repository, so it cannot be
  regenerated from the code here.
- `benchmark/results/full/` holds the seeded, three-seed benchmark results described above.
