# nnbench: framework parity and training/inference benchmark

An extension of the from-scratch project. The original NumPy network in `code/` is used,
unmodified, as the reference implementation; this folder rebuilds it in PyTorch and
TensorFlow/Keras and adds the training and serving mechanics around it.

> **Hardware used for every number here:** one cloud VM, 2 logical CPUs (Intel Xeon with
> AVX512_BF16 and AMX_BF16), 7.8 GB RAM, **no GPU**. CUDA mixed precision, NCCL, and multi-GPU
> MirroredStrategy are implemented but were **not executed**. The distributed runs are CPU
> demonstrations of the code paths, not GPU scaling results. See the status table below.

## What is compared, and how it is kept fair

- **Same data.** Every framework gets the arrays produced by the original `code/data_loader.py`
  (binarized pixels) from the official train / validation / test files, fingerprinted with
  SHA-256 in `results.json`.
- **Same model and hyperparameters.** 784 -> 64 -> 32 -> 10 (digits) and 4200 -> 32 -> 16 -> 2
  (faces), sigmoid hidden layers, softmax cross-entropy, plain SGD at learning rate 0.5, the
  original batch sizes (16 and 8) and epochs (15 and 25).
- **Same initial weights and batch order.** PyTorch and Keras copy the NumPy class's initial
  weights and replay its exact per-epoch shuffle. The original script never seeded its shuffle;
  here it is seeded, which is why reruns now reproduce exactly.
- **Proof of equivalence.** In float64, NumPy manual backprop, PyTorch autograd, Keras, gradient
  accumulation, 2-process DDP, and 2-replica MirroredStrategy all end within 5e-16 of each other.

## Results (full profile, commit `b273f69`, 2026-09-23)

| | Digits (test, 1,000 images) | Faces (test, 150 images) |
|---|---|---|
| Test accuracy, mean +/- std over 3 seeds (NumPy, PyTorch fp32, Keras fp32 identical) | 90.23% +/- 0.53 | 90.89% +/- 0.31 |
| PyTorch with CPU bf16 autocast | 90.27% +/- 0.57 | 90.89% +/- 0.31 |
| Training time: NumPy / PyTorch fp32 / Keras (s) | 1.21 / 3.30 / 7.12 | 1.04 / 1.11 / 3.84 |
| ONNX vs PyTorch, max probability difference (argmax agreement) | 1.0e-6 (100%) | 2.4e-7 (100%) |
| Single-record p50 latency: ONNX Runtime / PyTorch / NumPy / Keras (us) | 15 / 32 / 35 / 421 | 20 / 43 / 47 / 438 |
| Batch of 1,000: ONNX Runtime / PyTorch (rows/s) | 1.48M / 1.23M | 0.89M / 0.77M |

Other measured results (all in `results/full/results.json`):

- **Checkpoint recovery:** training interrupted after epoch 6 of 15 and resumed from the
  checkpoint ends bitwise identical to an uninterrupted run.
- **DDP (gloo, 2 processes on 2 vCPUs):** same accuracy (90.90%, seed 0) but 12.9 s per rank vs
  3.4 s single-process. Synchronizing gradients of a tiny model every 8 rows costs more than it
  saves; that is the expected result on this hardware, not a scaling claim.
- **MirroredStrategy (2 logical CPU devices):** 20.6 s vs 8.0 s single-device, same accuracy.
- **Honest negatives:** at this model size NumPy trains fastest (Python overhead per PyTorch step
  dominates), bf16 autocast is slower than fp32 on both datasets (casts cost more than the tiny matmuls
  save), and DataLoader workers slow training (inter-process transfer of in-memory tensors).
  Concurrency beyond 2 threads does not help on 2 vCPUs.

Full tables: [`results/full/SUMMARY.md`](results/full/SUMMARY.md). Plots:
[`results/full/plots/`](results/full/plots/).

## Implemented vs executed

| Capability | Code | Executed here |
|---|---|---|
| Mini-batch training with configurable DataLoader (workers, pin_memory, persistent workers, prefetch) | `torch_train.py` | yes |
| Gradient accumulation (exactly equivalent to the larger batch, short final group handled) | `torch_train.py` | yes |
| Checkpoints (atomic write) and resume with config-hash check | `torch_train.py` | yes |
| CPU bfloat16 autocast | `torch_train.resolve_amp` | yes |
| CUDA float16 autocast + GradScaler | `torch_train.resolve_amp` | **no, no GPU** |
| DDP, gloo backend, 2 CPU processes | `ddp.py` | yes |
| DDP, NCCL backend on GPUs | `ddp.choose_backend` | **no, no GPU** |
| TF MirroredStrategy on logical CPU devices | `mirrored.py` | yes |
| TF MirroredStrategy on GPUs | `mirrored.configure_devices` | **no, no GPU** |
| ONNX export (opset 17, dynamic batch) + ONNX Runtime + parity check | `onnx_io.py` | yes |
| Single-record, batch, and concurrent inference benchmarks | `bench.py` | yes |

`results.json` carries the same table under `execution_status`, generated from detected hardware.

## Run it

```bash
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r benchmark/requirements.txt
pip install --no-deps -e benchmark
nnbench env                         # detected hardware and packages
pytest benchmark/tests              # 22 tests; the CUDA test skips without a GPU
nnbench run --profile smoke         # about 1 minute
nnbench run --profile full          # about 4 minutes on 2 vCPUs -> benchmark/results/full
python -m nnbench.ddp --world-size 2          # gloo on CPU, NCCL automatically with 2+ GPUs
python -m nnbench.mirrored --replicas 2       # logical CPUs, or GPUs when present
```

Docker: `docker build -f benchmark/Dockerfile -t nnbench:cpu .` then
`docker run --rm nnbench:cpu run --profile smoke`. CI: `.github/workflows/benchmark-smoke.yml`
runs lint, the tests, and the smoke profile on a CPU runner. Neither the image build nor the
workflow has been run yet (the build environment could not reach Docker Hub or GitHub runners).

## Tests (`benchmark/tests/test_nnbench.py`)

Original code and results unchanged since the first commit; shared preprocessing equals the
original loader; split fingerprints stable; shuffle replay equals the original; PyTorch and Keras
equal NumPy in float64; gradient accumulation equals the larger batch; DataLoader workers do not
change results; pin_memory only on CUDA; bf16 autocast trains; fp16 refuses to run without CUDA;
checkpoint resume is bitwise identical and refuses a different config; DDP (2 processes) equals
single-process training; DDP never selects NCCL without GPUs; MirroredStrategy equals
single-device training; ONNX parity with a dynamic batch axis; environment capture reports only
detected hardware; GPU paths are marked not executed; the smoke profile writes every file.
Last run: 21 passed, 1 skipped (CUDA) in `results/pytest_output.txt`.
