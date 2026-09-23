# Benchmark results (full profile)

Generated 2026-09-23T01:45:49+00:00 by `nnbench run --profile full` in 242 s.
Commit `b273f699029551eabd64651e8c25ef8e319e6999` (branch `feat/training-benchmark`, source dirty: False).

## Hardware (detected)

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz, 2 logical CPUs, 7.84 GB RAM
- CPU bf16 support: AVX512_BF16=True, AMX_BF16=True
- CUDA available: False (devices: 0); NCCL available in this torch build: True
- Container: False; Python 3.12.3; numpy 2.5.3, torch 2.14.0, tensorflow-cpu 2.21.0, keras 3.15.1, onnx 1.23.0, onnxruntime 1.30.0

All numbers below were measured on this hardware in this run. No GPU numbers exist because no GPU was present.

## Execution status

| Capability | Implemented | Executed here | Note |
|---|---|---|---|
| NumPy from-scratch network (original code, unmodified) | yes | yes |  |
| PyTorch mini-batch training, configurable DataLoader | yes | yes |  |
| Keras training | yes | yes |  |
| Gradient accumulation | yes | yes |  |
| Checkpoint save and resume | yes | yes |  |
| CPU bfloat16 autocast | yes | yes | CPU reports AVX512_BF16/AMX_BF16 |
| CUDA float16 autocast + GradScaler | yes | **no** | no CUDA device detected on this host |
| DDP, gloo backend, 2 CPU processes | yes | yes |  |
| DDP, NCCL backend, multi-GPU | yes | **no** | no CUDA device detected on this host |
| TF MirroredStrategy (logical CPU devices) | yes | yes |  |
| TF MirroredStrategy on multiple GPUs | yes | **no** | no CUDA device detected on this host |
| ONNX export + ONNX Runtime inference + parity | yes | yes |  |
| Single-record, batch, and concurrent inference benchmarks | yes | yes |  |

## Training (official train split; accuracy on the official test split)

| Dataset | Framework | Variant | Runs | Test accuracy | Train time (s) | Samples/s |
|---|---|---|---|---|---|---|
| digits | numpy | original_from_scratch | 3 | 0.9023 +/- 0.0053 | 1.21 +/- 0.06 | 62,031 |
| digits | pytorch | fp32 | 3 | 0.9023 +/- 0.0053 | 3.30 +/- 0.19 | 22,793 |
| digits | pytorch | fp32_grad_accum_x2 | 3 | 0.9023 +/- 0.0053 | 5.17 +/- 0.05 | 14,513 |
| digits | pytorch | fp32_dataloader_workers2 | 3 | 0.9023 +/- 0.0053 | 10.73 +/- 0.07 | 6,990 |
| digits | pytorch | bf16_autocast | 3 | 0.9027 +/- 0.0057 | 4.98 +/- 0.09 | 15,052 |
| digits | keras | fp32 | 3 | 0.9023 +/- 0.0053 | 7.12 +/- 0.12 | 10,538 |
| faces | numpy | original_from_scratch | 3 | 0.9089 +/- 0.0031 | 1.04 +/- 0.05 | 10,823 |
| faces | pytorch | fp32 | 3 | 0.9089 +/- 0.0031 | 1.11 +/- 0.02 | 10,120 |
| faces | pytorch | fp32_grad_accum_x2 | 3 | 0.9089 +/- 0.0031 | 1.79 +/- 0.14 | 6,344 |
| faces | pytorch | fp32_dataloader_workers2 | 3 | 0.9089 +/- 0.0031 | 3.67 +/- 0.12 | 3,073 |
| faces | pytorch | bf16_autocast | 3 | 0.9089 +/- 0.0031 | 1.41 +/- 0.02 | 7,992 |
| faces | keras | fp32 | 3 | 0.9089 +/- 0.0031 | 3.84 +/- 0.08 | 2,937 |

## Exactness checks (float64, identical data, initial weights, and batch order)

- NumPy (manual backprop) vs PyTorch (autograd): max weight difference 3.89e-16
- NumPy vs Keras: 5.00e-16
- Gradient accumulation (8 x 2) vs batch 16: 4.44e-16
- DataLoader with 2 workers vs in-process loading: 0.00e+00
- DDP (gloo, 2 processes) vs single process: 5.00e-16
- MirroredStrategy (2 replicas on logical-cpu) vs single device: 4.44e-16

## Checkpoint recovery

Training was interrupted after epoch 6 of 15 and resumed from the checkpoint (213,553 bytes). Final weights vs an uninterrupted run: max difference 0.0e+00, bitwise identical: True.

## Distributed runs (CPU only)

- PyTorch DDP, backend gloo, 2 processes: test accuracy 0.9090; per-rank training time 12.9, 12.9 s vs single process 3.4 s. Separate processes with gloo all-reduce on one CPU host: validates DDP code and gradient sync; not multi-GPU training. Launch attempts: 1 (timed run), 1 (exactness run).
- TF MirroredStrategy, 2 replicas on logical-cpu: test accuracy 0.9090; 20.6 s vs single device 8.0 s. Logical CPU devices on one host: exercises the strategy, not GPU scaling.

Both distributed runs are slower than single-process training here: the model is tiny, the host has 2 logical CPUs, and every step pays inter-process or cross-replica synchronization.

## ONNX

- digits: opset 17, 211,380 bytes; PyTorch vs ONNX Runtime on 1000 test rows: max probability difference 1.01e-06, argmax agreement 100.0%
- faces: opset 17, 540,754 bytes; PyTorch vs ONNX Runtime on 150 test rows: max probability difference 2.38e-07, argmax agreement 100.0%

## Inference

Single-record latency (microseconds):

| Dataset | Backend | p50 | p95 | p99 |
|---|---|---|---|---|
| digits | numpy_original | 35 | 64 | 82 |
| digits | pytorch_eager | 32 | 55 | 86 |
| digits | onnxruntime | 15 | 24 | 49 |
| digits | keras_tf_function | 421 | 771 | 997 |
| faces | numpy_original | 47 | 75 | 92 |
| faces | pytorch_eager | 43 | 104 | 164 |
| faces | onnxruntime | 20 | 30 | 50 |
| faces | keras_tf_function | 438 | 624 | 740 |

Batch throughput (rows per second):

| Dataset | Backend | batch=1 | batch=16 | batch=128 | batch=1000 |
|---|---|---|---|---|---|
| digits | keras_tf_function | 2,533 | 30,225 | 148,899 | 512,274 |
| digits | numpy_original | 27,355 | 197,607 | 351,280 | 385,888 |
| digits | onnxruntime | 62,843 | 508,001 | 1,148,075 | 1,475,115 |
| digits | pytorch_eager | 29,956 | 261,856 | 835,309 | 1,232,316 |
| faces | keras_tf_function | 2,126 | 23,452 | 94,138 | 185,138 |
| faces | numpy_original | 20,199 | 75,034 | 119,641 | 106,601 |
| faces | onnxruntime | 44,394 | 387,911 | 684,101 | 890,672 |
| faces | pytorch_eager | 24,284 | 154,748 | 482,304 | 768,949 |

Concurrent single-record requests (requests per second, threads in one process):

| Dataset | Backend | threads=1 | threads=2 | threads=4 | threads=8 |
|---|---|---|---|---|---|
| digits | keras_tf_function | 2,567 | 1,632 | 1,892 | 1,942 |
| digits | numpy_original | 14,039 | 8,073 | 8,685 | 9,246 |
| digits | onnxruntime | 17,576 | 17,334 | 17,899 | 18,510 |
| digits | pytorch_eager | 8,736 | 6,670 | 3,187 | 3,873 |
| faces | keras_tf_function | 2,288 | 1,869 | 1,917 | 1,824 |
| faces | numpy_original | 10,336 | 8,519 | 7,810 | 8,321 |
| faces | onnxruntime | 18,984 | 20,410 | 15,335 | 4,762 |
| faces | pytorch_eager | 3,829 | 6,370 | 4,843 | 3,936 |

Machine-readable files: `results.json`, `training_runs.csv`, `training_summary.csv`, `inference_*.csv`. Plots: `plots/`.
