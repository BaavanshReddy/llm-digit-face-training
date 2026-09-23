"""Tests for the benchmark extension. CPU-only; CUDA-specific tests skip when no GPU is detected."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from nnbench import data, env, numpy_ref
from nnbench import torch_train as tt

N = 400  # rows used by the fast exactness tests
TOL = 1e-9


def _hp(name: str = "digits", epochs: int = 2) -> dict:
    return dict(data.ORIGINAL_HPARAMS[name], epochs=epochs)


def _w(model: torch.nn.Module) -> dict[str, np.ndarray]:
    return {
        **{f"W{i}": getattr(model, f"layer{i}").weight.detach().cpu().numpy().T for i in (1, 2, 3)},
        **{f"b{i}": getattr(model, f"layer{i}").bias.detach().cpu().numpy() for i in (1, 2, 3)},
    }


def _maxdiff(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    return max(float(np.abs(a[k] - b[k]).max()) for k in a)


@pytest.fixture(scope="module")
def digits() -> data.Dataset:
    return data.load("digits")


@pytest.fixture(scope="module")
def numpy_ref_weights(digits):
    net, _ = numpy_ref.train(digits, _hp(), 0, digits.train.x[:N], digits.train.y[:N])
    return {k: getattr(net, k) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}


# ------------------------------------------------------------------ data and preservation
def test_shared_preprocessing_uses_original_loader_and_official_splits(digits):
    faces = data.load("faces")
    assert digits.train.x.shape == (5000, 784) and digits.validation.x.shape == (1000, 784)
    assert digits.test.x.shape == (1000, 784)
    assert faces.train.x.shape == (451, 4200) and faces.test.x.shape == (150, 4200)
    assert set(np.unique(digits.train.x)) <= {0.0, 1.0} and digits.train.x.dtype == np.float32
    assert set(np.unique(digits.train.y)) == set(range(10)) and set(np.unique(faces.train.y)) == {
        0,
        1,
    }
    loader = data.original_module("data_loader")
    tx, ty, _, _ = loader.load_digits(str(data.REPO / "digitdata"))
    np.testing.assert_array_equal(tx, digits.train.x)
    np.testing.assert_array_equal(ty, digits.train.y)
    assert not digits.train.x.flags.writeable  # shared arrays cannot be mutated by one framework


def test_split_fingerprints_are_stable(digits):
    fp1 = digits.fingerprint()
    data.load.cache_clear()
    fp2 = data.load("digits").fingerprint()
    assert fp1 == fp2 and len(fp1["train"]["sha256"]) == 64


ORIGINAL_FILES = {
    # committed before this extension; the extension must not change them
    "results.json": None,
    "results/results.json": None,
    "code/neural_net_digits.py": None,
    "code/neural_net_faces.py": None,
    "code/pytorch_nn_digits.py": None,
    "code/run_experiments.py": None,
}


def test_original_code_and_results_are_untouched():
    """The original files must match the initial commit byte for byte."""
    first = subprocess.run(
        ["git", "rev-list", "--max-parents=0", "HEAD"],
        cwd=data.REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()[0]
    for rel in ORIGINAL_FILES:
        committed = subprocess.run(
            ["git", "show", f"{first}:{rel}"], cwd=data.REPO, capture_output=True, check=True
        ).stdout
        current = (data.REPO / rel).read_bytes()
        assert hashlib.sha256(committed).digest() == hashlib.sha256(current).digest(), rel


def test_epoch_permutations_reproduce_original_shuffle():
    """The original fit() shuffles with the global NumPy RNG and re-indexes cumulatively."""
    n, epochs = 50, 3
    x = np.arange(n)
    np.random.seed(7)
    for _ in range(epochs):
        order = np.arange(n)
        np.random.shuffle(order)
        x = x[order]
    assert np.array_equal(data.epoch_permutations(n, epochs, 7)[-1], x)


# ------------------------------------------------------------------ exactness (float64)
def test_pytorch_autograd_matches_numpy_manual_backprop(digits, numpy_ref_weights):
    cfg = tt.TrainConfig.from_original("digits", _hp(), dtype="float64", train_n=N, device="cpu")
    assert _maxdiff(numpy_ref_weights, _w(tt.train(digits, cfg).model)) < TOL


def test_gradient_accumulation_equals_larger_batch(digits, numpy_ref_weights):
    hp = dict(_hp(), batch_size=8)
    cfg = tt.TrainConfig.from_original(
        "digits", hp, dtype="float64", train_n=N, device="cpu", grad_accum_steps=2
    )
    assert _maxdiff(numpy_ref_weights, _w(tt.train(digits, cfg).model)) < TOL


def test_accumulation_groups_handle_short_tail():
    assert tt.accumulation_groups(20, 8, 2) == [16, 4]
    assert tt.accumulation_groups(24, 8, 3) == [24]
    assert tt.accumulation_groups(5, 2, 1) == [2, 2, 1]


def test_dataloader_workers_do_not_change_results(digits, numpy_ref_weights):
    cfg = tt.TrainConfig.from_original(
        "digits",
        _hp(),
        dtype="float64",
        train_n=N,
        device="cpu",
        num_workers=2,
        persistent_workers=True,
        prefetch_factor=3,
    )
    assert _maxdiff(numpy_ref_weights, _w(tt.train(digits, cfg).model)) < TOL


def test_dataloader_pin_memory_only_on_cuda(digits):
    cfg = tt.TrainConfig.from_original(
        "digits", _hp(), train_n=32, device="cpu", num_workers=1, prefetch_factor=2
    )
    loader = tt.make_loader(
        digits.train.x[:32],
        digits.train.y[:32],
        tt.OrderedSampler(data.epoch_permutations(32, 1, 0)),
        cfg,
        torch.device("cpu"),
    )
    assert loader.pin_memory is False and loader.num_workers == 1 and loader.prefetch_factor == 2


# ------------------------------------------------------------------ AMP
def test_cpu_bf16_autocast_trains(digits):
    if not tt.cpu_supports_bf16():
        pytest.skip("CPU has no bf16 support; bf16 autocast would be emulated")
    cfg = tt.TrainConfig.from_original(
        "digits", _hp(epochs=3), train_n=1000, device="cpu", amp="auto"
    )
    res = tt.train(digits, cfg)
    assert res.amp_dtype == "bfloat16" and res.grad_scaler is False
    assert all(np.isfinite(res.epoch_losses)) and res.epoch_losses[-1] < res.epoch_losses[0]
    assert tt.accuracy(res.model, digits.test.x, digits.test.y) > 0.5


def test_fp16_requires_cuda():
    cfg = tt.TrainConfig(amp="fp16")
    if torch.cuda.is_available():
        assert tt.resolve_amp(cfg, torch.device("cuda")) == (torch.float16, True)
    else:
        with pytest.raises(RuntimeError, match="needs CUDA"):
            tt.resolve_amp(cfg, torch.device("cpu"))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device detected")
def test_cuda_fp16_autocast_with_grad_scaler(digits):  # pragma: no cover - needs a GPU
    cfg = tt.TrainConfig.from_original(
        "digits", _hp(epochs=2), train_n=1000, device="cuda", amp="auto"
    )
    res = tt.train(digits, cfg)
    assert res.amp_dtype == "float16" and res.grad_scaler is True


# ------------------------------------------------------------------ checkpoints
def test_checkpoint_resume_is_bitwise_identical(digits, tmp_path):
    hp = _hp(epochs=4)
    straight = tt.train(digits, tt.TrainConfig.from_original("digits", hp, train_n=N))
    cfg = tt.TrainConfig.from_original("digits", hp, train_n=N, checkpoint_dir=str(tmp_path))
    first = tt.train(digits, dataclasses.replace(cfg, stop_after_epoch=1))
    assert first.epochs_run == [0, 1]
    assert tt.load_checkpoint(tmp_path / "last.pt")["epoch"] == 1
    resumed = tt.train(digits, dataclasses.replace(cfg, resume=True))
    assert resumed.resumed_from_epoch == 1 and resumed.epochs_run == [2, 3]
    a, b = straight.model.state_dict(), resumed.model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not list(tmp_path.glob("*.tmp"))  # atomic write leaves no partial files


def test_resume_refuses_a_different_config(digits, tmp_path):
    cfg = tt.TrainConfig.from_original(
        "digits", _hp(epochs=2), train_n=64, checkpoint_dir=str(tmp_path)
    )
    tt.train(digits, dataclasses.replace(cfg, stop_after_epoch=0))
    with pytest.raises(RuntimeError, match="different training configuration"):
        tt.train(digits, dataclasses.replace(cfg, lr=0.1, resume=True))


# ------------------------------------------------------------------ distributed
@pytest.mark.slow
def test_ddp_gloo_two_processes_matches_single_process(digits):
    from nnbench import ddp

    cfg = tt.TrainConfig.from_original("digits", _hp(), dtype="float64", train_n=N, device="cpu")
    res = ddp.run(cfg, world_size=2, backend="gloo")
    assert res["backend"] == "gloo" and res["world_size"] == 2
    assert res["all_ranks_identical"]
    assert [r["rows_per_epoch_this_rank"] for r in res["ranks"]] == [N // 2, N // 2]
    single = tt.train(digits, cfg)
    assert ddp.compare_to_single_process(res["state_dict"], single.model) < TOL


def test_ddp_backend_selection_never_claims_nccl_without_gpus():
    from nnbench import ddp

    if torch.cuda.device_count() < 2:
        assert ddp.choose_backend(2) == "gloo"


@pytest.mark.slow
def test_tf_mirrored_strategy_logical_cpus(tmp_path):
    out = tmp_path / "m.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nnbench.mirrored",
            "--replicas",
            "2",
            "--epochs",
            "1",
            "--train-n",
            str(N),
            "--floatx",
            "float64",
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    res = json.loads(out.read_text())
    assert res["num_replicas_in_sync"] == 2
    if res["device_kind"] == "logical-cpu":
        assert "not GPU scaling" in res["note"] and res["note"][0].isupper()
    assert res["max_abs_weight_diff_vs_single_device"] < TOL


@pytest.mark.slow
def test_keras_matches_numpy_in_float64(digits, numpy_ref_weights):
    from nnbench import keras_model

    model, _ = keras_model.train(digits, _hp(), 0, "float64", train_n=N)
    import keras

    keras.backend.set_floatx("float32")
    assert _maxdiff(numpy_ref_weights, keras_model.weights(model)) < TOL


# ------------------------------------------------------------------ ONNX
def test_onnx_export_and_runtime_parity(digits, tmp_path):
    from nnbench import onnx_io

    res = tt.train(digits, tt.TrainConfig.from_original("digits", _hp(epochs=1), train_n=N))
    meta = onnx_io.export(res.model, digits.num_features, tmp_path / "m.onnx")
    assert meta["opset"] == onnx_io.OPSET and meta["bytes"] > 0
    sess = onnx_io.session(tmp_path / "m.onnx")
    p = onnx_io.parity(res.model, sess, digits.test.x)
    assert p["max_abs_prob_diff"] < 1e-5 and p["argmax_agreement"] == 1.0
    # dynamic batch axis
    assert onnx_io.logits(sess, digits.test.x[:1]).shape == (1, 10)
    assert onnx_io.logits(sess, digits.test.x[:257]).shape == (257, 10)


# ------------------------------------------------------------------ environment honesty
def test_environment_capture_reports_detected_hardware_only():
    hw = env.hardware()
    assert hw["cuda_available"] == torch.cuda.is_available()
    assert hw["cuda_device_count"] == (
        torch.cuda.device_count() if torch.cuda.is_available() else 0
    )
    assert len(hw["cuda_devices"]) == hw["cuda_device_count"]
    cap = env.capture()
    assert cap["packages"]["torch"] and cap["git"]["commit"]


def test_execution_status_marks_gpu_paths_not_executed_without_gpu():
    from nnbench.bench import execution_status

    hw = env.hardware()
    fake = {
        "ddp": {"run": {"backend": "gloo"}},
        "mirrored": {"run": {"device_kind": "logical-cpu"}},
    }
    status = {s["capability"]: s for s in execution_status(hw, fake)}
    if not hw["cuda_available"]:
        assert not status["CUDA float16 autocast + GradScaler"]["executed"]
        assert not status["DDP, NCCL backend, multi-GPU"]["executed"]
        assert not status["TF MirroredStrategy on multiple GPUs"]["executed"]
        assert "no CUDA device" in status["DDP, NCCL backend, multi-GPU"]["note"]


# ------------------------------------------------------------------ end-to-end smoke
@pytest.mark.slow
def test_smoke_profile_writes_machine_readable_results(tmp_path):
    from nnbench.bench import run

    res = run("smoke", tmp_path, log=lambda _m: None)
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["schema_version"] == 1 and saved["profile"] == "smoke"
    for f in (
        "training_runs.csv",
        "training_summary.csv",
        "inference_single_record.csv",
        "inference_batch.csv",
        "inference_concurrent.csv",
        "execution_status.csv",
        "SUMMARY.md",
    ):
        assert (tmp_path / f).stat().st_size > 0, f
    for p in saved["plots"]:
        assert (tmp_path / "plots" / p).stat().st_size > 0
    frameworks = {r["framework"] for r in saved["training"]}
    assert frameworks == {"numpy", "pytorch", "keras"}
    assert res["parity"]["numpy_vs_pytorch"] < TOL
    assert res["checkpoint_recovery"]["bitwise_identical"]
    assert {r["backend"] for r in saved["inference"]["single_record"]} == {
        "numpy_original",
        "pytorch_eager",
        "onnxruntime",
        "keras_tf_function",
    }
