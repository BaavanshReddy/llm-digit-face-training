"""ONNX export of the PyTorch model and ONNX Runtime inference."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

OPSET = 17


def export(model: torch.nn.Module, num_features: int, path: Path) -> dict[str, Any]:
    """Export with a dynamic batch dimension; output is logits (softmax applied by callers)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.float().cpu().eval()
    dummy = torch.zeros(1, num_features, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["pixels"],
        output_names=["logits"],
        dynamic_axes={"pixels": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,  # TorchScript exporter: no onnxscript dependency, stable for an MLP
    )
    proto = onnx.load(str(path))
    onnx.checker.check_model(proto)
    return {
        "path": str(path),
        "opset": OPSET,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "graph_nodes": [n.op_type for n in proto.graph.node],
    }


def session(path: Path, intra_op_threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def logits(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return sess.run(["logits"], {"pixels": np.asarray(x, dtype=np.float32)})[0]


def probabilities(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    z = logits(sess, x)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def parity(model: torch.nn.Module, sess: ort.InferenceSession, x: np.ndarray) -> dict[str, Any]:
    from nnbench.torch_train import probabilities as torch_probs

    pt = torch_probs(model.float().cpu(), x, "float32")
    ox = probabilities(sess, x)
    return {
        "rows": len(x),
        "max_abs_prob_diff": float(np.abs(pt - ox).max()),
        "argmax_agreement": float((pt.argmax(1) == ox.argmax(1)).mean()),
    }
