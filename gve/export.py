"""Export the fine-tuned CNN to ONNX, check it agrees with PyTorch, and benchmark CPU latency."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np

from .images import normalize


def export_onnx(cnn, path: Path) -> Path:
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net = cnn.net.to("cpu").eval()
    dummy = torch.zeros(1, 3, cnn.size, cnn.size)
    names = list(cnn.labels)
    kw = dict(input_names=["image"], output_names=names, opset_version=17,
              dynamic_axes={"image": {0: "batch"}, **{n: {0: "batch"} for n in names}})
    try:
        torch.onnx.export(net, dummy, str(path), dynamo=False, **kw)    # classic exporter where available
    except TypeError:
        torch.onnx.export(net, dummy, str(path), **kw)
    net.to(cnn.dev)
    path.with_suffix(".labels.json").write_text(json.dumps({"labels": cnn.labels, "size": cnn.size}, indent=2))
    return path


class OnnxPredictor:
    def __init__(self, path: Path):
        import onnxruntime as ort
        meta = json.loads(Path(path).with_suffix(".labels.json").read_text())
        self.labels, self.size = meta["labels"], meta["size"]
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.name = "ResNet-18 ONNX (CPU)"

    def proba_from_array(self, X: np.ndarray, bs: int = 256) -> Dict[str, np.ndarray]:
        outs = {t: [] for t in self.labels}
        for i in range(0, len(X), bs):
            for t, o in zip(self.labels, self.sess.run(None, {"image": normalize(X[i:i + bs])})):
                e = np.exp(o - o.max(1, keepdims=True))
                outs[t].append(e / e.sum(1, keepdims=True))
        return {t: np.concatenate(v) for t, v in outs.items()}


def parity(torch_probs: Dict[str, np.ndarray], onnx_probs: Dict[str, np.ndarray]) -> Dict:
    agree = [float((torch_probs[t].argmax(1) == onnx_probs[t].argmax(1)).mean()) for t in torch_probs]
    diff = max(float(np.abs(torch_probs[t] - onnx_probs[t]).max()) for t in torch_probs)
    return {"top1_agreement": round(min(agree), 5), "max_abs_prob_diff": float(f"{diff:.2e}")}


def latency(fn, x1: np.ndarray, xb: np.ndarray, reps: int = 50) -> Dict:
    """Single-image p50/p95 latency (ms) and batch throughput (images/s)."""
    fn(x1)
    t = []
    for _ in range(reps):
        s = time.perf_counter()
        fn(x1)
        t.append((time.perf_counter() - s) * 1000)
    s = time.perf_counter()
    fn(xb)
    thr = len(xb) / (time.perf_counter() - s)
    return {"p50_ms": round(float(np.percentile(t, 50)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2),
            "batch_images_per_s": round(thr, 1)}
