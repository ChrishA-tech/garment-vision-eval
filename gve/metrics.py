"""Classification metrics with uncertainty: accuracy, macro-F1, balanced accuracy, ECE and bootstrap CIs."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    m = np.zeros((k, k), dtype=np.int64)
    np.add.at(m, (y, p), 1)
    return m


def macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    m = confusion(y, p, k)
    tp = np.diag(m).astype(float)
    prec = np.divide(tp, m.sum(0), out=np.zeros(k), where=m.sum(0) > 0)
    rec = np.divide(tp, m.sum(1), out=np.zeros(k), where=m.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    present = m.sum(1) > 0
    return float(f1[present].mean()) if present.any() else 0.0


def per_class_f1(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    m = confusion(y, p, k)
    tp = np.diag(m).astype(float)
    prec = np.divide(tp, m.sum(0), out=np.zeros(k), where=m.sum(0) > 0)
    rec = np.divide(tp, m.sum(1), out=np.zeros(k), where=m.sum(1) > 0)
    return np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)


def balanced_accuracy(y: np.ndarray, p: np.ndarray, k: int) -> float:
    m = confusion(y, p, k)
    present = m.sum(1) > 0
    return float((np.diag(m)[present] / m.sum(1)[present]).mean())


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-1 confidence."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            e += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(e)


def bootstrap_ci(y: np.ndarray, p: np.ndarray, k: int, n: int = 1000, seed: int = 0) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        accs.append((y[i] == p[i]).mean())
        f1s.append(macro_f1(y[i], p[i], k))
    q = lambda v: (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4))
    return {"accuracy": q(accs), "macro_f1": q(f1s)}


def summarise(probs: np.ndarray, y: np.ndarray, classes: List[str], n_boot: int = 1000) -> Dict:
    k = len(classes)
    p = probs.argmax(1)
    ci = bootstrap_ci(y, p, k, n_boot)
    m = confusion(y, p, k)
    off = [(int(m[i, j]), classes[i], classes[j]) for i in range(k) for j in range(k) if i != j and m[i, j]]
    off.sort(reverse=True)
    return {"n": int(len(y)), "accuracy": round(float((p == y).mean()), 4), "accuracy_ci95": ci["accuracy"],
            "macro_f1": round(macro_f1(y, p, k), 4), "macro_f1_ci95": ci["macro_f1"],
            "balanced_accuracy": round(balanced_accuracy(y, p, k), 4), "ece": round(ece(probs, y), 4),
            "per_class_f1": {c: round(float(v), 4) for c, v in zip(classes, per_class_f1(y, p, k))},
            "top_confusions": [{"count": c, "true": a, "predicted": b} for c, a, b in off[:5]]}
