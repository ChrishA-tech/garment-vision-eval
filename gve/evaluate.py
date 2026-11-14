"""Score one model's probabilities: clean metrics per attribute, plus robustness and consistency under perturbations."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .metrics import summarise


def evaluate(probs: Dict[str, np.ndarray], y: Dict[str, np.ndarray], labels: Dict[str, List[str]],
             perturbed: Dict[str, Dict[str, np.ndarray]] = None, n_boot: int = 1000) -> Dict:
    """
    probs:     {task: (n, k)} on the clean test images
    y:         {task: (n,)} class index, -1 = no label for that task (excluded)
    perturbed: {perturbation: {task: (n, k)}} on perturbed copies of the same images
    Robustness = accuracy on perturbed images; consistency = share of predictions unchanged by the perturbation
    (computed on all images, labelled or not, since it does not need a label).
    """
    out = {}
    for task, classes in labels.items():
        if task not in probs:
            continue
        m = y[task] >= 0
        r = summarise(probs[task][m], y[task][m], classes, n_boot)
        if perturbed:
            clean = probs[task].argmax(1)
            rob = {}
            for name, pp in perturbed.items():
                pred = pp[task].argmax(1)
                rob[name] = {"accuracy": round(float((pred[m] == y[task][m]).mean()), 4),
                             "consistency": round(float((pred == clean).mean()), 4)}
            r["robustness"] = rob
            r["mean_consistency"] = round(float(np.mean([v["consistency"] for v in rob.values()])), 4)
            r["worst_accuracy_drop"] = round(max(r["accuracy"] - v["accuracy"] for v in rob.values()), 4)
        out[task] = r
    return out
