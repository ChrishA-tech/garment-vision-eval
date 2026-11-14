"""
Regression gate: block a model release if quality drops.

    python -m gve.regress                                   # results/metrics.json vs results/baseline.json
    python -m gve.regress --candidate new.json --baseline results/baseline.json --tolerance 0.01

Fails (exit code 1) when, for any model and attribute present in both files:
  - accuracy or macro-F1 falls by more than --tolerance (absolute), or
  - mean consistency under perturbations falls by more than --consistency-tolerance,
and when any absolute floor in thresholds.yaml is broken (ONNX parity, leakage, and calibration of the
deployed model).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from . import config as C

DEFAULT_FLOORS = {"onnx_top1_agreement_min": 0.99, "leakage_groups_max": 0, "ece_max": 0.25,
                  "test_fraction_min": 0.10}


def load_floors(path: Path = None) -> Dict:
    path = path or C.ROOT / "thresholds.yaml"
    floors = dict(DEFAULT_FLOORS)
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.split("#")[0].strip()
            if ":" in line:
                k, v = (s.strip() for s in line.split(":", 1))
                if v:
                    floors[k] = float(v)
    return floors


def compare(candidate: Dict, baseline: Dict, tolerance: float = 0.01, consistency_tolerance: float = 0.02,
            floors: Dict = None) -> List[str]:
    floors = floors or DEFAULT_FLOORS
    fails = []
    for model, tasks in candidate.get("models", {}).items():
        base = baseline.get("models", {}).get(model, {})
        for task, r in tasks.get("metrics", {}).items():
            b = base.get("metrics", {}).get(task)
            if b:
                for k in ("accuracy", "macro_f1"):
                    if r[k] < b[k] - tolerance:
                        fails.append(f"{model} / {task}: {k} {r[k]:.4f} < baseline {b[k]:.4f} - {tolerance}")
                if "mean_consistency" in r and "mean_consistency" in b and \
                        r["mean_consistency"] < b["mean_consistency"] - consistency_tolerance:
                    fails.append(f"{model} / {task}: consistency {r['mean_consistency']:.4f} < baseline "
                                 f"{b['mean_consistency']:.4f} - {consistency_tolerance}")
            if model == candidate.get("deployed_model") and r.get("ece", 0) > floors["ece_max"]:
                fails.append(f"{model} / {task}: ECE {r['ece']:.3f} > {floors['ece_max']}")
    onnx = candidate.get("onnx")
    if onnx and onnx.get("top1_agreement", 1) < floors["onnx_top1_agreement_min"]:
        fails.append(f"ONNX top-1 agreement {onnx['top1_agreement']:.4f} < {floors['onnx_top1_agreement_min']}")
    sizes = candidate.get("data", {}).get("split_sizes")
    if sizes and sum(sizes.values()):
        frac = sizes.get("test", 0) / sum(sizes.values())
        if frac < floors["test_fraction_min"]:
            fails.append(f"test split is {frac:.1%} of the data (< {floors['test_fraction_min']:.0%}): too few "
                         "test images for reliable metrics")
    leak = candidate.get("data", {}).get("leakage_cross_split_groups", 0)
    if leak > floors["leakage_groups_max"]:
        fails.append(f"{leak} near-duplicate groups span two splits (leakage)")
    return fails


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, default=None)
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--consistency-tolerance", type=float, default=0.02)
    a = ap.parse_args(argv)
    a.candidate = a.candidate or C.RESULTS / "metrics.json"
    a.baseline = a.baseline or C.RESULTS / "baseline.json"
    cand = json.loads(a.candidate.read_text())
    base = json.loads(a.baseline.read_text()) if a.baseline.exists() else {}
    fails = compare(cand, base, a.tolerance, a.consistency_tolerance, load_floors())
    if fails:
        print("REGRESSION GATE FAILED:\n  " + "\n  ".join(fails))
        return 1
    print(f"Regression gate passed ({a.candidate.name} vs {a.baseline.name if base else 'floors only'}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
