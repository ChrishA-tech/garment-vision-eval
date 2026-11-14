"""
End-to-end run: curate data -> zero-shot CLIP/SigLIP -> linear probes -> fine-tuned ResNet-18 -> ONNX ->
evaluation (CIs, calibration, robustness) -> report, README results, MLflow, regression gate.

    python -m gve.run                      # full run (Apple Silicon: ~20-40 min)
    python -m gve.run --max-images 4000    # quick run
    python -m gve.run --report-only        # refresh report/README from saved metrics (no training)
"""
from __future__ import annotations

import argparse
import json
import warnings
import platform
import shutil
import time
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

from . import config as C
from .data import build, load_curated

# NumPy 2 + Apple Accelerate emit spurious floating-point warnings from matmul on Apple Silicon; results are
# unaffected (all metrics are finite and checked), so they are silenced to keep the run log readable.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)
from .evaluate import evaluate
from .images import PERTURBATIONS, decode, to_uint8
from .models import CNNPredictor, HFEncoder, LinearProbe, ZeroShot, device

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def make_encoder(model_id: str):          # patched in tests
    return HFEncoder(model_id)


def _labels(df) -> Dict[str, List[str]]:
    return {t: sorted(df[t].dropna().unique().tolist()) for t in C.TASKS}


def _y(df, labels) -> Dict[str, np.ndarray]:
    return {t: np.array([labels[t].index(v) if isinstance(v, str) else -1 for v in df[t]], dtype=np.int64)
            for t in labels}


def _ms_per_image(fn, images, n=128):
    sub = images[:n]
    fn(sub[:4])
    s = time.perf_counter()
    fn(sub)
    return round((time.perf_counter() - s) * 1000 / max(len(sub), 1), 2)


def run(max_images=None, epochs: int = 6, encoders=(C.CLIP_ID, C.SIGLIP_ID), n_boot: int = 1000,
        rebuild: bool = False, pretrained: bool = True, log=print) -> Dict:
    t_start = time.perf_counter()
    if rebuild or not (C.DATA_DIR / "curated.parquet").exists():
        log("Building dataset (download + curation)...")
        df, card = build(max_images)
    else:
        df = load_curated()
        card = json.loads((C.RESULTS / "data_card.json").read_text())
    labels = _labels(df)
    split = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    imgs = {s: [decode(b) for b in d["blob"]] for s, d in split.items()}
    y = {s: _y(d, labels) for s, d in split.items()}
    test_pert = {p: [f(im) for im in imgs["test"]] for p, f in PERTURBATIONS.items()}
    res: Dict = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "device": device(),
                 "machine": f"{platform.system()} {platform.machine()}", "labels": labels,
                 "data": {k: card[k] for k in ("final_rows", "split_sizes", "leakage_cross_split_groups",
                                               "exact_duplicates_removed", "near_duplicate_groups",
                                               "near_duplicate_groups_with_label_conflicts", "near_duplicate_detection",
                                               "split_fractions") if k in card},
                 "models": {}, "errors": {}}

    # ---------------------------------------------------------- vision-language models
    for mid in encoders:
        try:
            log(f"Encoding with {mid} ...")
            enc = make_encoder(mid)
            emb = {s: enc.encode_images(imgs[s]) for s in split}
            emb_p = {p: enc.encode_images(v) for p, v in test_pert.items()}
            zs = ZeroShot(enc, labels)
            probe = LinearProbe(enc, labels).fit(emb["train"], y["train"], emb["val"], y["val"])
            ms = _ms_per_image(enc.encode_images, imgs["test"])
            for pred, fam in ((zs, "zero-shot vision-language model"), (probe, "linear probe on frozen embeddings")):
                res["models"][pred.name] = {
                    "family": fam, "ms_per_image": ms,
                    "metrics": evaluate(pred.proba_from_embeddings(emb["test"]), y["test"], labels,
                                        {p: pred.proba_from_embeddings(e) for p, e in emb_p.items()}, n_boot)}
            res["models"][probe.name]["chosen_C"] = probe.C
        except Exception as e:      # e.g. a model download fails: report it, keep going
            res["errors"][mid] = f"{type(e).__name__}: {e}"
            log(f"!! {mid} failed: {res['errors'][mid]}")

    # ---------------------------------------------------------- fine-tuned CNN
    log("Fine-tuning ResNet-18 ...")
    X = {s: np.stack([to_uint8(im, C.IMG_SIZE) for im in imgs[s]]) for s in split}     # uint8: ~4x less RAM
    Xp = {p: np.stack([to_uint8(im, C.IMG_SIZE) for im in v]) for p, v in test_pert.items()}
    cnn = CNNPredictor(labels, pretrained=pretrained).fit(X["train"], y["train"], X["val"], y["val"],
                                                          epochs=epochs, log=log)
    from .metrics import ece as _ece
    raw_ece = {t: round(_ece(p[y["test"][t] >= 0], y["test"][t][y["test"][t] >= 0]), 4)
               for t, p in cnn.proba_from_array(X["test"]).items()}
    temps = cnn.calibrate(X["val"], y["val"])
    probs_test = cnn.proba_from_array(X["test"])
    res["models"][cnn.name] = {
        "calibration": {"method": "temperature scaling per attribute, fitted on the validation split",
                        "temperature": temps, "test_ece_before": raw_ece},
        "family": "fine-tuned CNN (ImageNet-pretrained ResNet-18, one head per attribute)",
        "ms_per_image": _ms_per_image(lambda a: cnn.proba_from_array(np.stack(a)), list(X["test"])),
        "train": {"epochs": epochs, "best_epoch": cnn.best_epoch, "history": cnn.history},
        "metrics": evaluate(probs_test, y["test"], labels, {p: cnn.proba_from_array(v) for p, v in Xp.items()},
                            n_boot)}
    res["deployed_model"] = cnn.name
    C.MODELS.mkdir(exist_ok=True)
    cnn.save(C.MODELS / "garment_resnet18.pt")

    # ---------------------------------------------------------- ONNX
    try:
        from .export import OnnxPredictor, export_onnx, latency, parity
        path = export_onnx(cnn, C.MODELS / "garment_resnet18.onnx")
        onnx = OnnxPredictor(path)
        res["onnx"] = parity(probs_test, onnx.proba_from_array(X["test"]))
        cpu = CNNPredictor(labels, size=cnn.size, pretrained=False, dev="cpu")
        cpu.net.load_state_dict({k: v.cpu() for k, v in cnn.net.state_dict().items()})
        x1, xb = X["test"][:1], X["test"][:256]
        res["onnx"]["latency_cpu"] = {"pytorch": latency(lambda a: cpu.proba_from_array(a), x1, xb),
                                      "onnxruntime": latency(onnx.proba_from_array, x1, xb)}
        res["onnx"]["size_mb"] = round(path.stat().st_size / 1e6, 1)
    except Exception as e:
        res["errors"]["onnx"] = f"{type(e).__name__}: {e}"
        log(f"!! ONNX step failed: {res['errors']['onnx']}")

    res["seconds"] = round(time.perf_counter() - t_start)
    return res


# ------------------------------------------------------------------ reporting
def _f(v):
    return f"{v:.3f}"


def report_md(res: Dict) -> str:
    L = [f"Run {res['run_at'][:10]} on {res['machine']} ({res['device']}). Test set: "
         f"{res['data'].get('split_sizes', {}).get('test', '?')} garment photos, split by near-duplicate group "
         f"(leakage: {res['data'].get('leakage_cross_split_groups', '?')} groups across splits). "
         "Brackets: 95% bootstrap confidence interval.", ""]
    for task in res["labels"]:
        L += [f"**{task}** ({len(res['labels'][task])} classes)", "",
              "| Model | Accuracy | Macro-F1 | Calibration error (ECE) | Consistency under perturbation | "
              "Worst accuracy drop |", "|---|---|---|---|---|---|"]
        best = max(res["models"].items(), key=lambda kv: kv[1]["metrics"].get(task, {}).get("macro_f1", -1))[0]
        for name, m in res["models"].items():
            r = m["metrics"].get(task)
            if not r:
                continue
            b = "**" if name == best else ""
            L.append(f"| {b}{name}{b} | {_f(r['accuracy'])} ({_f(r['accuracy_ci95'][0])}-{_f(r['accuracy_ci95'][1])}) "
                     f"| {b}{_f(r['macro_f1'])}{b} ({_f(r['macro_f1_ci95'][0])}-{_f(r['macro_f1_ci95'][1])}) | "
                     f"{_f(r['ece'])} | {_f(r.get('mean_consistency', float('nan')))} | "
                     f"{_f(r.get('worst_accuracy_drop', float('nan')))} |")
        L.append("")
    dep = res["models"].get(res.get("deployed_model", ""), {})
    if dep:
        L += [f"**Robustness of the deployed model ({res['deployed_model']})**: accuracy / share of predictions unchanged", "",
              "| Attribute | " + " | ".join(PERTURBATIONS) + " |", "|---" * (len(PERTURBATIONS) + 1) + "|"]
        for task, r in dep["metrics"].items():
            L.append(f"| {task} | " + " | ".join(f"{_f(r['robustness'][p]['accuracy'])} / "
                                                   f"{_f(r['robustness'][p]['consistency'])}" for p in PERTURBATIONS) + " |")
        L.append("")
    cal = dep.get("calibration") if dep else None
    if cal:
        L += ["Calibration of the deployed model (expected calibration error on test, before -> after temperature "
              "scaling fitted on validation): " + "; ".join(
                  f"{t} {cal['test_ece_before'][t]:.3f} -> {dep['metrics'][t]['ece']:.3f} (T={cal['temperature'][t]})"
                  for t in cal["temperature"]) + ".", ""]
    o = res.get("onnx")
    if o and "latency_cpu" in o:
        lp, lo = o["latency_cpu"]["pytorch"], o["latency_cpu"]["onnxruntime"]
        L += ["**Deployment (CPU)**", "", "| Runtime | p50 latency, 1 image | p95 | Batch throughput |", "|---|---|---|---|",
              f"| PyTorch | {lp['p50_ms']} ms | {lp['p95_ms']} ms | {lp['batch_images_per_s']} img/s |",
              f"| ONNX Runtime | {lo['p50_ms']} ms | {lo['p95_ms']} ms | {lo['batch_images_per_s']} img/s |", "",
              f"ONNX model {o['size_mb']} MB; agrees with PyTorch on {o['top1_agreement'] * 100:.2f}% of test "
              f"predictions (max probability difference {o['max_abs_prob_diff']}).", ""]
    if res.get("errors"):
        L += ["Steps that failed in this run: " + "; ".join(f"{k}: {v}" for k, v in res["errors"].items()), ""]
    diff = C.RESULTS / "diffusion.json"
    if diff.exists():
        d = json.loads(diff.read_text())
        L += ["**Diffusion augmentation (Colab GPU, see notebooks/diffusion_augmentation_colab.ipynb)**", "",
              d.get("summary", ""), ""]
    else:
        L += ["Diffusion augmentation experiment: not run yet (needs a GPU; see "
              "notebooks/diffusion_augmentation_colab.ipynb).", ""]
    return "\n".join(L)


def write_outputs(res: Dict, log=print) -> int:
    from .regress import compare, load_floors
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "metrics.json").write_text(json.dumps(res, indent=2))
    md = report_md(res)
    (C.RESULTS / "report.md").write_text("# Results\n\n" + md)
    readme = C.ROOT / "README.md"
    if readme.exists():
        s = readme.read_text()
        if START in s and END in s:
            readme.write_text(s.split(START)[0] + START + "\n" + md + "\n" + END + s.split(END)[1])
    base = C.RESULTS / "baseline.json"
    if not base.exists():
        shutil.copy(C.RESULTS / "metrics.json", base)
        log("No baseline yet: this run is now results/baseline.json.")
    try:
        from .tracking import log_run
        log_run(res)
    except Exception as e:
        log(f"(MLflow logging skipped: {e})")
    fails = compare(res, json.loads(base.read_text()), floors=load_floors())
    log("Regression gate: " + ("passed" if not fails else "FAILED\n  " + "\n  ".join(fails)))
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--rebuild-data", action="store_true")
    ap.add_argument("--no-siglip", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild report and README from results/metrics.json (e.g. after adding diffusion.json)")
    a = ap.parse_args(argv)
    if a.report_only:
        res = json.loads((C.RESULTS / "metrics.json").read_text())
        code = write_outputs(res)
        print("\n" + report_md(res))
        raise SystemExit(code)
    enc = (C.CLIP_ID,) if a.no_siglip else (C.CLIP_ID, C.SIGLIP_ID)
    res = run(a.max_images, a.epochs, enc, a.n_boot, a.rebuild_data)
    code = write_outputs(res)
    print("\n" + report_md(res))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
