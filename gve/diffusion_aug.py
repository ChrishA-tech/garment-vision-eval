"""
Does diffusion-generated training data help the rarest garment types?

Run on a GPU (notebooks/diffusion_augmentation_colab.ipynb). The generation step needs `diffusers`;
everything else here is plain numpy / scikit-learn so it is unit-tested on CPU.

Protocol (the real test split is never used for any choice):
  1. pick the k article types with the fewest real training images
  2. generate N images per type with SD-Turbo, prompted as white-background catalogue photos
  3. prompt fidelity: CLIP score of each image against its prompt
  4. realism gap: Frechet distance in CLIP embedding space, synthetic vs real, next to the same statistic for
     two disjoint real samples of the same size (the reference for "indistinguishable")
  5. usefulness: linear probe on CLIP embeddings trained on (a) real only, (b) real + synthetic, (c) synthetic
     only; all scored on the REAL test split, overall macro-F1 and F1 on the rare classes
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .metrics import macro_f1, per_class_f1
from .models import label_text


def rare_classes(train_labels: Sequence[str], k: int = 4) -> List[str]:
    vals, counts = np.unique([v for v in train_labels if isinstance(v, str)], return_counts=True)
    return [v for _, v in sorted(zip(counts, vals))[:k]]


def generation_prompts(label: str, colours: Sequence[str], n: int) -> List[str]:
    item = label_text("articleType", label)
    return [f"professional e-commerce catalogue photo of {item} in {colours[i % len(colours)].lower()}, "
            f"single garment, centred, isolated on a plain white background, studio lighting" for i in range(n)]


def to_catalogue_format(img, size=(60, 80)):
    """Match the real data: small portrait product photo on white (keeps the comparison fair)."""
    from PIL import Image
    w, h = size
    img = img.convert("RGB")
    img.thumbnail((w, h), Image.BICUBIC)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return canvas


def clip_score(img_emb: np.ndarray, txt_emb: np.ndarray) -> float:
    """Mean CLIPScore (100 x cosine, floored at 0) between each image and its own prompt."""
    return float(np.mean(100 * np.clip((img_emb * txt_emb).sum(1), 0, None)))


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = (covmean[0] if isinstance(covmean, tuple) else covmean).real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def _probe(Xtr, ytr, Xte, yte, k, C=1.0):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
    p = np.zeros((len(Xte), k))
    p[:, m.classes_] = m.predict_proba(Xte)
    pred = p.argmax(1)
    return macro_f1(yte, pred, k), per_class_f1(yte, pred, k)


def evaluate_augmentation(emb_train, y_train, emb_test, y_test, emb_syn, y_syn, classes: List[str],
                          rare: List[str], C: float = 1.0, seed: int = 0) -> Dict:
    k = len(classes)
    rare_idx = [classes.index(r) for r in rare]
    out = {}
    for name, (X, Y) in {"real only": (emb_train, y_train),
                         "real + synthetic": (np.vstack([emb_train, emb_syn]), np.concatenate([y_train, y_syn])),
                         "synthetic only (rare classes) + real (others)": (
                             np.vstack([emb_train[~np.isin(y_train, rare_idx)], emb_syn]),
                             np.concatenate([y_train[~np.isin(y_train, rare_idx)], y_syn]))}.items():
        f1, per = _probe(X, Y, emb_test, y_test, k, C)
        out[name] = {"macro_f1": round(f1, 4), "rare_class_f1": {classes[i]: round(float(per[i]), 4) for i in rare_idx},
                     "rare_mean_f1": round(float(np.mean(per[rare_idx])), 4)}
    rng = np.random.default_rng(seed)
    n = min(len(emb_syn), len(emb_train) // 2)
    perm = rng.permutation(len(emb_train))
    real_a, real_b = emb_train[perm[:n]], emb_train[perm[n:2 * n]]
    syn = emb_syn[rng.permutation(len(emb_syn))[:n]]
    gap = {"fd_synthetic_vs_real": round(frechet_distance(syn, real_a), 4),
           "fd_real_vs_real_reference": round(frechet_distance(real_b, real_a), 4), "n_per_side": int(n)}
    delta = out["real + synthetic"]["rare_mean_f1"] - out["real only"]["rare_mean_f1"]
    summary = (f"Adding {len(emb_syn)} SD-Turbo images for the {len(rare)} rarest article types changed their mean "
               f"F1 on the real test split from {out['real only']['rare_mean_f1']:.3f} to "
               f"{out['real + synthetic']['rare_mean_f1']:.3f} ({delta:+.3f}); overall macro-F1 "
               f"{out['real only']['macro_f1']:.3f} -> {out['real + synthetic']['macro_f1']:.3f}. Replacing their real "
               f"images with synthetic ones gives {out['synthetic only (rare classes) + real (others)']['rare_mean_f1']:.3f}. "
               f"Realism gap (Frechet distance in CLIP space, n={n}): synthetic vs real {gap['fd_synthetic_vs_real']:.3f}, "
               f"real vs real {gap['fd_real_vs_real_reference']:.3f}.")
    return {"rare_classes": rare, "probes": out, "realism_gap": gap, "summary": summary}
