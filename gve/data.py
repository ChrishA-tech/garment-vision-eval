"""
Dataset construction and curation.

Source: Hugging Face `ashraq/fashion-product-images-small` (Kaggle "Fashion Product Images (Small)", MIT):
catalogue photos with attribute labels. Real-world issues handled here, each counted in the data card:

  - unreadable or tiny images                        -> dropped
  - missing / whitespace-variant labels              -> normalised; missing labels masked per task
  - exact duplicate files (md5)                      -> one copy kept; conflicting labels counted
  - near-duplicate photos (dHash, Hamming <= 4)      -> grouped; a group never spans two splits (no leakage)
  - near-duplicate groups with conflicting labels    -> counted as suspected label noise
  - rare classes (long tail)                         -> masked for that task (kept for the other tasks)

    python -m gve.data            # download, curate, write data/curated.parquet and results/data_card.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .images import decode, dhash, md5

LABEL_FIXES = {"Navy blue": "Navy Blue", "Off white": "Off White"}


# ------------------------------------------------------------------ download
def download_raw(dataset: str = C.HF_DATASET) -> pd.DataFrame:
    """Read every parquet shard of the dataset from the Hugging Face Hub (cached by huggingface_hub)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    rev = None
    files = [f for f in api.list_repo_files(dataset, repo_type="dataset") if f.endswith(".parquet")]
    if not files:   # datasets stored in another format: use the Hub's automatic parquet conversion
        rev = "refs/convert/parquet"
        files = [f for f in api.list_repo_files(dataset, repo_type="dataset", revision=rev) if f.endswith(".parquet")]
    if not files:
        raise RuntimeError(f"No parquet files found for {dataset}")
    frames = [pd.read_parquet(hf_hub_download(dataset, f, repo_type="dataset", revision=rev)) for f in sorted(files)]
    return pd.concat(frames, ignore_index=True)


def image_bytes(v) -> Optional[bytes]:
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    if isinstance(v, dict):
        b = v.get("bytes")
        return bytes(b) if b is not None else None
    return None


# ------------------------------------------------------------------ near-duplicates
def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def near_duplicate_groups(hashes: List[int], max_dist: Optional[int] = None, chunk: int = 512) -> np.ndarray:
    """Union-find over all pairs with dHash Hamming distance <= max_dist (vectorised, chunked)."""
    max_dist = C.NEAR_DUP_HAMMING if max_dist is None else max_dist
    h = np.array(hashes, dtype=np.uint64)
    n = len(h)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s in range(0, n, chunk):
        d = _popcount(h[s:s + chunk, None] ^ h[None, :])
        ii, jj = np.nonzero(d <= max_dist)
        for a, b in zip(ii + s, jj):
            if a < b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


# ------------------------------------------------------------------ curation
def curate(raw: pd.DataFrame, max_images: Optional[int] = None, seed: int = C.SEED) -> Tuple[pd.DataFrame, Dict]:
    need = {"masterCategory", "image", *C.TASKS}
    missing = need - set(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns {sorted(missing)}; has {list(raw.columns)}")
    card: Dict = {"source": C.HF_DATASET, "raw_rows": int(len(raw))}
    df = raw[raw["masterCategory"].isin(C.GARMENT_CATEGORIES)].copy()
    card["garment_rows"] = int(len(df))
    if max_images and len(df) > max_images:
        df = df.sample(max_images, random_state=seed)
        card["sampled_to"] = int(max_images)

    df["blob"] = df["image"].map(image_bytes)
    imgs = [decode(b) if b is not None else None for b in df["blob"]]
    ok = np.array([im is not None and min(im.size) >= 20 for im in imgs])
    card["dropped_unreadable_or_tiny"] = int((~ok).sum())
    df = df[ok].copy()
    imgs = [im for im, k in zip(imgs, ok) if k]

    for t in C.TASKS:  # normalise labels
        s = df[t].astype("string").str.strip()
        s = s.replace({"": pd.NA, "NA": pd.NA, "nan": pd.NA}).replace(LABEL_FIXES)
        df[t] = s

    # exact duplicates
    df["md5"] = [md5(b) for b in df["blob"]]
    conflicts = 0
    for _, g in df.groupby("md5"):
        if len(g) > 1 and any(g[t].nunique(dropna=True) > 1 for t in C.TASKS):
            conflicts += 1
    keep = ~df["md5"].duplicated()
    card["exact_duplicates_removed"] = int((~keep).sum())
    card["exact_duplicate_label_conflicts"] = conflicts
    imgs = [im for im, k in zip(imgs, keep) if k]
    df = df[keep].reset_index(drop=True)

    # near duplicates -> groups
    df["dhash"] = [dhash(im) for im in imgs]
    df["group"] = near_duplicate_groups(df["dhash"].tolist())
    sizes = df["group"].value_counts()
    card["near_duplicate_groups"] = int((sizes > 1).sum())
    card["images_in_near_duplicate_groups"] = int(sizes[sizes > 1].sum())
    noisy = 0
    for _, g in df[df["group"].isin(sizes[sizes > 1].index)].groupby("group"):
        if any(g[t].nunique(dropna=True) > 1 for t in C.TASKS):
            noisy += 1
    card["near_duplicate_groups_with_label_conflicts"] = noisy

    # rare classes -> masked per task
    card["classes"] = {}
    for t in C.TASKS:
        counts = df[t].value_counts()
        kept = [c for c in counts.index if counts[c] >= C.MIN_CLASS_COUNT[t]][: C.MAX_CLASSES[t]]
        masked = int(df[t].notna().sum() - df[t].isin(kept).sum())
        df[t] = df[t].where(df[t].isin(kept))
        card["classes"][t] = {"kept": sorted(kept), "masked_rows": masked, "missing_rows": int(df[t].isna().sum())}
    df = df[df[list(C.TASKS)].notna().any(axis=1)].reset_index(drop=True)

    df["split"] = group_split(df, seed=seed)
    card["leakage_cross_split_groups"] = int(df.groupby("group")["split"].nunique().gt(1).sum())
    card["split_sizes"] = df["split"].value_counts().reindex(["train", "val", "test"]).fillna(0).astype(int).to_dict()
    card["final_rows"] = int(len(df))
    card["class_counts"] = {t: {s: df[df.split == s][t].value_counts().to_dict() for s in ("train", "val", "test")}
                            for t in C.TASKS}
    return df[["id" if "id" in df.columns else "md5", "blob", *C.TASKS, "group", "split", "dhash"]], card


def group_split(df: pd.DataFrame, fracs=None, seed: int = C.SEED) -> pd.Series:
    """Assign whole near-duplicate groups to splits, stratified by the group's article type."""
    fracs = fracs or C.SPLIT
    rng = np.random.default_rng(seed)
    first = df.groupby("group").head(1).set_index("group")
    strata = first[C.TASKS[0]].fillna("__missing__")
    sizes = df["group"].value_counts()
    assign = {}
    for _, gs in strata.groupby(strata):
        groups = list(gs.index)
        rng.shuffle(groups)
        total = sum(sizes[g] for g in groups)
        acc = 0
        for g in groups:
            pos = acc / max(total, 1)
            assign[g] = "train" if pos < fracs[0] else ("val" if pos < fracs[0] + fracs[1] else "test")
            acc += sizes[g]
    return df["group"].map(assign)


def data_card_md(card: Dict) -> str:
    L = ["# Data card", "", f"Source: Hugging Face `{card['source']}` (garments only: masterCategory Apparel).", "",
         "| Step | Count |", "|---|---|",
         f"| Raw rows | {card['raw_rows']:,} |", f"| Garment rows | {card['garment_rows']:,} |"]
    if "sampled_to" in card:
        L.append(f"| Random sample used | {card['sampled_to']:,} |")
    L += [f"| Unreadable or tiny images dropped | {card['dropped_unreadable_or_tiny']:,} |",
          f"| Exact duplicates removed | {card['exact_duplicates_removed']:,} "
          f"({card['exact_duplicate_label_conflicts']} with conflicting labels) |",
          f"| Near-duplicate groups (kept within one split) | {card['near_duplicate_groups']:,} groups, "
          f"{card['images_in_near_duplicate_groups']:,} images |",
          f"| Near-duplicate groups with conflicting labels (suspected label noise) | "
          f"{card['near_duplicate_groups_with_label_conflicts']:,} |",
          f"| Groups spanning two splits (leakage) | {card['leakage_cross_split_groups']} |",
          f"| Final images | {card['final_rows']:,} (train {card['split_sizes']['train']:,}, val "
          f"{card['split_sizes']['val']:,}, test {card['split_sizes']['test']:,}) |", ""]
    for t, c in card["classes"].items():
        L.append(f"**{t}**: {len(c['kept'])} classes kept ({', '.join(c['kept'])}); "
                 f"{c['masked_rows']:,} rows with rarer classes and {c['missing_rows'] - c['masked_rows']:,} "
                 f"rows without a label are excluded for this attribute only.")
        L.append("")
    return "\n".join(L)


def load_curated(path: Optional[Path] = None) -> pd.DataFrame:
    path = path or C.DATA_DIR / "curated.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m gve.data` first.")
    return pd.read_parquet(path)


def build(max_images: Optional[int] = None, raw: Optional[pd.DataFrame] = None, out_dir: Optional[Path] = None,
          results: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict]:
    out_dir, results = out_dir or C.DATA_DIR, results or C.RESULTS
    raw = download_raw() if raw is None else raw
    df, card = curate(raw, max_images=max_images)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "curated.parquet", index=False)
    (results / "data_card.json").write_text(json.dumps(card, indent=2, default=int))
    (results / "data_card.md").write_text(data_card_md(card))
    return df, card


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=None, help="random sample of garment rows (default: all)")
    ap.add_argument("--raw", type=Path, help="a local parquet file instead of downloading")
    a = ap.parse_args(argv)
    _, card = build(a.max_images, raw=pd.read_parquet(a.raw) if a.raw else None)
    print(data_card_md(card))


if __name__ == "__main__":
    main()
