import numpy as np
import pytest

from gve import config as C
from gve.data import curate, near_duplicate_groups
from gve.images import PERTURBATIONS, decode, dhash, hamming, preprocess
from gve.metrics import bootstrap_ci, ece, macro_f1, summarise
from synth import draw, jpeg, make_raw


def test_curation_handles_real_world_problems(small_classes):
    df, card = curate(make_raw(400))
    assert card["dropped_unreadable_or_tiny"] == 1                 # the corrupt file
    assert card["exact_duplicates_removed"] >= 1
    assert card["garment_rows"] == len(make_raw(400)) - 1          # footwear row filtered
    assert card["near_duplicate_groups_with_label_conflicts"] >= 1
    assert card["leakage_cross_split_groups"] == 0
    assert "Kurtas" not in card["classes"]["articleType"]["kept"]  # rare class masked
    assert "Navy blue" not in set(df["baseColour"].dropna())       # spelling variant normalised
    assert set(df["split"]) == {"train", "val", "test"}
    sizes = card["split_sizes"]
    assert sizes["train"] > sizes["val"] > 0 and sizes["test"] > 0


def test_near_duplicates_grouped_and_never_split(small_classes):
    df, _ = curate(make_raw(400))
    assert df.groupby("group")["split"].nunique().max() == 1
    im = draw("Tshirts", "Red", "Casual")
    a, b = dhash(decode(jpeg(im, 95))), dhash(decode(jpeg(im, 40)))
    assert hamming(a, b) <= C.NEAR_DUP_HAMMING
    g = near_duplicate_groups([a, b, a ^ 0xFFFF_0000_FFFF])
    assert g[0] == g[1] != g[2]


def test_curate_reports_missing_columns():
    import pandas as pd
    with pytest.raises(ValueError, match="missing columns"):
        curate(pd.DataFrame({"image": []}))


def test_preprocess_and_perturbations():
    im = draw("Dresses", "Blue", "Formal")
    x = preprocess(im, 64)
    assert x.shape == (3, 64, 64) and x.dtype == np.float32
    for name, f in PERTURBATIONS.items():
        assert f(im).size == im.size, name


def test_metrics_against_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 4, 300), rng.integers(0, 4, 300)
    assert macro_f1(y, p, 4) == pytest.approx(f1_score(y, p, average="macro"))
    lo, hi = bootstrap_ci(y, p, 4, n=300)["macro_f1"]
    assert lo <= macro_f1(y, p, 4) <= hi


def test_ece_is_zero_when_confidence_matches_accuracy():
    probs = np.array([[1.0, 0.0]] * 50 + [[0.0, 1.0]] * 50)
    y = np.array([0] * 50 + [1] * 50)
    assert ece(probs, y) == pytest.approx(0.0)
    over = np.array([[0.99, 0.01]] * 100)
    assert ece(over, np.array([0] * 50 + [1] * 50)) > 0.4


def test_summarise_fields():
    probs = np.eye(3)[[0, 1, 2, 0, 1, 2]] * 0.9 + 0.033
    r = summarise(probs, np.array([0, 1, 2, 0, 1, 1]), ["a", "b", "c"], n_boot=100)
    assert set(r) >= {"accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "ece", "per_class_f1",
                      "top_confusions"}
    assert r["top_confusions"][0] == {"count": 1, "true": "b", "predicted": "c"}
