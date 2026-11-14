import numpy as np
import pytest

from gve import config as C
from gve.data import curate, near_duplicate_groups
from gve.images import PERTURBATIONS, decode, dhash256, preprocess, thumb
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
    df, card = curate(make_raw(400))
    assert df.groupby("group")["split"].nunique().max() == 1
    same = [decode(jpeg(draw("Tshirts", "Red", "Casual"), q)) for q in (95, 40)]
    other = decode(jpeg(draw("Dresses", "Blue", "Formal")))
    ims = same + [other]
    g, stats = near_duplicate_groups(np.stack([dhash256(i) for i in ims]), np.stack([thumb(i) for i in ims]))
    assert g[0] == g[1] != g[2]
    assert stats["pixel_confirmed_pairs"] == 1


def test_look_alike_garments_do_not_chain_into_one_group(small_classes):
    """Regression test for the first real run: similar catalogue garments chained into huge groups."""
    df, card = curate(make_raw(600))
    nd = card["near_duplicate_detection"]
    from gve import config as C
    assert nd["largest_group"] <= C.MAX_GROUP            # no giant chain survives
    assert nd["pixel_confirmed_pairs"] < nd["hash_candidate_pairs"]   # the pixel check rejects hash look-alikes
    assert card["split_fractions"]["test"] >= 0.10 and card["split_fractions"]["train"] <= 0.75


def test_oversized_groups_are_dissolved():
    h = np.zeros((30, 4), dtype=np.uint64)               # 30 identical hashes and thumbnails
    t = np.zeros((30, 16, 16, 3), dtype=np.uint8)
    g, stats = near_duplicate_groups(h, t, max_group=25)
    assert len(set(g)) == 30 and stats["oversized_groups_dissolved"] == 1 and stats["largest_dissolved_group"] == 30


def test_build_fails_loudly_if_test_split_too_small(small_classes, monkeypatch):
    from gve import config as C
    monkeypatch.setattr(C, "MIN_TEST_FRACTION", 0.9)
    with pytest.raises(ValueError, match="Test split is only"):
        curate(make_raw(200))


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
