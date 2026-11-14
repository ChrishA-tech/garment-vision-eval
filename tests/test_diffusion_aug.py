import numpy as np

from gve.diffusion_aug import (clip_score, evaluate_augmentation, frechet_distance, generation_prompts,
                               rare_classes, to_catalogue_format)


def test_rare_classes_and_prompts():
    assert rare_classes(["a"] * 5 + ["b"] * 2 + ["c"] * 9 + [None], k=2) == ["b", "a"]
    p = generation_prompts("Tshirts", ["Red", "Blue"], 3)
    assert len(p) == 3 and "a t-shirt in red" in p[0] and "white background" in p[0]


def test_catalogue_format_and_clip_score():
    from PIL import Image
    im = to_catalogue_format(Image.new("RGB", (512, 512), (10, 200, 10)))
    assert im.size == (60, 80) and im.getpixel((0, 0)) == (255, 255, 255)
    e = np.eye(3)
    assert clip_score(e, e) == 100.0 and clip_score(e, -e) == 0.0


def test_frechet_distance_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(400, 5))
    assert frechet_distance(a, a) < 1e-6
    assert frechet_distance(a, a + 3) > 40


def test_augmentation_protocol_uses_real_test_only():
    rng = np.random.default_rng(0)
    k, d = 4, 8
    centers = rng.normal(size=(k, d)) * 3
    def sample(cls, n, shift=0.0):
        return centers[cls] + shift + rng.normal(size=(n, d)), np.full(n, cls)
    tr = [sample(c, 60 if c < 2 else 4) for c in range(k)]          # classes 2, 3 are rare
    te = [sample(c, 40) for c in range(k)]
    sy = [sample(c, 40, shift=0.3) for c in (2, 3)]                 # helpful synthetic data
    cat = lambda parts: (np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    (Xtr, ytr), (Xte, yte), (Xs, ys) = cat(tr), cat(te), cat(sy)
    r = evaluate_augmentation(Xtr, ytr, Xte, yte, Xs, ys, ["a", "b", "c", "d"], ["c", "d"])
    assert set(r["probes"]) == {"real only", "real + synthetic", "synthetic only (rare classes) + real (others)"}
    assert r["probes"]["real + synthetic"]["rare_mean_f1"] >= r["probes"]["real only"]["rare_mean_f1"] - 0.05
    assert "rarest article types" in r["summary"]
