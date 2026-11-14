"""Synthetic stand-in for the HF fashion dataset: shapes = article type, fill = colour, border = usage.
Includes the real-world problems the curation must handle (corrupt files, duplicates, near-duplicates with
conflicting labels, non-garment rows, a rare class, label spelling variants, missing labels)."""
import io

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

SHAPES = {"Tshirts": "ellipse", "Trousers": "rect", "Dresses": "triangle", "Shirts": "tall"}
COLOURS = {"Red": (200, 30, 30), "Blue": (30, 60, 200), "Green": (30, 160, 60), "Black": (20, 20, 20),
           "Navy Blue": (20, 30, 90)}
USAGES = ("Casual", "Formal")


def draw(article, colour, usage, jitter=0, seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (60, 80), (255, 255, 255))
    d = ImageDraw.Draw(im)
    o = int(rng.integers(-jitter, jitter + 1)) if jitter else 0
    c = COLOURS[colour]
    s = SHAPES[article]
    if s == "ellipse":
        d.ellipse((10 + o, 20, 50 + o, 60), fill=c)
    elif s == "rect":
        d.rectangle((15 + o, 10, 45 + o, 70), fill=c)
    elif s == "triangle":
        d.polygon([(30 + o, 8), (8 + o, 72), (52 + o, 72)], fill=c)
    else:
        d.rectangle((22 + o, 5, 38 + o, 75), fill=c)
    if usage == "Formal":
        d.rectangle((1, 1, 58, 78), outline=(120, 120, 120), width=3)
    return im


def jpeg(im, q=90) -> bytes:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return b.getvalue()


def make_raw(n=600, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a = list(SHAPES)[i % 4]
        c = list(COLOURS)[(i // 4) % 5]
        u = USAGES[(i // 20) % 2]
        im = draw(a, c, u, jitter=6, seed=i)
        # tiny per-image noise so photos are distinct (not near-duplicates)
        arr = np.asarray(im).astype(np.int16)
        arr = np.clip(arr + rng.integers(-25, 26, arr.shape), 0, 255).astype(np.uint8)
        label_c = "Navy blue" if (c == "Navy Blue" and i % 2) else c        # spelling variant
        rows.append({"id": i, "masterCategory": "Apparel", "articleType": a, "baseColour": label_c,
                     "usage": u if i % 15 else None, "image": {"bytes": jpeg(Image.fromarray(arr)), "path": None}})
    base = rows[5]
    rows.append({**base, "id": 10_001})                                      # exact duplicate
    near = Image.open(io.BytesIO(base["image"]["bytes"]))
    rows.append({**base, "id": 10_002, "baseColour": "Blue", "image": {"bytes": jpeg(near, 40), "path": None}})  # near dup, conflicting label
    rows.append({**base, "id": 10_003, "image": {"bytes": b"not an image", "path": None}})                       # corrupt
    for k in range(3):                                                         # rare class
        rows.append({**base, "id": 10_010 + k, "articleType": "Kurtas",
                     "image": {"bytes": jpeg(draw("Shirts", "Red", "Casual", 6, 900 + k)), "path": None}})
    rows.append({**base, "id": 10_020, "masterCategory": "Footwear"})          # not a garment
    return pd.DataFrame(rows)


class FakeEncoder:
    """Deterministic stand-in for CLIP/SigLIP: colour histogram + downsampled shape, and hashed text."""
    scale = 10.0

    def __init__(self, name="fake-clip"):
        self.name = name

    def encode_images(self, images):
        out = []
        for im in images:
            a = np.asarray(im.convert("RGB").resize((16, 16)), dtype=np.float32) / 255.0
            hist = [np.histogram(a[..., ch], bins=8, range=(0, 1))[0] for ch in range(3)]
            v = np.concatenate([np.concatenate(hist) / 256.0, a.mean(2).flatten()])
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.array(out, dtype=np.float32) if out else np.zeros((0, 280), np.float32)

    def encode_texts(self, texts):
        out = []
        for t in texts:
            r = np.random.default_rng(abs(hash(t)) % (2 ** 32)).normal(size=280)
            out.append(r / np.linalg.norm(r))
        return np.array(out, dtype=np.float32)
