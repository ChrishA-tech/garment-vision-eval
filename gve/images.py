"""Image decoding, hashing, preprocessing and robustness perturbations (numpy + PIL only)."""
from __future__ import annotations

import hashlib
import io
from typing import Callable, Dict, Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode(blob: bytes) -> Optional[Image.Image]:
    """Return an RGB image, or None if the bytes are not a readable image."""
    try:
        with Image.open(io.BytesIO(blob)) as im:
            im.verify()
        im = Image.open(io.BytesIO(blob))
        im.load()
        return im.convert("RGB")
    except Exception:
        return None


def md5(blob: bytes) -> str:
    return hashlib.md5(blob).hexdigest()


def dhash(img: Image.Image, size: int = 8) -> int:
    """64-bit difference hash: robust to resizing and recompression, used for near-duplicate detection."""
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dhash256(img: Image.Image) -> np.ndarray:
    """256-bit difference hash as 4 uint64 words (16x16 gradients): far fewer collisions than 64 bits."""
    g = np.asarray(square_pad(img).convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten()).view(">u8").astype(np.uint64)


def thumb(img: Image.Image, size: int = 16) -> np.ndarray:
    """Small RGB thumbnail used to confirm near-duplicates pixel by pixel."""
    return np.asarray(square_pad(img).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def square_pad(img: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    """Pad to a square on the product-photo white background, so garments are not distorted."""
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def to_uint8(img: Image.Image, size: int) -> np.ndarray:
    """Square-pad and resize: HWC uint8 (compact storage for whole splits)."""
    return np.asarray(square_pad(img).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def normalize(x: np.ndarray) -> np.ndarray:
    """uint8 HWC (single image or batch) -> float32 CHW normalised. Already-normalised float input passes through."""
    if x.dtype != np.uint8:
        return x.astype(np.float32, copy=False)
    f = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(np.moveaxis(f, -1, -3))


def preprocess(img: Image.Image, size: int) -> np.ndarray:
    """The single preprocessing path used in training, evaluation, ONNX and the API: CHW float32."""
    return normalize(to_uint8(img, size))


def _crop(img: Image.Image, frac: float = 0.85) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BILINEAR)


PERTURBATIONS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    "blur": lambda im: im.filter(ImageFilter.GaussianBlur(radius=1.2)),
    "darker": lambda im: ImageEnhance.Brightness(im).enhance(0.75),
    "brighter": lambda im: ImageEnhance.Brightness(im).enhance(1.25),
    "crop_85": _crop,
    "hflip": ImageOps.mirror,
    "jpeg_q30": lambda im: _jpeg(im, 30),
}


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
