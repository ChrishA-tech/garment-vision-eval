"""
Garment attribute API (ONNX Runtime, CPU; no PyTorch needed at serving time).

    uvicorn gve.api:app --port 8000
    curl -F "file=@shirt.jpg" localhost:8000/predict

Uses the same preprocessing function as training and evaluation (gve.images.preprocess).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from . import config as C
from .images import decode, preprocess

MODEL = Path(os.environ.get("GVE_MODEL", C.MODELS / "garment_resnet18.onnx"))
MAX_BYTES = 5_000_000
app = FastAPI(title="Garment attribute API", version="0.1.0")
_pred = None


def predictor():
    global _pred
    if _pred is None:
        if not MODEL.exists():
            raise HTTPException(503, f"No model at {MODEL}: run `python -m gve.run` first.")
        from .export import OnnxPredictor
        _pred = OnnxPredictor(MODEL)
    return _pred


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL.exists()}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    blob = await file.read()
    if len(blob) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 5 MB.")
    img = decode(blob)
    if img is None:
        raise HTTPException(422, "Not a readable image (JPEG, PNG or WebP).")
    p = predictor()
    probs = p.proba_from_array(preprocess(img, p.size)[None])
    out = {}
    for task, pr in probs.items():
        order = np.argsort(-pr[0])[:3]
        out[task] = [{"label": p.labels[task][i], "probability": round(float(pr[0][i]), 4)} for i in order]
    return {"attributes": out}
