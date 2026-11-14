# Garment Vision Eval

Garment attribute recognition (article type, colour, usage) on real catalogue photos, built evaluation-first:
curated leakage-free data, three model families compared on the same held-out test set, calibration, robustness
and consistency checks, a regression gate in CI, and an ONNX model served by FastAPI in Docker.

The question it answers: **for a garment-processing product, is a zero-shot vision-language model good enough,
or do you need a probe or a fine-tuned network, and how do you know a new model is not worse before it ships?**

## Results

<!-- RESULTS:START -->
Results appear here after `python -m gve.run` (written by the run itself, never by hand).
<!-- RESULTS:END -->

Full report: [`results/report.md`](results/report.md). Data card: [`results/data_card.md`](results/data_card.md).

## What is in it

| Part | File | What it does |
|---|---|---|
| Data curation | `gve/data.py` | Downloads the dataset from Hugging Face; drops unreadable images; removes exact duplicates (md5); groups near-duplicate photos (256-bit dHash candidates confirmed by a pixel check; look-alike chains over 25 images dissolved) so a group never spans train/val/test, and fails the build if the test split is under 10%; counts groups with conflicting labels (suspected label noise); masks long-tail classes per attribute; writes a data card |
| Zero-shot VLMs | `gve/models.py` | CLIP ViT-B/32 and SigLIP base: image vs prompt-ensemble text similarity, no training |
| Linear probes | `gve/models.py` | Logistic regression on frozen CLIP / SigLIP embeddings; C chosen on the validation split |
| Fine-tuned CNN | `gve/models.py` | ImageNet ResNet-18 with one head per attribute, trained on Apple Silicon (MPS), best epoch by validation macro-F1, temperature scaling per attribute fitted on validation |
| Evaluation framework | `gve/metrics.py`, `gve/evaluate.py` | Accuracy, macro-F1, balanced accuracy, expected calibration error, 95% bootstrap intervals, per-class F1, top confusions; robustness (blur, brightness, crop, flip, JPEG) and consistency (share of predictions unchanged) |
| Regression gate | `gve/regress.py`, `thresholds.yaml` | Fails if accuracy, macro-F1 or consistency drop beyond tolerance against `results/baseline.json`, if ONNX disagrees with PyTorch, if any near-duplicate group leaks across splits, if the test split is under 10% of the data, or if the deployed model is badly calibrated. Runs in CI |
| Deployment | `gve/export.py`, `gve/api.py`, `Dockerfile` | ONNX export with a parity check and CPU latency benchmark; FastAPI `/predict` on ONNX Runtime (no PyTorch in the image) |
| Tracking | `gve/tracking.py` | Each run logged to MLflow (`mlflow ui` to browse) |
| Diffusion experiment | `gve/diffusion_aug.py`, `notebooks/diffusion_augmentation_colab.ipynb` | SD-Turbo images for the rarest article types on a free Colab GPU: CLIP score, realism gap (Fréchet distance in CLIP space vs a real-vs-real reference), and whether they help a probe on the real test split |

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m gve.run              # download, curate, train, evaluate, export, report (Apple Silicon: ~20-40 min)
python -m gve.regress          # regression gate: compare results/metrics.json with results/baseline.json
pytest -q                      # 26 tests on synthetic images (no downloads)
uvicorn gve.api:app            # then: curl -F "file=@garment.jpg" localhost:8000/predict
docker build -t garment-api . && docker run -p 8000:8000 garment-api
```

The first run becomes `results/baseline.json`. Retrain or change a model, run again, and the gate tells you if
anything got worse. To add the diffusion result, run the Colab notebook, put `diffusion.json` in `results/`, then
`python -m gve.run --report-only`.

## Limitations

- Catalogue photos (white background, 60×80 px), not photos taken in the wild: numbers here are an upper bound
  for messier inputs.
- Labels come from the retailer; near-duplicate groups with conflicting labels show they are not perfect.
- Zero-shot prompts were written once and never tuned on test data, so zero-shot scores are fair but not optimal.
- Brightness changes can legitimately change the colour label, so colour "consistency" under darker/brighter is
  partly a property of the task, not only of the model.
- No 3D geometry or garment reconstruction.

## Data and licences

Images and labels: [`ashraq/fashion-product-images-small`](https://huggingface.co/datasets/ashraq/fashion-product-images-small)
on Hugging Face (from Kaggle "Fashion Product Images (Small)", MIT). Models: OpenAI CLIP, Google SigLIP, torchvision
ResNet-18 (ImageNet weights); SD-Turbo (Stability AI Non-Commercial Research Community License) in the optional notebook.
