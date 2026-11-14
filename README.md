# Garment Vision Eval

Garment attribute recognition (article type, colour, usage) on real catalogue photos, built evaluation-first:
curated leakage-free data, three model families compared on the same held-out test set, calibration, robustness
and consistency checks, a regression gate in CI, and an ONNX model served by FastAPI in Docker.

The question it answers: **for a garment-processing product, is a zero-shot vision-language model good enough,
or do you need a probe or a fine-tuned network, and how do you know a new model is not worse before it ships?**

## Results

<!-- RESULTS:START -->
Run 2026-11-14 on Darwin arm64 (mps). Test set: 3087 garment photos, split by near-duplicate group (leakage: 0 groups across splits). Brackets: 95% bootstrap confidence interval.

**articleType** (15 classes)

| Model | Accuracy | Macro-F1 | Calibration error (ECE) | Consistency under perturbation | Worst accuracy drop |
|---|---|---|---|---|---|
| clip-vit-base-patch32 zero-shot | 0.690 (0.675-0.706) | 0.694 (0.672-0.714) | 0.088 | 0.839 | 0.116 |
| clip-vit-base-patch32 linear probe | 0.915 (0.905-0.925) | 0.860 (0.839-0.880) | 0.026 | 0.911 | 0.059 |
| siglip-base-patch16-224 zero-shot | 0.779 (0.763-0.793) | 0.840 (0.820-0.857) | 0.083 | 0.883 | 0.179 |
| **siglip-base-patch16-224 linear probe** | 0.951 (0.943-0.959) | **0.928** (0.912-0.943) | 0.019 | 0.928 | 0.099 |
| ResNet-18 fine-tuned | 0.927 (0.917-0.937) | 0.890 (0.870-0.908) | 0.010 | 0.897 | 0.094 |

**baseColour** (12 classes)

| Model | Accuracy | Macro-F1 | Calibration error (ECE) | Consistency under perturbation | Worst accuracy drop |
|---|---|---|---|---|---|
| clip-vit-base-patch32 zero-shot | 0.575 (0.557-0.594) | 0.593 (0.574-0.612) | 0.046 | 0.818 | 0.046 |
| clip-vit-base-patch32 linear probe | 0.761 (0.744-0.777) | 0.738 (0.717-0.755) | 0.039 | 0.832 | 0.087 |
| siglip-base-patch16-224 zero-shot | 0.714 (0.697-0.732) | 0.716 (0.697-0.734) | 0.038 | 0.853 | 0.074 |
| **siglip-base-patch16-224 linear probe** | 0.794 (0.779-0.809) | **0.776** (0.756-0.792) | 0.028 | 0.852 | 0.128 |
| ResNet-18 fine-tuned | 0.775 (0.758-0.790) | 0.749 (0.728-0.766) | 0.029 | 0.828 | 0.079 |

**usage** (4 classes)

| Model | Accuracy | Macro-F1 | Calibration error (ECE) | Consistency under perturbation | Worst accuracy drop |
|---|---|---|---|---|---|
| clip-vit-base-patch32 zero-shot | 0.636 (0.619-0.653) | 0.584 (0.564-0.603) | 0.074 | 0.843 | 0.072 |
| clip-vit-base-patch32 linear probe | 0.902 (0.891-0.912) | 0.817 (0.796-0.835) | 0.013 | 0.916 | 0.101 |
| siglip-base-patch16-224 zero-shot | 0.779 (0.765-0.793) | 0.715 (0.694-0.733) | 0.043 | 0.880 | 0.087 |
| siglip-base-patch16-224 linear probe | 0.916 (0.906-0.926) | 0.840 (0.820-0.858) | 0.013 | 0.934 | 0.056 |
| **ResNet-18 fine-tuned** | 0.917 (0.907-0.926) | **0.848** (0.829-0.865) | 0.017 | 0.933 | 0.058 |

**Robustness of the deployed model (ResNet-18 fine-tuned)**: accuracy / share of predictions unchanged

| Attribute | blur | darker | brighter | crop_85 | hflip | jpeg_q30 |
|---|---|---|---|---|---|---|
| articleType | 0.833 / 0.830 | 0.898 / 0.912 | 0.905 / 0.934 | 0.861 / 0.863 | 0.928 / 0.949 | 0.889 / 0.893 |
| baseColour | 0.695 / 0.753 | 0.706 / 0.816 | 0.705 / 0.816 | 0.760 / 0.862 | 0.771 / 0.906 | 0.726 / 0.816 |
| usage | 0.859 / 0.890 | 0.896 / 0.948 | 0.900 / 0.963 | 0.864 / 0.902 | 0.923 / 0.973 | 0.880 / 0.922 |

Calibration of the deployed model (expected calibration error on test, before -> after temperature scaling fitted on validation): articleType 0.035 -> 0.010 (T=0.8312); baseColour 0.029 -> 0.029 (T=1.0); usage 0.024 -> 0.017 (T=0.8706).

**Deployment (CPU)**

| Runtime | p50 latency, 1 image | p95 | Batch throughput |
|---|---|---|---|
| PyTorch | 3.88 ms | 3.93 ms | 212.0 img/s |
| ONNX Runtime | 5.2 ms | 5.49 ms | 212.5 img/s |

ONNX model 44.8 MB; agrees with PyTorch on 100.00% of test predictions (max probability difference 3.49e-06).

Diffusion augmentation experiment: not run yet (needs a GPU; see notebooks/diffusion_augmentation_colab.ipynb).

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
