# Results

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
