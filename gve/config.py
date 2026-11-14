"""Shared settings. Everything that changes a reported number lives here or in the CLI flags of gve.run."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

HF_DATASET = "ashraq/fashion-product-images-small"   # 44k product photos with attribute labels (Kaggle, MIT)
GARMENT_CATEGORIES = ("Apparel",)                    # masterCategory values kept: garments only
TASKS = ("articleType", "baseColour", "usage")       # attributes predicted
MIN_CLASS_COUNT = {"articleType": 150, "baseColour": 150, "usage": 100}   # rarer classes dropped (documented)
MAX_CLASSES = {"articleType": 15, "baseColour": 12, "usage": 6}
SPLIT = (0.70, 0.15, 0.15)                            # train / val / test, by near-duplicate group
SEED = 13
IMG_SIZE = 128                                        # CNN input (source photos are 60x80)
CLIP_ID = "openai/clip-vit-base-patch32"
SIGLIP_ID = "google/siglip-base-patch16-224"
NEAR_DUP_HAMMING = 40      # max differing bits of a 256-bit dHash for a candidate pair (cheap pre-filter)
NEAR_DUP_MAD = 5.0         # ...confirmed only if mean absolute pixel difference (0-255, 16x16 RGB) is below this
MAX_GROUP = 25             # larger "groups" are hash chains of look-alike garments, not one photo: dissolved
MIN_TEST_FRACTION = 0.10   # curation and the regression gate fail if the test split is smaller than this
