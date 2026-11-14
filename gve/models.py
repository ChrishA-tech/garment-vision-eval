"""
Three families of garment-attribute models, all behind one interface:

    predictor.predict_proba(list_of_PIL_images) -> {task: (n, n_classes) probabilities}

  ZeroShot     CLIP / SigLIP vision-language models, no training: image vs text-prompt similarity
  LinearProbe  logistic regression on frozen CLIP / SigLIP image embeddings (C chosen on the val split)
  CNNPredictor ResNet-18 (ImageNet weights) fine-tuned with one head per attribute, on MPS / CUDA / CPU
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config as C
from .images import normalize, to_uint8
from .metrics import macro_f1

Labels = Dict[str, List[str]]


def device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------ vision-language encoders
class HFEncoder:
    """CLIP or SigLIP from Hugging Face. Embeddings are L2-normalised."""

    def __init__(self, model_id: str, dev: Optional[str] = None, batch: int = 64):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch, self.model_id, self.batch = torch, model_id, batch
        self.dev = dev or device()
        self.model = AutoModel.from_pretrained(model_id).to(self.dev).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.siglip = "siglip" in model_id.lower()
        ls = getattr(self.model, "logit_scale", None)
        self.scale = float(ls.exp().item()) if ls is not None else 100.0
        self.name = model_id.split("/")[-1]

    @staticmethod
    def _tensor(out):
        if hasattr(out, "pooler_output") and not hasattr(out, "dim"):
            return out.pooler_output
        if hasattr(out, "image_embeds"):
            return out.image_embeds
        if hasattr(out, "text_embeds"):
            return out.text_embeds
        return out

    def encode_images(self, images: Sequence) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images), self.batch):
                x = self.proc(images=list(images[i:i + self.batch]), return_tensors="pt")["pixel_values"].to(self.dev)
                f = self._tensor(self.model.get_image_features(pixel_values=x)).float()
                out.append(self.torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        kw = {"padding": "max_length", "max_length": 64} if self.siglip else {"padding": True}
        with self.torch.no_grad():
            t = self.proc(text=list(texts), return_tensors="pt", truncation=True, **kw)
            t = {k: v.to(self.dev) for k, v in t.items() if k in ("input_ids", "attention_mask")}
            f = self._tensor(self.model.get_text_features(**t)).float()
            return self.torch.nn.functional.normalize(f, dim=-1).cpu().numpy()


# ------------------------------------------------------------------ prompts
ARTICLE_TEXT = {
    "Tshirts": "a t-shirt", "Shirts": "a shirt", "Tops": "a women's top", "Kurtas": "a kurta", "Kurtis": "a kurti",
    "Jeans": "jeans", "Trousers": "trousers", "Shorts": "shorts", "Track Pants": "track pants",
    "Sweatshirts": "a sweatshirt", "Jackets": "a jacket", "Dresses": "a dress", "Sweaters": "a sweater",
    "Leggings": "leggings", "Skirts": "a skirt", "Briefs": "briefs", "Bra": "a bra", "Sarees": "a saree",
    "Innerwear Vests": "an innerwear vest", "Capris": "capri pants", "Night suits": "a night suit",
    "Tunics": "a tunic", "Lounge Pants": "lounge pants", "Blazers": "a blazer", "Trunk": "swim trunks",
    "Boxers": "boxer shorts", "Dupatta": "a dupatta scarf", "Waistcoat": "a waistcoat", "Jumpsuit": "a jumpsuit",
}
USAGE_TEXT = {"Casual": "casual", "Ethnic": "traditional Indian ethnic", "Formal": "formal office",
              "Sports": "sports", "Smart Casual": "smart casual", "Party": "party", "Travel": "travel"}
TEMPLATES = {
    "articleType": ["a product photo of {}.", "a catalogue photo of {} on a white background.", "a photo of {}."],
    "baseColour": ["a product photo of a {} garment.", "a photo of {} clothing.", "a {} piece of clothing."],
    "usage": ["a product photo of {} clothing.", "a catalogue photo of {} wear.", "{} clothing."],
}


def label_text(task: str, label: str) -> str:
    if task == "articleType":
        return ARTICLE_TEXT.get(label, label.lower())
    if task == "usage":
        return USAGE_TEXT.get(label, label.lower())
    return label.lower()


def prompts(task: str, label: str) -> List[str]:
    return [t.format(label_text(task, label)) for t in TEMPLATES[task]]


# ------------------------------------------------------------------ predictors
class EmbeddingPredictor:
    """Base for predictors that work on encoder embeddings (lets evaluation reuse cached embeddings)."""
    encoder: HFEncoder

    def predict_proba(self, images) -> Dict[str, np.ndarray]:
        return self.proba_from_embeddings(self.encoder.encode_images(images))

    def proba_from_embeddings(self, emb: np.ndarray) -> Dict[str, np.ndarray]:
        raise NotImplementedError


class ZeroShot(EmbeddingPredictor):
    def __init__(self, encoder, labels: Labels):
        self.encoder, self.labels = encoder, labels
        self.name = f"{encoder.name} zero-shot"
        self.text = {}
        for task, classes in labels.items():   # average the prompt-ensemble embedding per class
            rows = []
            for c in classes:
                e = encoder.encode_texts(prompts(task, c)).mean(0)
                rows.append(e / np.linalg.norm(e))
            self.text[task] = np.stack(rows)

    def proba_from_embeddings(self, emb):
        return {t: softmax(self.encoder.scale * emb @ T.T) for t, T in self.text.items()}


class LinearProbe(EmbeddingPredictor):
    def __init__(self, encoder, labels: Labels):
        self.encoder, self.labels, self.clf, self.C = encoder, labels, {}, {}
        self.name = f"{encoder.name} linear probe"

    def fit(self, emb_tr, y_tr: Dict[str, np.ndarray], emb_va, y_va: Dict[str, np.ndarray], grid=(0.1, 1.0, 10.0)):
        from sklearn.linear_model import LogisticRegression
        for task, classes in self.labels.items():
            mt, mv = y_tr[task] >= 0, y_va[task] >= 0
            best = None
            for c in grid:
                m = LogisticRegression(C=c, max_iter=3000).fit(emb_tr[mt], y_tr[task][mt])
                p = self._full(m, emb_va[mv], len(classes)).argmax(1)
                f = macro_f1(y_va[task][mv], p, len(classes))
                if best is None or f > best[0]:
                    best = (f, c, m)
            self.C[task], self.clf[task] = best[1], best[2]
        return self

    @staticmethod
    def _full(m, X, k):
        p = np.zeros((len(X), k))
        p[:, m.classes_] = m.predict_proba(X)
        return p

    def proba_from_embeddings(self, emb):
        return {t: self._full(m, emb, len(self.labels[t])) for t, m in self.clf.items()}


def _cnn(n_classes: Dict[str, int], pretrained: bool):
    import torch
    import torchvision

    class MultiHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.resnet18(weights=w)
            feat = net.fc.in_features
            net.fc = torch.nn.Identity()
            self.backbone = net
            self.tasks = list(n_classes)
            self.heads = torch.nn.ModuleList([torch.nn.Linear(feat, n_classes[t]) for t in self.tasks])
            self.register_buffer("temperature", torch.ones(len(self.tasks)))   # set by calibrate(); exported

        def forward(self, x):
            f = self.backbone(x)
            return tuple(h(f) / self.temperature[i] for i, h in enumerate(self.heads))

    return MultiHead()


class CNNPredictor:
    def __init__(self, labels: Labels, size: Optional[int] = None, pretrained: bool = True, dev: Optional[str] = None):
        self.labels, self.size = labels, size or C.IMG_SIZE
        self.dev = dev or device()
        self.net = _cnn({t: len(c) for t, c in labels.items()}, pretrained).to(self.dev)
        self.name = "ResNet-18 fine-tuned"
        self.history: List[Dict] = []

    def _batches(self, X: np.ndarray, bs: int):
        for i in range(0, len(X), bs):
            yield X[i:i + bs]

    def fit(self, X_tr: np.ndarray, y_tr: Dict[str, np.ndarray], X_va: np.ndarray, y_va: Dict[str, np.ndarray],
            epochs: int = 6, bs: int = 64, lr: float = 3e-4, seed: int = C.SEED, log=print):
        """X: (n, H, W, 3) uint8 from images.to_uint8 (normalised per batch). y: class index, -1 = no label."""
        import copy
        import torch
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * int(np.ceil(len(X_tr) / bs))))
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.05)
        tasks = list(self.labels)
        Y = np.stack([y_tr[t] for t in tasks], 1)
        best = (-1.0, None, 0)
        for ep in range(1, epochs + 1):
            self.net.train()
            idx = rng.permutation(len(X_tr))
            t0, total = time.perf_counter(), 0.0
            for i in range(0, len(idx), bs):
                b = idx[i:i + bs]
                x = torch.from_numpy(normalize(X_tr[b])).to(self.dev)
                flip = torch.from_numpy(rng.random(len(b)) < 0.5).to(self.dev)
                x = torch.where(flip[:, None, None, None], x.flip(-1), x)        # horizontal flip
                yb = torch.from_numpy(Y[b]).long().to(self.dev)
                out = self.net(x)
                loss = sum(loss_fn(o, yb[:, j]) for j, o in enumerate(out))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += float(loss.item()) * len(b)
            probs = self.proba_from_array(X_va)
            f1 = {t: macro_f1(y_va[t][y_va[t] >= 0], probs[t][y_va[t] >= 0].argmax(1), len(self.labels[t]))
                  for t in tasks}
            mean_f1 = float(np.mean(list(f1.values())))
            self.history.append({"epoch": ep, "train_loss": round(total / len(X_tr), 4),
                                 "val_macro_f1": {t: round(v, 4) for t, v in f1.items()},
                                 "seconds": round(time.perf_counter() - t0, 1)})
            log(f"  epoch {ep}: loss {total / len(X_tr):.3f}, val macro-F1 {mean_f1:.3f}")
            if mean_f1 > best[0]:
                best = (mean_f1, copy.deepcopy(self.net.state_dict()), ep)
        self.net.load_state_dict(best[1])
        self.best_epoch = best[2]
        return self

    def calibrate(self, X_va: np.ndarray, y_va: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Temperature scaling per attribute: pick T minimising validation NLL (does not change predictions)."""
        import torch
        self.net.temperature.fill_(1.0)
        probs = self.proba_from_array(X_va)
        grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 61))
        temps = {}
        for i, t in enumerate(self.labels):
            m = y_va[t] >= 0
            logp = np.log(np.clip(probs[t][m], 1e-12, 1))          # log-softmax of logits at T=1
            best = None
            for T in grid:
                z = logp / T
                z = z - z.max(1, keepdims=True)
                nll = -(z[np.arange(m.sum()), y_va[t][m]] - np.log(np.exp(z).sum(1))).mean()
                if best is None or nll < best[0]:
                    best = (nll, T)
            temps[t] = round(float(best[1]), 4)
            self.net.temperature[i] = float(best[1])
        self.temperatures = temps
        return temps

    def proba_from_array(self, X: np.ndarray, bs: int = 256) -> Dict[str, np.ndarray]:
        import torch
        self.net.eval()
        outs = {t: [] for t in self.labels}
        with torch.no_grad():
            for xb in self._batches(X, bs):
                for t, o in zip(self.labels, self.net(torch.from_numpy(normalize(xb)).to(self.dev))):
                    outs[t].append(torch.softmax(o.float(), -1).cpu().numpy())
        return {t: np.concatenate(v) for t, v in outs.items()}

    def predict_proba(self, images) -> Dict[str, np.ndarray]:
        return self.proba_from_array(np.stack([to_uint8(im, self.size) for im in images]))

    def save(self, path):
        import torch
        torch.save({"state": self.net.state_dict(), "labels": self.labels, "size": self.size}, path)
