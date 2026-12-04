"""Frozen-backbone module classifier: frozen timm backbone -> [cls, mean-patch] embedding -> logistic regression.

Implements pvdet.classify_api.ModuleClassifier. Trained by scripts/train_frozen.py on the features of
scripts/extract_features.py; inference recomputes exactly the same embedding from the detector's boxes.

Embedding (recipe 'cls_mean_l2'): normalize(concat(normalize(cls), normalize(mean))), cls/mean rounded to fp16 first (the
extraction files are fp16). Feature sets: 'global' = emb, 'context' = [emb, emb - median of the OTHER modules' embeddings of
the same frame]. At inference the context median is taken over the other boxes of the image; with fewer than 2 boxes it
falls back to the stored median embedding of the training crops (training does the same for single-module frames).

Model file (joblib dict, format 1): modality, backbone, out_hw, margin, img_mean, img_std, recipe {embedding, features},
global_median (D2,), binary / category heads (see fit_head), threshold, meta (reproduction info), and optionally
backbone_state_dict (otherwise the pretrained weights are fetched by timm on load).
"""
from __future__ import annotations

import platform
from pathlib import Path

import joblib
import numpy as np
import torch

from pvdet.classifier import autocast, data_config, patch_size
from pvdet.crops import to_tensor
from pvdet.features import frame_context, normalize
from pvdet.preprocess import ir_to_gray3
from pvdet.rectify import rectify

FORMAT = 1
FEATURES = ("global", "context")
EMBEDDING = "cls_mean_l2"


def build_frozen(backbone: str, hw, pretrained: bool = True) -> torch.nn.Module:
    """Same model as scripts/extract_features.build_frozen: no head, eval mode, no grad."""
    import timm
    kw = {"num_classes": 0, "pretrained": pretrained}
    try:
        m = timm.create_model(backbone, img_size=tuple(hw), **kw)
    except TypeError:                                          # conv nets take no img_size
        m = timm.create_model(backbone, **kw)
    return m.eval().requires_grad_(False)


@torch.no_grad()
def encode_cls_mean(model: torch.nn.Module, x: torch.Tensor, patch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(cls (B,D), mean (B,D)) float32; identical to scripts/extract_features.encode without the grid."""
    f = model.forward_features(x)
    if f.ndim == 4:
        cls, fmap = model.forward_head(f, pre_logits=True), f
    else:
        npre = getattr(model, "num_prefix_tokens", 1)
        cls = f[:, 0] if npre > 0 else model.forward_head(f, pre_logits=True)
        tok = f[:, npre:]
        gh, gw = x.shape[2] // patch, x.shape[3] // patch
        fmap = tok.reshape(len(x), gh, gw, -1).permute(0, 3, 1, 2)
    return cls.float(), fmap.mean((2, 3)).float()


def embed_cls_mean(cls, mean) -> torch.Tensor:
    """Global embedding (unit norm) from raw cls / mean features (as scripts/feature_experiments.make_data)."""
    return normalize(torch.cat([normalize(cls), normalize(mean)], 1))


def make_features(emb: torch.Tensor, frame_ids, features: str) -> np.ndarray:
    """float32 design matrix of the embeddings of crops `emb` (n, D2); frame_ids groups the crops of one frame."""
    if features not in FEATURES:
        raise ValueError(f"features must be one of {FEATURES}, got {features!r}")
    if features == "global":
        return emb.numpy().astype(np.float32)
    ctx = frame_context(emb, frame_ids, "median", exclude_self=True)
    return torch.cat([emb, emb - ctx], 1).numpy().astype(np.float32)


def fit_head(X: np.ndarray, y: np.ndarray, C: float, class_weight: str | None = "balanced", max_iter: int = 300,
             binary: bool = True) -> dict:
    """Standardise + logistic regression as plain arrays. binary: classes {0, 1}, coef (1, D), P = sigmoid(score).
    Otherwise softmax over classes (coef (K, D)); a single class gives a constant head (probability 1)."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, dtype=np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    classes = np.unique(y)
    if len(classes) == 1:
        if binary:
            raise ValueError("binary head needs both classes")
        w, b = np.zeros((1, X.shape[1])), np.zeros(1)
    else:
        lr = LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter).fit((X - mu) / sd, y)
        w, b = lr.coef_, lr.intercept_
        if len(classes) == 2 and not binary:                   # softmax over 2 classes == sigmoid of the difference
            w, b = np.stack([-w[0] / 2, w[0] / 2]), np.array([-b[0] / 2, b[0] / 2])
    return {"kind": "binary" if binary else "softmax", "mean": mu.astype(np.float32), "scale": sd.astype(np.float32),
            "coef": np.asarray(w, dtype=np.float64), "intercept": np.asarray(b, dtype=np.float64),
            "classes": [c.item() if hasattr(c, "item") else c for c in classes], "C": float(C),
            "class_weight": class_weight}


def head_scores(h: dict, X: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float32) - h["mean"]) / h["scale"]
    return Z.astype(np.float64) @ h["coef"].T + h["intercept"]


def head_prob(h: dict, X: np.ndarray) -> np.ndarray:
    """P(class 1) of a binary head, (n,)."""
    return 1.0 / (1.0 + np.exp(-np.clip(head_scores(h, X)[:, 0], -500, 500)))


def head_softmax(h: dict, X: np.ndarray) -> np.ndarray:
    """(n, K) class probabilities in the order of h['classes']."""
    s = head_scores(h, X)
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def make_bundle(modality: str, info: dict, features: str, global_median, binary: dict, category: dict | None,
                threshold: float, meta: dict, backbone_state_dict: dict | None = None) -> dict:
    """The dict written by save_frozen; `info` is the extraction info.json (backbone, out_hw, margin, mean, std)."""
    import sklearn
    import timm
    b = {"format": FORMAT, "modality": modality, "backbone": info["backbone"], "out_hw": [int(v) for v in info["out_hw"]],
         "margin": float(info["margin"]), "img_mean": list(info["mean"]), "img_std": list(info["std"]),
         "recipe": {"embedding": EMBEDDING, "features": features, "context": "median_of_other_modules"},
         "global_median": np.asarray(global_median, dtype=np.float32), "binary": binary, "category": category,
         "threshold": float(threshold),
         "meta": {**meta, "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                       "timm": timm.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__}}}
    if backbone_state_dict is not None:
        b["backbone_state_dict"] = {k: v.detach().cpu() for k, v in backbone_state_dict.items()}
    return b


def save_frozen(bundle: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def _device(device) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, int) or (isinstance(device, str) and device.isdigit()):
        return torch.device(f"cuda:{device}")
    return torch.device(device)


class FrozenClassifier:
    """pvdet.classify_api.ModuleClassifier backed by a frozen backbone and logistic-regression heads."""

    def __init__(self, bundle: dict, device=None, model: torch.nn.Module | None = None, batch: int = 64):
        if bundle.get("format") != FORMAT:
            raise ValueError(f"unsupported frozen model format {bundle.get('format')!r}")
        self.bundle, self.batch = bundle, batch
        self.modality, self.backbone = bundle["modality"], bundle["backbone"]
        self.out_hw, self.margin = tuple(bundle["out_hw"]), bundle["margin"]
        self.mean, self.std = bundle["img_mean"], bundle["img_std"]
        self.features, self.threshold = bundle["recipe"]["features"], bundle["threshold"]
        self.binary, self.category = bundle["binary"], bundle.get("category")
        self.categories: list[str] = list(self.category["classes"]) if self.category else []
        self.global_median = torch.as_tensor(bundle["global_median"], dtype=torch.float32)
        self.device = _device(device)
        if model is None:
            sd = bundle.get("backbone_state_dict")
            model = build_frozen(self.backbone, self.out_hw, pretrained=sd is None)
            if sd is not None:
                model.load_state_dict(sd)
        self.model = model.to(self.device).eval()
        self.patch = patch_size(self.backbone) if "patch" in self.backbone else 1

    @torch.no_grad()
    def embed(self, img_bgr: np.ndarray, quads: list) -> torch.Tensor:
        """(n, D2) global embeddings of the boxes (same crops, transform and embedding as the training features)."""
        if self.modality == "IR":
            img_bgr = ir_to_gray3(img_bgr)
        elif img_bgr.ndim == 2:
            img_bgr = np.repeat(img_bgr[..., None], 3, axis=2)
        amp = self.device.type == "cuda"
        out = []
        for i in range(0, len(quads), self.batch):
            x = torch.stack([to_tensor(rectify(img_bgr, q, self.out_hw, self.margin), self.mean, self.std)
                             for q in quads[i:i + self.batch]]).to(self.device)
            with autocast(self.device, amp):
                cls, mean = encode_cls_mean(self.model, x, self.patch)
            out.append(embed_cls_mean(cls.cpu().half().float(), mean.cpu().half().float()))   # fp16 like the stored files
        return torch.cat(out)

    def design(self, emb: torch.Tensor) -> np.ndarray:
        """Features of the boxes of ONE image (context = median of the other boxes; stored global median if n < 2)."""
        if self.features == "global":
            return make_features(emb, None, "global")
        if len(emb) < 2:
            return torch.cat([emb, emb - self.global_median[None]], 1).numpy().astype(np.float32)
        return make_features(emb, np.zeros(len(emb), dtype=int), "context")

    def predict(self, img_bgr: np.ndarray, quads: list) -> dict:
        n, k = len(quads), len(self.categories)
        if n == 0:
            return {"prob": np.zeros(0), "cat_probs": np.zeros((0, k)) if k else None}
        X = self.design(self.embed(img_bgr, quads))
        cat = head_softmax(self.category, X) if k else None
        return {"prob": head_prob(self.binary, X), "cat_probs": cat}


def load_frozen(path, device=None) -> FrozenClassifier:
    """Load a file written by scripts/train_frozen.py (the backbone is built, pretrained weights fetched if not embedded)."""
    return FrozenClassifier(joblib.load(path), device)
