"""Stage-2 module classifier: timm backbone with a single logit, loss, LLRD param groups, inference API.

Checkpoint (torch.save dict): backbone, state_dict, out_hw [h, w], margin, modality, img_mean, img_std,
pretrained_cfg_note (plus optional training extras that inference ignores).
"""
from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pvdet.crops import to_tensor
from pvdet.preprocess import ir_to_gray3
from pvdet.rectify import rectify


def patch_size(backbone: str) -> int:
    """ViT patch size from the name (patch14/patch16/...); 32 for conv nets (stride)."""
    m = re.search(r"patch(\d+)", backbone)
    return int(m.group(1)) if m else 32


def default_out_hw(backbone: str, modality: str) -> tuple[int, int]:
    """Input size snapped to the model's stride. EO crops are ~460x280 px for defects (cracks are thin: keep
    ~0.7x), IR defect modules are only ~135x90 px (anything above ~224 high is upsampling). Aspect ~1.6."""
    unit = patch_size(backbone)
    h0 = 320 if modality == "EO" else 224
    h = max(unit, round(h0 / unit) * unit)
    return h, max(unit, round(h / 1.6 / unit) * unit)


def build_model(backbone: str, pretrained: bool = True, img_size=None, drop_path: float | None = None) -> nn.Module:
    """timm model with ONE output logit (shape B x 1). `img_size` (h, w) is applied to models that accept it
    (ViT/EVA/SigLIP: position embeddings are resampled to it); conv nets ignore it."""
    import timm
    kw = {"num_classes": 1, "pretrained": pretrained}
    if drop_path:
        kw["drop_path_rate"] = drop_path
    if img_size is not None:
        try:
            return timm.create_model(backbone, img_size=tuple(img_size), **kw)
        except TypeError:
            pass
    return timm.create_model(backbone, **kw)


def pretrained_note(model: nn.Module) -> str:
    cfg = getattr(model, "pretrained_cfg", None) or {}
    keep = {k: cfg[k] for k in ("architecture", "tag", "hf_hub_id", "license", "mean", "std") if k in cfg}
    return str(keep)


def data_config(model: nn.Module) -> tuple[list[float], list[float]]:
    cfg = getattr(model, "pretrained_cfg", None) or {}
    return list(cfg.get("mean", (0.485, 0.456, 0.406))), list(cfg.get("std", (0.229, 0.224, 0.225)))


def param_groups(model: nn.Module, lr: float, wd: float, layer_decay: float = 1.0) -> list[dict]:
    """AdamW groups with weight decay off for biases/norms/tokens. layer_decay < 1 scales lr by
    layer_decay**(depth from the head) via timm's group matcher (falls back to flat lr if unsupported).
    Each group has `lr_scale`; the training loop sets group lr = schedule(step) * lr_scale."""
    if layer_decay < 1.0:
        try:
            from timm.optim import param_groups_layer_decay
            groups = param_groups_layer_decay(model, weight_decay=wd, layer_decay=layer_decay,
                                              no_weight_decay_list=getattr(model, "no_weight_decay", lambda: set())())
            for g in groups:
                g["lr_scale"] = g.get("lr_scale", 1.0)
            return groups
        except Exception as e:  # noqa: BLE001 - model without a layer matcher
            print(f"layer decay unavailable ({type(e).__name__}: {e}); using a flat lr")
    skip = set(getattr(model, "no_weight_decay", lambda: set())())
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 or n in skip else decay).append(p)
    return [{"params": decay, "weight_decay": wd, "lr_scale": 1.0},
            {"params": no_decay, "weight_decay": 0.0, "lr_scale": 1.0}]


class FocalLoss(nn.Module):
    """Binary focal loss on logits: -w_y (1-p_t)^gamma log p_t; `pos_weight` multiplies the positive term."""

    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.0):
        super().__init__()
        self.gamma, self.pos_weight = gamma, pos_weight

    def forward(self, logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logit, y = logit.float(), y.float()
        ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        pt = torch.exp(-ce)
        w = torch.where(y > 0.5, torch.full_like(y, self.pos_weight), torch.ones_like(y))
        return (w * (1 - pt) ** self.gamma * ce).mean()


class WeightedBCE(nn.Module):
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pw = torch.tensor(self.pos_weight, device=logit.device)
        return F.binary_cross_entropy_with_logits(logit.float(), y.float(), pos_weight=pw)


def make_loss(kind: str = "bce", pos_weight: float = 1.0, gamma: float = 2.0) -> nn.Module:
    if kind == "bce":
        return WeightedBCE(pos_weight)
    if kind == "focal":
        return FocalLoss(gamma, pos_weight)
    raise ValueError(f"unknown loss {kind!r}")


def make_checkpoint(model: nn.Module, backbone: str, out_hw, margin: float, modality: str, **extra) -> dict:
    mean, std = data_config(model)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return {"backbone": backbone, "state_dict": sd, "out_hw": [int(out_hw[0]), int(out_hw[1])],
            "margin": float(margin), "modality": modality, "img_mean": mean, "img_std": std,
            "pretrained_cfg_note": pretrained_note(model), **extra}


def autocast(device: torch.device, enabled: bool = True):
    """fp16 autocast on CUDA, a no-op elsewhere (old torch rejects fp16 CPU autocast even when disabled)."""
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@dataclass
class Classifier:
    model: nn.Module
    device: torch.device
    backbone: str
    out_hw: tuple[int, int]
    margin: float
    modality: str
    img_mean: list
    img_std: list


def load_classifier(path, device=None) -> Classifier:
    """Load a checkpoint written by train_classifier.py; the model is built WITHOUT downloading weights."""
    if isinstance(device, int) or (isinstance(device, str) and device.isdigit()):
        device = f"cuda:{device}"                                  # CLI-style device index
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - older torch / non-tensor extras
        ck = torch.load(path, map_location="cpu")
    out_hw = tuple(ck["out_hw"])
    model = build_model(ck["backbone"], pretrained=False, img_size=out_hw)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return Classifier(model, device, ck["backbone"], out_hw, float(ck["margin"]), ck["modality"],
                      list(ck["img_mean"]), list(ck["img_std"]))


@torch.no_grad()
def classify_quads(clf: Classifier, img_bgr: np.ndarray, quads: list, batch: int = 64, tta: bool = False) -> np.ndarray:
    """P(defect) in [0, 1] for each quad (4 corners in pixel coordinates of `img_bgr`), shape (len(quads),).
    No jitter. tta=True averages the probabilities of the original, horizontal and vertical flip."""
    if len(quads) == 0:
        return np.zeros(0, dtype=np.float32)
    if clf.modality == "IR":
        img_bgr = ir_to_gray3(img_bgr)
    elif img_bgr.ndim == 2:
        img_bgr = np.repeat(img_bgr[..., None], 3, axis=2)
    use_amp = clf.device.type == "cuda"
    probs = []
    for i in range(0, len(quads), batch):
        x = torch.stack([to_tensor(rectify(img_bgr, q, clf.out_hw, clf.margin), clf.img_mean, clf.img_std)
                         for q in quads[i:i + batch]]).to(clf.device)
        views = [x] + ([x.flip(3), x.flip(2)] if tta else [])
        p = 0
        for v in views:
            with autocast(clf.device, use_amp):
                logit = clf.model(v)
            p = p + torch.sigmoid(logit.float().reshape(len(v)))
        probs.append((p / len(views)).cpu().numpy())
    return np.concatenate(probs).astype(np.float32)
