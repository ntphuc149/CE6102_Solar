"""Stage-2 data: per-module crop metadata, a rectified-crop Dataset and a rare-positive sampler."""
from __future__ import annotations

import csv
import json
from collections import Counter, OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler, get_worker_info

from pvdet.preprocess import ir_to_gray3
from pvdet.rectify import jitter_quad, order_quad, rectify
from pvdet.yolo_data import shape_to_quad

DEFECT = {"EO": "crack", "IR": "hotspot"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
META_COLS = ["crop_id", "frame_id", "shape_idx", "label", "y", "group", "burst_id", "fold_frame", "fold_burst",
             "fold_group", "quad", "img_path", "img_w", "img_h"]


def build_meta(train_dir: str | Path, folds_csv: str | Path, modality: str) -> tuple[pd.DataFrame, Counter]:
    """One row per module of `modality` (solar_panel + that modality's defect class). Quads are ordered with
    rectify.order_quad. Returns (meta, stats); stats counts 'dropped' (degenerate), 'other_modality' (a shape whose
    label belongs to the other modality; dropped) and non-4-vertex conversions."""
    train_dir = Path(train_dir)
    defect, stats = DEFECT[modality], Counter()
    keep = {"solar_panel", defect}
    with open(folds_csv, encoding="utf-8-sig", newline="") as f:
        frames = list(csv.DictReader(f))
    rows = []
    for fr in frames:
        fid = fr["frame_id"]
        with open(train_dir / modality / "label" / f"{fid}.json", encoding="utf-8") as f:
            d = json.load(f)
        img_path = (train_dir / modality / "image" / f"{fid}.jpg").resolve().as_posix()
        for i, s in enumerate(d["shapes"]):
            if s["label"] not in keep:
                stats[f"other_modality:{s['label']}"] += 1
                continue
            quad, kind = shape_to_quad(s["points"], d["imageWidth"], d["imageHeight"])
            if quad is None:
                stats["dropped"] += 1
                continue
            if kind != "ok":
                stats[kind] += 1
            rows.append({
                "crop_id": f"{fid}_{i}", "frame_id": fid, "shape_idx": i, "label": s["label"],
                "y": int(s["label"] == defect), "group": fr["group"], "burst_id": int(fr["burst_id"]),
                "fold_frame": int(fr["fold_frame"]), "fold_burst": int(fr["fold_burst"]),
                "fold_group": int(fr["fold_group"]),
                "quad": json.dumps(np.round(order_quad(quad), 2).tolist()),
                "img_path": img_path, "img_w": d["imageWidth"], "img_h": d["imageHeight"]})
    return pd.DataFrame(rows, columns=META_COLS), stats


def to_tensor(crop_bgr: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    """uint8 HxWx3 BGR -> float 3xHxW RGB normalised (shared by training and inference)."""
    x = torch.from_numpy(np.ascontiguousarray(crop_bgr[..., ::-1])).permute(2, 0, 1).float().div_(255.0)
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (x - m) / s


def read_frame(path: str, modality: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return ir_to_gray3(im) if modality == "IR" else im


class CropDataset(Dataset):
    """Rectified module crops. `meta` needs columns quad (JSON str or list), img_path, y.

    train=True: quad jitter `jitter=(scale, shift, rot_deg)` (stands in for detector noise), random h/v flips (the
    module is upright after rectification; no 90-degree rotation), mild gain/contrast (gentler for IR; black
    background stays black under gain, no blur, so thin cracks survive). Eval: deterministic, no jitter/flip.
    Randomness is seeded by (seed, epoch, worker id): call `set_epoch` each epoch.
    Decoding a frame (EO 1920x1080 jpg) dominates, so each worker keeps an LRU cache of `cache` decoded frames;
    sorting `meta` by frame_id (as the evaluation loader does) makes the cache hit for all modules of one frame.
    """

    def __init__(self, meta: pd.DataFrame, modality: str, out_hw=(256, 160), margin=0.1, train=False,
                 jitter=(0.1, 0.1, 3.0), hflip=True, vflip=True, color=True, seed=0, cache=4,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.modality, self.out_hw, self.margin, self.train = modality, tuple(out_hw), margin, train
        self.jitter, self.hflip, self.vflip, self.color = jitter, hflip, vflip, color
        self.seed, self.cache_size, self.mean, self.std, self.epoch = seed, cache, mean, std, 0
        self.meta = meta.reset_index(drop=True)
        self.quads = [np.asarray(json.loads(q) if isinstance(q, str) else q, dtype=np.float32)
                      for q in self.meta["quad"]]
        self.paths = self.meta["img_path"].tolist()
        self.y = self.meta["y"].to_numpy(dtype=np.float32)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._rng = None

    def __len__(self) -> int:
        return len(self.meta)

    def set_epoch(self, epoch: int) -> None:
        self.epoch, self._rng = epoch, None

    def _frame(self, path: str) -> np.ndarray:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        im = read_frame(path, self.modality)
        self._cache[path] = im
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return im

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = get_worker_info()
            self._rng = np.random.default_rng([self.seed, self.epoch, info.id if info else 0])
        return self._rng

    def crop(self, i: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """uint8 BGR crop of sample i (augmented iff train and rng/self rng available)."""
        quad = self.quads[i]
        if self.train:
            rng = rng or self._get_rng()
            quad = jitter_quad(quad, rng, *self.jitter)
        out = rectify(self._frame(self.paths[i]), quad, self.out_hw, self.margin)
        if self.train:
            if self.hflip and rng.random() < 0.5:
                out = out[:, ::-1]
            if self.vflip and rng.random() < 0.5:
                out = out[::-1]
            if self.color:
                g, c = (0.1, 0.1) if self.modality == "IR" else (0.2, 0.2)
                x = out.astype(np.float32) * rng.uniform(1 - g, 1 + g)
                mu = x.mean()
                out = np.clip((x - mu) * rng.uniform(1 - c, 1 + c) + mu, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(out)

    def __getitem__(self, i: int):
        return to_tensor(self.crop(i), self.mean, self.std), torch.tensor(self.y[i])


class BalancedSampler(Sampler):
    """Each epoch: the positives plus `neg_per_pos` random negatives per positive, shuffled.

    Default (num_samples=None): every positive exactly once and round(P * neg_per_pos) distinct negatives, so an
    epoch has P * (1 + neg_per_pos) samples. With `num_samples`, the epoch has that many samples at the same
    1 : neg_per_pos ratio (positives / negatives drawn without replacement while possible, else with replacement).
    The draw depends on (seed, epoch): call `set_epoch` each epoch (the training script does).
    """

    def __init__(self, y, neg_per_pos: float, num_samples: int | None = None, seed: int = 0):
        y = np.asarray(y)
        self.pos, self.neg = np.flatnonzero(y > 0.5), np.flatnonzero(y <= 0.5)
        if len(self.pos) == 0 or len(self.neg) == 0:
            raise ValueError("balanced sampling needs at least one positive and one negative")
        if num_samples is None:
            self.n_pos = len(self.pos)
        else:
            self.n_pos = max(1, round(num_samples / (1 + neg_per_pos)))
        self.n_neg = max(1, round(self.n_pos * neg_per_pos)) if neg_per_pos > 0 else 0
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_pos + self.n_neg

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        p = rng.choice(self.pos, self.n_pos, replace=self.n_pos > len(self.pos))
        n = rng.choice(self.neg, self.n_neg, replace=self.n_neg > len(self.neg)) if self.n_neg else self.neg[:0]
        idx = np.concatenate([p, n])
        rng.shuffle(idx)
        return iter(idx.tolist())


def balanced_sampler(meta: pd.DataFrame, neg_per_pos: float, num_samples: int | None = None,
                     seed: int = 0) -> BalancedSampler:
    """Sampler over `meta` rows (index order) drawing all positives + `neg_per_pos` negatives per positive per
    epoch; see BalancedSampler."""
    return BalancedSampler(meta["y"].to_numpy(), neg_per_pos, num_samples, seed)
