"""Intensity / texture statistics of rectified module crops and the intensity-based hotspot classifier (IR).

The statistics (ir_stats_v2 etc.) are the single source of truth for training (scripts/train_intensity.py,
scripts/intensity_features.py) and inference (IntensityClassifier). The classifier is a logistic regression on the
FRAME-RELATIVE statistics: each module's statistics minus the median of the other modules of the same image ('diff'),
which is what generalised to unseen scenes in the leave-scene-out probe (docs/findings.md, run 5c and the v2 follow-up).
"""
from __future__ import annotations

import joblib
import numpy as np
import torch

import cv2

from pvdet.features import frame_context
from pvdet.frozen import fit_head, head_prob
from pvdet.preprocess import ir_to_gray3
from pvdet.rectify import rectify

FORMAT = "intensity-1"
OUT_HW = (96, 60)
MARGIN = 0.0               # module only: the surrounding region carries scene-specific cues (see findings)

IR_NAMES = ["mean", "std", "p10", "p50", "p90", "p99", "max", "p99_minus_p50", "top5_mean", "frac_above_p50_30",
            "frac_above_mean_2std", "blob_frac", "block_std", "grad_mean"]
def _grid_means(g: np.ndarray, rows: int, cols: int) -> np.ndarray:
    h, w = g.shape
    return np.array([[g[i * h // rows:(i + 1) * h // rows, j * w // cols:(j + 1) * w // cols].mean() for j in range(cols)]
                     for i in range(rows)], np.float32)


V2_NAMES = (["mean", "std", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max", "skew", "p99_minus_p50", "p95_minus_p50",
             "top5_mean", "top1_mean"] +
            ["cell_max_m_med", "cell_min_m_med", "cell_std", "cell_top3_m_med", "cell_n_gt2mad", "cell_n_gt3mad", "cell_range",
             "cell_top1_m_top2"] +
            ["col3_max", "col3_min", "col3_range", "row3_max", "row3_min", "row3_range", "col2_range", "row2_range"] +
            [f"blob_{t}" for t in (10, 20, 30, 45)] + [f"blob_mad{k}" for k in (2, 4)] +
            ["hot_frac_10", "hot_frac_30", "grad_mean", "grad_p95", "edge_frac_hot"])


def ir_stats_v2(crop_bgr: np.ndarray) -> list[float]:
    """Spatial statistics of one upright IR module crop: percentiles, a 6x4 grid of cell means (hot cells / diode strings
    show as strips: thirds of columns / rows), contiguous hot blobs relative to the module median and edge strength."""
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p = np.percentile(g, [5, 10, 25, 50, 75, 90, 95, 99])
    med = float(p[3])
    mad = float(np.median(np.abs(g - med))) + 1.0
    flat = np.sort(g.ravel())
    sd = float(g.std()) + 1e-6
    skew = float(((g - g.mean()) ** 3).mean() / sd ** 3)
    out = [float(g.mean()), sd, *map(float, p), float(g.max()), skew, float(p[7] - med), float(p[6] - med),
           float(flat[int(0.95 * len(flat)):].mean()), float(flat[int(0.99 * len(flat)):].mean())]
    cells = _grid_means(g, 6, 4)
    cm = float(np.median(cells))
    cmad = float(np.median(np.abs(cells - cm))) + 1.0
    srt = np.sort(cells.ravel())[::-1]
    out += [float(srt[0] - cm), float(srt[-1] - cm), float(cells.std()), float(srt[:3].mean() - cm),
            float((cells > cm + 2 * cmad).sum()), float((cells > cm + 3 * cmad).sum()), float(srt[0] - srt[-1]),
            float(srt[0] - srt[1])]
    col3, row3 = _grid_means(g, 1, 3).ravel(), _grid_means(g, 3, 1).ravel()
    col2, row2 = _grid_means(g, 1, 2).ravel(), _grid_means(g, 2, 1).ravel()
    out += [float(col3.max() - med), float(col3.min() - med), float(col3.max() - col3.min()),
            float(row3.max() - med), float(row3.min() - med), float(row3.max() - row3.min()),
            float(col2.max() - col2.min()), float(row2.max() - row2.min())]
    for thr in (10, 20, 30, 45):
        hot = (g > med + thr).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
        out.append(float(st[1:, cv2.CC_STAT_AREA].max() / g.size) if n > 1 else 0.0)
    for k in (2, 4):
        hot = (g > med + k * 1.4826 * mad + 5).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
        out.append(float(st[1:, cv2.CC_STAT_AREA].max() / g.size) if n > 1 else 0.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    hot_mask = g > med + 20
    out += [float((g > med + 10).mean()), float(hot_mask.mean()), float(mag.mean()), float(np.percentile(mag, 95)),
            float(mag[hot_mask].mean() / (mag.mean() + 1e-3)) if hot_mask.any() else 1.0]
    return out


EO_NAMES = ["gray_mean", "gray_std", "p5", "p95", "edge_density", "lap_var", "dark_frac", "sat_mean", "b_mean", "g_mean",
            "r_mean", "block_std", "grad_mean"]


def block_std(g: np.ndarray, n: int = 8) -> float:
    h, w = g.shape
    hs, ws = max(1, h // n), max(1, w // n)
    blocks = [g[i:i + hs, j:j + ws].mean() for i in range(0, h - hs + 1, hs) for j in range(0, w - ws + 1, ws)]
    return float(np.std(blocks))


def ir_stats(crop_bgr: np.ndarray) -> list[float]:
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p = np.percentile(g, [10, 50, 90, 99])
    flat = np.sort(g.ravel())
    top5 = float(flat[int(0.95 * len(flat)):].mean())
    hot = (g > p[1] + 30).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
    blob = float(st[1:, cv2.CC_STAT_AREA].max() / g.size) if n > 1 else 0.0
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return [float(g.mean()), float(g.std()), *map(float, p), float(g.max()), float(p[3] - p[1]), top5,
            float(hot.mean()), float((g > g.mean() + 2 * g.std()).mean()), blob, block_std(g),
            float(np.sqrt(gx ** 2 + gy ** 2).mean())]


def eo_stats(crop_bgr: np.ndarray) -> list[float]:
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gf = g.astype(np.float32)
    p5, p95 = np.percentile(gf, [5, 95])
    edges = cv2.Canny(g, 50, 150)
    lap = cv2.Laplacian(gf, cv2.CV_32F)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    gx, gy = cv2.Sobel(gf, cv2.CV_32F, 1, 0), cv2.Sobel(gf, cv2.CV_32F, 0, 1)
    b, gg, r = (float(crop_bgr[..., i].mean()) for i in range(3))
    return [float(gf.mean()), float(gf.std()), float(p5), float(p95), float((edges > 0).mean()), float(lap.var()),
            float((gf < 40).mean()), float(hsv[..., 1].mean()), b, gg, r, block_std(gf),
            float(np.sqrt(gx ** 2 + gy ** 2).mean())]


def diff_design(raw: np.ndarray, frame_ids=None, global_median: np.ndarray | None = None) -> np.ndarray:
    """raw (n, F) statistics -> raw minus the median of the OTHER modules of the same frame (frame_ids groups the rows;
    None = one frame). With fewer than two modules in a frame the stored global median is the reference."""
    raw = np.asarray(raw, dtype=np.float32)
    ids = np.zeros(len(raw), dtype=int) if frame_ids is None else np.asarray(frame_ids)
    ctx = frame_context(torch.as_tensor(raw), ids, "median", exclude_self=True).numpy()
    if global_median is not None:
        _, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
        ctx[cnt[inv] < 2] = global_median[None]
    return (raw - ctx).astype(np.float32)


class IntensityClassifier:
    """pvdet.classify_api.ModuleClassifier for IR: P(hotspot) from frame-relative intensity statistics (no categories)."""

    def __init__(self, bundle: dict):
        if bundle.get("format") != FORMAT:
            raise ValueError(f"unsupported intensity model format {bundle.get('format')!r}")
        self.bundle = bundle
        self.modality = bundle["modality"]
        self.out_hw, self.margin = tuple(bundle["out_hw"]), float(bundle["margin"])
        self.head, self.threshold = bundle["head"], float(bundle["threshold"])
        self.global_median = np.asarray(bundle["global_median"], dtype=np.float32)
        self.categories: list[str] = []

    def stats(self, img_bgr: np.ndarray, quads: list) -> np.ndarray:
        if img_bgr.ndim == 2:
            img_bgr = np.repeat(img_bgr[..., None], 3, axis=2)
        img_bgr = ir_to_gray3(img_bgr)
        return np.asarray([ir_stats_v2(rectify(img_bgr, q, self.out_hw, self.margin)) for q in quads], dtype=np.float32)

    def predict(self, img_bgr: np.ndarray, quads: list) -> dict:
        if len(quads) == 0:
            return {"prob": np.zeros(0), "cat_probs": None}
        X = diff_design(self.stats(img_bgr, quads), None, self.global_median)
        return {"prob": head_prob(self.head, X), "cat_probs": None}


def make_bundle(head: dict, threshold: float, global_median, meta: dict) -> dict:
    return {"format": FORMAT, "modality": "IR", "stats": "v2", "out_hw": list(OUT_HW), "margin": MARGIN, "head": head,
            "threshold": float(threshold), "global_median": np.asarray(global_median, dtype=np.float32), "meta": meta}


def save_intensity(bundle: dict, path) -> None:
    joblib.dump(bundle, path)


def load_intensity(path) -> IntensityClassifier:
    return IntensityClassifier(joblib.load(path))
