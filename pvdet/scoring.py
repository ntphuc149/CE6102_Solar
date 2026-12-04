"""Local re-implementation of the scorer (evaluation kit README, sections 5-8).

Data model (same as the submission format, section 3):
    gt / pred: dict[image_key -> list[{"label": str, "points": [[x, y], ...], "reason": str | None}]]
GT entries may carry an extra "category" (root-cause category) used only by the text score.

F1_TIoU is reproduced exactly from the spec. The organisers' root-cause categories and
reference sentences are hidden, so F1_TEXT can only be computed here against *proxy*
categories/references that you supply; treat it as a relative signal, not the official value.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Iterable

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALIES = ("hotspot", "crack")
MATCH_IOU = 0.5


def to_polygon(points) -> Polygon:
    """Spec 3.1: 2 points = axis-aligned rectangle, 3+ = polygon; invalid ones repaired
    with buffer(0). A polygon with zero area is 'invalid' (never overlaps/matches)."""
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        poly = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    else:
        poly = Polygon(points)
        if not poly.is_valid:
            poly = poly.buffer(0)
    return poly


def _prep(objs: list[dict]) -> list[Polygon | None]:
    """Polygon per object, or None when it is invalid (area 0)."""
    out = []
    for o in objs:
        try:
            p = to_polygon(o["points"])
        except Exception:
            p = None
        out.append(p if p is not None and not p.is_empty and p.area > 0 else None)
    return out


def _inter_matrix(gts: list[Polygon | None], preds: list[Polygon | None]) -> np.ndarray:
    """Intersection areas [len(gts) x len(preds)]; only pairs whose bounding boxes overlap
    are intersected (touching-only boxes cannot overlap)."""
    mat = np.zeros((len(gts), len(preds)))
    gi = [i for i, g in enumerate(gts) if g is not None]
    pj = [j for j, p in enumerate(preds) if p is not None]
    if not gi or not pj:
        return mat
    gb = shapely.bounds(np.array([gts[i] for i in gi], dtype=object))
    pb = shapely.bounds(np.array([preds[j] for j in pj], dtype=object))
    hit = ((gb[:, None, 0] < pb[None, :, 2]) & (pb[None, :, 0] < gb[:, None, 2]) &
           (gb[:, None, 1] < pb[None, :, 3]) & (pb[None, :, 1] < gb[:, None, 3]))
    a, b = np.nonzero(hit)
    if len(a):
        ga = np.array([gts[gi[i]] for i in a], dtype=object)
        pa = np.array([preds[pj[j]] for j in b], dtype=object)
        areas = shapely.area(shapely.intersection(ga, pa))
        mat[[gi[i] for i in a], [pj[j] for j in b]] = areas
    return mat


def _iou(a: Polygon, b: Polygon, inter: float) -> float:
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _class_terms(gts: list[Polygon | None], preds: list[Polygon | None]):
    """Spec 5 steps 1-3 for one image and one class. Returns (sum_r, sum_s)."""
    inter = _inter_matrix(gts, preds)

    sum_r = 0.0
    for gi, g in enumerate(gts):
        best, best_a = -1, 0.0
        for pi in range(len(preds)):
            if inter[gi][pi] > best_a:  # strict '>' keeps the earlier prediction on ties
                best, best_a = pi, inter[gi][pi]
        if best >= 0:
            sum_r += _iou(g, preds[best], best_a) * (best_a / g.area)

    s_by_pred: dict[int, tuple[int, float]] = {}
    for pi, p in enumerate(preds):
        best, best_a = -1, 0.0
        for gi in range(len(gts)):
            if inter[gi][pi] > best_a:
                best, best_a = gi, inter[gi][pi]
        if best < 0:
            continue
        others = [g for gi, g in enumerate(gts) if gi != best and g is not None
                  and inter[gi][pi] > 0]
        o = 0.0
        if others:
            outside_g = unary_union(others).difference(gts[best])
            o = p.intersection(outside_g).area / p.area
        s_by_pred[pi] = (best, _iou(p, gts[best], best_a) * (1 - o))

    kept: dict[int, tuple[int, float]] = {}  # gt index -> (pred index, s)
    for pi in sorted(s_by_pred):
        gi, s = s_by_pred[pi]
        if gi not in kept or s > kept[gi][1]:
            kept[gi] = (pi, s)
    return sum_r, sum(s for _, s in kept.values())


def localization_score(gt: dict, pred: dict, images: Iterable[str] | None = None) -> dict:
    """F1_TIoU over the given image list (default: every image in `gt`).
    Returns {"F1_TIoU", "F1": {class: F1_c}, "R": {...}, "P": {...}}."""
    images = list(gt) if images is None else list(images)
    n_gt, n_pred = defaultdict(int), defaultdict(int)
    sum_r, sum_s = defaultdict(float), defaultdict(float)

    for img in images:
        g_objs, p_objs = gt.get(img, []), pred.get(img, [])
        for c in CLASSES:
            gc = [o for o in g_objs if o["label"] == c]
            pc = [o for o in p_objs if o["label"] == c]
            n_gt[c] += len(gc)
            n_pred[c] += len(pc)
            if gc and pc:
                r, s = _class_terms(_prep(gc), _prep(pc))
                sum_r[c] += r
                sum_s[c] += s

    f1, rec, prec = {}, {}, {}
    for c in CLASSES:
        if n_gt[c] == 0 and n_pred[c] == 0:
            continue  # class absent from this subset: not part of the mean
        r = sum_r[c] / n_gt[c] if n_gt[c] else 0.0
        p = sum_s[c] / n_pred[c] if n_pred[c] else 0.0
        rec[c], prec[c] = r, p
        f1[c] = 2 * r * p / (r + p) if r + p > 0 else 0.0
    return {"F1_TIoU": sum(f1.values()) / len(f1) if f1 else 0.0, "F1": f1, "R": rec, "P": prec}


def match_instances(gt: dict, pred: dict, images: Iterable[str] | None = None) -> list[dict]:
    """Spec 6: one-to-one greedy matching (same image, same anomaly class, IoU >= 0.5,
    descending IoU, ties by GT order then prediction order)."""
    images = list(gt) if images is None else list(images)
    matches = []
    for img in images:
        g_objs, p_objs = gt.get(img, []), pred.get(img, [])
        for c in ANOMALIES:
            g_idx = [i for i, o in enumerate(g_objs) if o["label"] == c]
            p_idx = [i for i, o in enumerate(p_objs) if o["label"] == c]
            gp = _prep([g_objs[i] for i in g_idx])
            pp = _prep([p_objs[i] for i in p_idx])
            mat = _inter_matrix(gp, pp)
            cands = []
            for a, b in zip(*np.nonzero(mat > 0)):
                v = _iou(gp[a], pp[b], mat[a, b])
                if v >= MATCH_IOU:
                    cands.append((-v, int(a), int(b)))
            cands.sort()
            used_g, used_p = set(), set()
            for negv, a, b in cands:
                if a in used_g or b in used_p:
                    continue
                used_g.add(a)
                used_p.add(b)
                matches.append({"image": img, "label": c, "gt": g_idx[a], "pred": p_idx[b],
                                "iou": -negv})
    return matches


def aggregate_text(s_by_category: dict[str, list[float]], categories: Iterable[str]) -> dict:
    """Spec 7.5. `s_by_category`: category -> s of its matched GTs; `categories`: the set G of
    categories present in the subset's GT (matched or not)."""
    cats = list(categories)
    if not cats:
        return {"raw": 0.0, "F1_TEXT": 0.0, "m": {}}
    m = {}
    for k in cats:
        vals = s_by_category.get(k, [])
        if not vals:
            return {"raw": 0.0, "F1_TEXT": 0.0, "m": m}
        m[k] = sum(vals) / len(vals)
    if any(v <= 0 for v in m.values()):
        return {"raw": 0.0, "F1_TEXT": 0.0, "m": m}
    raw = len(m) / sum(1 / v for v in m.values())
    return {"raw": raw, "F1_TEXT": min(max((raw - 0.30) / 0.40, 0.0), 1.0), "m": m}


def bert_single_score_fn() -> Callable[[str | None, list[str]], float]:
    """Spec 7.2/7.3 scorer (needs `pip install bert-score transformers torch`; downloads
    bert-base-chinese on first use)."""
    from bert_score import BERTScorer

    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh",
                        rescale_with_baseline=True)

    def single_score(reason, refs):
        if not isinstance(reason, str) or not reason.strip():
            return 0.0
        _, _, f = scorer.score([reason.strip()], [refs])
        s = f.item()
        return s if math.isfinite(s) else 0.0

    return single_score


def text_score(gt: dict, pred: dict, refs: dict[str, list[str]],
               single_score: Callable[[str | None, list[str]], float],
               images: Iterable[str] | None = None) -> dict:
    """F1_TEXT. Every GT anomaly needs a "category" key present in `refs` (proxy references)."""
    images = list(gt) if images is None else list(images)
    cats = {o["category"] for img in images for o in gt.get(img, [])
            if o["label"] in ANOMALIES}
    s_by_cat: dict[str, list[float]] = defaultdict(list)
    for m in match_instances(gt, pred, images):
        cat = gt[m["image"]][m["gt"]]["category"]
        reason = pred[m["image"]][m["pred"]].get("reason")
        s_by_cat[cat].append(single_score(reason, refs[cat]))
    return aggregate_text(s_by_cat, cats)


def total_score(f1_tiou: float, f1_text: float) -> float:
    return 0.7 * f1_tiou + 0.3 * f1_text
