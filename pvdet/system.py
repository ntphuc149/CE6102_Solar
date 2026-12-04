"""Two-stage system glue: stage-1 module boxes + stage-2 per-module classifier -> final labelled predictions.

Probabilities are computed once per image (`apply_classifier`) and cached in a table; the detector confidence and the
classifier threshold are then swept with cheap relabelling (`relabel`) and scoring (`score_system`).
"""
from __future__ import annotations

from typing import Callable, Iterable

import cv2
import numpy as np

from .scoring import CLASSES, localization_score, to_polygon

DEFECT = {"EO": "crack", "IR": "hotspot"}
PANEL = "solar_panel"

ProbTable = dict[str, dict]   # image_key -> {"boxes": list[dict], "probs": np.ndarray}


def modality_of(key: str) -> str:
    return key.split("/")[1]


def assign_labels(pred_boxes: list[dict], probs, modality: str, threshold: float) -> list[dict]:
    """Box becomes the modality's defect class when prob >= threshold, else solar_panel. Points and conf are kept."""
    defect = DEFECT[modality]
    return [{**b, "label": defect if p >= threshold else PANEL} for b, p in zip(pred_boxes, probs)]


def apply_classifier(preds: dict, clf_by_modality: dict, resolve: Callable[[str], str], det_conf: float,
                     batch: int = 64, tta: bool = False, images: Iterable[str] | None = None,
                     table: ProbTable | None = None, classify_fn: Callable | None = None) -> ProbTable:
    """Probability per box with conf >= det_conf, one batched network call per image. Modalities without a classifier
    are skipped. Pass an existing `table` to reuse it: images already in it are not re-run (use the lowest det_conf of
    a sweep first). `classify_fn(clf, img, quads, batch=, tta=)` defaults to classifier.classify_quads."""
    if classify_fn is None and clf_by_modality:
        from .classifier import classify_quads as classify_fn
    table = {} if table is None else table
    for key in (list(preds) if images is None else images):
        mod = modality_of(key)
        if key in table or mod not in clf_by_modality or key not in preds:
            continue
        boxes = [b for b in preds[key] if b.get("conf", 1.0) >= det_conf]
        probs = np.zeros(0, np.float32)
        if boxes:
            img = cv2.imread(resolve(key), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(resolve(key))
            probs = np.asarray(classify_fn(clf_by_modality[mod], img, [b["points"] for b in boxes],
                                              batch=batch, tta=tta), np.float32)
        table[key] = {"boxes": boxes, "probs": probs}
    return table


def relabel(preds: dict, table: ProbTable, images: Iterable[str], det_conf: float,
            thresholds: dict[str, float], strip_conf: bool = False) -> dict:
    """Final predictions for `images`: boxes with conf >= det_conf, labelled with the cached probabilities
    (modalities absent from `thresholds` / `table` stay solar_panel)."""
    out = {}
    for key in images:
        boxes = [b for b in preds.get(key, []) if b.get("conf", 1.0) >= det_conf]
        mod = modality_of(key)
        if mod in thresholds and key in table:
            t = table[key]
            keep = [(b, p) for b, p in zip(t["boxes"], t["probs"]) if b.get("conf", 1.0) >= det_conf]
            boxes = assign_labels([b for b, _ in keep], [p for _, p in keep], mod, thresholds[mod])
        else:
            boxes = [{**b, "label": PANEL} for b in boxes]
        out[key] = [{k: v for k, v in b.items() if not (strip_conf and k == "conf")} for b in boxes]
    return out


def oracle_labels(gt: dict, pred: dict, iou_thr: float = 0.5, images: Iterable[str] | None = None
                  ) -> tuple[dict, int]:
    """Label each predicted box with its best-IoU GT box's label (IoU >= iou_thr), else solar_panel: the result of a
    perfect classifier. Returns (labelled preds, number of boxes without a GT match)."""
    out, unmatched = {}, 0
    for key in (list(pred) if images is None else images):
        boxes, g = pred.get(key, []), gt.get(key, [])
        gp = [to_polygon(o["points"]) for o in g]
        res = []
        for b in boxes:
            p, best, lab = to_polygon(b["points"]), 0.0, None
            pb = p.bounds
            for o, q in zip(g, gp):
                if q.is_empty or p.is_empty:
                    continue
                qb = q.bounds
                if qb[0] >= pb[2] or pb[0] >= qb[2] or qb[1] >= pb[3] or pb[1] >= qb[3]:
                    continue
                u = p.union(q).area
                iou = p.intersection(q).area / u if u > 0 else 0.0
                if iou > best:
                    best, lab = iou, o["label"]
            if best < iou_thr:
                lab, unmatched = PANEL, unmatched + 1
            res.append({**b, "label": lab})
        out[key] = res
    return out, unmatched


def score_system(gt: dict, pred: dict, images: list[str]) -> dict:
    """F1 per class and F1_TIoU for EO, IR (scored independently) and both pooled.
    {"EO"|"IR"|"both": {"F1_TIoU": float, "F1": {class: f1}}} (classes absent from GT and pred are omitted)."""
    out = {}
    for name, sel in (("EO", [k for k in images if modality_of(k) == "EO"]),
                      ("IR", [k for k in images if modality_of(k) == "IR"]), ("both", list(images))):
        if sel:
            r = localization_score(gt, pred, sel)
            out[name] = {"F1_TIoU": r["F1_TIoU"], "F1": {c: r["F1"].get(c, 0.0) for c in CLASSES if c in r["F1"]}}
    return out
