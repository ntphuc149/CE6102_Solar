"""Stage-1 module detection with a YOLO-OBB model, in original image pixel coordinates."""
from __future__ import annotations

from pathlib import Path

import cv2

from pvdet.data import image_key
from pvdet.preprocess import ir_to_gray3


def predict_modules(weights, image_paths, modality: str, imgsz: int = 1280, conf: float = 0.05,
                    iou: float = 0.5, max_det: int = 300, device=None, batch: int = 8,
                    augment: bool = False) -> dict[str, list[dict]]:
    """{image path: [{"label": "module", "points": [[x, y]] * 4, "conf": float}]}.

    `weights` is a path or a loaded ultralytics YOLO. IR images are converted with ir_to_gray3
    (test IR is partly colormapped); arrays are passed as BGR, which ultralytics expects.
    Defaults for dense scenes (up to ~130 modules, small IR boxes): max_det=300 leaves headroom,
    conf=0.05 keeps recall high (the operating threshold is chosen on validation), and NMS
    iou=0.5 is safe because adjacent panels are rotated boxes that barely overlap.
    """
    if modality not in ("EO", "IR"):
        raise ValueError(f"modality must be EO or IR, got {modality!r}")
    if isinstance(weights, (str, Path)):
        from ultralytics import YOLO
        weights = YOLO(str(weights))
    paths = [str(p) for p in image_paths]
    out: dict[str, list[dict]] = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        imgs = []
        for p in chunk:
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(p)
            imgs.append(ir_to_gray3(im) if modality == "IR" else im)
        results = weights.predict(imgs, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
                                  device=device, augment=augment, verbose=False)
        for p, res in zip(chunk, results):
            out[p] = _result_to_preds(res)
    return out


def predict_objects(weights, image_paths, modality: str, imgsz: int = 1280, conf: float = 0.05, iou: float = 0.5,
                    max_det: int = 300, device=None, batch: int = 4, augment: bool = False) -> dict[str, list[dict]]:
    """Like predict_modules, but for a multi-class (one-stage) detector: every prediction also carries its class id
    {"points", "conf", "cls"} (0 = solar_panel, 1 = the modality's defect, see scripts/prepare_yolo.py --multiclass)."""
    if isinstance(weights, (str, Path)):
        from ultralytics import YOLO
        weights = YOLO(str(weights))
    paths = [str(p) for p in image_paths]
    out: dict[str, list[dict]] = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        imgs = []
        for p in chunk:
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(p)
            imgs.append(ir_to_gray3(im) if modality == "IR" else im)
        results = weights.predict(imgs, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, device=device,
                                  augment=augment, verbose=False)
        for p, res in zip(chunk, results):
            obb = res.obb
            if obb is None or len(obb) == 0:
                out[p] = []
                continue
            pts = obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
            confs = obb.conf.cpu().numpy().reshape(-1)
            cls = obb.cls.cpu().numpy().reshape(-1)
            out[p] = [{"points": [[float(x), float(y)] for x, y in q], "conf": float(c), "cls": int(k)}
                      for q, c, k in zip(pts, confs, cls)]
    return out


def _result_to_preds(res) -> list[dict]:
    obb = res.obb
    if obb is None or len(obb) == 0:
        return []
    pts = obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
    confs = obb.conf.cpu().numpy().reshape(-1)
    return [{"label": "module", "points": [[float(x), float(y)] for x, y in q], "conf": float(c)}
            for q, c in zip(pts, confs)]


def filter_conf(preds: dict[str, list[dict]], thr: float) -> dict[str, list[dict]]:
    return {k: [o for o in v if o["conf"] >= thr] for k, v in preds.items()}


def to_submission_keys(preds: dict[str, list[dict]], split: str, modality: str) -> dict[str, list[dict]]:
    """Image paths -> image_key(split, modality, stem); 'module' -> 'solar_panel' (stage 1 only)."""
    return {image_key(split, modality, Path(k).stem):
            [{**o, "label": "solar_panel" if o["label"] == "module" else o["label"]} for o in v]
            for k, v in preds.items()}
