"""End-to-end inference: stage-1 detector -> stage-2 classifier (+ category) -> root-cause text -> submission dict.

Everything model-specific comes from a JSON config (see docs/pipeline.md):
    {"detector":   {"EO": {"weights", "imgsz", "conf", "iou", "max_det", "batch"}, "IR": {...}},
     "classifier": {"EO": {"type": "finetuned"|"frozen"|"none", "path", "threshold", "tta"}, "IR": {...}},
     "text":       {"table": "text_table.json", "min_category_conf": 0.0}}
Components are pluggable: `Pipeline` takes detector callables and classifier objects (pvdet.classify_api.ModuleClassifier)
directly, `build_pipeline` creates them from the config, `register_classifier` adds a new classifier `type`.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from pvdet.classify_api import check_output

MODALITIES = ("EO", "IR")
DEFECT = {"EO": "crack", "IR": "hotspot"}
PANEL = "solar_panel"
LABELS = (PANEL, "hotspot", "crack")
MAX_REASON = 500
MAX_OBJECTS = 500

DETECTOR_DEFAULTS = {"imgsz": 1280, "conf": 0.3, "iou": 0.5, "max_det": 300, "batch": 4, "augment": False}
CLASSIFIER_DEFAULTS = {"type": "none", "path": None, "threshold": 0.5, "tta": False, "batch": 64}
TEXT_DEFAULTS = {"table": None, "min_category_conf": 0.0}


# ----------------------------------------------------------------------------------------------- config
def _resolve(p, base: Path | None):
    """Relative paths are taken as given when they exist from the cwd, else relative to the config file."""
    if p is None:
        return None
    q = Path(p)
    if q.is_absolute() or q.exists() or base is None:
        return str(q)
    return str(base / q)


def _merge(section: str, given, defaults: dict, required: tuple = ()) -> dict:
    if not isinstance(given, dict):
        raise ValueError(f"config {section}: expected an object, got {type(given).__name__}")
    unknown = set(given) - set(defaults) - set(required)
    if unknown:
        raise ValueError(f"config {section}: unknown keys {sorted(unknown)}")
    for k in required:
        if k not in given:
            raise ValueError(f"config {section}: missing key {k!r}")
    return {**defaults, **given}


def validate_config(cfg: dict, base: Path | None = None) -> dict:
    """Validated copy of `cfg` with defaults filled in and paths resolved. Raises ValueError with a clear message."""
    if not isinstance(cfg, dict):
        raise ValueError("config must be a JSON object")
    unknown = set(cfg) - {"detector", "classifier", "text"}
    if unknown:
        raise ValueError(f"config: unknown top-level keys {sorted(unknown)}")
    det_in, cls_in = cfg.get("detector"), cfg.get("classifier", {})
    if not isinstance(det_in, dict):
        raise ValueError("config: 'detector' section is required (keys EO and IR)")
    if not isinstance(cls_in, dict):
        raise ValueError("config: 'classifier' must be an object")
    for sect, d in (("detector", det_in), ("classifier", cls_in)):
        bad = set(d) - set(MODALITIES)
        if bad:
            raise ValueError(f"config {sect}: unknown modalities {sorted(bad)} (use EO / IR)")
    out = {"detector": {}, "classifier": {}}
    for m in MODALITIES:
        if m not in det_in:
            raise ValueError(f"config detector: modality {m} is missing")
        d = _merge(f"detector.{m}", det_in[m], DETECTOR_DEFAULTS, required=("weights",))
        if not isinstance(d["weights"], str) or not d["weights"]:
            raise ValueError(f"config detector.{m}.weights must be a non-empty path")
        d["weights"] = _resolve(d["weights"], base)
        if int(d["imgsz"]) <= 0 or int(d["batch"]) <= 0 or int(d["max_det"]) <= 0:
            raise ValueError(f"config detector.{m}: imgsz, batch and max_det must be positive")
        if not 0.0 <= float(d["conf"]) <= 1.0 or not 0.0 <= float(d["iou"]) <= 1.0:
            raise ValueError(f"config detector.{m}: conf and iou must be in [0, 1]")
        out["detector"][m] = d
        c = _merge(f"classifier.{m}", cls_in.get(m, {}), CLASSIFIER_DEFAULTS)
        if c["type"] not in CLASSIFIER_FACTORIES:
            raise ValueError(f"config classifier.{m}.type {c['type']!r} not in {sorted(CLASSIFIER_FACTORIES)}")
        if c["type"] != "none":
            if not c["path"]:
                raise ValueError(f"config classifier.{m}: 'path' is required for type {c['type']!r}")
            c["path"] = _resolve(c["path"], base)
        if not 0.0 <= float(c["threshold"]) <= 1.0:
            raise ValueError(f"config classifier.{m}.threshold must be in [0, 1]")
        out["classifier"][m] = c
    t = _merge("text", cfg.get("text", {}), TEXT_DEFAULTS)
    if not 0.0 <= float(t["min_category_conf"]) <= 1.0:
        raise ValueError("config text.min_category_conf must be in [0, 1]")
    t["table"] = _resolve(t["table"], base)
    if t["table"] is None and any(c["type"] != "none" for c in out["classifier"].values()):
        raise ValueError("config text.table is required when a classifier is enabled (defect boxes need a reason)")
    out["text"] = t
    return out


def load_config(path) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8-sig") as f:
        return validate_config(json.load(f), path.resolve().parent)


def load_text_table(path_or_dict, base: Path | None = None) -> dict:
    """Load and validate the output of scripts/make_text_table.py."""
    if isinstance(path_or_dict, dict):
        t = path_or_dict
    else:
        with open(path_or_dict, encoding="utf-8-sig") as f:
            t = json.load(f)
    for k in ("categories", "modality", "default"):
        if k not in t:
            raise ValueError(f"text table: missing key {k!r}")
    for c, s in t["categories"].items():
        if not isinstance(s, str) or not s.strip() or len(s) > MAX_REASON:
            raise ValueError(f"text table: sentence of {c!r} must be a non-empty string of <= {MAX_REASON} characters")
        if t["modality"].get(c) not in MODALITIES:
            raise ValueError(f"text table: category {c!r} has no valid modality")
    for m in MODALITIES:
        if t["default"].get(m) not in t["categories"] or t["modality"][t["default"][m]] != m:
            raise ValueError(f"text table: default[{m}] must be a category of modality {m}")
    return t


# ------------------------------------------------------------------------------------------ classifiers
class FinetunedClassifier:
    """ModuleClassifier over a checkpoint of scripts/train_classifier.py (single logit, no category head)."""

    def __init__(self, path, device=None, tta: bool = False, batch: int = 64):
        from pvdet.classifier import load_classifier
        self.clf = load_classifier(path, device)
        self.modality = self.clf.modality
        self.categories: list[str] = []
        self.tta, self.batch = tta, batch

    def predict(self, img_bgr: np.ndarray, quads: list) -> dict:
        from pvdet.classifier import classify_quads
        p = classify_quads(self.clf, img_bgr, quads, batch=self.batch, tta=self.tta)
        return {"prob": np.asarray(p, dtype=np.float64), "cat_probs": None}


def _make_finetuned(spec: dict, modality: str, device):
    return FinetunedClassifier(spec["path"], device, bool(spec.get("tta", False)), int(spec.get("batch", 64)))


def _make_frozen(spec: dict, modality: str, device):
    try:
        from pvdet.frozen import load_frozen
    except ImportError as e:
        raise RuntimeError("classifier type 'frozen' needs pvdet/frozen.py (load_frozen), which could not be "
                           f"imported: {e}") from e
    return load_frozen(spec["path"], device=device)


def _make_intensity(spec: dict, modality: str, device):
    from pvdet.intensity import load_intensity
    return load_intensity(spec["path"])


CLASSIFIER_FACTORIES: dict[str, Callable] = {"finetuned": _make_finetuned, "frozen": _make_frozen,
                                             "intensity": _make_intensity,
                                             "none": lambda spec, modality, device: None}


def register_classifier(type_name: str, factory: Callable) -> None:
    """Plug in a new classifier type: factory(spec, modality, device) -> ModuleClassifier (or None)."""
    CLASSIFIER_FACTORIES[type_name] = factory


def load_module_classifier(spec: dict, modality: str, device=None):
    """Classifier object for `spec` (a classifier.<modality> config entry); None for type 'none'."""
    t = spec.get("type", "none")
    if t not in CLASSIFIER_FACTORIES:
        raise ValueError(f"unknown classifier type {t!r}; known: {sorted(CLASSIFIER_FACTORIES)}")
    clf = CLASSIFIER_FACTORIES[t](spec, modality, device)
    if clf is not None and getattr(clf, "modality", modality) != modality:
        raise ValueError(f"classifier {spec.get('path')} is for modality {clf.modality}, config slot is {modality}")
    return clf


class YoloDetector:
    """Stage-1 detector: callable(paths) -> {path: [{"points": 4x2, "conf": float}]}; the model is loaded once."""

    def __init__(self, spec: dict, modality: str, device=None):
        from ultralytics import YOLO
        self.spec, self.modality, self.device = spec, modality, device
        self.model = YOLO(spec["weights"])

    def __call__(self, paths: list[str]) -> dict[str, list[dict]]:
        from pvdet.infer import predict_modules
        s = self.spec
        return predict_modules(self.model, paths, self.modality, int(s["imgsz"]), float(s["conf"]), float(s["iou"]),
                               int(s["max_det"]), self.device, int(s["batch"]), bool(s.get("augment", False)))


# ------------------------------------------------------------------------------------------------ pipeline
def _fl(v) -> float:
    return float(v)


def make_objects(boxes: list[dict], prob, cat_probs, categories: list[str], modality: str, threshold: float,
                 table: dict | None, min_category_conf: float = 0.0) -> tuple[list[dict], list[str | None]]:
    """Submission objects for one image. `prob` None means no classifier: every box stays solar_panel.
    Returns (objects, category name or None per object)."""
    objs, cats = [], []
    for i, b in enumerate(boxes):
        pts = [[_fl(x), _fl(y)] for x, y in b["points"]]
        if prob is not None and prob[i] >= threshold:
            if table is None:
                raise ValueError("a text table is required to label defect boxes")
            cat = table["default"][modality]
            if cat_probs is not None and len(categories):
                j = int(np.argmax(cat_probs[i]))
                if cat_probs[i][j] >= min_category_conf:
                    cat = categories[j]
            objs.append({"label": DEFECT[modality], "points": pts, "reason": table["categories"][cat]})
            cats.append(cat)
        else:
            objs.append({"label": PANEL, "points": pts})
            cats.append(None)
    return objs, cats


class Pipeline:
    def __init__(self, cfg: dict, detectors: dict, classifiers: dict | None = None, table: dict | None = None):
        """cfg: validated config; detectors: {modality: callable(paths) -> {path: [{"points", "conf"}]}};
        classifiers: {modality: ModuleClassifier or None}; table: loaded text table."""
        self.cfg, self.detectors = cfg, detectors
        self.classifiers = {m: (classifiers or {}).get(m) for m in MODALITIES}
        self.table = table
        for m in MODALITIES:
            if m not in detectors:
                raise ValueError(f"no detector for {m}")
            clf = self.classifiers[m]
            if clf is None:
                continue
            if table is None:
                raise ValueError("a text table is required when a classifier is enabled")
            for c in clf.categories:
                if c not in table["categories"] or table["modality"][c] != m:
                    raise ValueError(f"classifier {m} category {c!r} is not a {m} category of the text table")
        self.stats = {"time": Counter(), "labels": Counter(), "categories": Counter(), "boxes": Counter(),
                      "images": Counter()}
        self.failures: list[tuple[str, str]] = []
        self.scores: dict[str, dict] = {}       # per image key: every kept box with its classifier scores (for offline re-thresholding)

    def _detect(self, mod: str, paths: list[str]) -> dict:
        """Detections per path; a failing batch is retried image by image so one bad file loses only itself."""
        try:
            return self.detectors[mod](paths)
        except Exception:  # noqa: BLE001
            res = {}
            for p in paths:
                try:
                    res.update(self.detectors[mod]([p]))
                except Exception as e:  # noqa: BLE001
                    res[p] = e
            return res

    def _classify(self, mod: str, path: str, boxes: list[dict]):
        clf = self.classifiers[mod]
        if clf is None or not boxes:
            return None, None
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        out = check_output(clf.predict(img, [b["points"] for b in boxes]), len(boxes), len(clf.categories))
        return out["prob"], out["cat_probs"]

    def process(self, mod: str, key_paths: list[tuple[str, str]]) -> dict[str, list[dict]]:
        """Predictions for one batch of (key, path) of one modality. Never raises for a single image."""
        spec_c = self.cfg["classifier"][mod]
        thr, mcc = float(spec_c["threshold"]), float(self.cfg["text"]["min_category_conf"])
        t0 = time.time()
        dets = self._detect(mod, [p for _, p in key_paths])
        self.stats["time"]["detect"] += time.time() - t0
        out = {}
        for key, path in key_paths:
            d = dets.get(path)
            if d is None or isinstance(d, Exception):
                self.failures.append((key, f"detector: {d!r}" if d is not None else "detector: no result"))
                out[key] = []
                continue
            boxes = [b for b in d if b["conf"] >= float(self.cfg["detector"][mod]["conf"])]
            t0 = time.time()
            try:
                prob, cp = self._classify(mod, path, boxes)
            except Exception as e:  # noqa: BLE001 - keep the stage-1 boxes as solar_panel
                self.failures.append((key, f"classifier (boxes kept as solar_panel): {type(e).__name__}: {e}"))
                prob, cp = None, None
            self.stats["time"]["classify"] += time.time() - t0
            clf = self.classifiers[mod]
            self.scores[key] = {"mod": mod, "boxes": [
                {"points": [[_fl(x), _fl(y)] for x, y in b["points"]], "conf": _fl(b["conf"]),
                 "prob": None if prob is None else _fl(prob[i]),
                 "cat": None if cp is None else [_fl(v) for v in cp[i]]} for i, b in enumerate(boxes)]}
            objs, cats = make_objects(boxes, prob, cp, clf.categories if clf else [], mod, thr, self.table, mcc)
            out[key] = objs
            self.stats["images"][mod] += 1
            self.stats["boxes"][mod] += len(objs)
            for o, c in zip(objs, cats):
                self.stats["labels"][(mod, o["label"])] += 1
                if c is not None:
                    self.stats["categories"][c] += 1
        return out

    def run(self, items: list[tuple[str, str]], progress: Callable | None = None) -> dict[str, list[dict]]:
        """items: [(key, image path)], key 'split/MOD/image/name.jpg'. Returns {key: objects} for every key."""
        sub: dict[str, list[dict]] = {}
        for mod in MODALITIES:
            todo = [(k, p) for k, p in items if k.split("/")[1] == mod]
            step = max(1, int(self.cfg["detector"][mod]["batch"]))
            for i in range(0, len(todo), step):
                sub.update(self.process(mod, todo[i:i + step]))
                if progress:
                    progress(mod, min(i + step, len(todo)), len(todo))
        for k, _ in items:
            sub.setdefault(k, [])
        return sub


def build_pipeline(cfg: dict, device=None) -> Pipeline:
    """Create the real detectors / classifiers / text table from a validated config."""
    table = load_text_table(cfg["text"]["table"]) if cfg["text"]["table"] else None
    detectors = {m: YoloDetector(cfg["detector"][m], m, device) for m in MODALITIES}
    classifiers = {m: load_module_classifier(cfg["classifier"][m], m, device) for m in MODALITIES}
    return Pipeline(cfg, detectors, classifiers, table)


# ---------------------------------------------------------------------------------------- output checks
def validate_submission(sub: dict, keys: list[str] | None = None) -> list[str]:
    """Problems (empty list = fine) following the kit's rules; also requires every key in `keys`."""
    bad = []
    if keys is not None:
        missing = [k for k in keys if k not in sub]
        extra = [k for k in sub if k not in set(keys)]
        if missing:
            bad.append(f"{len(missing)} keys missing, e.g. {missing[:3]}")
        if extra:
            bad.append(f"{len(extra)} unknown keys, e.g. {extra[:3]}")
    for k, objs in sub.items():
        if not isinstance(objs, list):
            bad.append(f"{k}: value is not a list")
            continue
        if len(objs) > MAX_OBJECTS:
            bad.append(f"{k}: {len(objs)} objects > {MAX_OBJECTS}")
        for j, o in enumerate(objs):
            where = f"{k}[{j}]"
            if not isinstance(o, dict) or o.get("label") not in LABELS:
                bad.append(f"{where}: invalid label {o.get('label') if isinstance(o, dict) else o!r}")
                continue
            pts = o.get("points")
            if not isinstance(pts, list) or not 2 <= len(pts) <= 100:
                bad.append(f"{where}: points must be a list of 2..100 vertices")
            else:
                for p in pts:
                    if (not isinstance(p, (list, tuple)) or len(p) != 2 or
                            not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                                    and abs(v) <= 1e6 for v in p)):
                        bad.append(f"{where}: bad vertex {p!r}")
                        break
            r = o.get("reason")
            if o["label"] != PANEL:
                if r is not None and (not isinstance(r, str) or len(r) > MAX_REASON):
                    bad.append(f"{where}: reason must be a string of <= {MAX_REASON} characters")
            elif "reason" in o:
                bad.append(f"{where}: solar_panel must not carry a reason")
    return bad


def write_submission(sub: dict, path, keys: list[str] | None = None) -> None:
    """Validate, convert numbers to python floats and write UTF-8 without BOM (allow_nan=False)."""
    problems = validate_submission(sub, keys)
    if problems:
        raise ValueError("invalid submission:\n  " + "\n  ".join(problems[:20]))
    clean = {k: [{**o, "points": [[float(x), float(y)] for x, y in o["points"]]} for o in v] for k, v in sub.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(clean, f, allow_nan=False, ensure_ascii=False)
