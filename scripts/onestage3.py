"""One-stage defect detectors trained on WHOLE images (baseline-like recipe), three dataset layouts.

    python scripts/onestage3.py prepare --data DIR --out OUT --modalities EO IR [--crop]     # joint EO+IR dataset
    python scripts/onestage3.py prepare --data DIR --out OUT --modalities EO --crop          # one modality
    python scripts/onestage3.py train --dataset OUT --model yolo26m-obb.pt --epochs 200 --imgsz 1280 --device 0,1 --name X
    python scripts/onestage3.py predict --weights best.pt --data DIR --modalities EO IR --imgsz 1280 [--crop] --out dets.json

Classes are the same in every layout: 0 solar_panel, 1 crack, 2 hotspot (a single-modality model simply never sees the
other defect). IR images are converted to grey (pvdet.preprocess.ir_to_gray3) at training and inference.

--crop: every image is cut to the bounding box of its non-black content (+ a small margin) before training and inference.
The organisers black out everything outside the annotated modules in train AND test, so the crop removes only empty pixels;
at the same input size the modules become larger. Predictions are mapped back to full-image coordinates.

predict writes {submission key: [{"points", "conf", "label"}]} for every key of test_images.csv (conf >= --conf, default 0.05),
so thresholds and fusion with the two-stage pipeline are applied offline.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvdet.preprocess import ir_to_gray3  # noqa: E402
from pvdet.yolo_data import shapes_to_label_lines  # noqa: E402

NAMES = {0: "solar_panel", 1: "crack", 2: "hotspot"}
CLASS_MAP = {"EO": {"solar_panel": 0, "crack": 1}, "IR": {"solar_panel": 0, "hotspot": 2}}
BLACK_THR, MARGIN = 12, 16


def content_box(img: np.ndarray, thr: int = BLACK_THR, margin: int = MARGIN) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the pixels brighter than `thr` in any channel, padded by `margin`; whole image if all black."""
    h, w = img.shape[:2]
    m = img.max(axis=2) > thr if img.ndim == 3 else img > thr
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return 0, 0, w, h
    return (max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
            min(w, int(xs.max()) + 1 + margin), min(h, int(ys.max()) + 1 + margin))


def stretch(img: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Per-image contrast stretch: the [lo, hi] percentiles of the non-black (module) pixels map to [0, 255]."""
    g = img[..., 0].astype(np.float32)
    v = g[g > BLACK_THR]
    if v.size < 100:
        return img
    a, b = np.percentile(v, [lo, hi])
    out = np.clip((g - a) / max(b - a, 1.0) * 255, 0, 255).astype(np.uint8)
    out[g <= BLACK_THR] = 0                                    # keep the de-identified background black
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def load_image(path: str | Path, modality: str, ir_keep_color: bool = False, ir_stretch: bool = False) -> np.ndarray:
    """BGR image; IR is converted to grey (ir_to_gray3) unless `ir_keep_color` (models trained on colour-mapped copies);
    `ir_stretch` then applies the per-image percentile contrast stretch (same at training and inference)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if modality != "IR" or ir_keep_color:
        return img
    g = ir_to_gray3(img)
    return stretch(g) if ir_stretch else g


COLORMAPS = {"INFERNO": cv2.COLORMAP_INFERNO, "MAGMA": cv2.COLORMAP_MAGMA, "HOT": cv2.COLORMAP_HOT,
             "PLASMA": cv2.COLORMAP_PLASMA, "JET": cv2.COLORMAP_JET}


def shift_shapes(shapes: list[dict], dx: float, dy: float) -> list[dict]:
    return [{**s, "points": [[p[0] - dx, p[1] - dy] for p in s["points"]]} for s in shapes]


# ---------------------------------------------------------------- prepare
def colormap_gray(img: np.ndarray, cmap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Grey IR frame -> pseudo-colour (inferno, the closest OpenCV palette to the test colour maps) -> luminance grey:
    reproduces the non-linear tone curve that ir_to_gray3 produces on the ~29% colour-mapped TEST IR images."""
    g = img[..., 0] if img.ndim == 3 else img
    return cv2.cvtColor(cv2.cvtColor(cv2.applyColorMap(g, cmap), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def prepare(a) -> int:
    train = Path(a.data) / "train"
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    names, counts, extra = [], {m: {} for m in a.modalities}, {"cmap": 0, "oversample": 0}
    defect_id = {"EO": "1", "IR": "2"}

    def save(name, img, lines):
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / f"{name}.txt").write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
        names.append(name)

    for mod in a.modalities:
        for lp in sorted((train / mod / "label").glob("*.json")):
            d = json.loads(lp.read_text(encoding="utf-8"))
            img = load_image(train / mod / "image" / f"{lp.stem}.jpg", mod, ir_stretch=getattr(a, "ir_stretch", False))
            shapes = d["shapes"]
            if a.crop:
                x0, y0, x1, y1 = content_box(img)
                img, shapes = img[y0:y1, x0:x1], shift_shapes(shapes, x0, y0)
            h, w = img.shape[:2]
            stats: dict = {}
            lines = shapes_to_label_lines(shapes, w, h, stats, CLASS_MAP[mod])
            name = f"{mod}_{lp.stem}"
            versions = [(name, img)]
            if mod == "IR" and a.cmap_copies:
                versions.append((f"{name}_cm", colormap_gray(img)))
                extra["cmap"] += 1
            if mod == "IR":                                   # colour-mapped copies that KEEP their colour (test IR is ~29% colour)
                for cm in getattr(a, "color_copies", None) or []:
                    versions.append((f"{name}_c{cm.lower()}", cv2.applyColorMap(img[..., 0], COLORMAPS[cm])))
                    extra["cmap"] += 1
            has_defect = any(ln.split()[0] == defect_id[mod] for ln in lines)
            for nm, im in versions:
                save(nm, im, lines)
                if has_defect:                                    # extra physical copies of frames with a defect
                    for r in range(a.oversample_defect - 1):
                        save(f"{nm}_os{r}", im, lines)
                        extra["oversample"] += 1
            for ln in lines:
                c = NAMES[int(ln.split()[0])]
                counts[mod][c] = counts[mod].get(c, 0) + 1
    random.Random(0).shuffle(names)
    val = sorted(n for n in names[: max(1, len(names) // 20)])   # monitoring only: these frames are ALSO in train (final model)
    (out / "train.txt").write_text("".join(str((out / "images" / f"{n}.jpg").resolve()) + "\n" for n in sorted(names)))
    (out / "val.txt").write_text("".join(str((out / "images" / f"{n}.jpg").resolve()) + "\n" for n in val))
    yaml = (f"path: {out.resolve()}\ntrain: {(out / 'train.txt').resolve()}\nval: {(out / 'val.txt').resolve()}\n"
            "names:\n" + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()))
    (out / "data.yaml").write_text(yaml, encoding="utf-8")
    print(f"{out}: {len(names)} images (crop={a.crop}, colour-map copies {extra['cmap']}, oversampled copies {extra['oversample']}), "
          f"instances per original frame {counts}")
    return 0


# ---------------------------------------------------------------- train
def parse_sets(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        else:
            v = {"True": True, "False": False}.get(v, v)
        out[k] = v
    return out


def train(a) -> int:
    from ultralytics import YOLO
    dev = [int(d) for d in a.device.split(",")] if "," in a.device else a.device
    kw = dict(data=str(Path(a.dataset) / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=dev,
              project=a.project, name=a.name, exist_ok=True, seed=0, workers=a.workers, save_period=a.save_period,
              patience=a.epochs, plots=False,
              # baseline-like augmentation (organisers' hyp.scratch.p5: mosaic 1, mixup 0.15, scale 0.9, translate 0.2)
              mosaic=1.0, mixup=0.15, scale=0.9, translate=0.2, fliplr=0.5, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4)
    kw.update(parse_sets(a.set))
    if a.resume:
        YOLO(str(Path(a.project) / a.name / "weights" / "last.pt")).train(resume=True)
    else:
        YOLO(a.model).train(**kw)
    return 0


# ---------------------------------------------------------------- predict
def test_keys(data: Path, modalities: list[str]) -> list[str]:
    hits = sorted(data.glob("evaluation_kit/**/test_images.csv"))
    if not hits:
        raise SystemExit(f"test_images.csv not found under {data}/evaluation_kit")
    with open(hits[0], encoding="utf-8-sig", newline="") as f:
        keys = [r["filename"].strip() for r in csv.DictReader(f)]
    return [k for k in keys if k.split("/")[1] in modalities]


def predict(a) -> int:
    from ultralytics import YOLO
    model = YOLO(a.weights)
    data = Path(a.data)
    out = {}
    keys = test_keys(data, a.modalities)
    for i in range(0, len(keys), a.batch):
        chunk = keys[i:i + a.batch]
        imgs, offs = [], []
        for k in chunk:
            img = load_image(data / k, k.split("/")[1], a.ir_keep_color, a.ir_stretch)
            x0 = y0 = 0
            if a.crop:
                x0, y0, x1, y1 = content_box(img)
                img = img[y0:y1, x0:x1]
            imgs.append(img)
            offs.append((x0, y0))
        res = model.predict(imgs, imgsz=a.imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det, device=a.device, verbose=False)
        for k, r, (x0, y0) in zip(chunk, res, offs):
            mod = k.split("/")[1]
            objs = []
            if r.obb is not None and len(r.obb):
                pts = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
                for q, c, cl in zip(pts, r.obb.conf.cpu().numpy(), r.obb.cls.cpu().numpy()):
                    lab = NAMES[int(cl)]
                    if lab != "solar_panel" and lab not in CLASS_MAP[mod]:
                        continue                                   # impossible class for this modality
                    objs.append({"points": [[float(x) + x0, float(y) + y0] for x, y in q], "conf": float(c), "label": lab})
            out[k] = objs
        if i % (a.batch * 50) == 0:
            print(f"  {i + len(chunk)}/{len(keys)}", flush=True)
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    for mod in a.modalities:
        for lab in ("crack", "hotspot"):
            if lab in CLASS_MAP[mod]:
                c = [o["conf"] for k, v in out.items() if k.split("/")[1] == mod for o in v if o["label"] == lab]
                print(f"{mod} {lab}: " + ", ".join(f">={t}: {sum(x >= t for x in c)}" for t in (0.05, 0.1, 0.25, 0.5)))
    print(f"wrote {a.out} ({len(out)} images)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data", required=True, help="extract_data.py output (train/, test/, evaluation_kit/)")
    p.add_argument("--out", required=True)
    p.add_argument("--modalities", nargs="+", default=["EO", "IR"], choices=["EO", "IR"])
    p.add_argument("--crop", action="store_true")
    p.add_argument("--cmap-copies", action="store_true", help="IR: add an inferno-colour-map -> grey copy of every frame")
    p.add_argument("--color-copies", nargs="*", default=[], choices=sorted(COLORMAPS),
                   help="IR: add colour-mapped copies of every frame, kept in colour (use predict --ir-keep-color)")
    p.add_argument("--ir-stretch", action="store_true", help="IR: per-image 1-99%% percentile contrast stretch (use predict --ir-stretch)")
    p.add_argument("--oversample-defect", type=int, default=1, help="frames with a defect appear this many times")
    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True)
    t.add_argument("--model", default="yolo26m-obb.pt")
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--imgsz", type=int, default=1280)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--device", default="0")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--project", default="runs_os3")
    t.add_argument("--name", required=True)
    t.add_argument("--save-period", type=int, default=10)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    q = sub.add_parser("predict")
    q.add_argument("--weights", required=True)
    q.add_argument("--data", required=True)
    q.add_argument("--modalities", nargs="+", default=["EO", "IR"], choices=["EO", "IR"])
    q.add_argument("--imgsz", type=int, default=1280)
    q.add_argument("--crop", action="store_true")
    q.add_argument("--ir-stretch", action="store_true", help="IR: per-image percentile contrast stretch (model trained with it)")
    q.add_argument("--ir-keep-color", action="store_true", help="feed colour-mapped test IR images in colour (no grey conversion)")
    q.add_argument("--conf", type=float, default=0.05)
    q.add_argument("--iou", type=float, default=0.5)
    q.add_argument("--max-det", type=int, default=300)
    q.add_argument("--batch", type=int, default=8)
    q.add_argument("--device", default="0")
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"prepare": prepare, "train": train, "predict": predict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
