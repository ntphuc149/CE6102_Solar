"""Zero-shot hotspot detection on the TEST IR images with the public PV-HSD-2025 models (run on Kaggle, not locally:
the checkpoints are third-party pickles).

    python scripts/pvhsd_infer.py --weights-dir W --data DIR --out dets_pvhsd.json [--models yolov8m-p1 rtdetr-l] [--conf 0.05]

PV-HSD-2025 (https://huggingface.co/datasets/MisakaMikoto128/PV-HSD-2025, DJI Mavic 3T 640x512 R-JPEG, 25k hotspot boxes;
"academic research only") ships Ultralytics checkpoints that detect the hot SPOT (a small box), not the module. Each test IR
image is fed in several renderings because the palette of their training images is unknown:
    raw     the file as stored (grey, or the camera pseudo-colour for ~29% of the images)
    gray    luminance grey (what our own models see)
    inferno the grey image rendered through OpenCV's inferno colour map
Output: {test key: [{"xyxy": [x1, y1, x2, y2], "conf": c, "model": m, "render": r}]} in original pixel coordinates.
Spots are mapped to modules offline (a module is a hotspot candidate if a spot centre lies inside it).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def renderings(img: np.ndarray) -> dict[str, np.ndarray]:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {"raw": img, "gray": cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), "inferno": cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)}


def test_keys(data: Path) -> list[str]:
    hits = sorted(data.glob("evaluation_kit/**/test_images.csv"))
    with open(hits[0], encoding="utf-8-sig", newline="") as f:
        return [r["filename"].strip() for r in csv.DictReader(f) if r["filename"].strip().split("/")[1] == "IR"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["yolov8m-p1", "yolov8l-p1", "rtdetr-l"])
    ap.add_argument("--renders", nargs="+", default=["raw", "gray", "inferno"])
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from ultralytics import RTDETR, YOLO
    data = Path(a.data)
    keys = test_keys(data)[: a.limit]
    out: dict[str, list] = {k: [] for k in keys}
    for m in a.models:
        path = Path(a.weights_dir) / f"pvhsd2025-{m}.pt"
        try:
            model = RTDETR(str(path)) if m.startswith("rtdetr") else YOLO(str(path))
        except Exception as e:  # noqa: BLE001 - a custom architecture that this ultralytics cannot load must not stop the others
            print(f"[{m}] cannot load: {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        print(f"[{m}] classes {model.names}", flush=True)
        n = {r: 0 for r in a.renders}
        for k in keys:
            img = cv2.imread(str(data / k), cv2.IMREAD_COLOR)
            for r, x in renderings(img).items():
                if r not in a.renders:
                    continue
                res = model.predict(x, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                    out[k].append({"xyxy": [float(v) for v in b], "conf": float(c), "model": m, "render": r})
                    n[r] += 1
        print(f"[{m}] spots (conf >= {a.conf}) per rendering: {n}", flush=True)
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {a.out}: {sum(len(v) for v in out.values())} spots on {len(keys)} IR test images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
