"""Build the final submission file from the outputs of the component models.

    python scripts/make_final_submission.py --test-dir <test images> --panels panels.json \
        --crack-dets B/dets_test.json --grey-dets B/dets_test.json s1/dets_EO_IR.json s2/dets_EO_IR.json \
        --spots spots_*.json --clip frozen_EO_clip_full.joblib --text-table text_table.json --out submission.json

Inputs
- panels: a submission-format file whose polygons are the modules found by the stage-1 one-class detectors
  (scripts/make_predictions.py with classifier "none"; labels are ignored, every polygon is a module).
- crack-dets / grey-dets: scripts/onestage3.py predict outputs of the 3-class detector B (and its seeds).
- spots: scripts/pvhsd_infer.py outputs of the hot-spot detectors trained on PV-HSD-2025.

Rules
- EO: every B crack box with conf >= 0.25 is a crack (it replaces the modules it overlaps with IoU >= 0.5); its root-cause
  sentence is the medoid sentence of the category predicted by the CLIP ViT-L/14 category head.
- IR, colour-mapped frames (mean |B - R| > 2): a module is a hotspot when the centre of any spot (conf >= 0.1, raw image) of the
  listed PV-HSD models lies inside its polygon.
- IR, grey frames: every hotspot box (conf >= 0.25) of the listed B-family detectors is a hotspot (replaces modules with IoU >= 0.5).
- Every hotspot gets the ir_bypass_diode sentence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COLOUR_MODELS = ["yolo26m-1280", "yolo26l-1280", "yolo26x-1280", "yolo26m-1280-s1", "yolo26m-1280-pal"]


def poly(pts):
    return Polygon(pts).buffer(0)


def iou(a, b) -> float:
    u = a.union(b).area
    return a.intersection(b).area / u if u else 0.0


def is_colour(img) -> bool:
    return float(np.abs(img[..., 0].astype(int) - img[..., 2]).mean()) > 2


def insert(objs, pts, label, reason):
    """Add a defect box: modules overlapping it (IoU >= 0.5) are removed; a duplicate defect box is skipped."""
    q = poly(pts)
    objs = [o for o in objs if not (o["label"] == "solar_panel" and iou(poly(o["points"]), q) >= .5)]
    if any(o["label"] == label and iou(poly(o["points"]), q) >= .5 for o in objs):
        return objs
    return objs + [{"label": label, "points": pts, "reason": reason}]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", required=True, help="folder holding the test image keys (e.g. .../9_30_test_set)")
    ap.add_argument("--panels", required=True)
    ap.add_argument("--crack-dets", required=True)
    ap.add_argument("--grey-dets", nargs="+", required=True)
    ap.add_argument("--spots", nargs="+", required=True)
    ap.add_argument("--colour-models", nargs="+", default=COLOUR_MODELS)
    ap.add_argument("--clip", required=True, help="frozen CLIP-L EO classifier (joblib) with the category head")
    ap.add_argument("--text-table", required=True)
    ap.add_argument("--crack-conf", type=float, default=0.25)
    ap.add_argument("--spot-conf", type=float, default=0.1)
    ap.add_argument("--grey-conf", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from pvdet import frozen as fz
    load = lambda p: json.load(open(p, encoding="utf-8"))
    panels, crack_dets = load(a.panels), load(a.crack_dets)
    grey_dets = [load(p) for p in a.grey_dets]
    spots: dict[str, list] = {}
    for p in a.spots:
        for k, v in load(p).items():
            spots.setdefault(k, []).extend(v)
    table = load(a.text_table)["categories"]
    diode = table["ir_bypass_diode"]
    clf = fz.load_frozen(a.clip, device=a.device)
    test = Path(a.test_dir)

    sub, n = {}, {"crack": 0, "hot_colour": 0, "hot_grey": 0, "colour_frames": 0}
    for k, objs in panels.items():
        cur = [{"label": "solar_panel", "points": o["points"]} for o in objs]
        img = cv2.imread(str(test / k))
        if "/IR/" not in k:
            cracks = [o["points"] for o in crack_dets.get(k, []) if o["label"] == "crack" and o["conf"] >= a.crack_conf]
            if cracks:
                pr = fz.head_softmax(clf.category, clf.design(clf.embed(img, cracks)))
                for pts, r in zip(cracks, pr):
                    q = poly(pts)
                    cur = [o for o in cur if iou(poly(o["points"]), q) < .5]
                    cur.append({"label": "crack", "points": pts, "reason": table[clf.categories[int(np.argmax(r))]]})
                    n["crack"] += 1
        elif is_colour(img):
            n["colour_frames"] += 1
            polys = [poly(o["points"]) for o in cur]
            hot = set()
            for s in spots.get(k, []):
                if s["model"] in a.colour_models and s["render"] == "raw" and s["conf"] >= a.spot_conf:
                    x1, y1, x2, y2 = s["xyxy"]
                    c = Point((x1 + x2) / 2, (y1 + y2) / 2)
                    hot |= {i for i, p in enumerate(polys) if p.contains(c)}
            cur = [{"label": "hotspot", "points": o["points"], "reason": diode} if i in hot else o for i, o in enumerate(cur)]
            n["hot_colour"] += len(hot)
        else:
            for d in grey_dets:
                for o in d.get(k, []):
                    if o["label"] == "hotspot" and o["conf"] >= a.grey_conf:
                        cur = insert(cur, o["points"], "hotspot", diode)
            n["hot_grey"] += sum(o["label"] == "hotspot" for o in cur)
        sub[k] = cur
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(sub, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(sub)} images; cracks {n['crack']}; colour IR frames {n['colour_frames']}, hotspot modules {n['hot_colour']}; "
          f"grey hotspots {n['hot_grey']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
