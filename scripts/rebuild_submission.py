"""Rebuild a submission from dumped scores with a different decision policy (no detector / classifier run needed).

    python scripts/make_predictions.py ... --dump-scores scores.json      # once (GPU): every kept box with its scores
    python scripts/rebuild_submission.py --scores scores.json --table text_table.json --out sub.json \
        --thr-EO 0.3 --thr-IR 0.5 --cap-EO 2 --cap-IR 2 [--kit DIR]

Policy per image and modality: a box is a defect if its defect probability >= thr; at most `cap` defects are kept, the ones
with the highest probability. The train labels never have more than 2 cracks (EO) or 2 hotspots (IR) per image, so cap = 2 is
a data-derived prior; the first submission (no cap) flagged up to 23 modules per image and scored TIoU_crack = 0.
The reason sentence comes from the argmax category of the box (table['default'] when the classifier has no category head).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvdet.pipeline import DEFECT, PANEL, validate_submission, write_submission  # noqa: E402


def topn_thresholds(scores: dict, topn: dict | None) -> dict:
    """Per modality: the probability of the N-th highest box over ALL images (keep the N most defective-looking boxes,
    no per-image cap). Reproducible stand-in for a probability threshold chosen from a target number of flags."""
    out = {}
    for mod, n in (topn or {}).items():
        if not n:
            continue
        p = np.sort(np.array([b["prob"] for e in scores.values() if e["mod"] == mod for b in e["boxes"]
                              if b["prob"] is not None]))[::-1]
        out[mod] = float(p[min(int(n), len(p)) - 1]) if len(p) else 2.0
    return out


def image_thresholds(scores: dict, frac: dict | None) -> dict:
    """Per modality: the best-score value that only the top `frac` share of images reaches (rank policy: the number of
    flagged images follows the share of defective images seen in training, not an absolute probability)."""
    out = {}
    for mod, f in (frac or {}).items():
        if not f:
            continue
        best = [max([b["prob"] for b in e["boxes"] if b["prob"] is not None] or [-1.0]) for e in scores.values() if e["mod"] == mod]
        out[mod] = float(np.quantile(best, 1 - f)) if best else 2.0
    return out


def build(scores: dict, categories: dict, table: dict, thr: dict, cap: dict, min_cat_conf: float = 0.0,
          frac: dict | None = None, topn: dict | None = None) -> dict:
    sub = {}
    thr = {**thr, **topn_thresholds(scores, topn)}
    img_thr = image_thresholds(scores, frac)
    for key, e in scores.items():
        mod, boxes = e["mod"], e["boxes"]
        prob = np.array([-1.0 if b["prob"] is None else b["prob"] for b in boxes])
        gate = prob.max(initial=-1.0) >= img_thr.get(mod, -np.inf)
        keep = [int(i) for i in np.argsort(-prob, kind="stable") if prob[i] >= thr[mod] and gate]
        keep = set(keep[:cap[mod]] if cap[mod] is not None else keep)
        objs = []
        for i, b in enumerate(boxes):
            if i in keep:
                cat = table["default"][mod]
                if b["cat"] is not None and categories[mod]:
                    j = int(np.argmax(b["cat"]))
                    if b["cat"][j] >= min_cat_conf:
                        cat = categories[mod][j]
                objs.append({"label": DEFECT[mod], "points": b["points"], "reason": table["categories"][cat]})
            else:
                objs.append({"label": PANEL, "points": b["points"]})
        sub[key] = objs
    return sub


def summarize(sub: dict) -> None:
    for mod, lab in (("EO", "crack"), ("IR", "hotspot")):
        n = [sum(o["label"] == lab for o in v) for k, v in sub.items() if f"/{mod}/" in k]
        if n:
            hist = Counter(n)
            print(f"  {mod}: {len(n)} images, {sum(n)} {lab}s, images with >=1: {sum(x > 0 for x in n)} "
                  f"({100 * np.mean([x > 0 for x in n]):.1f}%), per-image counts {dict(sorted(hist.items()))}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    for m in ("EO", "IR"):
        ap.add_argument(f"--thr-{m}", type=float, default=0.5)
        ap.add_argument(f"--cap-{m}", type=int, default=2, help="max defects per image (<=0: no cap)")
        ap.add_argument(f"--topn-{m}", type=int, default=0, help="keep the N highest-probability boxes of the modality (overrides --thr)")
        ap.add_argument(f"--frac-{m}", type=float, default=0.0,
                        help="rank policy: flag only the top share of images by best score (0 = off; e.g. 0.3)")
    ap.add_argument("--min-cat-conf", type=float, default=0.0)
    ap.add_argument("--kit", help="folder with test_images.csv and make_submission.py: also run the official checker")
    a = ap.parse_args()

    dump = json.loads(Path(a.scores).read_text(encoding="utf-8"))
    table = json.loads(Path(a.table).read_text(encoding="utf-8"))
    thr = {"EO": a.thr_EO, "IR": a.thr_IR}
    cap = {"EO": a.cap_EO if a.cap_EO > 0 else None, "IR": a.cap_IR if a.cap_IR > 0 else None}
    sub = build(dump["scores"], dump["categories"], table, thr, cap, a.min_cat_conf, {"EO": a.frac_EO, "IR": a.frac_IR},
                 {"EO": a.topn_EO, "IR": a.topn_IR})
    keys = None
    if a.kit:
        import csv
        keys = [r["filename"] for r in csv.DictReader(open(Path(a.kit) / "test_images.csv", encoding="utf-8-sig"))]
        sub = {k: sub.get(k, []) for k in keys}
    problems = validate_submission(sub, keys)
    if problems:
        print("INVALID:", problems[:5])
        return 1
    write_submission(sub, a.out, keys)
    print(f"wrote {a.out}: {len(sub)} images, {sum(len(v) for v in sub.values())} objects; thresholds {thr} caps {cap}")
    summarize(sub)
    if a.kit:
        r = subprocess.run([sys.executable, str(Path(a.kit) / "make_submission.py"), "--check", a.out], capture_output=True,
                           text=True, env={**__import__("os").environ, "PYTHONUTF8": "1"})
        print(r.stdout.strip()[-600:])
        return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
