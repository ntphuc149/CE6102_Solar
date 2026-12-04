"""Run the full pipeline (detector -> classifier -> category -> text) and write a submission JSON.

Test split (submission file):
    python scripts/make_predictions.py --config cfg.json --split test --data DIR --out submission.json [--device 0]
  DIR is the output of extract_data.py (test/ with EO/IR images and evaluation_kit/ with test_images.csv; use --kit to
  point at the kit folder elsewhere). EVERY key of test_images.csv appears in the output (no detection -> []).
Validation on a CV fold of the train split (local scorer):
    python scripts/make_predictions.py --config cfg.json --split train --scheme fold_burst --fold 0 \
        --train-dir DIR --folds-csv folds.csv --out work/val_fold0.json [--text-proxy --groups-csv train_groups.csv]
Common: --limit N (only N images, half per modality; the others stay []), --viz N (overlay PNGs under --viz-dir).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pvdet.data import MODALITIES, image_key, load_groups, load_train_gt  # noqa: E402
from pvdet.pipeline import (DEFECT, build_pipeline, load_config, validate_submission,  # noqa: E402
                            write_submission)

COLORS = {"solar_panel": (0, 200, 0), "hotspot": (0, 0, 255), "crack": (255, 0, 255)}   # BGR


def read_test_keys(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return [r["filename"].strip() for r in csv.DictReader(f) if r["filename"].strip()]


def find_kit_csv(data: Path, kit: str | None) -> Path:
    if kit:
        k = Path(kit)
        return k if k.is_file() else k / "test_images.csv"
    hits = sorted(data.glob("evaluation_kit/**/test_images.csv"))
    if not hits:
        raise SystemExit(f"test_images.csv not found under {data}/evaluation_kit (use --kit)")
    return hits[0]


def fold_frames(folds_csv: str, scheme: str, fold: int) -> list[str]:
    with open(folds_csv, encoding="utf-8-sig", newline="") as f:
        return sorted(r["frame_id"] for r in csv.DictReader(f) if int(r[scheme]) == fold)


def limit_keys(keys: list[str], n: int | None) -> list[str]:
    """First ceil(n/2) keys of each modality (all keys when n is None)."""
    if n is None:
        return list(keys)
    per = (n + 1) // 2
    return [k for m in MODALITIES for k in [x for x in keys if x.split("/")[1] == m][:per]]


def draw_overlay(img: np.ndarray, objs: list[dict], max_side: int = 1280) -> np.ndarray:
    """Boxes coloured by label (green panel, red hotspot, magenta crack); reasons are not drawn."""
    vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    th = max(1, round(max(vis.shape[:2]) / 600))
    for o in objs:
        pts = np.round(np.array(o["points"])).astype(np.int32)
        if len(pts) == 2:
            pts = np.array([[pts[0][0], pts[0][1]], [pts[1][0], pts[0][1]], [pts[1][0], pts[1][1]],
                            [pts[0][0], pts[1][1]]], np.int32)
        cv2.polylines(vis, [pts.reshape(-1, 1, 2)], True, COLORS[o["label"]], th * (2 if o["label"] != "solar_panel" else 1))
    s = max_side / max(vis.shape[:2])
    return cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else vis


def save_viz(sub: dict, resolve, keys: list[str], n: int, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    per = (n + 1) // 2
    pick = [k for m in MODALITIES for k in [x for x in keys if x.split("/")[1] == m][:per]][:n]
    paths = []
    for k in pick:
        img = cv2.imread(resolve(k), cv2.IMREAD_COLOR)
        if img is None:
            continue
        p = out_dir / (k.replace("/image/", "_").replace("/", "_").replace(".jpg", "") + ".png")
        cv2.imwrite(str(p), draw_overlay(img, sub.get(k, [])))
        paths.append(p)
    return paths


def print_stats(pipe, sub: dict, keys: list[str], elapsed: float) -> None:
    st = pipe.stats
    print(f"\nimages listed {len(keys)}, processed {sum(st['images'].values())}, failures {len(pipe.failures)}")
    for m in MODALITIES:
        n, b = st["images"][m], st["boxes"][m]
        d = st["labels"][(m, DEFECT[m])]
        print(f"  {m}: {n} images, {b} boxes ({b / n if n else 0:.1f}/image), "
              f"{DEFECT[m]} {d} ({d / b if b else 0:.2%})")
    if st["categories"]:
        print("  categories:", dict(st["categories"]))
    t = st["time"]
    print(f"  time: detect {t['detect']:.1f}s, classify {t['classify']:.1f}s, total {elapsed:.1f}s")
    for k, why in pipe.failures[:20]:
        print(f"  FAILED {k}: {why}")


def run_checker(out: Path, csv_path: Path, kit_script: Path) -> int:
    env = {**os.environ, "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, str(kit_script), "--check", str(out), "--test-images", str(csv_path)],
                       capture_output=True, env=env)
    print("\n== kit checker ==")
    print(r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace"), end="")
    print(f"(checker exit code {r.returncode}: {'ACCEPTED' if r.returncode == 0 else 'REJECTED'})")
    return r.returncode


def proxy_categories(gt: dict, groups: dict[str, str]) -> None:
    """Adds gt[key][i]['category'] (scripts/text_analysis.category) to every defect object, in place."""
    from text_analysis import category
    for k, objs in gt.items():
        mod, fid = k.split("/")[1], Path(k).stem
        for o in objs:
            if o["label"] == DEFECT[mod]:
                o["category"] = category(mod, groups[fid], o["reason"] or "")


def text_proxy(gt: dict, sub: dict, images: list[str], train: Path, groups_csv: str, val_frames: set[str]) -> None:
    try:
        from pvdet.scoring import bert_single_score_fn, text_score
        single = bert_single_score_fn()
    except Exception as e:  # noqa: BLE001
        print(f"\n--text-proxy skipped (bert-score unavailable: {type(e).__name__}: {e})")
        return
    groups = load_groups(groups_csv)
    proxy_categories(gt, groups)
    from text_analysis import category
    # references: sentences of the proxy category found OUTSIDE the validation frames (no leakage)
    refs: dict[str, set[str]] = {}
    for mod, lab in (("EO", "crack"), ("IR", "hotspot")):
        for p in sorted((train / mod / "label").glob("*.json")):
            if p.stem in val_frames:
                continue
            for s in json.loads(p.read_text(encoding="utf-8"))["shapes"]:
                if s["label"] == lab:
                    refs.setdefault(category(mod, groups[p.stem], s["reason"]), set()).add(s["reason"])
    gt_cats = {o["category"] for k in images for o in gt[k] if "category" in o}
    refs_l = {c: sorted(refs.get(c) or {o["reason"] for k in gt for o in gt[k] if o.get("category") == c})
              for c in gt_cats}
    r = text_score(gt, sub, refs_l, single, images)
    print("\nPROXY F1_TEXT (proxy categories + other train sentences as references; NOT the official value): "
          f"raw {r['raw']:.4f}  F1_TEXT {r['F1_TEXT']:.4f}  per-category mean s "
          f"{ {k: round(v, 3) for k, v in r['m'].items()} }")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True, choices=["test", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", help="extract_data.py output with test/ and evaluation_kit/ (split test)")
    ap.add_argument("--kit", help="folder with test_images.csv and make_submission.py, if not under --data")
    ap.add_argument("--train-dir", help="folder with EO/ and IR/ train images and labels (split train)")
    ap.add_argument("--folds-csv", default=str(ROOT / "folds.csv"))
    ap.add_argument("--scheme", default="fold_burst", choices=["fold_frame", "fold_burst", "fold_group"])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--groups-csv", help="train_groups.csv (for --text-proxy)")
    ap.add_argument("--text-proxy", action="store_true", help="also compute a proxy F1_TEXT (needs bert-score)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--modalities", nargs="+", choices=MODALITIES, help="process only these modalities (the other one stays [] and is not scored)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--viz", type=int, default=0)
    ap.add_argument("--dump-scores", help="write every kept box with its classifier scores to this JSON (for scripts/rebuild_submission.py)")
    ap.add_argument("--viz-dir", default=str(ROOT / "work" / "viz"))
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.split == "test":
        if not a.data:
            ap.error("--split test needs --data")
        data = Path(a.data)
        csv_path = find_kit_csv(data, a.kit)
        all_keys = read_test_keys(csv_path)
        root = data
    else:
        if not (a.train_dir and a.fold is not None):
            ap.error("--split train needs --train-dir and --fold")
        root = Path(a.train_dir)
        frames = fold_frames(a.folds_csv, a.scheme, a.fold)
        all_keys = [image_key("train", m, f) for m in MODALITIES for f in frames]

    def resolve(key: str) -> str:
        return str(root / key) if a.split == "test" else str(root / key.split("/", 1)[1])

    todo = limit_keys(all_keys, a.limit)
    if a.modalities:
        todo = [k for k in todo if k.split("/")[1] in a.modalities]          # the other modality's keys stay []
    print(f"{a.split}: {len(all_keys)} images listed, processing {len(todo)}")
    pipe = build_pipeline(cfg, a.device)
    t0 = time.time()

    def progress(mod, i, n):
        if i == n or i % 50 < pipe.cfg["detector"][mod]["batch"]:
            print(f"  {mod} {i}/{n} ({time.time() - t0:.0f}s)", flush=True)

    sub = pipe.run([(k, resolve(k)) for k in todo], progress)
    if a.dump_scores:
        cats = {m: (list(c.categories) if c is not None else []) for m, c in pipe.classifiers.items()}
        Path(a.dump_scores).write_text(json.dumps({"categories": cats, "scores": pipe.scores}), encoding="utf-8")
        print("wrote scores:", a.dump_scores, f"({len(pipe.scores)} images)")
    sub = {k: sub.get(k, []) for k in all_keys}               # every listed key present ([] when not processed)
    elapsed = time.time() - t0
    problems = validate_submission(sub, all_keys)
    if problems:
        print("INVALID OUTPUT:\n  " + "\n  ".join(problems[:20]))
        return 1
    out = Path(a.out)
    write_submission(sub, out, all_keys)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {sum(map(len, sub.values()))} objects)")
    print_stats(pipe, sub, todo, elapsed)

    if a.viz:
        for p in save_viz(sub, resolve, todo, a.viz, Path(a.viz_dir)):
            print("viz:", p)

    rc = 0
    if a.split == "test":
        kit_script = csv_path.parent / "make_submission.py"
        if kit_script.is_file():
            rc = run_checker(out, csv_path, kit_script)
        else:
            print(f"kit checker not found next to {csv_path}")
    else:
        from pvdet.scoring import CLASSES
        from pvdet.system import score_system
        frames_done = sorted({Path(k).stem for k in todo})
        gt = load_train_gt(root, frames_done)
        res = score_system(gt, sub, todo)
        print("\n== local F1_TIoU (all three labels) on the processed fold images ==")
        for name in ("EO", "IR", "both"):
            if name in res:
                f = res[name]["F1"]
                print(f"  {name:<4} F1_TIoU {res[name]['F1_TIoU']:.4f}  " +
                      "  ".join(f"{c} {f[c]:.3f}" for c in CLASSES if c in f))
        if a.text_proxy:
            if not a.groups_csv:
                print("--text-proxy needs --groups-csv")
            else:
                text_proxy(gt, sub, todo, root, a.groups_csv, set(fold_frames(a.folds_csv, a.scheme, a.fold)))
    return rc


if __name__ == "__main__":
    sys.exit(main())
