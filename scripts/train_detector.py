"""Train the one-class `module` YOLO11-OBB detector for one modality / fold.

    python scripts/train_detector.py --modality EO --scheme fold_burst --fold 0 --model yolo11m-obb.pt
    python scripts/train_detector.py --modality IR --scheme full --device 1
    python scripts/train_detector.py --modality EO --scheme fold_burst --fold 0 --resume   # after an interruption
    python scripts/train_detector.py --modality EO --scheme fold_burst --fold 0 --dry-run
    python scripts/train_detector.py --modality IR --scheme fold_burst --fold 0 --set close_mosaic=20 box=10

Every run starts from the same pretrained weights with a fixed seed (never from another fold).
Multi-GPU: `--device 0,1` must be launched with `python scripts/...` (ultralytics spawns the DDP
workers itself); do not call it from inside a notebook cell with `%run`.
Outputs: {project}/{name}/weights/{best,last}.pt, results.csv, summary.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

SCHEMES = ("fold_frame", "fold_burst", "fold_group", "full")
# per-modality defaults (see docs/stage1_training.md for the reasoning)
MOD = {
    "EO": dict(imgsz=1280, batch=8, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, scale=0.3),
    "IR": dict(imgsz=640, batch=16, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, scale=0.3),
}


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="work/yolo")
    ap.add_argument("--modality", required=True, choices=list(MOD))
    ap.add_argument("--scheme", required=True, choices=SCHEMES)
    ap.add_argument("--fold", type=int, help="0..4; not used for --scheme full")
    ap.add_argument("--model", default="yolo11m-obb.pt")
    ap.add_argument("--imgsz", type=int, help="default EO 1280, IR 640")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, help="total batch over all GPUs; default EO 8, IR 16")
    ap.add_argument("--device", default="0", help="e.g. 0 | 1 | 0,1 | cpu")
    ap.add_argument("--workers", type=int, help="default 0 on Windows, 4 elsewhere")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="work/runs")
    ap.add_argument("--name", default="auto")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--save-period", type=int, default=5, help="also keep epochN.pt every N epochs (-1 off)")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--cache", default="False", help="False | ram | disk")
    ap.add_argument("--optimizer", default="auto", help="auto picks AdamW for short runs / SGD for long ones")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue {project}/{name}/weights/last.pt")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override any ultralytics train argument, e.g. --set mosaic=0 close_mosaic=20 lr0=0.005")
    a = ap.parse_args()
    if a.scheme == "full":
        a.fold = None
    elif a.fold is None or not 0 <= a.fold <= 4:
        ap.error("--fold 0..4 is required unless --scheme full")
    return a


def resolve(a: argparse.Namespace) -> tuple[Path, Path, dict]:
    d = MOD[a.modality]
    imgsz = a.imgsz or d["imgsz"]
    yaml_name = "full.yaml" if a.scheme == "full" else f"{a.scheme}_fold{a.fold}.yaml"
    data = Path(a.data_root) / a.modality / "yaml" / yaml_name
    fold = "full" if a.scheme == "full" else f"f{a.fold}"
    name = a.name if a.name != "auto" else f"{a.modality}_{a.scheme}_{fold}_{Path(a.model).stem}_{imgsz}"
    project = Path(a.project).resolve()
    workers = a.workers if a.workers is not None else (0 if sys.platform == "win32" else 4)
    cache = {"false": False, "true": "ram"}.get(str(a.cache).lower(), a.cache)
    args = dict(
        data=str(data.resolve()), imgsz=imgsz, epochs=a.epochs, batch=a.batch or d["batch"], device=a.device,
        workers=workers, seed=a.seed, deterministic=True, project=str(project), name=name, exist_ok=True,
        patience=a.patience, save_period=a.save_period, fraction=a.fraction, cache=cache, amp=not a.no_amp,
        optimizer=a.optimizer, cos_lr=True, close_mosaic=10, plots=True, val=True,
        # top-down aerial views: flips are valid, panels are near axis-aligned so no rotation (degrees=0)
        degrees=0.0, flipud=0.5, fliplr=0.5, mosaic=1.0, mixup=0.0, translate=0.1, scale=d["scale"],
        hsv_h=d["hsv_h"], hsv_s=d["hsv_s"], hsv_v=d["hsv_v"], erasing=0.2,
        # up to ~130 panels per EO frame: default 300 is enough, keep headroom for NMS duplicates
        max_det=300,
    )
    import yaml
    for kv in a.set:
        key, _, val = kv.partition("=")
        if not key or not _:
            sys.exit(f"--set expects KEY=VALUE, got {kv!r}")
        args[key] = yaml.safe_load(val)
    return data, project / name, args


def last_metrics(run: Path) -> dict:
    f = run / "results.csv"
    if not f.exists():
        return {}
    with open(f, newline="") as fh:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)]
    if not rows:
        return {}
    keys = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return {"epochs_done": len(rows), "last": {k: float(rows[-1][k]) for k in keys},
            "best_epoch": int(float(best["epoch"])), "best": {k: float(best[k]) for k in keys}}


def main() -> None:
    a = parse()
    data, run, args = resolve(a)
    last = run / "weights" / "last.pt"
    problems = []
    if not data.exists():
        problems.append(f"missing dataset yaml: {data}")
    if a.resume and not last.exists():
        problems.append(f"--resume but no checkpoint: {last}")
    if a.dry_run:
        print(f"yaml : {data.resolve()} ({'ok' if data.exists() else 'MISSING'})")
        if data.exists():
            import yaml
            cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
            root = Path(cfg.get("path", data.parent))
            for k in ("train", "val"):
                p = Path(cfg[k]) if Path(cfg[k]).is_absolute() else root / cfg[k]
                n = len(p.read_text().splitlines()) if p.suffix == ".txt" and p.exists() else None
                print(f"{k:5s}: {p} ({'ok, %d images' % n if n is not None else 'ok' if p.exists() else 'MISSING'})")
                if not p.exists():
                    problems.append(f"missing {k} list {p}")
        print(f"run  : {run}\nmodel: {a.model}\nresume: {a.resume} (last.pt {'exists' if last.exists() else 'absent'})")
        print(json.dumps(args, indent=2))
        print("PROBLEMS: " + "; ".join(problems) if problems else "dry-run OK")
        sys.exit(1 if problems else 0)
    if problems:
        sys.exit("; ".join(problems))

    from ultralytics import YOLO
    run.mkdir(parents=True, exist_ok=True)
    if a.resume:
        # resume restores all training args (incl. device/batch) from the checkpoint
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(a.model).train(**args)
    best = run / "weights" / "best.pt"
    summary = {"best_pt": str(best), "last_pt": str(last), "args": args, "metrics": last_metrics(run)}
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
