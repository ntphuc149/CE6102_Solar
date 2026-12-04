"""Train the stage-2 per-module binary classifier (EO: crack vs panel, IR: hotspot vs panel) for one modality / fold.

    python scripts/train_classifier.py --modality EO --scheme fold_burst --fold 0 --backbone vit_large_patch14_dinov2.lvd142m
    python scripts/train_classifier.py --modality IR --scheme fold_burst --fold 0 --backbone convnext_tiny.fb_in22k_ft_in1k
    python scripts/train_classifier.py --modality EO --scheme fold_burst --fold 0 --backbone ... --resume
    python scripts/train_classifier.py --modality EO --scheme full --backbone ... --epochs 15
    python scripts/train_classifier.py --modality EO --scheme fold_burst --fold 0 --backbone ... --dry-run

Every run starts from the same pretrained weights with a fixed seed (never from another fold). Training draws all
positives + `neg-per-pos` random negatives per positive each epoch; validation uses ALL crops of the held-out fold.
Outputs in {project}/{name}/: best.pt (best val AP), last.pt, val_probs.csv (best), val_probs_last.csv,
history.csv, summary.json (and resume.pt while unfinished; kept with --keep-resume).
Needs: pip install timm pandas scikit-learn; prepare data with scripts/prepare_crops.py.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from pvdet.classifier import (autocast, build_model, data_config, default_out_hw, make_checkpoint, make_loss,  # noqa: E402
                              param_groups, patch_size)
from pvdet.crops import CropDataset, balanced_sampler  # noqa: E402

SCHEMES = ("fold_frame", "fold_burst", "fold_group", "full")
BIG = ("large", "huge", "giant", "so400m")


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-root", default="work/crops")
    ap.add_argument("--modality", required=True, choices=("EO", "IR"))
    ap.add_argument("--scheme", required=True, choices=SCHEMES)
    ap.add_argument("--fold", type=int, help="0..4; not used for --scheme full")
    ap.add_argument("--backbone", required=True, help="any timm name, e.g. vit_large_patch14_dinov2.lvd142m")
    ap.add_argument("--img-h", type=int, help="default by family: EO ~320, IR ~224, snapped to patch/stride")
    ap.add_argument("--img-w", type=int)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, help="micro-batch per step; default 16 for large models, else 32")
    ap.add_argument("--accum", type=int, help="gradient accumulation steps; default keeps the effective batch at 32")
    ap.add_argument("--lr", type=float, help="peak lr of the top layers; default 1e-4 large, 2e-4 otherwise")
    ap.add_argument("--layer-decay", type=float, help="LLRD factor; default 0.85 large ViT, 0.9 large conv / base, 1.0 (off) small")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--drop-path", type=float, help="stochastic depth; default 0.1 large/base, 0 otherwise")
    ap.add_argument("--neg-per-pos", type=float, default=10.0)
    ap.add_argument("--loss", default="bce", choices=("bce", "focal"))
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0", help="cuda index or 'cpu'")
    ap.add_argument("--workers", type=int, help="default 0 on Windows, 4 elsewhere")
    ap.add_argument("--project", default="work/cls_runs")
    ap.add_argument("--name", default="auto")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the training samples per epoch (smoke tests)")
    ap.add_argument("--val-fraction", type=float, default=1.0, help="fraction of val FRAMES (all positives' frames kept)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="fp16 autocast")
    ap.add_argument("--grad-checkpointing", action="store_true", help="trade compute for memory (huge models)")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (tests only)")
    ap.add_argument("--keep-resume", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue {project}/{name}/ from last.pt + resume.pt")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.scheme == "full":
        a.fold = None
    elif a.fold is None or not 0 <= a.fold <= 4:
        ap.error("--fold 0..4 is required unless --scheme full")
    return a


def resolve(a: argparse.Namespace) -> argparse.Namespace:
    """Fill the auto defaults (family-dependent) in place."""
    b = a.backbone.lower()
    big, base = any(k in b for k in BIG), "base" in b
    dh, dw = default_out_hw(a.backbone, a.modality)
    unit = patch_size(a.backbone)
    a.img_w = a.img_w or (dw if not a.img_h or a.img_h == dh else max(unit, round(a.img_h / 1.6 / unit) * unit))
    a.img_h = a.img_h or dh
    a.batch = a.batch or (16 if big else 32)
    a.accum = a.accum or max(1, 32 // a.batch)
    a.lr = a.lr or (1e-4 if big else 2e-4)
    a.layer_decay = a.layer_decay if a.layer_decay is not None else (0.85 if big and patch_size(a.backbone) < 32 else 0.9 if big or base else 1.0)
    a.drop_path = a.drop_path if a.drop_path is not None else (0.1 if big or base else 0.0)
    a.workers = a.workers if a.workers is not None else (0 if sys.platform == "win32" else 4)
    fold = "full" if a.scheme == "full" else f"f{a.fold}"
    if a.name == "auto":
        a.name = f"{a.modality}_{a.scheme}_{fold}_{a.backbone.replace('/', '-')}_{a.img_h}x{a.img_w}"
    a.run = Path(a.project).resolve() / a.name
    return a


def split(meta: pd.DataFrame, a: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    if a.scheme == "full":   # val only keeps the loop running (it is a subset of train)
        tr, va = meta, meta[meta["fold_burst"] == 0]
    else:
        tr, va = meta[meta[a.scheme] != a.fold], meta[meta[a.scheme] == a.fold]
    if a.val_fraction < 1.0:
        frames = va.frame_id.drop_duplicates()
        keep = set(frames.sample(frac=a.val_fraction, random_state=0)) | set(va[va.y == 1].frame_id)
        va = va[va.frame_id.isin(keep)]
    return tr.reset_index(drop=True), va.sort_values(["frame_id", "shape_idx"]).reset_index(drop=True)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
    if y.min() == y.max():
        return {"auroc": float("nan"), "ap": float("nan"), "f1": float("nan"), "thr": float("nan")}
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1[:-1])) if len(thr) else 0
    return {"auroc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
            "f1": float(f1[i]), "thr": float(thr[i])}


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        with autocast(device, amp):
            lg = model(x.to(device, non_blocking=True))
        out.append(torch.sigmoid(lg.float().flatten()).cpu().numpy())
    return np.concatenate(out)


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    a = resolve(parse())
    meta_path = Path(a.crops_root) / a.modality / "meta.csv"
    problems = [] if meta_path.exists() else [f"missing {meta_path} (run scripts/prepare_crops.py)"]
    if a.resume and not (a.run / "last.pt").exists():
        problems.append(f"--resume but no {a.run / 'last.pt'}")
    import timm
    if not timm.is_model(a.backbone.split(".")[0]):
        problems.append(f"unknown timm model {a.backbone!r}")
    elif not a.no_pretrained and not timm.list_models(a.backbone if "." in a.backbone else a.backbone + ".*",
                                                       pretrained=True):
        problems.append(f"no pretrained weights listed for {a.backbone!r} (use the full 'name.tag')")
    if a.dry_run or problems:
        print(f"run     : {a.run}\nconfig  : {json.dumps({k: v for k, v in vars(a).items() if k != 'run'})}")
        if meta_path.exists():
            tr, va = split(pd.read_csv(meta_path), a)
            print(f"train   : {len(tr)} crops, {int(tr.y.sum())} positive; val: {len(va)} crops, {int(va.y.sum())} positive")
            print(f"epoch   : {math.ceil((int(tr.y.sum()) * (1 + a.neg_per_pos)) * a.fraction)} samples "
                  f"= {math.ceil(int(tr.y.sum()) * (1 + a.neg_per_pos) * a.fraction / (a.batch * a.accum))} optimizer steps")
        print("PROBLEMS: " + "; ".join(problems) if problems else "dry-run OK")
        sys.exit(1 if problems else 0)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    amp = a.amp and device.type == "cuda"
    a.run.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(meta_path)
    tr, va = split(meta, a)
    model = build_model(a.backbone, pretrained=not a.no_pretrained, img_size=(a.img_h, a.img_w), drop_path=a.drop_path)
    if a.grad_checkpointing:
        model.set_grad_checkpointing(True)
    mean, std = data_config(model)
    model.to(device)
    kw = dict(modality=a.modality, out_hw=(a.img_h, a.img_w), margin=a.margin, seed=a.seed, mean=mean, std=std)
    ds_tr, ds_va = CropDataset(tr, train=True, **kw), CropDataset(va, train=False, **kw)
    n_epoch = max(1, round(int(tr.y.sum()) * (1 + a.neg_per_pos) * a.fraction))
    sampler = balanced_sampler(tr, a.neg_per_pos, n_epoch if a.fraction < 1 else None, a.seed)
    dl_kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda")
    dl_tr = DataLoader(ds_tr, batch_size=a.batch, sampler=sampler, drop_last=True, **dl_kw)
    dl_va = DataLoader(ds_va, batch_size=a.batch * 2, shuffle=False, **dl_kw)

    opt = torch.optim.AdamW(param_groups(model, a.lr, a.wd, a.layer_decay), lr=a.lr, betas=(0.9, 0.999))
    scaler = (getattr(torch.amp, "GradScaler", None) or torch.cuda.amp.GradScaler)(enabled=amp) if amp else None
    loss_fn = make_loss(a.loss, a.pos_weight, a.focal_gamma)
    steps_ep = max(1, len(dl_tr) // a.accum)
    total, warm = steps_ep * a.epochs, int(steps_ep * a.warmup_epochs)

    def lr_at(step: int) -> float:
        if step < warm:
            return a.lr * (step + 1) / warm
        return a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))

    hist, best, start, step = [], {"ap": -1.0, "epoch": -1}, 0, 0
    if a.resume:
        ck = torch.load(a.run / "last.pt", map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        rs = torch.load(a.run / "resume.pt", map_location="cpu")
        opt.load_state_dict(rs["opt"])
        if scaler is not None and rs.get("scaler"):
            scaler.load_state_dict(rs["scaler"])
        hist, best, start = rs["history"], rs["best"], rs["epoch"] + 1
        step = start * steps_ep
        print(f"resumed after epoch {rs['epoch']} (best ap {best['ap']:.4f} @ {best['epoch']})")
    print(f"{a.name}: train {len(tr)} crops ({int(tr.y.sum())} pos), {len(dl_tr)} it/epoch, val {len(va)} crops "
          f"({int(va.y.sum())} pos); batch {a.batch}x{a.accum} lr {a.lr} ld {a.layer_decay}; "
          f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)

    def ckpt() -> dict:
        return make_checkpoint(model, a.backbone, (a.img_h, a.img_w), a.margin, a.modality)

    def dump_probs(p: np.ndarray, name: str) -> None:
        d = va[["crop_id", "frame_id", "group", "y"]].copy()
        d["prob"] = p
        d.to_csv(a.run / name, index=False)

    t_train = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for ep in range(start, a.epochs):
        ds_tr.set_epoch(ep)
        sampler.set_epoch(ep)
        model.train()
        t0, run_loss, n_it = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl_tr):
            if i // a.accum >= steps_ep:
                break
            if i % a.accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step) * g.get("lr_scale", 1.0)
            with autocast(device, amp):
                lg = model(x.to(device, non_blocking=True))
            loss = loss_fn(lg.flatten(), y.to(device, non_blocking=True))
            (scaler.scale(loss / a.accum) if scaler else loss / a.accum).backward()
            run_loss += float(loss)
            n_it += 1
            if (i + 1) % a.accum == 0:
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
        t_ep = time.time() - t0
        t_train += t_ep
        t1 = time.time()
        p = predict(model, dl_va, device, amp)
        m = metrics(va.y.to_numpy(), p)
        row = {"epoch": ep, "train_loss": run_loss / max(1, n_it), "lr": lr_at(max(0, step - 1)), **{f"val_{k}": v for k, v in m.items()},
               "train_s": t_ep, "val_s": time.time() - t1, "it_per_s": n_it / t_ep}
        hist.append(row)
        pd.DataFrame(hist).to_csv(a.run / "history.csv", index=False)
        save_atomic(ckpt(), a.run / "last.pt")
        dump_probs(p, "val_probs_last.csv")
        if not math.isnan(m["ap"]) and m["ap"] > best["ap"] or best["epoch"] < 0:
            best = {"ap": m["ap"], "epoch": ep, **m}
            save_atomic(ckpt(), a.run / "best.pt")
            dump_probs(p, "val_probs.csv")
        save_atomic({"opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                     "history": hist, "best": best, "epoch": ep}, a.run / "resume.pt")
        print(f"ep {ep:2d} loss {row['train_loss']:.4f} | val AUROC {m['auroc']:.4f} AP {m['ap']:.4f} "
              f"F1 {m['f1']:.4f}@{m['thr']:.3f} | {row['it_per_s']:.2f} it/s, train {t_ep:.0f}s val {row['val_s']:.0f}s",
              flush=True)

    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0
    summary = {"name": a.name, "args": {k: v for k, v in vars(a).items() if k != "run"}, "best": best,
               "last": hist[-1] if hist else {}, "peak_gpu_gb": peak, "train_seconds": t_train,
               "n_train": len(tr), "n_train_pos": int(tr.y.sum()), "n_val": len(va), "n_val_pos": int(va.y.sum()),
               "best_pt": str(a.run / "best.pt"), "last_pt": str(a.run / "last.pt")}
    (a.run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not a.keep_resume and (a.run / "resume.pt").exists():
        (a.run / "resume.pt").unlink()
    print(json.dumps({k: summary[k] for k in ("name", "best", "peak_gpu_gb", "train_seconds")}, indent=2))


if __name__ == "__main__":
    main()
