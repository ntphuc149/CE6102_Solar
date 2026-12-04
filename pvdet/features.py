"""Frozen-feature tools for stage 2: loading, per-frame context, kNN / PatchCore-style scores, metrics.

Features are written by scripts/extract_features.py as {root}/{MOD}/{tag}/{cls,mean,grid}.npy (fp16, raw) aligned with
meta.csv rows (or with `rows.npy` when only a subset of crops was extracted). Everything here is pure (torch/numpy);
distances are cosine distances (1 - cos) on L2-normalised vectors.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _t(x) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(x))


def load_features(root, modality: str, backbone_tag: str, mmap: bool = True) -> dict:
    """dict(cls, mean, grid, info[, rows]); arrays are fp16 numpy (grid memory-mapped by default; None when the extraction
    used --no-grid).
    `rows` (if present) are the meta.csv row indices the features belong to (subset extractions)."""
    d = Path(root) / modality / backbone_tag
    mode = "r" if mmap else None
    out = {"cls": np.load(d / "cls.npy", mmap_mode=mode), "mean": np.load(d / "mean.npy", mmap_mode=mode),
           "grid": np.load(d / "grid.npy", mmap_mode=mode) if (d / "grid.npy").exists() else None,
           "info": json.loads((d / "info.json").read_text("utf-8"))}
    if (d / "rows.npy").exists():
        out["rows"] = np.load(d / "rows.npy")
    return out


def normalize(x, eps: float = 1e-8) -> torch.Tensor:
    """float32 L2 normalisation along the last axis."""
    x = _t(x).float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def frame_context(emb, frame_ids, mode: str = "mean", exclude_self: bool = True) -> torch.Tensor:
    """Per-frame statistic (mean/median over crops) of `emb` (N, D) or (N,), broadcast back to the crops. With
    exclude_self the statistic uses the OTHER crops of the frame only, so a defect is never compared with itself.
    Fallback: a frame whose other-crop set is empty (single crop) gets the statistic over ALL crops given.
    (The median of an even count is the lower middle value, as torch.median.)"""
    if mode not in ("mean", "median"):
        raise ValueError(mode)
    x = _t(emb).float()
    squeeze = x.ndim == 1
    x = x[:, None] if squeeze else x
    glob = x.mean(0) if mode == "mean" else x.median(0).values
    codes = pd.factorize(np.asarray(frame_ids))[0]
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    out = glob.expand(len(x), -1).clone()
    for idx in np.split(order, bounds):
        n, xs = len(idx), x[idx]
        if not exclude_self:
            out[idx] = xs.mean(0) if mode == "mean" else xs.median(0).values
        elif n >= 2 and mode == "mean":
            out[idx] = (xs.sum(0, keepdim=True) - xs) / (n - 1)
        elif n >= 2:
            j = np.arange(n - 1)[None, :]
            others = j + (j >= np.arange(n)[:, None])            # row i: every index except i
            out[idx] = xs[torch.from_numpy(others)].median(dim=1).values
    return out[:, 0] if squeeze else out


def _device(device) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, int) or (isinstance(device, str) and device.isdigit()):
        return torch.device(f"cuda:{device}")
    return torch.device(device)


@torch.no_grad()
def _topk_sim(q: torch.Tensor, bank: torch.Tensor, k: int, q_ids=None, b_ids=None, bank_chunk: int = 65536) -> torch.Tensor:
    """(n, k) largest cosine similarities of normalised q to normalised bank, both on the same device. Bank entries
    whose id equals the query's id are ignored (leakage control: pass burst/frame ids)."""
    k = min(k, len(bank))
    best = torch.full((len(q), k), -2.0, device=q.device)
    for s in range(0, len(bank), bank_chunk):
        sim = q @ bank[s:s + bank_chunk].T
        if q_ids is not None:
            sim.masked_fill_(q_ids[:, None] == b_ids[None, s:s + bank_chunk], -2.0)
        best = torch.cat([best, sim], 1).topk(k, dim=1).values
    return best


def _joint_ids(query_ids, bank_ids, dev):
    if query_ids is None:
        return None, None
    both = pd.factorize(np.concatenate([np.asarray(query_ids), np.asarray(bank_ids)]))[0]
    n = len(query_ids)
    return torch.as_tensor(both[:n], device=dev), torch.as_tensor(both[n:], device=dev)


@torch.no_grad()
def knn_score(query, bank, k: int = 5, chunk: int = 2048, device=None, query_ids=None, bank_ids=None,
              bank_chunk: int = 65536) -> np.ndarray:
    """Mean cosine distance of each query row to its k nearest bank rows (inputs are normalised here).
    query_ids/bank_ids: bank rows sharing the query's id are excluded (e.g. same burst)."""
    dev = _device(device)
    bank = normalize(bank).to(dev)
    qi, bi = _joint_ids(query_ids, bank_ids, dev)
    q = _t(query)
    out = []
    for s in range(0, len(q), chunk):
        sim = _topk_sim(normalize(q[s:s + chunk]).to(dev), bank, k, None if qi is None else qi[s:s + chunk], bi, bank_chunk)
        out.append((1.0 - sim).mean(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


@torch.no_grad()
def patch_knn_score(query_grid, bank_patches, k: int = 1, topk_patches: int = 1, chunk: int = 64, device=None,
                    query_ids=None, bank_ids=None, bank_chunk: int = 65536) -> np.ndarray:
    """PatchCore-style crop score. query_grid (N, P, D) (any array-like, e.g. an fp16 memmap), bank_patches (M, D).
    Each patch gets its mean distance to its k nearest bank patches; the crop score is the mean of its
    `topk_patches` largest patch scores (1 = max). query_ids (N,)/bank_ids (M,) exclude same-id bank patches."""
    dev = _device(device)
    bank = normalize(bank_patches).to(dev)
    qi, bi = _joint_ids(query_ids, bank_ids, dev)
    out = []
    for s in range(0, len(query_grid), chunk):
        g = normalize(_t(np.asarray(query_grid[s:s + chunk]))).to(dev)       # (c, P, D)
        c, p, d = g.shape
        ids = None if qi is None else qi[s:s + chunk].repeat_interleave(p)
        sim = _topk_sim(g.reshape(c * p, d), bank, k, ids, bi, bank_chunk)
        dist = (1.0 - sim).mean(1).reshape(c, p)
        out.append(dist.topk(min(topk_patches, p), dim=1).values.mean(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def subsample_bank(x, n: int, seed: int = 0, method: str = "random", return_idx: bool = False):
    """Rows of x (kept in original order). 'random': uniform without replacement. 'coreset': greedy k-center on a
    128-d random projection of a random 4n pre-sample (cheap approximation of PatchCore's coreset)."""
    x = _t(x)
    m = len(x)
    if n >= m:
        idx = np.arange(m)
    else:
        rng = np.random.default_rng(seed)
        if method == "random":
            idx = np.sort(rng.choice(m, n, replace=False))
        elif method == "coreset":
            pre = np.sort(rng.choice(m, min(m, 4 * n), replace=False))
            z = normalize(x[pre]) @ torch.randn(x.shape[1], 128, generator=torch.Generator().manual_seed(seed))
            sel = [int(rng.integers(len(pre)))]
            dmin = (z - z[sel[0]]).norm(dim=1)
            for _ in range(n - 1):
                j = int(dmin.argmax())
                sel.append(j)
                dmin = torch.minimum(dmin, (z - z[j]).norm(dim=1))
            idx = np.sort(pre[sel])
        else:
            raise ValueError(method)
    return (idx, x[idx]) if return_idx else x[idx]


def auroc_ap_f1(y, score) -> dict:
    """AUROC, average precision, best F1 over thresholds and recall at precision >= 0.5 (NaN / 0-guarded when
    one class only)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
    y = np.asarray(y).astype(int)
    s = np.nan_to_num(np.asarray(score, dtype=np.float64), nan=0.0, posinf=1e12, neginf=-1e12)
    out = {"n": len(y), "n_pos": int(y.sum()), "auroc": float("nan"), "ap": float("nan"), "f1": float("nan"),
           "rec_p50": float("nan")}
    if len(y) == 0 or y.min() == y.max():
        return out
    prec, rec, _ = precision_recall_curve(y, s)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    ok = prec >= 0.5
    out.update(auroc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)), f1=float(f1.max()),
               rec_p50=float(rec[ok].max()) if ok.any() else 0.0)
    return out
