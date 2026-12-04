"""How much can the root-cause text earn? Offline analysis with the official BERTScore config (spec 7.3).

    python scripts/text_analysis.py --train-dir DIR --groups-csv train_groups.csv [--device cuda]

The organisers' root-cause categories and reference sentences are hidden. As a PROXY, defects are grouped into
categories by (modality, scene group, wording) and the other train sentences of a category play the role of the
reference descriptions. All numbers are therefore proxies, not official values.
Output: within/cross-category scores s, and a simulated F1_TEXT for several decision strategies.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvdet.scoring import aggregate_text  # noqa: E402


def category(mod: str, group: str, text: str) -> str:
    """Heuristic proxy categories read off the train sentences (see the printed list in the analysis)."""
    if mod == "EO":
        return {"G04": "eo_deep_crack", "G01": "eo_surface_damage", "G07": "eo_impact_crack"}[group]
    if group == "G03":
        return "ir_bypass_diode"
    if group == "G04":
        return "ir_cell_crack" if ("電池片" in text or "裂紋" in text) else "ir_module_crack"
    return "ir_micro_crack_electrical"            # G02 and G01


def load_defects(train_dir: Path, groups_csv: Path) -> list[tuple[str, str, str]]:
    with open(groups_csv, encoding="utf-8-sig", newline="") as f:
        groups = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    rows = []
    for mod, lab in (("EO", "crack"), ("IR", "hotspot")):
        for p in sorted((train_dir / mod / "label").glob("*.json")):
            for s in json.loads(p.read_text(encoding="utf-8"))["shapes"]:
                if s["label"] == lab:
                    rows.append((mod, category(mod, groups[p.stem], s["reason"]), s["reason"]))
    return rows


def pair_scores(scorer, cands: list[str], refs: list[str], batch: int = 256) -> np.ndarray:
    """F[i, j] = rescaled BERTScore F1 of candidate i against reference j (all pairs)."""
    ci = [c for c in cands for _ in refs]
    rj = [r for _ in cands for r in refs]
    out = []
    for k in range(0, len(ci), batch):
        _, _, f = scorer.score(ci[k:k + batch], rj[k:k + batch], batch_size=batch)
        out.append(f.numpy())
    return np.concatenate(out).reshape(len(cands), len(refs))


def expected_s(F: np.ndarray, cand_ids: list[int], refs_by_cat: dict[str, list[int]], cat: str, n_refs: int,
               trials: int, rng: random.Random) -> float:
    """Mean over random reference sets (n_refs sentences of `cat`, the candidate itself excluded) of max_r F[cand, r]."""
    vals = []
    for c in cand_ids:
        pool = [j for j in refs_by_cat[cat] if j != c]
        for _ in range(trials):
            vals.append(max(F[c, j] for j in rng.sample(pool, min(n_refs, len(pool)))))
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--groups-csv", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-refs", type=int, default=5, help="assumed number of hidden reference sentences per category")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = load_defects(Path(a.train_dir), Path(a.groups_csv))
    counts = Counter(c for _, c, _ in rows)
    print("category sizes (instances):", dict(counts))
    uniq = sorted({t for _, _, t in rows})
    cat_of = {}
    for _, c, t in rows:
        cat_of.setdefault(t, c)
    sent_by_cat = defaultdict(list)
    for t in uniq:
        sent_by_cat[cat_of[t]].append(uniq.index(t))
    cats = sorted(sent_by_cat)
    print(f"{len(uniq)} unique sentences in {len(cats)} proxy categories")

    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True,
                        device=a.device)
    F = pair_scores(scorer, uniq, uniq)                        # all pairs of unique sentences
    Path("work").mkdir(exist_ok=True)
    np.save("work/text_F.npy", F)

    # 1) best single sentence ("medoid") per category and its expected s on the same / other categories
    print("\n== best single sentence per category: expected s against each category's references ==")
    print(f"(each cell: mean over {a.trials} random sets of {a.n_refs} references; rescaled BERTScore F1)")
    medoid = {}
    table = np.zeros((len(cats), len(cats)))
    for i, cat in enumerate(cats):
        score = {c: expected_s(F, [c], sent_by_cat, cat, a.n_refs, a.trials, rng) for c in sent_by_cat[cat]}
        medoid[cat] = max(score, key=score.get)
        for j, other in enumerate(cats):
            table[i, j] = expected_s(F, [medoid[cat]], sent_by_cat, other, a.n_refs, a.trials, rng)
        print(f"  {cat:28s} -> {uniq[medoid[cat]]}")
    print("\nrows = sentence of category, cols = references of category")
    print(" " * 28 + " ".join(f"{c[:10]:>10s}" for c in cats))
    for i, cat in enumerate(cats):
        print(f"{cat:28s}" + " ".join(f"{table[i, j]:10.3f}" for j in range(len(cats))))

    # 2) simulated F1_TEXT on a subset that mirrors the train category mix (every GT matched)
    def simulate(pick) -> dict:
        s_by_cat = defaultdict(list)
        for _, cat, _ in rows:
            sent = pick(cat)
            pool = [j for j in sent_by_cat[cat] if j != sent]
            s_by_cat[cat].append(max(F[sent, j] for j in rng.sample(pool, min(a.n_refs, len(pool)))))
        return aggregate_text(s_by_cat, cats)

    print("\n== simulated F1_TEXT (all GT matched; proxy references) ==")
    r = simulate(lambda c: medoid[c])
    print(f"perfect category + best sentence : raw={r['raw']:.3f} F1_TEXT={r['F1_TEXT']:.3f}")
    wrong = {c: medoid[cats[(cats.index(c) + 1) % len(cats)]] for c in cats}
    r = simulate(lambda c: wrong[c])
    print(f"always a WRONG category          : raw={r['raw']:.3f} F1_TEXT={r['F1_TEXT']:.3f}")
    best_universal = max(range(len(uniq)), key=lambda c: np.mean([
        expected_s(F, [c], sent_by_cat, cat, a.n_refs, 5, rng) for cat in cats]))
    r = simulate(lambda c: best_universal)
    print(f"one universal sentence           : raw={r['raw']:.3f} F1_TEXT={r['F1_TEXT']:.3f}  ({uniq[best_universal]})")
    for acc in (0.9, 0.7, 0.5):
        vals = []
        for _ in range(10):
            r = simulate(lambda c: medoid[c] if rng.random() < acc else medoid[rng.choice(cats)])
            vals.append(r["F1_TEXT"])
        print(f"category accuracy {acc:.0%}: mean F1_TEXT over 10 draws = {np.mean(vals):.3f}")


if __name__ == "__main__":
    main()
