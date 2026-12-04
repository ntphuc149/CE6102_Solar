"""Build the category -> sentence table used for the `reason` field.

    python scripts/make_text_table.py --train-dir DIR --groups-csv train_groups.csv [--device cuda] [--out text_table.json]

For every proxy category (scripts/text_analysis.py) the sentence with the highest mean rescaled BERTScore F1 against the
OTHER train sentences of its category is chosen (leave-one-out medoid, official BERTScore config). Text run 4 showed that
this plain medoid is as good as any composed sentence on held-out references, so nothing fancier is used.
Output JSON: {"categories": {cat: sentence}, "modality": {cat: "EO"|"IR"}, "default": {"EO": cat, "IR": cat}} where the
default (used when a classifier has no category head) is the most frequent category of the modality.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_analysis import load_defects, pair_scores  # noqa: E402


def build_table(rows: list[tuple[str, str, str]], scorer) -> dict:
    uniq = sorted({t for _, _, t in rows})
    cat_of, mod_of = {}, {}
    for mod, c, t in rows:
        cat_of.setdefault(t, c)
        mod_of[c] = mod
    by_cat = defaultdict(list)
    for i, t in enumerate(uniq):
        by_cat[cat_of[t]].append(i)
    F = pair_scores(scorer, uniq, uniq)
    np.fill_diagonal(F, np.nan)                                  # leave-one-out: never score a sentence against itself
    best = {}
    for c, idx in by_cat.items():
        if len(idx) == 1:
            best[c] = uniq[idx[0]]
            continue
        sub = F[np.ix_(idx, idx)]
        best[c] = uniq[idx[int(np.nanargmax(np.nanmean(sub, axis=1)))]]
    counts = Counter(c for _, c, _ in rows)
    default = {m: max((c for c in by_cat if mod_of[c] == m), key=lambda c: counts[c]) for m in ("EO", "IR")}
    return {"categories": best, "modality": mod_of, "default": default}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--groups-csv", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="text_table.json")
    ap.add_argument("--default-ir", help="category whose sentence is used for every IR hotspot (the IR classifier has no category head); "
                                         "default: the most frequent IR category. The submitted system uses ir_bypass_diode, chosen "
                                         "by F1_TEXT feedback among the four IR sentences.")
    a = ap.parse_args()
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True, device=a.device)
    table = build_table(load_defects(Path(a.train_dir), Path(a.groups_csv)), scorer)
    if a.default_ir:
        if table["modality"].get(a.default_ir) != "IR":
            raise SystemExit(f"--default-ir {a.default_ir!r} is not an IR category: {sorted(c for c, m in table['modality'].items() if m == 'IR')}")
        table["default"]["IR"] = a.default_ir
    Path(a.out).write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    for c, s in table["categories"].items():
        print(f"{c:28s} {s}")
    print("default:", table["default"], "->", a.out)


if __name__ == "__main__":
    main()
