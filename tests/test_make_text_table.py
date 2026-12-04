import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_text_table as mt  # noqa: E402


class FakeScorer:
    """Character-overlap 'BERTScore': a sentence close to the others of its category scores high."""

    def score(self, cands, refs, batch_size=64):
        f = torch.tensor([len(set(c) & set(r)) / max(len(set(c) | set(r)), 1) for c, r in zip(cands, refs)])
        return f, f, f


def test_leave_one_out_medoid_and_defaults():
    rows = [("EO", "eo_a", "aaab"), ("EO", "eo_a", "aaac"), ("EO", "eo_a", "aaa"), ("EO", "eo_a", "zzzz"),
            ("EO", "eo_b", "qqq"), ("IR", "ir_a", "xxyy"), ("IR", "ir_a", "xxyz"), ("IR", "ir_a", "xxyy")]
    t = mt.build_table(rows, FakeScorer())
    assert t["categories"]["eo_a"] in {"aaab", "aaac", "aaa"}      # never the outlier "zzzz"
    assert t["categories"]["eo_b"] == "qqq"                        # single-sentence category
    assert t["default"] == {"EO": "eo_a", "IR": "ir_a"}            # most frequent category of each modality
    assert t["modality"]["ir_a"] == "IR"
