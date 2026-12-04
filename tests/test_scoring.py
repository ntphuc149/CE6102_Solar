"""Checks against the worked examples in the evaluation kit README (sections 5 and 7.5)."""
import math

import pytest

from pvdet.scoring import (aggregate_text, localization_score, match_instances,
                           text_score, to_polygon)


def rect(x1, y1, x2, y2, label="crack", **kw):
    return {"label": label, "points": [[x1, y1], [x2, y2]], **kw}


IMG = "test/EO/image/test_001.jpg"
GT = {IMG: [rect(0, 0, 10, 10), rect(20, 0, 30, 10)]}
PRED = {IMG: [rect(0, 0, 10, 8), rect(0, 0, 10, 5), rect(5, 0, 30, 10)]}


def test_section5_worked_example():
    out = localization_score(GT, PRED)
    assert out["R"]["crack"] == pytest.approx(0.52)
    assert out["P"]["crack"] == pytest.approx(1.12 / 3)
    assert out["F1"]["crack"] == pytest.approx(0.4346, abs=1e-4)


def test_section5_extra_invalid_polygon_lowers_precision():
    pred = {IMG: PRED[IMG] + [{"label": "crack", "points": [[0, 0], [5, 5], [10, 10]]}]}
    out = localization_score(GT, pred)
    assert out["P"]["crack"] == pytest.approx(0.28)
    assert out["F1"]["crack"] == pytest.approx(0.364, abs=1e-3)


def test_figure_eight_is_repaired_to_one_triangle():
    assert to_polygon([[0, 0], [10, 10], [10, 0], [0, 10]]).area == pytest.approx(25)


def test_perfect_prediction_scores_one_and_absent_class_is_excluded():
    gt = {IMG: [rect(0, 0, 10, 10, "solar_panel"), rect(20, 0, 30, 10, "crack")]}
    out = localization_score(gt, gt)
    assert set(out["F1"]) == {"solar_panel", "crack"}  # hotspot: no GT, no prediction
    assert out["F1_TIoU"] == pytest.approx(1.0)


def test_class_with_prediction_but_no_gt_counts_as_zero():
    gt = {IMG: [rect(0, 0, 10, 10, "solar_panel")]}
    pred = {IMG: [rect(0, 0, 10, 10, "solar_panel"), rect(50, 50, 60, 60, "hotspot")]}
    out = localization_score(gt, pred)
    assert out["F1"]["hotspot"] == 0.0
    assert out["F1_TIoU"] == pytest.approx(0.5)


def test_matching_is_greedy_one_to_one_with_iou_threshold():
    gt = {IMG: [rect(0, 0, 10, 10), rect(20, 0, 30, 10)]}
    pred = {IMG: [rect(0, 0, 10, 10), rect(0, 0, 10, 10), rect(20, 0, 30, 4)]}  # last IoU 0.4
    m = match_instances(gt, pred)
    assert [(x["gt"], x["pred"]) for x in m] == [(0, 0)]  # duplicate and low-IoU box unmatched


def test_matching_ignores_solar_panel_and_other_classes():
    gt = {IMG: [rect(0, 0, 10, 10, "solar_panel"), rect(20, 0, 30, 10, "hotspot")]}
    pred = {IMG: [rect(0, 0, 10, 10, "solar_panel"), rect(20, 0, 30, 10, "crack")]}
    assert match_instances(gt, pred) == []


def test_section75_text_examples():
    cats = ["A", "B"]
    one = aggregate_text({"A": [0.8, 0.6, 0.0], "B": [0.7, 0.5]}, cats)
    assert one["raw"] == pytest.approx(0.525)
    assert one["F1_TEXT"] == pytest.approx(0.5625)
    assert aggregate_text({"A": [0.8, 0.6, 0.0]}, cats)["F1_TEXT"] == 0  # B never matched
    assert aggregate_text({"A": [0.8], "B": [0.10, -0.20]}, cats)["F1_TEXT"] == 0  # m_B <= 0
    low = aggregate_text({"A": [0.8, 0.6, 0.0], "B": [0.2, 0.2]}, cats)  # spec case 4
    assert low["raw"] == pytest.approx(0.28, abs=1e-2)
    assert low["F1_TEXT"] == 0  # raw <= 0.30


def test_text_score_end_to_end_with_stub_scorer():
    gt = {IMG: [rect(0, 0, 10, 10, category="K")]}
    pred = {IMG: [rect(0, 0, 10, 10, reason="  ")]}
    blank = text_score(gt, pred, {"K": ["ref"]}, lambda r, refs: 0.0 if not (r or "").strip() else 1.0)
    assert blank["F1_TEXT"] == 0
    pred = {IMG: [rect(0, 0, 10, 10, reason="ref")]}
    full = text_score(gt, pred, {"K": ["ref"]}, lambda r, refs: 1.0 if r in refs else 0.0)
    assert math.isclose(full["F1_TEXT"], 1.0)
