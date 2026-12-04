import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rebuild_submission as rb  # noqa: E402

BOX = [[0, 0], [10, 0], [10, 10], [0, 10]]
TABLE = {"categories": {"eo_a": "sentence a", "eo_b": "sentence b"}, "modality": {"eo_a": "EO", "eo_b": "EO"},
         "default": {"EO": "eo_a", "IR": "eo_a"}}


def scores(probs, cats=None):
    return {"test/EO/image/test_001.jpg": {"mod": "EO", "boxes": [
        {"points": BOX, "conf": 0.9, "prob": p, "cat": (cats[i] if cats else None)} for i, p in enumerate(probs)]}}


def labels(sub):
    return [o["label"] for o in sub["test/EO/image/test_001.jpg"]]


def test_threshold_then_cap_keeps_the_most_probable_defects_in_box_order():
    s = scores([0.2, 0.9, 0.7, 0.95, 0.6])
    sub = rb.build(s, {"EO": []}, TABLE, {"EO": 0.5}, {"EO": 2})
    assert labels(sub) == ["solar_panel", "crack", "solar_panel", "crack", "solar_panel"]      # the two highest: 0.95 and 0.9
    sub = rb.build(s, {"EO": []}, TABLE, {"EO": 0.65}, {"EO": None})
    assert labels(sub) == ["solar_panel", "crack", "crack", "crack", "solar_panel"]            # no cap, 0.7/0.9/0.95 pass


def test_reason_only_on_defects_and_category_argmax_or_default():
    s = scores([0.9, 0.1], cats=[[0.1, 0.9], [0.9, 0.1]])
    sub = rb.build(s, {"EO": ["eo_a", "eo_b"]}, TABLE, {"EO": 0.5}, {"EO": 2})
    objs = sub["test/EO/image/test_001.jpg"]
    assert objs[0]["reason"] == "sentence b" and "reason" not in objs[1]
    sub = rb.build(scores([0.9]), {"EO": []}, TABLE, {"EO": 0.5}, {"EO": 2})                    # no category head -> default
    assert sub["test/EO/image/test_001.jpg"][0]["reason"] == "sentence a"


def test_missing_probability_never_becomes_a_defect():
    sub = rb.build(scores([None, 0.9]), {"EO": []}, TABLE, {"EO": 0.0}, {"EO": 2})
    assert labels(sub) == ["solar_panel", "crack"]


def test_frac_policy_flags_only_the_top_images():
    scores = {f"test/EO/image/test_{i:03d}.jpg": {"mod": "EO", "boxes": [
        {"points": BOX, "conf": 0.9, "prob": p, "cat": None}]} for i, p in enumerate([0.9, 0.8, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01])}
    sub = rb.build(scores, {"EO": []}, TABLE, {"EO": 0.0}, {"EO": 2}, 0.0, {"EO": 0.2})
    flagged = [k for k, v in sub.items() if v[0]["label"] == "crack"]
    assert flagged == ["test/EO/image/test_000.jpg", "test/EO/image/test_001.jpg"]
    sub = rb.build(scores, {"EO": []}, TABLE, {"EO": 0.0}, {"EO": 2})                       # no frac: everything above thr 0 is flagged
    assert sum(v[0]["label"] == "crack" for v in sub.values()) == 10


def test_topn_keeps_exactly_the_n_best_boxes_per_modality():
    scores = {"test/EO/image/test_001.jpg": {"mod": "EO", "boxes": [
        {"points": BOX, "conf": 0.9, "prob": p, "cat": None} for p in (0.9, 0.8, 0.7, 0.2, 0.1)]}}
    sub = rb.build(scores, {"EO": []}, TABLE, {"EO": 0.99}, {"EO": None}, 0.0, None, {"EO": 3})
    assert labels(sub) == ["crack", "crack", "crack", "solar_panel", "solar_panel"]
