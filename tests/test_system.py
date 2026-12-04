import cv2
import numpy as np

from pvdet.system import apply_classifier, assign_labels, oracle_labels, relabel, score_system

EO, IR = "train/EO/image/train_0001.jpg", "train/IR/image/train_0001.jpg"


def quad(x, y, w=40, h=20):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def gt_fixture():
    return {EO: [{"label": "solar_panel", "points": quad(0, 0), "reason": None},
                 {"label": "crack", "points": quad(100, 0), "reason": None}],
            IR: [{"label": "hotspot", "points": quad(0, 0), "reason": None},
                 {"label": "solar_panel", "points": quad(100, 0), "reason": None}]}


def det_of(gt):
    return {k: [{"label": "solar_panel", "points": o["points"], "conf": 0.9} for o in v] for k, v in gt.items()}


def test_assign_labels_threshold_and_modality():
    boxes = [{"points": quad(0, 0), "conf": 0.9}, {"points": quad(50, 0), "conf": 0.8}]
    assert [b["label"] for b in assign_labels(boxes, [0.7, 0.2], "EO", 0.5)] == ["crack", "solar_panel"]
    assert [b["label"] for b in assign_labels(boxes, [0.5, 0.2], "IR", 0.5)] == ["hotspot", "solar_panel"]
    assert assign_labels(boxes, [0.7, 0.2], "EO", 0.5)[0]["points"] == boxes[0]["points"]


def test_oracle_labels_best_iou_and_unmatched():
    gt = gt_fixture()
    pred = det_of(gt)
    pred[EO].append({"label": "solar_panel", "points": quad(300, 300), "conf": 0.9})   # false positive
    out, unmatched = oracle_labels(gt, pred)
    assert [b["label"] for b in out[EO]] == ["solar_panel", "crack", "solar_panel"]
    assert [b["label"] for b in out[IR]] == ["hotspot", "solar_panel"]
    assert unmatched == 1


def test_scoring_perfect_detector_with_oracle_and_without_classifier():
    gt = gt_fixture()
    pred = det_of(gt)
    imgs = list(gt)
    orc, _ = oracle_labels(gt, pred)
    assert score_system(gt, orc, imgs)["both"]["F1_TIoU"] > 0.99
    base = score_system(gt, relabel(pred, {}, imgs, 0.3, {}), imgs)
    assert base["EO"]["F1"]["crack"] == 0 and base["IR"]["F1"]["hotspot"] == 0
    assert 0 < base["EO"]["F1_TIoU"] < 1


def test_apply_classifier_runs_network_once_for_many_sweeps(tmp_path):
    gt = gt_fixture()
    pred = det_of(gt)
    pred[EO][0]["conf"] = 0.35
    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((200, 300, 3), np.uint8))
    calls = []

    def fake(clf, img, quads, batch=64, tta=False):
        calls.append(len(quads))
        return np.array([1.0 if q[0][0] >= 100 else 0.0 for q in quads])   # defect iff the right-hand module

    table = apply_classifier(pred, {"EO": object(), "IR": object()}, lambda k: str(tmp_path / "a.jpg"), 0.3,
                             classify_fn=fake)
    assert calls == [2, 2]
    for dc in (0.3, 0.5):
        for thr in (0.1, 0.5, 0.9):
            relabel(pred, table, list(gt), dc, {"EO": thr, "IR": thr})
    assert calls == [2, 2]
    p = relabel(pred, table, [EO], 0.5, {"EO": 0.5}, strip_conf=True)
    assert [b["label"] for b in p[EO]] == ["crack"] and "conf" not in p[EO][0]   # 0.35-conf box filtered out
    again = apply_classifier(pred, {"EO": object()}, lambda k: "x", 0.3, images=[EO], table=table, classify_fn=fake)
    assert again is table and calls == [2, 2]


def test_modality_without_classifier_and_image_without_boxes(tmp_path):
    gt = gt_fixture()
    pred = det_of(gt)
    pred[EO] = []
    assert apply_classifier(pred, {}, lambda k: "x", 0.3, classify_fn=lambda *a, **k: 1 / 0) == {}
    out = relabel(pred, {}, list(gt), 0.3, {})
    assert out[EO] == [] and {b["label"] for b in out[IR]} == {"solar_panel"}
    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((50, 50, 3), np.uint8))
    t = apply_classifier(pred, {"EO": object()}, lambda k: str(tmp_path / "a.jpg"), 0.3, images=[EO],
                         classify_fn=lambda *a, **k: 1 / 0)    # never called: no boxes
    assert len(t[EO]["probs"]) == 0
    assert relabel(pred, t, [EO], 0.3, {"EO": 0.5})[EO] == []
    assert oracle_labels(gt, pred, images=[EO])[0][EO] == []
