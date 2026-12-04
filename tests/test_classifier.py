import numpy as np
import pytest
import torch

pytest.importorskip("timm")

from pvdet.classifier import (FocalLoss, build_model, classify_quads, default_out_hw, load_classifier,  # noqa: E402
                              make_checkpoint, make_loss, param_groups, patch_size)
from pvdet.preprocess import ir_to_gray3  # noqa: E402

HW = (64, 40)
QUADS = [[[10, 10], [60, 10], [60, 90], [10, 90]], [[80, 10], [140, 12], [138, 100], [82, 98]],
         [[0, 0], [30, 0], [30, 50], [0, 50]]]


def tiny():
    torch.manual_seed(0)
    return build_model("resnet18", pretrained=False, img_size=HW)       # conv net: img_size is ignored


def test_build_model_single_logit_and_vit_img_size():
    assert tiny().eval()(torch.zeros(2, 3, *HW)).shape == (2, 1)
    vit = build_model("vit_tiny_patch16_224", pretrained=False, img_size=(64, 48)).eval()
    assert vit(torch.zeros(1, 3, 64, 48)).shape == (1, 1)


def test_default_sizes_are_multiples_of_the_patch():
    assert patch_size("vit_large_patch14_dinov2.lvd142m") == 14 and patch_size("convnext_tiny") == 32
    for name in ("vit_large_patch14_dinov2.lvd142m", "vit_base_patch16_siglip_256.v2_webli", "convnext_tiny", "resnet50"):
        for mod in ("EO", "IR"):
            h, w = default_out_hw(name, mod)
            u = patch_size(name)
            assert h % u == 0 and w % u == 0 and h > w


def test_losses():
    logit, y = torch.tensor([2.0, -2.0, 0.5]), torch.tensor([1.0, 0.0, 1.0])
    bce = make_loss("bce")(logit, y)
    assert torch.isclose(bce, torch.nn.functional.binary_cross_entropy_with_logits(logit, y))
    assert make_loss("bce", pos_weight=5.0)(logit, y) > bce
    assert torch.isclose(FocalLoss(gamma=0.0)(logit, y), bce, atol=1e-6)             # gamma 0 == BCE
    assert make_loss("focal", gamma=2.0)(logit, y) < bce                             # easy examples down-weighted
    with pytest.raises(ValueError):
        make_loss("hinge")


def test_param_groups_layer_decay_and_no_decay():
    m = build_model("vit_tiny_patch16_224", pretrained=False, img_size=(64, 48))
    g = param_groups(m, 1e-3, 0.05, layer_decay=0.7)
    assert min(x["lr_scale"] for x in g) < 0.2 and max(x["lr_scale"] for x in g) == pytest.approx(1.0)
    assert sum(len(x["params"]) for x in g) == len(list(m.parameters()))
    assert {x["weight_decay"] for x in param_groups(tiny(), 1e-3, 0.05)} == {0.05, 0.0}


def test_checkpoint_roundtrip_and_classify_quads(tmp_path):
    m, p = tiny(), tmp_path / "m.pt"
    torch.save(make_checkpoint(m, "resnet18", HW, 0.1, "EO"), p)
    ck = torch.load(p)
    assert set(ck) >= {"backbone", "state_dict", "out_hw", "margin", "modality", "img_mean", "img_std", "pretrained_cfg_note"}
    clf = load_classifier(p, device="cpu")
    assert clf.out_hw == HW and clf.modality == "EO" and not clf.model.training
    for a, b in zip(m.state_dict().values(), clf.model.state_dict().values()):
        assert torch.equal(a, b)
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    p1 = classify_quads(clf, img, QUADS, batch=2)
    assert p1.shape == (3,) and p1.dtype == np.float32 and ((p1 >= 0) & (p1 <= 1)).all()
    assert np.allclose(p1, classify_quads(clf, img, QUADS, batch=3), atol=1e-5)    # batch-size invariant
    pt = classify_quads(clf, img, QUADS, tta=True)
    assert pt.shape == (3,) and ((pt >= 0) & (pt <= 1)).all()
    assert classify_quads(clf, img, []).shape == (0,)


def test_classify_quads_ir_colour_input_goes_through_gray_conversion(tmp_path):
    p = tmp_path / "ir.pt"
    torch.save(make_checkpoint(tiny(), "resnet18", HW, 0.1, "IR"), p)
    clf = load_classifier(p, device="cpu")
    color = np.random.default_rng(1).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    assert np.allclose(classify_quads(clf, color, QUADS[:1]), classify_quads(clf, ir_to_gray3(color), QUADS[:1]))


def test_load_classifier_accepts_cli_style_device_index(tmp_path):
    import torch
    from pvdet.classifier import load_classifier, make_checkpoint, build_model
    if not torch.cuda.is_available():
        import pytest
        pytest.skip("needs a GPU to resolve device '0'")
