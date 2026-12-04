import numpy as np

from pvdet.rectify import jitter_quad, order_quad, rectify


def test_order_quad_is_clockwise_from_top_left_with_short_first_edge():
    # landscape box (w=40, h=20), vertices given in a scrambled order
    pts = [[40, 20], [0, 0], [0, 20], [40, 0]]
    q = order_quad(pts)
    assert np.linalg.norm(q[1] - q[0]) <= np.linalg.norm(q[3] - q[0]) + 1e-4  # first edge is the short side
    cross = np.cross(q[1] - q[0], q[3] - q[0])
    assert cross != 0 and np.sign(cross) == np.sign(np.cross(q[2] - q[1], q[0] - q[1]))  # consistent winding


def test_rectify_puts_the_module_in_the_centre_and_keeps_the_margin():
    img = np.zeros((200, 300, 3), np.uint8)
    img[50:150, 100:180] = 255                                   # white portrait module 80 x 100
    quad = [[100, 50], [180, 50], [180, 150], [100, 150]]
    crop = rectify(img, quad, out_hw=(120, 96), margin=0.2)
    assert crop.shape == (120, 96, 3)
    inner = crop[int(120 * .2 / 1.4) + 1:-int(120 * .2 / 1.4) - 1, int(96 * .2 / 1.4) + 1:-int(96 * .2 / 1.4) - 1]
    assert inner.mean() > 250 and crop[:5].mean() < 5            # module bright, outside margin dark


def test_rectify_rotated_landscape_module_becomes_portrait():
    img = np.zeros((200, 300, 3), np.uint8)
    img[80:120, 50:250] = 200                                    # landscape 200 x 40
    crop = rectify(img, [[50, 80], [250, 80], [250, 120], [50, 120]], out_hw=(160, 64), margin=0.0)
    assert crop.shape == (160, 64, 3) and crop.mean() > 190


def test_jitter_quad_is_identity_without_noise_and_bounded_with_noise():
    quad = [[10, 10], [60, 12], [58, 110], [8, 108]]
    rng = np.random.default_rng(0)
    assert np.allclose(jitter_quad(quad, rng, 0, 0, 0), order_quad(quad), atol=1e-3)
    j = jitter_quad(quad, rng)
    assert np.abs(j - order_quad(quad)).max() < 40
