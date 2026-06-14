import pytest

from shenzhen.geometry import GameRect, Layout


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_ratio_mouse_pixel_roundtrip(scale):
    gr = GameRect.from_window(
        win_bounds=(100.0, 50.0, 800.0, 600.0),
        letterbox=(0.1, 0.05, 0.8, 0.9),
        scale=scale,
    )
    # game area in logical points
    assert gr.game_x == pytest.approx(180.0)
    assert gr.game_w == pytest.approx(640.0)
    # center ratio -> mouse (logical points), scale-independent
    mx, my = gr.ratio_to_mouse(0.5, 0.5)
    assert (mx, my) == pytest.approx((500.0, 350.0))
    # center ratio -> screenshot pixel scales with the backing factor
    px, py = gr.ratio_to_image_px(0.5, 0.5)
    assert (px, py) == (round(400 * scale), round(300 * scale))
    # pixel -> mouse inverts back to the same logical point
    assert gr.image_px_to_mouse(px, py) == pytest.approx((mx, my), abs=1.0 / scale)


def test_window_region_is_physical_pixels():
    gr = GameRect.from_window((0.0, 0.0, 800.0, 600.0), (0, 0, 1, 1), scale=2.0)
    assert gr.window_region == {"left": 0, "top": 0, "width": 1600, "height": 1200}


def test_layout_grid_and_roundtrip():
    lo = Layout()
    # columns march right by col_dx; cards fan down by card_dy
    assert lo.card_grab_point(1, 0)[0] == pytest.approx(lo.card_grab_point(0, 0)[0] + lo.col_dx)
    assert lo.card_grab_point(0, 1)[1] == pytest.approx(lo.card_grab_point(0, 0)[1] + lo.card_dy)
    # glyph box has the configured size and sits at the card's top-left corner
    x0, y0, x1, y1 = lo.glyph_box(3, 2)
    assert (x1 - x0, y1 - y0) == pytest.approx((lo.glyph_w, lo.glyph_h))
    tlx, tly = lo.card_top_left(3, 2)
    assert (x0, y0) == pytest.approx((tlx + lo.glyph_inset_x, tly + lo.glyph_inset_y))
    # cell glyph box uses the same corner offset from a full card's top-left
    assert lo.cell_glyph_box(0.5, 0.5)[2] - lo.cell_glyph_box(0.5, 0.5)[0] == pytest.approx(lo.glyph_w)
    # dict round-trip preserves tuples
    assert Layout.from_dict(lo.to_dict()) == lo
