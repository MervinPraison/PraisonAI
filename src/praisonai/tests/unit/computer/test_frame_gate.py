"""Unit tests for 256x160 cell-center luma FrameGate and roi_digest."""

from __future__ import annotations

import pytest
from praisonaiagents.computer.protocols import NormRect
from praisonai.computer.frame_gate import FrameGate, roi_digest


def _solid_rgb(width: int, height: int, r: int, g: int, b: int) -> bytearray:
    return bytearray(bytes((r, g, b)) * (width * height))


def _paint_rect_rgb(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgb: tuple[int, int, int],
) -> None:
    r, g, b = rgb
    for y in range(max(0, y0), min(height, y1)):
        for x in range(max(0, x0), min(width, x1)):
            off = (y * width + x) * 3
            buf[off] = r
            buf[off + 1] = g
            buf[off + 2] = b


@pytest.mark.parametrize("use_numpy", [False, True])
def test_luma_formula_rgb_and_bgr_match(use_numpy: bool):
    if use_numpy:
        pytest.importorskip("numpy")
    gate = FrameGate(grid_w=4, grid_h=4, use_numpy=use_numpy)
    numpy_calls = [0]
    if use_numpy:
        assert gate._np is not None
        orig_np_sampler = gate._sample_luma_numpy

        def _counting_np(*args, **kwargs):
            numpy_calls[0] += 1
            return orig_np_sampler(*args, **kwargs)

        gate._sample_luma_numpy = _counting_np  # type: ignore[method-assign]
    else:
        assert gate._np is None

    # R=100, G=150, B=200 -> (200*29 + 150*150 + 100*77) >> 8 = (5800+22500+7700)>>8 = 36000>>8 = 140
    expected_luma = (200 * 29 + 150 * 150 + 100 * 77) >> 8
    rgb = _solid_rgb(8, 8, 100, 150, 200)
    bgr = _solid_rgb(8, 8, 200, 150, 100)

    grid_rgb = gate.sample_luma_grid(rgb, 8, 8, pixel_format="rgb")
    grid_bgr = gate.sample_luma_grid(bgr, 8, 8, pixel_format="bgr")
    assert len(grid_rgb) == 16
    assert set(grid_rgb) == {expected_luma}
    assert grid_bgr == grid_rgb
    if use_numpy:
        assert numpy_calls[0] == 2


def test_sticky_baseline_accumulates_gradual_changes():
    now = [0.0]
    gate = FrameGate(
        grid_w=16,
        grid_h=10,
        luma_threshold=6,
        heartbeat_s=10.0,
        clock=lambda: now[0],
        use_numpy=False,
    )
    f0 = _solid_rgb(32, 20, 100, 100, 100)
    d0 = gate.evaluate(f0, 32, 20)
    assert d0.emit is True
    assert d0.reason == "initial_frame"

    # +3 luma -> below threshold (6), dropped; sticky baseline stays at 100
    now[0] = 0.2
    f1 = _solid_rgb(32, 20, 103, 103, 103)
    d1 = gate.evaluate(f1, 32, 20)
    assert d1.emit is False
    assert d1.reason == "static"

    # Another +4 luma (total +7 relative to sticky baseline 100) -> MUST emit!
    now[0] = 0.4
    f2 = _solid_rgb(32, 20, 107, 107, 107)
    d2 = gate.evaluate(f2, 32, 20)
    assert d2.emit is True
    assert d2.reason == "luma_changed"
    assert d2.changed_cells > 0


def test_top_row_and_hud_rect_exclusions():
    now = [0.0]
    hud_rect = NormRect(x=750.0, y=750.0, width=250.0, height=250.0)
    gate = FrameGate(
        grid_w=16,
        grid_h=10,
        luma_threshold=6,
        heartbeat_s=10.0,
        exclude_top_row=True,
        excluded_rects=(hud_rect,),
        clock=lambda: now[0],
    )
    base = _solid_rgb(32, 20, 50, 50, 50)
    assert gate.evaluate(base, 32, 20).emit is True

    # Change ONLY menu-bar row 0 (y in [0, 2)) -> ignored!
    now[0] = 0.1
    top_changed = bytearray(base)
    _paint_rect_rgb(top_changed, 32, 20, 0, 0, 32, 2, (250, 250, 250))
    assert gate.evaluate(top_changed, 32, 20).emit is False

    # Change ONLY inside excluded HUD rect (x in [24, 32), y in [15, 20)) -> ignored!
    now[0] = 0.2
    hud_changed = bytearray(base)
    _paint_rect_rgb(hud_changed, 32, 20, 25, 16, 32, 20, (250, 250, 250))
    assert gate.evaluate(hud_changed, 32, 20).emit is False

    # Change outside excluded regions -> emitted!
    now[0] = 0.3
    body_changed = bytearray(base)
    _paint_rect_rgb(body_changed, 32, 20, 4, 6, 12, 12, (220, 220, 220))
    dec = gate.evaluate(body_changed, 32, 20)
    assert dec.emit is True
    assert dec.dirty_bbox is not None


def test_heartbeat_emits_on_static_screen():
    now = [1.0]
    gate = FrameGate(grid_w=8, grid_h=8, heartbeat_s=1.0, clock=lambda: now[0])
    frame = _solid_rgb(16, 16, 80, 80, 80)
    assert gate.evaluate(frame, 16, 16).reason == "initial_frame"

    now[0] = 1.5
    assert gate.evaluate(frame, 16, 16).emit is False

    now[0] = 2.05
    dec = gate.evaluate(frame, 16, 16)
    assert dec.emit is True
    assert dec.reason == "heartbeat"


def test_busy_screen_suppression_with_unchanged_a11y_hash():
    now = [0.0]
    gate = FrameGate(
        grid_w=16,
        grid_h=10,
        luma_threshold=6,
        heartbeat_s=10.0,
        busy_rect_suppress_count=3,
        clock=lambda: now[0],
    )
    base = _solid_rgb(32, 20, 20, 20, 20)
    assert gate.evaluate(base, 32, 20, a11y_hash="tree-v1").emit is True

    # Animate a banner in the exact same region with same a11y_hash
    results = []
    for step in range(4):
        now[0] += 0.1
        f = bytearray(base)
        val = 40 + (step % 2) * 120
        _paint_rect_rgb(f, 32, 20, 4, 6, 12, 10, (val, val, val))
        results.append(gate.evaluate(f, 32, 20, a11y_hash="tree-v1"))

    assert results[0].emit is True
    assert results[1].emit is True
    assert results[2].emit is False
    assert results[2].reason == "busy_rect_suppressed"
    assert results[3].emit is False

    # Once a11y_hash changes, animation emits immediately again
    now[0] += 0.1
    f_new = bytearray(base)
    _paint_rect_rgb(f_new, 32, 20, 4, 6, 12, 10, (240, 240, 240))
    dec = gate.evaluate(f_new, 32, 20, a11y_hash="tree-v2")
    assert dec.emit is True
    assert dec.reason == "luma_changed"


def test_roi_digest_detects_local_changes_only():
    buf_a = _solid_rgb(20, 20, 10, 20, 30)
    buf_b = bytearray(buf_a)
    _paint_rect_rgb(buf_b, 20, 20, 12, 12, 18, 18, (200, 100, 50))

    top_left = NormRect(0.0, 0.0, 400.0, 400.0)
    bottom_right = NormRect(500.0, 500.0, 500.0, 500.0)

    assert roi_digest(buf_a, 20, 20, top_left) == roi_digest(buf_b, 20, 20, top_left)
    assert roi_digest(buf_a, 20, 20, bottom_right) != roi_digest(
        buf_b, 20, 20, bottom_right
    )
