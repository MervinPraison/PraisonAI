"""Unit tests for DisplayLayout, DeskDive mixed-DPI axis-shift, and DisplayFrameFence."""

from __future__ import annotations

import threading

import pytest
from praisonaiagents.computer.protocols import DisplayGeometry, NormPoint, NormRect
from praisonai.computer.geometry import (
    DisplayFrameFence,
    DisplayLayout,
    StaleDisplayInput,
)


def _retina_and_external() -> list[DisplayGeometry]:
    return [
        DisplayGeometry(
            display_id="primary-retina",
            x=0.0,
            y=0.0,
            width_pt=1440.0,
            height_pt=900.0,
            width_px=2880,
            height_px=1800,
            scale_factor=2.0,
            is_primary=True,
        ),
        DisplayGeometry(
            display_id="right-1x",
            x=1440.0,
            y=0.0,
            width_pt=1920.0,
            height_pt=1080.0,
            width_px=1920,
            height_px=1080,
            scale_factor=1.0,
            is_primary=False,
        ),
    ]


def test_mixed_dpi_deskdive_axis_shift_right_display():
    layout = DisplayLayout(_retina_and_external())
    pb_primary = layout.physical_bounds("primary-retina")
    pb_right = layout.physical_bounds("right-1x")

    assert pb_primary.phys_x == 0.0
    assert pb_primary.phys_y == 0.0
    assert pb_primary.width_px == 2880
    # Right 1x monitor must start immediately at 2880 physical px (1440 + 1440*(2-1))
    assert pb_right.phys_x == 2880.0
    assert pb_right.phys_y == 0.0
    assert pb_right.width_px == 1920


def test_mixed_dpi_rezero_when_retina_is_left_of_primary():
    displays = [
        DisplayGeometry(
            display_id="left-retina",
            x=-1000.0,
            y=0.0,
            width_pt=1000.0,
            height_pt=800.0,
            width_px=2000,
            height_px=1600,
            scale_factor=2.0,
            is_primary=False,
        ),
        DisplayGeometry(
            display_id="primary-1x",
            x=0.0,
            y=0.0,
            width_pt=1920.0,
            height_pt=1080.0,
            width_px=1920,
            height_px=1080,
            scale_factor=1.0,
            is_primary=True,
        ),
    ]
    layout = DisplayLayout(displays)
    pb_left = layout.physical_bounds("left-retina")
    pb_primary = layout.physical_bounds("primary-1x")

    # Re-zeroed to primary: primary at 0, left-retina spans [-2000, 0)
    assert pb_primary.phys_x == 0.0
    assert pb_left.phys_x == -2000.0


def test_mixed_dpi_vertical_stack_and_no_column_double_count():
    displays = [
        DisplayGeometry("top-left", 0.0, 0.0, 1000.0, 600.0, 2000, 1200, 2.0, True),
        DisplayGeometry("bottom-left", 0.0, 600.0, 1000.0, 600.0, 1000, 600, 1.0, False),
        DisplayGeometry("right", 1000.0, 0.0, 1000.0, 1000.0, 1000, 1000, 1.0, False),
    ]
    layout = DisplayLayout(displays)
    assert layout.physical_bounds("bottom-left").phys_y == 1200.0
    assert layout.physical_bounds("bottom-left").phys_x == 0.0
    assert layout.physical_bounds("right").phys_x == 2000.0


def test_pixel_center_norm1000_roundtrip_and_edge_safety():
    layout = DisplayLayout(_retina_and_external())
    for nx, ny in ((0.0, 0.0), (500.0, 500.0), (1000.0, 1000.0), (123.4, 789.6)):
        pt = NormPoint(nx, ny)
        px, py = layout.norm_to_physical_pixel(pt, "primary-retina", pixel_center=True)
        back = layout.physical_pixel_to_norm(px, py, "primary-retina", pixel_center=True)
        assert back.x == pytest.approx(nx, abs=1e-4)
        assert back.y == pytest.approx(ny, abs=1e-4)

        gx, gy = layout.norm_to_global_point(pt, "primary-retina", pixel_center=True)
        back_g = layout.global_point_to_norm(gx, gy, "primary-retina", pixel_center=True)
        assert back_g.x == pytest.approx(nx, abs=1e-4)
        assert back_g.y == pytest.approx(ny, abs=1e-4)

    # Edge point 1000.0 must stay strictly inside primary display (not bleed into right-1x at x=1440)
    gx_edge, _ = layout.norm_to_global_point(NormPoint(1000.0, 500.0), "primary-retina")
    assert gx_edge < 1440.0
    assert layout.display_at_global_point(gx_edge, 450.0).display_id == "primary-retina"


def test_global_point_physical_pixel_conversion():
    layout = DisplayLayout(_retina_and_external())
    # Point at x=1540 (100pt into right-1x display) -> physical x = 2880 + 100 = 2980
    px, py = layout.global_point_to_physical_pixel(1540.0, 200.0)
    assert px == pytest.approx(2980.0)
    assert py == pytest.approx(200.0)

    gx, gy = layout.physical_pixel_to_global_point(px, py)
    assert gx == pytest.approx(1540.0)
    assert gy == pytest.approx(200.0)


def test_quartz_appkit_y_flip_roundtrip():
    layout = DisplayLayout(_retina_and_external())
    ax, ay = layout.quartz_to_appkit_point(100.0, 200.0)
    assert (ax, ay) == (100.0, 700.0)
    assert layout.appkit_to_quartz_point(ax, ay) == (100.0, 200.0)

    ar = layout.quartz_to_appkit_rect(50.0, 100.0, 200.0, 150.0)
    assert ar == (50.0, 650.0, 200.0, 150.0)
    assert layout.appkit_to_quartz_rect(*ar) == (50.0, 100.0, 200.0, 150.0)


def test_norm_rect_to_global_rect():
    layout = DisplayLayout(_retina_and_external())
    x, y, w, h = layout.norm_rect_to_global_rect(
        NormRect(100.0, 200.0, 500.0, 250.0), "right-1x"
    )
    assert x == pytest.approx(1440.0 + 192.0)
    assert y == pytest.approx(216.0)
    assert w == pytest.approx(960.0)
    assert h == pytest.approx(270.0)


def test_display_frame_fence_validation_and_thread_safety():
    fence = DisplayFrameFence(initial=1)
    assert fence.current_generation == 1
    assert fence.validate(1) is True
    assert fence.validate(None) is True
    assert fence.validate(None, require_present=True) is False
    assert fence.validate(0) is False

    with pytest.raises(StaleDisplayInput) as exc_info:
        fence.validate(0, raise_on_stale=True)
    assert exc_info.value.expected == 1
    assert exc_info.value.received == 0

    # Concurrent advances must be strictly atomic
    threads = [threading.Thread(target=fence.advance) for _ in range(25)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fence.current_generation == 26
    assert fence.assert_current(26) == 26
