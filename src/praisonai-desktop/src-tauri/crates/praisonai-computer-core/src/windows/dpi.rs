//! Windows Per-Monitor V2 DPI awareness guard and virtual-desktop coordinate math.
//!
//! Ensures Tokio worker threads never leak thread-local DPI awareness state across tasks,
//! and provides exact integer pixel-center normalization for `SendInput` (`MOUSEEVENTF_ABSOLUTE |
//! MOUSEEVENTF_VIRTUALDESK`), including negative multi-monitor virtual desktop coordinates.

use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use crate::driver::DisplayInfo;

/// Upper bound of Win32 `SendInput` normalized virtual-desktop coordinates (`0..=65535`).
pub const VIRTUAL_DESK_MAX_COORD: i32 = 65_535;

/// Total coordinate buckets in Win32 `SendInput` normalized space (`65536`).
pub const VIRTUAL_DESK_COORD_SPAN: i64 = 65_536;

/// Compute the exact Win32 `SendInput` `MOUSEEVENTF_VIRTUALDESK` normalized coordinate
/// targeting the center of physical pixel `x_px` along an axis with virtual-desktop
/// origin `origin_px` and extent `extent_px`.
///
/// Uses the exact pixel-center formula:
/// `((2 * rel + 1) * 65536) / (2 * ext)`
/// clamped to `0..=65535`, where `rel = x_px - origin_px`.
///
/// Correctly handles negative multi-monitor virtual coordinates (e.g. a secondary monitor
/// positioned to the left of or above the primary monitor) and non-positive extents.
pub fn virtual_desk_normalized_coord(x_px: i32, origin_px: i32, extent_px: i32) -> i32 {
    if extent_px <= 0 {
        return 0;
    }
    let rel = i64::from(x_px) - i64::from(origin_px);
    let ext = i64::from(extent_px);
    let numerator = (2 * rel + 1).saturating_mul(VIRTUAL_DESK_COORD_SPAN);
    let denominator = 2 * ext;
    let raw = numerator.div_euclid(denominator);
    raw.clamp(0, i64::from(VIRTUAL_DESK_MAX_COORD)) as i32
}

/// Bounding rectangle of the Win32 virtual desktop across all active monitors in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualDesktopBounds {
    /// `SM_XVIRTUALSCREEN` (may be negative on multi-monitor layouts).
    pub origin_x: i32,
    /// `SM_YVIRTUALSCREEN` (may be negative on multi-monitor layouts).
    pub origin_y: i32,
    /// `SM_CXVIRTUALSCREEN` (total virtual width in pixels).
    pub width: i32,
    /// `SM_CYVIRTUALSCREEN` (total virtual height in pixels).
    pub height: i32,
}

impl VirtualDesktopBounds {
    pub const fn new(origin_x: i32, origin_y: i32, width: i32, height: i32) -> Self {
        Self {
            origin_x,
            origin_y,
            width,
            height,
        }
    }

    /// Derive virtual desktop bounds from a slice of [`DisplayInfo`] descriptors.
    ///
    /// Returns `None` if `displays` is empty or contains no positive-area displays.
    pub fn from_displays(displays: &[DisplayInfo]) -> Option<Self> {
        let mut min_x = i64::MAX;
        let mut min_y = i64::MAX;
        let mut max_x = i64::MIN;
        let mut max_y = i64::MIN;
        let mut found = false;

        for d in displays {
            let w = if d.pixel_width > 0 {
                i64::from(d.pixel_width)
            } else if d.width_pt.is_finite() && d.width_pt > 0.0 {
                d.width_pt.round() as i64
            } else {
                continue;
            };
            let h = if d.pixel_height > 0 {
                i64::from(d.pixel_height)
            } else if d.height_pt.is_finite() && d.height_pt > 0.0 {
                d.height_pt.round() as i64
            } else {
                continue;
            };
            if !d.origin_x.is_finite() || !d.origin_y.is_finite() {
                continue;
            }
            let ox = d.origin_x.round() as i64;
            let oy = d.origin_y.round() as i64;
            min_x = min_x.min(ox);
            min_y = min_y.min(oy);
            max_x = max_x.max(ox.saturating_add(w));
            max_y = max_y.max(oy.saturating_add(h));
            found = true;
        }

        if !found || max_x <= min_x || max_y <= min_y {
            return None;
        }

        Some(Self {
            origin_x: min_x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
            origin_y: min_y.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
            width: (max_x - min_x).clamp(1, i64::from(i32::MAX)) as i32,
            height: (max_y - min_y).clamp(1, i64::from(i32::MAX)) as i32,
        })
    }

    /// Normalize a physical virtual-desktop pixel `(x_px, y_px)` into `(dx, dy)` in `0..=65535`
    /// for `SendInput` with `MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`.
    pub fn normalize_pixel(&self, x_px: i32, y_px: i32) -> (i32, i32) {
        (
            virtual_desk_normalized_coord(x_px, self.origin_x, self.width),
            virtual_desk_normalized_coord(y_px, self.origin_y, self.height),
        )
    }
}

/// Query the live Win32 virtual desktop bounds under Per-Monitor V2 DPI awareness.
#[cfg(windows)]
pub fn query_virtual_desktop_bounds() -> Option<VirtualDesktopBounds> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    };

    let _dpi = PerMonitorDpiGuard::enter();
    let origin_x = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) };
    let origin_y = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) };
    let width = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) };
    let height = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) };
    if width <= 0 || height <= 0 {
        return None;
    }
    Some(VirtualDesktopBounds::new(origin_x, origin_y, width, height))
}

/// Non-Windows stub returning `None`; callers fall back to [`VirtualDesktopBounds::from_displays`].
#[cfg(not(windows))]
pub fn query_virtual_desktop_bounds() -> Option<VirtualDesktopBounds> {
    None
}

/// Abstract thread DPI awareness context value used to test RAII restoration cross-platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadDpiContext {
    Unaware,
    SystemAware,
    PerMonitorAware,
    PerMonitorAwareV2,
}

/// Generic RAII DPI awareness guard restoring the previous context on `Drop`.
///
/// Used both to validate guard semantics on non-Windows hosts and to model the
/// Windows `SetThreadDpiAwarenessContext` contract cleanly.
pub struct ScopedDpiContextGuard<'a, S, R>
where
    S: FnMut(ThreadDpiContext) -> Option<ThreadDpiContext>,
    R: FnMut(ThreadDpiContext),
{
    previous: Option<ThreadDpiContext>,
    restore: &'a mut R,
    _set_marker: PhantomData<S>,
}

impl<'a, S, R> ScopedDpiContextGuard<'a, S, R>
where
    S: FnMut(ThreadDpiContext) -> Option<ThreadDpiContext>,
    R: FnMut(ThreadDpiContext),
{
    pub fn enter(mut set_fn: S, restore: &'a mut R) -> Self {
        let previous = set_fn(ThreadDpiContext::PerMonitorAwareV2);
        Self {
            previous,
            restore,
            _set_marker: PhantomData,
        }
    }

    pub const fn previous(&self) -> Option<ThreadDpiContext> {
        self.previous
    }
}

impl<S, R> Drop for ScopedDpiContextGuard<'_, S, R>
where
    S: FnMut(ThreadDpiContext) -> Option<ThreadDpiContext>,
    R: FnMut(ThreadDpiContext),
{
    fn drop(&mut self) {
        if let Some(prev) = self.previous.take() {
            (self.restore)(prev);
        }
    }
}

/// RAII thread-local Per-Monitor V2 DPI awareness guard.
///
/// On Windows, calls `SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)`
/// on construction and restores the previous thread DPI context in [`Drop`]. Marked `!Send`
/// via `PhantomData<*mut ()>` so it cannot be held across `.await` points onto another Tokio
/// worker thread.
pub struct PerMonitorDpiGuard {
    #[cfg(windows)]
    previous: windows_sys::Win32::UI::HiDpi::DPI_AWARENESS_CONTEXT,
    active: bool,
    /// Prevent sending across threads (Win32 DPI context is strictly thread-local).
    _not_send: PhantomData<*mut ()>,
}

impl PerMonitorDpiGuard {
    /// Switch the current thread into `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`
    /// until the returned guard is dropped.
    pub fn enter() -> Self {
        #[cfg(windows)]
        {
            use windows_sys::Win32::UI::HiDpi::{
                SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
            };
            let previous =
                unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
            Self {
                previous,
                active: !previous.is_null(),
                _not_send: PhantomData,
            }
        }
        #[cfg(not(windows))]
        {
            Self {
                active: true,
                _not_send: PhantomData,
            }
        }
    }

    /// Return `true` if Per-Monitor V2 DPI awareness was successfully activated.
    pub const fn is_active(&self) -> bool {
        self.active
    }
}

impl Drop for PerMonitorDpiGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            if !self.previous.is_null() {
                unsafe {
                    windows_sys::Win32::UI::HiDpi::SetThreadDpiAwarenessContext(self.previous);
                }
                self.previous = std::ptr::null_mut();
            }
        }
        self.active = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn virtual_desk_pixel_center_math_handles_primary_and_negative_monitors() {
        // Single 1920x1080 primary monitor at origin (0, 0).
        // Pixel 0 center: ((0 + 1) * 65536) / (2 * 1920) = 65536 / 3840 = 17.
        assert_eq!(virtual_desk_normalized_coord(0, 0, 1920), 17);
        // Rightmost pixel 1919 center: (3839 * 65536) / 3840 = 65518.
        assert_eq!(virtual_desk_normalized_coord(1919, 0, 1920), 65_518);
        // Midpoint pixel 960 center: (1921 * 65536) / 3840 = 32785.
        assert_eq!(virtual_desk_normalized_coord(960, 0, 1920), 32_785);

        // Dual-monitor layout: secondary 1920px left of primary -> origin = -1920, extent = 3840.
        assert_eq!(virtual_desk_normalized_coord(-1920, -1920, 3840), 8);
        assert_eq!(virtual_desk_normalized_coord(0, -1920, 3840), 32_776);
        assert_eq!(virtual_desk_normalized_coord(1919, -1920, 3840), 65_527);

        // Clamping beyond virtual bounds and zero/negative extent safety.
        assert_eq!(virtual_desk_normalized_coord(-5000, -1920, 3840), 0);
        assert_eq!(virtual_desk_normalized_coord(9999, -1920, 3840), 65_535);
        assert_eq!(virtual_desk_normalized_coord(100, 0, 0), 0);
        assert_eq!(virtual_desk_normalized_coord(100, 0, -100), 0);
    }

    #[test]
    fn virtual_desktop_bounds_merges_mixed_dpi_and_negative_origins() {
        let displays = vec![
            DisplayInfo {
                id: "display-left".to_string(),
                numeric_id: 2,
                name: "Left 1080p".to_string(),
                origin_x: -1920.0,
                origin_y: -120.0,
                width_pt: 1920.0,
                height_pt: 1080.0,
                pixel_width: 1920,
                pixel_height: 1080,
                scale_factor: 1.0,
                is_primary: false,
            },
            DisplayInfo {
                id: "display-main".to_string(),
                numeric_id: 1,
                name: "Primary 4K".to_string(),
                origin_x: 0.0,
                origin_y: 0.0,
                width_pt: 2560.0,
                height_pt: 1440.0,
                pixel_width: 3840,
                pixel_height: 2160,
                scale_factor: 1.5,
                is_primary: true,
            },
        ];

        let bounds = VirtualDesktopBounds::from_displays(&displays).expect("bounds");
        assert_eq!(bounds.origin_x, -1920);
        assert_eq!(bounds.origin_y, -120);
        assert_eq!(bounds.width, 5760);
        assert_eq!(bounds.height, 2280);

        let (nx, ny) = bounds.normalize_pixel(-1920, -120);
        assert_eq!(nx, 5);
        assert_eq!(ny, 14);
        assert_eq!(VirtualDesktopBounds::from_displays(&[]), None);
    }

    #[test]
    fn dpi_guard_restores_previous_thread_context_on_drop() {
        let current = Cell::new(ThreadDpiContext::SystemAware);
        let mut restore = |prev| current.set(prev);

        {
            let guard = ScopedDpiContextGuard::enter(
                |next| {
                    let prev = current.get();
                    current.set(next);
                    Some(prev)
                },
                &mut restore,
            );
            assert_eq!(guard.previous(), Some(ThreadDpiContext::SystemAware));
            assert_eq!(current.get(), ThreadDpiContext::PerMonitorAwareV2);
        }

        // Tokio worker thread context must be cleanly restored after guard drop.
        assert_eq!(current.get(), ThreadDpiContext::SystemAware);

        // Smoke-test PerMonitorDpiGuard enter/drop lifecycle on every platform.
        let native_guard = PerMonitorDpiGuard::enter();
        assert!(native_guard.is_active());
        drop(native_guard);
    }
}
