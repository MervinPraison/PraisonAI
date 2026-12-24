//! Native Windows Direct2D / `UpdateLayeredWindowIndirect` dirty-band overlay canvas.
//!
//! Renders the 1.5px 4-state perimeter trust border (`guide` / `confirm` / `drive` / `paused`)
//! and 2D vector annotations onto a click-through, non-activating Win32 layered window
//! (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`).
//!
//! Guarantees:
//! - Honors `PRAISONAI_NATIVE_OVERLAY=0` (returns `DisabledByFlag` so the shell cleanly
//!   falls back to the Stage 2A WebView overlay).
//! - Tracks `display_affinity_verified` via `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`
//!   followed by `GetWindowDisplayAffinity` read-back verification.
//! - Computes minimal dirty-band rectangles for `UpdateLayeredWindowIndirect` so 4K overlays
//!   only upload changed border strips or annotation bounds.
//! - Respects Windows `prefers_reduced_motion` (`SPI_GETCLIENTAREAANIMATION`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::driver::{
    CanvasColor, CanvasShape, DriverError, NativeOverlayCanvas, RuntimeFeatureFlags,
    TrustBorderState, ENV_NATIVE_OVERLAY,
};

/// Win32 `WS_EX_LAYERED` (`0x00080000`).
pub const WS_EX_LAYERED: u32 = 0x0008_0000;
/// Win32 `WS_EX_TRANSPARENT` (`0x00000020`) — click-through hit-testing.
pub const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
/// Win32 `WS_EX_TOPMOST` (`0x00000008`).
pub const WS_EX_TOPMOST: u32 = 0x0000_0008;
/// Win32 `WS_EX_TOOLWINDOW` (`0x00000080`) — hidden from taskbar and Alt-Tab.
pub const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
/// Win32 `WS_EX_NOACTIVATE` (`0x08000000`) — never steals foreground focus.
pub const WS_EX_NOACTIVATE: u32 = 0x0800_0000;

/// Combined extended window style required for every native Windows overlay HWND.
pub const OVERLAY_WINDOW_EX_STYLE: u32 =
    WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;

/// Win32 `WDA_EXCLUDEFROMCAPTURE` (`0x00000011`, Windows 10 2004+).
pub const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;

/// Perimeter trust border thickness in DIPs/pixels (`1.5 px`).
pub const TRUST_BORDER_WIDTH_PX: f64 = 1.5;

/// Default corner radius applied to the perimeter trust border.
pub const TRUST_BORDER_CORNER_RADIUS_PX: f64 = 10.0;

/// Verify that `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` succeeded AND
/// `GetWindowDisplayAffinity` read back `WDA_EXCLUDEFROMCAPTURE`.
pub const fn verify_display_affinity(set_succeeded: bool, queried_affinity: Option<u32>) -> bool {
    match (set_succeeded, queried_affinity) {
        (true, Some(affinity)) => affinity == WDA_EXCLUDEFROMCAPTURE,
        _ => false,
    }
}

/// Convert a linear RGBA [`CanvasColor`] into premultiplied BGRA8 bytes for
/// `UpdateLayeredWindowIndirect` (`AC_SRC_ALPHA`).
pub fn premultiply_bgra8(color: CanvasColor) -> [u8; 4] {
    let a = color.a.clamp(0.0, 1.0);
    let r = (color.r.clamp(0.0, 1.0) * a * 255.0).round() as u8;
    let g = (color.g.clamp(0.0, 1.0) * a * 255.0).round() as u8;
    let b = (color.b.clamp(0.0, 1.0) * a * 255.0).round() as u8;
    let a_u8 = (a * 255.0).round() as u8;
    [b, g, r, a_u8]
}

/// Pure visual specification for the Windows 1.5px 4-state perimeter trust border.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WinBorderStyle {
    pub state: TrustBorderState,
    pub stroke_width_px: f64,
    pub corner_radius_px: f64,
    pub color: CanvasColor,
    pub opacity: f32,
    pub animated_pulse: bool,
}

/// Resolve the 1.5px 4-state trust border styling, disabling pulse animations when
/// `prefers_reduced_motion` is `true`.
pub const fn win_border_style_for_state(
    state: TrustBorderState,
    prefers_reduced_motion: bool,
) -> WinBorderStyle {
    match state {
        TrustBorderState::Idle => WinBorderStyle {
            state,
            stroke_width_px: 0.0,
            corner_radius_px: TRUST_BORDER_CORNER_RADIUS_PX,
            color: CanvasColor::rgba(0.0, 0.0, 0.0, 0.0),
            opacity: 0.0,
            animated_pulse: false,
        },
        TrustBorderState::Guide => WinBorderStyle {
            state,
            stroke_width_px: TRUST_BORDER_WIDTH_PX,
            corner_radius_px: TRUST_BORDER_CORNER_RADIUS_PX,
            color: CanvasColor::rgba(0.23, 0.51, 0.96, 0.92), // Blue (#3B82F6)
            opacity: 1.0,
            animated_pulse: !prefers_reduced_motion,
        },
        TrustBorderState::Confirm => WinBorderStyle {
            state,
            stroke_width_px: TRUST_BORDER_WIDTH_PX,
            corner_radius_px: TRUST_BORDER_CORNER_RADIUS_PX,
            color: CanvasColor::rgba(0.96, 0.62, 0.04, 0.95), // Amber (#F59E0B)
            opacity: 1.0,
            animated_pulse: !prefers_reduced_motion,
        },
        TrustBorderState::Drive => WinBorderStyle {
            state,
            stroke_width_px: TRUST_BORDER_WIDTH_PX,
            corner_radius_px: TRUST_BORDER_CORNER_RADIUS_PX,
            color: CanvasColor::rgba(0.06, 0.73, 0.51, 0.95), // Emerald (#10B981)
            opacity: 1.0,
            animated_pulse: !prefers_reduced_motion,
        },
        TrustBorderState::Paused => WinBorderStyle {
            state,
            stroke_width_px: TRUST_BORDER_WIDTH_PX,
            corner_radius_px: TRUST_BORDER_CORNER_RADIUS_PX,
            color: CanvasColor::rgba(0.58, 0.64, 0.72, 0.85), // Slate (#94A3B8)
            opacity: 0.85,
            animated_pulse: false,
        },
    }
}

/// Dirty-band rectangle passed as `UPDATELAYEREDWINDOWINFO.prcDirty` to `UpdateLayeredWindowIndirect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyBandRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl DirtyBandRect {
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    pub const fn width(&self) -> i32 {
        self.right.saturating_sub(self.left)
    }

    pub const fn height(&self) -> i32 {
        self.bottom.saturating_sub(self.top)
    }

    pub const fn is_non_empty(&self) -> bool {
        self.right > self.left && self.bottom > self.top
    }

    /// Return the union bounding box of two non-empty dirty bands.
    pub fn union(self, other: Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }
}

/// Compute the 4 perimeter dirty bands (top, bottom, left, right strips) covering a
/// trust border of thickness `band_px` around a `(width, height)` display.
pub fn border_dirty_bands(width: i32, height: i32, band_px: i32) -> Vec<DirtyBandRect> {
    if width <= 0 || height <= 0 || band_px <= 0 {
        return Vec::new();
    }
    let t = band_px.min(width).min(height);
    let mut bands = vec![
        DirtyBandRect::new(0, 0, width, t),
        DirtyBandRect::new(0, height - t, width, height),
    ];
    if height > 2 * t {
        bands.push(DirtyBandRect::new(0, t, t, height - t));
        bands.push(DirtyBandRect::new(width - t, t, width, height - t));
    }
    bands.into_iter().filter(DirtyBandRect::is_non_empty).collect()
}

/// Compute a conservative dirty-band rectangle bounding a single [`CanvasShape`] with stroke padding.
pub fn shape_dirty_band(shape: &CanvasShape) -> Option<DirtyBandRect> {
    let (min_x, min_y, max_x, max_y) = match shape {
        CanvasShape::Box {
            x,
            y,
            width,
            height,
            stroke_width,
            ..
        } => {
            let pad = stroke_width.max(0.0) + 2.0;
            (*x - pad, *y - pad, *x + *width + pad, *y + *height + pad)
        }
        CanvasShape::Circle {
            cx,
            cy,
            radius,
            stroke_width,
            ..
        } => {
            let r = radius.max(0.0) + stroke_width.max(0.0) + 2.0;
            (*cx - r, *cy - r, *cx + r, *cy + r)
        }
        CanvasShape::Ellipse {
            cx,
            cy,
            rx,
            ry,
            stroke_width,
            ..
        } => {
            let pad = stroke_width.max(0.0) + 2.0;
            let ex = rx.max(0.0) + pad;
            let ey = ry.max(0.0) + pad;
            (*cx - ex, *cy - ey, *cx + ex, *cy + ey)
        }
        CanvasShape::Point { x, y, radius, .. } => {
            let r = radius.max(1.0) * 2.0 + 2.0;
            (*x - r, *y - r, *x + r, *y + r)
        }
        CanvasShape::Caption {
            x,
            y,
            text,
            max_width,
            ..
        } => {
            let w = max_width.max(40.0);
            let lines = (text.chars().count().max(1) / 32).max(1) as f64;
            let h = lines * 24.0 + 16.0;
            (*x - 4.0, *y - 4.0, *x + w + 4.0, *y + h + 4.0)
        }
    };

    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return None;
    }

    let rect = DirtyBandRect::new(
        min_x.floor() as i32,
        min_y.floor() as i32,
        max_x.ceil() as i32,
        max_y.ceil() as i32,
    );
    rect.is_non_empty().then_some(rect)
}

/// Compute the minimal dirty band covering all changed shapes between `previous` and `next`.
pub fn diff_shapes_dirty_band(
    previous: &[CanvasShape],
    next: &[CanvasShape],
) -> Option<DirtyBandRect> {
    if previous == next {
        return None;
    }
    previous
        .iter()
        .chain(next.iter())
        .filter_map(shape_dirty_band)
        .reduce(DirtyBandRect::union)
}

/// Per-display retained state for [`WinOverlayCanvas`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WinDisplayCanvasState {
    pub display_id: String,
    pub ex_style: u32,
    pub border_state: TrustBorderState,
    pub border_style: WinBorderStyle,
    pub shapes: Vec<CanvasShape>,
    pub last_dirty_band: Option<DirtyBandRect>,
    pub display_affinity_verified: bool,
    pub revision: u64,
}

impl WinDisplayCanvasState {
    fn new(display_id: String, reduced_motion: bool, affinity_verified: bool) -> Self {
        Self {
            display_id,
            ex_style: OVERLAY_WINDOW_EX_STYLE,
            border_state: TrustBorderState::Idle,
            border_style: win_border_style_for_state(TrustBorderState::Idle, reduced_motion),
            shapes: Vec::new(),
            last_dirty_band: None,
            display_affinity_verified: affinity_verified,
            revision: 0,
        }
    }
}

/// Query Windows `SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION)` to detect reduced motion.
#[cfg(windows)]
pub fn system_prefers_reduced_motion() -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SystemParametersInfoW, SPI_GETCLIENTAREAANIMATION,
    };
    let mut animations_enabled: i32 = 1;
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            (&mut animations_enabled as *mut i32).cast(),
            0,
        )
    };
    ok != 0 && animations_enabled == 0
}

#[cfg(not(windows))]
pub fn system_prefers_reduced_motion() -> bool {
    false
}

/// Apply `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` and verify via
/// `GetWindowDisplayAffinity`.
///
/// # Safety
/// `hwnd` must be either null or a valid live Win32 window handle belonging to the current process.
#[cfg(windows)]
pub unsafe fn apply_and_verify_window_display_affinity(
    hwnd: windows_sys::Win32::Foundation::HWND,
) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowDisplayAffinity, SetWindowDisplayAffinity,
    };
    if hwnd.is_null() {
        return false;
    }
    let set_ok = unsafe { SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) } != 0;
    let mut actual: u32 = 0;
    let get_ok = unsafe { GetWindowDisplayAffinity(hwnd, &mut actual) } != 0;
    verify_display_affinity(set_ok, get_ok.then_some(actual))
}

/// Present a premultiplied BGRA8 dirty band via `UpdateLayeredWindowIndirect`.
///
/// # Safety
/// `hwnd` must be a valid live layered Win32 window handle (`WS_EX_LAYERED`).
#[cfg(windows)]
pub unsafe fn present_dirty_band_layered(
    hwnd: windows_sys::Win32::Foundation::HWND,
    width: i32,
    height: i32,
    premultiplied_bgra: &[u8],
    dirty: Option<DirtyBandRect>,
) -> Result<(), DriverError> {
    use windows_sys::Win32::Foundation::{POINT, RECT, SIZE};
    use windows_sys::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, SelectObject, AC_SRC_ALPHA,
        AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION, DIB_RGB_COLORS,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        UpdateLayeredWindowIndirect, ULW_ALPHA, UPDATELAYEREDWINDOWINFO,
    };

    if hwnd.is_null() || width <= 0 || height <= 0 {
        return Err(DriverError::InvalidInput(
            "invalid HWND or overlay dimensions".to_string(),
        ));
    }
    let expected_bytes = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if premultiplied_bgra.len() < expected_bytes {
        return Err(DriverError::InvalidInput(
            "premultiplied BGRA buffer shorter than width * height * 4".to_string(),
        ));
    }

    let mem_dc = unsafe { CreateCompatibleDC(std::ptr::null_mut()) };
    if mem_dc.is_null() {
        return Err(DriverError::Backend(
            "CreateCompatibleDC failed for layered overlay".to_string(),
        ));
    }

    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: width,
            biHeight: -height, // top-down DIB
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            biSizeImage: expected_bytes as u32,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        },
        bmiColors: [unsafe { std::mem::zeroed() }],
    };

    let mut bits_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
    let hbitmap = unsafe {
        CreateDIBSection(
            mem_dc,
            &bmi,
            DIB_RGB_COLORS,
            &mut bits_ptr,
            std::ptr::null_mut(),
            0,
        )
    };
    if hbitmap.is_null() || bits_ptr.is_null() {
        unsafe { DeleteDC(mem_dc) };
        return Err(DriverError::Backend(
            "CreateDIBSection failed for layered overlay".to_string(),
        ));
    }

    unsafe {
        std::ptr::copy_nonoverlapping(
            premultiplied_bgra.as_ptr(),
            bits_ptr.cast::<u8>(),
            expected_bytes,
        );
    }

    let prev_obj = unsafe { SelectObject(mem_dc, hbitmap) };
    let size = SIZE {
        cx: width,
        cy: height,
    };
    let src_pt = POINT { x: 0, y: 0 };
    let blend = BLENDFUNCTION {
        BlendOp: AC_SRC_OVER as u8,
        BlendFlags: 0,
        SourceConstantAlpha: 255,
        AlphaFormat: AC_SRC_ALPHA as u8,
    };
    let dirty_rect = dirty.map(|d| RECT {
        left: d.left.clamp(0, width),
        top: d.top.clamp(0, height),
        right: d.right.clamp(0, width),
        bottom: d.bottom.clamp(0, height),
    });
    let info = UPDATELAYEREDWINDOWINFO {
        cbSize: std::mem::size_of::<UPDATELAYEREDWINDOWINFO>() as u32,
        hdcDst: std::ptr::null_mut(),
        pptDst: std::ptr::null(),
        psize: &size,
        hdcSrc: mem_dc,
        pptSrc: &src_pt,
        crKey: 0,
        pblend: &blend,
        dwFlags: ULW_ALPHA,
        prcDirty: dirty_rect
            .as_ref()
            .map_or(std::ptr::null(), |r| r as *const RECT),
    };

    let ok = unsafe { UpdateLayeredWindowIndirect(hwnd, &info) } != 0;
    unsafe {
        SelectObject(mem_dc, prev_obj);
        DeleteObject(hbitmap);
        DeleteDC(mem_dc);
    }

    if !ok {
        return Err(DriverError::Backend(
            "UpdateLayeredWindowIndirect failed".to_string(),
        ));
    }
    Ok(())
}

/// Native Windows Direct2D / `UpdateLayeredWindowIndirect` multi-monitor overlay canvas.
pub struct WinOverlayCanvas {
    flags: RuntimeFeatureFlags,
    prefers_reduced_motion: AtomicBool,
    display_affinity_verified: AtomicBool,
    displays: Mutex<HashMap<String, WinDisplayCanvasState>>,
}

impl Default for WinOverlayCanvas {
    fn default() -> Self {
        Self::new()
    }
}

impl WinOverlayCanvas {
    pub fn new() -> Self {
        Self::with_flags(
            RuntimeFeatureFlags::from_env(),
            system_prefers_reduced_motion(),
        )
    }

    pub fn with_flags(flags: RuntimeFeatureFlags, prefers_reduced_motion: bool) -> Self {
        Self {
            flags,
            prefers_reduced_motion: AtomicBool::new(prefers_reduced_motion),
            display_affinity_verified: AtomicBool::new(false),
            displays: Mutex::new(HashMap::new()),
        }
    }

    /// Extended Win32 window style flags applied to every native overlay HWND.
    pub const fn window_ex_style(&self) -> u32 {
        OVERLAY_WINDOW_EX_STYLE
    }

    /// Return whether reduced motion is currently enabled on this canvas.
    pub fn prefers_reduced_motion(&self) -> bool {
        self.prefers_reduced_motion.load(Ordering::SeqCst)
    }

    /// Return `true` only after `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` has been
    /// confirmed via `GetWindowDisplayAffinity`.
    pub fn display_affinity_verified(&self) -> bool {
        self.display_affinity_verified.load(Ordering::SeqCst)
    }

    /// Record the outcome of a `SetWindowDisplayAffinity` + `GetWindowDisplayAffinity` check
    /// and propagate the verified status to all tracked displays.
    pub fn record_display_affinity_check(
        &self,
        set_succeeded: bool,
        queried_affinity: Option<u32>,
    ) -> bool {
        let verified = verify_display_affinity(set_succeeded, queried_affinity);
        self.display_affinity_verified
            .store(verified, Ordering::SeqCst);
        if let Ok(mut map) = self.displays.lock() {
            for state in map.values_mut() {
                state.display_affinity_verified = verified;
            }
        }
        verified
    }

    /// Snapshot the retained canvas state for `display_id`, if tracked.
    pub fn display_state(&self, display_id: &str) -> Option<WinDisplayCanvasState> {
        self.displays.lock().ok()?.get(display_id).cloned()
    }

    /// Return all currently tracked display IDs sorted deterministically.
    pub fn tracked_display_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .displays
            .lock()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        ids.sort();
        ids
    }
}

impl NativeOverlayCanvas for WinOverlayCanvas {
    fn set_trust_border(
        &self,
        display_id: &str,
        state: TrustBorderState,
    ) -> Result<(), DriverError> {
        if !self.flags.native_overlay {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY));
        }
        if display_id.trim().is_empty() {
            return Err(DriverError::InvalidInput(
                "display_id must not be empty".to_string(),
            ));
        }

        let reduced = self.prefers_reduced_motion();
        let verified = self.display_affinity_verified();
        let mut map = self
            .displays
            .lock()
            .map_err(|_| DriverError::Backend("overlay canvas state lock poisoned".to_string()))?;
        let entry = map
            .entry(display_id.to_string())
            .or_insert_with(|| WinDisplayCanvasState::new(display_id.to_string(), reduced, verified));
        entry.border_state = state;
        entry.border_style = win_border_style_for_state(state, reduced);
        entry.display_affinity_verified = verified;
        entry.revision = entry.revision.saturating_add(1);
        Ok(())
    }

    fn set_shapes(&self, display_id: &str, shapes: Vec<CanvasShape>) -> Result<(), DriverError> {
        if !self.flags.native_overlay {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY));
        }
        if display_id.trim().is_empty() {
            return Err(DriverError::InvalidInput(
                "display_id must not be empty".to_string(),
            ));
        }

        let reduced = self.prefers_reduced_motion();
        let verified = self.display_affinity_verified();
        let mut map = self
            .displays
            .lock()
            .map_err(|_| DriverError::Backend("overlay canvas state lock poisoned".to_string()))?;
        let entry = map
            .entry(display_id.to_string())
            .or_insert_with(|| WinDisplayCanvasState::new(display_id.to_string(), reduced, verified));
        entry.last_dirty_band = diff_shapes_dirty_band(&entry.shapes, &shapes);
        entry.shapes = shapes;
        entry.display_affinity_verified = verified;
        entry.revision = entry.revision.saturating_add(1);
        Ok(())
    }

    fn clear(&self) -> Result<(), DriverError> {
        if !self.flags.native_overlay {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY));
        }
        let mut map = self
            .displays
            .lock()
            .map_err(|_| DriverError::Backend("overlay canvas state lock poisoned".to_string()))?;
        map.clear();
        Ok(())
    }

    fn set_reduced_motion(&self, reduced: bool) {
        self.prefers_reduced_motion.store(reduced, Ordering::SeqCst);
        if let Ok(mut map) = self.displays.lock() {
            for state in map.values_mut() {
                state.border_style = win_border_style_for_state(state.border_state, reduced);
            }
        }
    }

    fn is_native_enabled(&self) -> bool {
        self.flags.native_overlay
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_window_ex_style_includes_all_required_clickthrough_non_activating_flags() {
        assert_ne!(OVERLAY_WINDOW_EX_STYLE & WS_EX_LAYERED, 0);
        assert_ne!(OVERLAY_WINDOW_EX_STYLE & WS_EX_TRANSPARENT, 0);
        assert_ne!(OVERLAY_WINDOW_EX_STYLE & WS_EX_TOPMOST, 0);
        assert_ne!(OVERLAY_WINDOW_EX_STYLE & WS_EX_TOOLWINDOW, 0);
        assert_ne!(OVERLAY_WINDOW_EX_STYLE & WS_EX_NOACTIVATE, 0);
    }

    #[test]
    fn display_affinity_verification_requires_wda_excludefromcapture_readback() {
        assert!(verify_display_affinity(true, Some(WDA_EXCLUDEFROMCAPTURE)));
        assert!(!verify_display_affinity(false, Some(WDA_EXCLUDEFROMCAPTURE)));
        assert!(!verify_display_affinity(true, Some(0x0000_0001))); // WDA_MONITOR only
        assert!(!verify_display_affinity(true, Some(0))); // WDA_NONE
        assert!(!verify_display_affinity(true, None));
    }

    #[test]
    fn dirty_band_computation_and_premultiplied_bgra_work_cleanly() {
        let bands = border_dirty_bands(1920, 1080, 4);
        assert_eq!(bands.len(), 4);
        assert_eq!(bands[0], DirtyBandRect::new(0, 0, 1920, 4));
        assert_eq!(bands[1], DirtyBandRect::new(0, 1076, 1920, 1080));
        assert_eq!(bands[2], DirtyBandRect::new(0, 4, 4, 1076));
        assert_eq!(bands[3], DirtyBandRect::new(1916, 4, 1920, 1076));

        let box_shape = CanvasShape::Box {
            id: "b1".to_string(),
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 40.0,
            stroke_width: 2.0,
            color: CanvasColor::rgba(1.0, 0.5, 0.0, 0.5),
            corner_radius: 4.0,
        };
        let dirty = diff_shapes_dirty_band(&[], &[box_shape]).expect("dirty band");
        assert_eq!(dirty, DirtyBandRect::new(96, 196, 184, 244));

        // Premultiplied BGRA for (r=1.0, g=0.5, b=0.0, a=0.5) => B=0, G=64, R=128, A=128.
        assert_eq!(
            premultiply_bgra8(CanvasColor::rgba(1.0, 0.5, 0.0, 0.5)),
            [0, 64, 128, 128]
        );
    }

    #[test]
    fn canvas_honors_kill_switch_reduced_motion_and_affinity_tracking() {
        let disabled = WinOverlayCanvas::with_flags(
            RuntimeFeatureFlags {
                native_overlay: false,
                ..RuntimeFeatureFlags::default()
            },
            false,
        );
        assert!(!disabled.is_native_enabled());
        assert_eq!(
            disabled.set_trust_border("display-1", TrustBorderState::Drive),
            Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY))
        );

        let canvas = WinOverlayCanvas::with_flags(RuntimeFeatureFlags::default(), false);
        assert!(canvas.is_native_enabled());
        assert!(!canvas.display_affinity_verified());
        assert_eq!(canvas.window_ex_style(), OVERLAY_WINDOW_EX_STYLE);

        canvas
            .set_trust_border("display-1", TrustBorderState::Drive)
            .expect("set drive border");
        let st = canvas.display_state("display-1").expect("state");
        assert_eq!(st.border_style.stroke_width_px, 1.5);
        assert!(st.border_style.animated_pulse);
        assert!(!st.display_affinity_verified);

        // Verify WDA_EXCLUDEFROMCAPTURE readback propagates.
        assert!(canvas.record_display_affinity_check(true, Some(WDA_EXCLUDEFROMCAPTURE)));
        assert!(canvas.display_affinity_verified());
        assert!(canvas
            .display_state("display-1")
            .expect("state")
            .display_affinity_verified);

        // Toggle reduced motion -> pulse stops immediately.
        canvas.set_reduced_motion(true);
        let st_rm = canvas.display_state("display-1").expect("state");
        assert!(!st_rm.border_style.animated_pulse);

        canvas.clear().expect("clear");
        assert!(canvas.tracked_display_ids().is_empty());
    }
}
