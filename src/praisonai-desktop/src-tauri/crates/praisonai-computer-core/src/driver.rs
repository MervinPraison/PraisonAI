//! Cross-platform native driver traits, runtime kill-switches, and shared media/canvas types.
//!
//! All platform backends (`macos`, `windows`, `linux`) and the desktop shell implement
//! or consume these pure-Rust contracts without pulling in any GUI framework (`tauri`,
//! `wry`, `tao`) or C++ native build dependencies.

use std::fmt;

use jpeg_encoder::{ColorType, Encoder};
use serde::{Deserialize, Serialize};

use crate::ipc::{MAX_VIDEO_FRAME_BYTES, MEDIA_FRAME_HEADER_LEN};

/// Maximum encoded JPEG payload size in bytes (`MAX_VIDEO_FRAME_BYTES - MEDIA_FRAME_HEADER_LEN`)
/// so the 13-byte `MediaFrame` header + JPEG payload always fits within the 4 MiB wire cap.
pub const MAX_VIDEO_JPEG_PAYLOAD_BYTES: usize = MAX_VIDEO_FRAME_BYTES - MEDIA_FRAME_HEADER_LEN;

/// Environment variable disabling the native 2D overlay canvas (`0`/`false` → Stage 2A WebView).
pub const ENV_NATIVE_OVERLAY: &str = "PRAISONAI_NATIVE_OVERLAY";

/// Environment variable disabling native OS capture/input drivers (`0`/`false` → Stage 1 Python).
pub const ENV_NATIVE_DRIVER: &str = "PRAISONAI_NATIVE_DRIVER";

/// Environment variable disabling pure-Rust `aec3` echo cancellation (`0`/`false` → bypass).
pub const ENV_AEC_ENABLED: &str = "PRAISONAI_AEC_ENABLED";

/// Parse an opt-out boolean flag where unset or unrecognized values default to `true`,
/// and `"0"`, `"false"`, `"no"`, or `"off"` (ASCII case-insensitive, trimmed) evaluate to `false`.
pub fn parse_env_flag_default_true(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(val) => !matches!(
            val.to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
    }
}

/// Runtime feature kill-switches evaluated from process environment variables.
///
/// Every native Stage 2C subsystem honors its corresponding flag so operators and
/// regression suites can fall back cleanly to Stage 2A / Stage 1 paths at runtime
/// without rebuilding binaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeFeatureFlags {
    /// Use native OS 2D overlay canvas (`CALayer` / D2D / X11-Cairo) instead of Stage 2A WebView.
    pub native_overlay: bool,
    /// Use native OS capture & input drivers instead of the Stage 1 Python driver.
    pub native_driver: bool,
    /// Enable pure-Rust `aec3` acoustic echo cancellation on duplex voice audio.
    pub aec_enabled: bool,
}

impl Default for RuntimeFeatureFlags {
    fn default() -> Self {
        Self {
            native_overlay: true,
            native_driver: true,
            aec_enabled: true,
        }
    }
}

impl RuntimeFeatureFlags {
    /// Read runtime kill-switches from `std::env::var`.
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Deterministic constructor using a caller-supplied lookup function (ideal for unit tests).
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let native_overlay = parse_env_flag_default_true(lookup(ENV_NATIVE_OVERLAY).as_deref());
        let native_driver = parse_env_flag_default_true(lookup(ENV_NATIVE_DRIVER).as_deref());
        let aec_enabled = parse_env_flag_default_true(lookup(ENV_AEC_ENABLED).as_deref());
        Self {
            native_overlay,
            native_driver,
            aec_enabled,
        }
    }
}

/// Cross-OS permission health state, including SkyLight/TCC cache drift states on macOS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionState {
    /// Permission is active and verified live.
    Granted,
    /// Permission is not granted by the OS.
    Denied,
    /// Permission was granted in System Settings, but the current process's cached
    /// TCC token predates the grant and requires an app restart to take effect.
    GrantedNeedsRestart,
    /// Cached preflight reports granted, but live probe failed because the user
    /// revoked or expired consent while the process remained running.
    RevokedButCached,
    /// Permission could not be determined on this platform or session.
    Unknown,
}

impl PermissionState {
    /// Returns `true` only when the capability can be used immediately without restarting.
    pub const fn is_usable(self) -> bool {
        matches!(self, Self::Granted)
    }

    /// Returns `true` when the user must grant, renew, or restart to restore access.
    pub const fn needs_user_action(self) -> bool {
        matches!(
            self,
            Self::Denied | Self::GrantedNeedsRestart | Self::RevokedButCached
        )
    }
}

/// 4-state trust perimeter border (+ `Idle`) rendered around the active display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrustBorderState {
    #[default]
    Idle,
    Guide,
    Confirm,
    Drive,
    Paused,
}

/// Normalized linear RGBA color in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CanvasColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl CanvasColor {
    pub const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }
}

/// Declarative 2D annotation primitive rendered by [`NativeOverlayCanvas`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CanvasShape {
    Box {
        id: String,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        stroke_width: f64,
        color: CanvasColor,
        #[serde(default)]
        corner_radius: f64,
    },
    Circle {
        id: String,
        cx: f64,
        cy: f64,
        radius: f64,
        stroke_width: f64,
        color: CanvasColor,
    },
    Ellipse {
        id: String,
        cx: f64,
        cy: f64,
        rx: f64,
        ry: f64,
        stroke_width: f64,
        color: CanvasColor,
    },
    Point {
        id: String,
        x: f64,
        y: f64,
        radius: f64,
        color: CanvasColor,
        #[serde(default)]
        pulse: bool,
    },
    Caption {
        id: String,
        x: f64,
        y: f64,
        text: String,
        max_width: f64,
        color: CanvasColor,
    },
}

/// Physical and logical geometry of an active OS display.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayInfo {
    /// Stable cross-platform display identifier (e.g. `"display-1"` or CGDirectDisplayID string).
    pub id: String,
    /// Platform numeric display identifier (`CGDirectDisplayID` on macOS, index elsewhere).
    pub numeric_id: u32,
    /// Human-readable display label.
    pub name: String,
    /// Logical virtual-desktop X origin in OS points.
    pub origin_x: f64,
    /// Logical virtual-desktop Y origin in OS points.
    pub origin_y: f64,
    /// Logical display width in OS points.
    pub width_pt: f64,
    /// Logical display height in OS points.
    pub height_pt: f64,
    /// Backing framebuffer width in physical pixels.
    pub pixel_width: u32,
    /// Backing framebuffer height in physical pixels.
    pub pixel_height: u32,
    /// HiDPI backing scale factor (e.g. `2.0` on Retina displays, `1.0` on standard DPI).
    pub scale_factor: f64,
    /// Whether this is the OS primary display.
    pub is_primary: bool,
}

impl DisplayInfo {
    /// Convert a `NORM1000` coordinate (`[0.0, 1000.0]`) to OS virtual-desktop point
    /// coordinates on this display, safely handling mixed-DPI origins and non-finite inputs.
    pub fn norm1000_to_point(&self, norm_x: f64, norm_y: f64) -> (f64, f64) {
        let nx = if norm_x.is_finite() {
            norm_x.clamp(0.0, 1000.0)
        } else {
            0.0
        };
        let ny = if norm_y.is_finite() {
            norm_y.clamp(0.0, 1000.0)
        } else {
            0.0
        };
        let width = if self.width_pt.is_finite() && self.width_pt > 0.0 {
            self.width_pt
        } else {
            0.0
        };
        let height = if self.height_pt.is_finite() && self.height_pt > 0.0 {
            self.height_pt
        } else {
            0.0
        };
        let scale = if self.scale_factor.is_finite() && self.scale_factor > 0.0 {
            self.scale_factor.max(1.0)
        } else {
            1.0
        };
        let max_x = self.origin_x + (width - 1.0 / scale).max(0.0);
        let max_y = self.origin_y + (height - 1.0 / scale).max(0.0);
        let x = (self.origin_x + (nx / 1000.0) * width).min(max_x);
        let y = (self.origin_y + (ny / 1000.0) * height).min(max_y);
        (x, y)
    }

    /// Convert an OS virtual-desktop point back to `NORM1000` (`[0.0, 1000.0]`) coordinates.
    pub fn point_to_norm1000(&self, x: f64, y: f64) -> (f64, f64) {
        if !x.is_finite()
            || !y.is_finite()
            || !self.width_pt.is_finite()
            || !self.height_pt.is_finite()
            || self.width_pt <= 0.0
            || self.height_pt <= 0.0
        {
            return (0.0, 0.0);
        }
        let nx = (((x - self.origin_x) / self.width_pt) * 1000.0).clamp(0.0, 1000.0);
        let ny = (((y - self.origin_y) / self.height_pt) * 1000.0).clamp(0.0, 1000.0);
        (nx, ny)
    }
}

/// Normalized bounding rectangle in `NORM1000` (`[0.0, 1000.0]`) display coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl NormalizedRect {
    /// Convert a display-space logical rectangle into a clamped `NORM1000` rectangle.
    ///
    /// Returns `None` if dimensions are non-finite or non-positive.
    pub fn from_logical_bounds(
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        display_width: f64,
        display_height: f64,
    ) -> Option<Self> {
        if !x.is_finite()
            || !y.is_finite()
            || !width.is_finite()
            || !height.is_finite()
            || !display_width.is_finite()
            || !display_height.is_finite()
            || display_width <= 0.0
            || display_height <= 0.0
            || width <= 0.0
            || height <= 0.0
        {
            return None;
        }
        let x0 = ((x / display_width) * 1000.0).clamp(0.0, 1000.0);
        let y0 = ((y / display_height) * 1000.0).clamp(0.0, 1000.0);
        let x1 = (((x + width) / display_width) * 1000.0).clamp(0.0, 1000.0);
        let y1 = (((y + height) / display_height) * 1000.0).clamp(0.0, 1000.0);
        let nw = (x1 - x0).max(0.0);
        let nh = (y1 - y0).max(0.0);
        if nw <= 0.0 || nh <= 0.0 {
            return None;
        }
        Some(Self {
            x: x0,
            y: y0,
            width: nw,
            height: nh,
        })
    }

    /// Project this `NORM1000` rectangle onto framebuffer pixel coordinates `(x, y, width, height)`.
    pub fn to_pixel_bounds(self, pixel_width: u32, pixel_height: u32) -> (u32, u32, u32, u32) {
        if pixel_width == 0 || pixel_height == 0 {
            return (0, 0, 0, 0);
        }
        let pw = f64::from(pixel_width);
        let ph = f64::from(pixel_height);
        let x0 = ((self.x.clamp(0.0, 1000.0) / 1000.0) * pw).floor().max(0.0) as u32;
        let y0 = ((self.y.clamp(0.0, 1000.0) / 1000.0) * ph).floor().max(0.0) as u32;
        let x1 = (((self.x + self.width).clamp(0.0, 1000.0) / 1000.0) * pw)
            .ceil()
            .min(pw) as u32;
        let y1 = (((self.y + self.height).clamp(0.0, 1000.0) / 1000.0) * ph)
            .ceil()
            .min(ph) as u32;
        (x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0))
    }
}

/// Cross-platform foreground application and window metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AppWindowInfo {
    pub pid: Option<u32>,
    pub app_name: String,
    pub bundle_id: String,
    pub window_title: String,
}

/// Single node captured from an OS accessibility tree snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct A11yNodeInfo {
    pub node_id: String,
    pub role: String,
    pub title: String,
    pub value: String,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub enabled: bool,
    pub focused: bool,
    pub secure: bool,
}

/// Bounded snapshot of the active application's accessibility tree plus redacted password bounds.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct A11ySnapshot {
    pub app_name: String,
    pub bundle_id: String,
    pub pid: Option<u32>,
    pub nodes: Vec<A11yNodeInfo>,
    pub truncated: bool,
    pub secure_rects: Vec<NormalizedRect>,
}

/// Raw 32-bit pixel layout produced by native screen capture backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelFormat {
    Rgba8,
    Bgra8,
}

impl PixelFormat {
    fn to_jpeg_color_type(self) -> ColorType {
        match self {
            Self::Rgba8 => ColorType::Rgba,
            Self::Bgra8 => ColorType::Bgra,
        }
    }
}

/// Raw captured display frame with pure-Rust SIMD JPEG encoding capped at [`MAX_VIDEO_FRAME_BYTES`].
#[derive(Debug, Clone, PartialEq)]
pub struct CapturedFrame {
    pub display_id: String,
    pub width: u32,
    pub height: u32,
    /// Bytes per row in `pixels` (must be `>= width * 4`).
    pub stride: usize,
    pub format: PixelFormat,
    pub pixels: Vec<u8>,
    pub timestamp_ms: u64,
    pub scale_factor: f64,
}

/// Window-scoped capture result pairing the display-sized composited [`CapturedFrame`]
/// with the OS-verified identity of the matched target window.
#[derive(Debug, Clone, PartialEq)]
pub struct ScopedCapturedFrame {
    pub frame: CapturedFrame,
    pub window: AppWindowInfo,
    /// Optional OS-native window handle (e.g. Win32 `HWND` as `isize`) of the captured
    /// window so post-capture password masking inspects the exact captured window.
    pub window_handle: Option<isize>,
}

impl CapturedFrame {
    /// Downscale this frame proportionally if its longest edge exceeds `max_edge`,
    /// preserving aspect ratio and pixel format. Returns a tightly packed frame.
    pub fn downscale_to_max_edge(&self, max_edge: u32) -> Result<Self, CaptureError> {
        if self.width == 0 || self.height == 0 {
            return Err(CaptureError::EncodingFailed(
                "cannot process zero-dimension frame".to_string(),
            ));
        }
        let min_stride = (self.width as usize).saturating_mul(4);
        if self.stride < min_stride {
            return Err(CaptureError::EncodingFailed(format!(
                "invalid stride {}: smaller than width*4 ({min_stride})",
                self.stride
            )));
        }
        let required_len = self.stride.saturating_mul(self.height as usize);
        if self.pixels.len() < required_len {
            return Err(CaptureError::EncodingFailed(format!(
                "pixel buffer truncated: got {} bytes, need at least {required_len}",
                self.pixels.len()
            )));
        }

        let longest = self.width.max(self.height);
        if max_edge == 0 || longest <= max_edge {
            if self.stride == min_stride && self.pixels.len() == required_len {
                return Ok(self.clone());
            }
            let packed = self.tightly_packed_pixels()?;
            return Ok(Self {
                display_id: self.display_id.clone(),
                width: self.width,
                height: self.height,
                stride: min_stride,
                format: self.format,
                pixels: packed,
                timestamp_ms: self.timestamp_ms,
                scale_factor: self.scale_factor,
            });
        }

        let scale = f64::from(max_edge) / f64::from(longest);
        let dst_w = ((f64::from(self.width) * scale).round() as u32).max(1);
        let dst_h = ((f64::from(self.height) * scale).round() as u32).max(1);
        let dst_stride = (dst_w as usize).saturating_mul(4);
        let mut out = vec![0u8; dst_stride.saturating_mul(dst_h as usize)];

        let src_w = self.width as usize;
        let src_h = self.height as usize;

        for dy in 0..(dst_h as usize) {
            let sy_f = (dy as f64 + 0.5) * (src_h as f64 / dst_h as f64) - 0.5;
            let sy0 = (sy_f.floor().max(0.0) as usize).min(src_h - 1);
            let sy1 = (sy0 + 1).min(src_h - 1);
            let wy = (sy_f - sy0 as f64).clamp(0.0, 1.0);

            let row0 = sy0 * self.stride;
            let row1 = sy1 * self.stride;
            let dst_row = dy * dst_stride;

            for dx in 0..(dst_w as usize) {
                let sx_f = (dx as f64 + 0.5) * (src_w as f64 / dst_w as f64) - 0.5;
                let sx0 = (sx_f.floor().max(0.0) as usize).min(src_w - 1);
                let sx1 = (sx0 + 1).min(src_w - 1);
                let wx = (sx_f - sx0 as f64).clamp(0.0, 1.0);

                let i00 = row0 + sx0 * 4;
                let i10 = row0 + sx1 * 4;
                let i01 = row1 + sx0 * 4;
                let i11 = row1 + sx1 * 4;

                let w00 = (1.0 - wx) * (1.0 - wy);
                let w10 = wx * (1.0 - wy);
                let w01 = (1.0 - wx) * wy;
                let w11 = wx * wy;

                let di = dst_row + dx * 4;
                for c in 0..4 {
                    let v = f64::from(self.pixels[i00 + c]) * w00
                        + f64::from(self.pixels[i10 + c]) * w10
                        + f64::from(self.pixels[i01 + c]) * w01
                        + f64::from(self.pixels[i11 + c]) * w11;
                    out[di + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }

        Ok(Self {
            display_id: self.display_id.clone(),
            width: dst_w,
            height: dst_h,
            stride: dst_stride,
            format: self.format,
            pixels: out,
            timestamp_ms: self.timestamp_ms,
            scale_factor: self.scale_factor * scale,
        })
    }

    fn tightly_packed_pixels(&self) -> Result<Vec<u8>, CaptureError> {
        let row_bytes = (self.width as usize).saturating_mul(4);
        if self.stride < row_bytes {
            return Err(CaptureError::EncodingFailed(format!(
                "invalid stride {}: smaller than width*4 ({row_bytes})",
                self.stride
            )));
        }
        let required = self.stride.saturating_mul(self.height as usize);
        if self.pixels.len() < required {
            return Err(CaptureError::EncodingFailed(format!(
                "pixel buffer truncated: got {} bytes, need at least {required}",
                self.pixels.len()
            )));
        }
        let mut packed = Vec::with_capacity(row_bytes.saturating_mul(self.height as usize));
        for y in 0..(self.height as usize) {
            let start = y * self.stride;
            packed.extend_from_slice(&self.pixels[start..start + row_bytes]);
        }
        Ok(packed)
    }

    /// Encode the frame as JPEG using pure-Rust SIMD `jpeg-encoder`, enforcing the
    /// hard [`MAX_VIDEO_JPEG_PAYLOAD_BYTES`] (`MAX_VIDEO_FRAME_BYTES - 13`) payload cap so the
    /// complete `MediaFrame` stays within the 4 MiB wire cap.
    pub fn encode_jpeg(&self, quality: u8) -> Result<Vec<u8>, CaptureError> {
        if self.width == 0 || self.height == 0 {
            return Err(CaptureError::EncodingFailed(
                "cannot encode zero-dimension frame".to_string(),
            ));
        }
        let width_u16 = u16::try_from(self.width).map_err(|_| {
            CaptureError::EncodingFailed(format!("width {} exceeds JPEG u16 limit", self.width))
        })?;
        let height_u16 = u16::try_from(self.height).map_err(|_| {
            CaptureError::EncodingFailed(format!("height {} exceeds JPEG u16 limit", self.height))
        })?;

        let row_bytes = (self.width as usize).saturating_mul(4);
        let q = quality.clamp(1, 100);
        let color = self.format.to_jpeg_color_type();

        let owned_packed;
        let data: &[u8] = if self.stride == row_bytes {
            let needed = row_bytes.saturating_mul(self.height as usize);
            if self.pixels.len() < needed {
                return Err(CaptureError::EncodingFailed(format!(
                    "pixel buffer truncated: got {} bytes, need at least {needed}",
                    self.pixels.len()
                )));
            }
            &self.pixels[..needed]
        } else {
            owned_packed = self.tightly_packed_pixels()?;
            &owned_packed
        };

        let max_jpeg_bytes = MAX_VIDEO_JPEG_PAYLOAD_BYTES;
        let mut encoded = Vec::with_capacity((data.len() / 8).clamp(4096, max_jpeg_bytes));
        let encoder = Encoder::new(&mut encoded, q);
        encoder
            .encode(data, width_u16, height_u16, color)
            .map_err(|e| CaptureError::EncodingFailed(e.to_string()))?;

        if encoded.len() > max_jpeg_bytes {
            return Err(CaptureError::OversizedFrame {
                actual: encoded.len(),
                max: max_jpeg_bytes,
            });
        }
        Ok(encoded)
    }
}

/// Mouse button for synthetic HID dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

/// Cross-platform keyboard modifier keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyModifier {
    Shift,
    Control,
    OptionAlt,
    CommandSuper,
}

/// Cross-OS synthetic input action dispatched by [`NativeInputDriver`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum InputAction {
    MouseMove {
        x: f64,
        y: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_id: Option<String>,
        #[serde(default)]
        normalized: bool,
    },
    MouseClick {
        x: f64,
        y: f64,
        button: MouseButton,
        #[serde(default = "default_clicks")]
        clicks: u8,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_id: Option<String>,
        #[serde(default)]
        normalized: bool,
    },
    MouseDrag {
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
        button: MouseButton,
        #[serde(default = "default_drag_duration_ms")]
        duration_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_id: Option<String>,
        #[serde(default)]
        normalized: bool,
    },
    MouseScroll {
        x: f64,
        y: f64,
        delta_x: i32,
        delta_y: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_id: Option<String>,
        #[serde(default)]
        normalized: bool,
    },
    TypeText {
        text: String,
    },
    KeyCombo {
        key: String,
        #[serde(default)]
        modifiers: Vec<KeyModifier>,
    },
}

const fn default_clicks() -> u8 {
    1
}

const fn default_drag_duration_ms() -> u64 {
    180
}

/// Events emitted by [`NativePreemptionMonitor`] when the physical user preempts automation
/// or when OS tap state changes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum PreemptionEvent {
    /// Physical user pressed Escape twice within the configured takeover window (<= 450 ms).
    DoubleEscape { elapsed_ms: u64 },
    /// Physical user moved the mouse beyond the takeover threshold (>= 30 pt).
    PhysicalMouseTakeover { distance_pt: f64 },
    /// Physical user pressed a non-exempt key while automation was driving.
    PhysicalKeyInterrupt { keycode: u16 },
    /// OS disabled the passive event tap due to timeout and the monitor re-enabled it.
    TapReenabledAfterTimeout,
    /// OS Secure Event Input (password field) became active.
    SecureInputActivated,
}

/// Alias for [`PreemptionEvent`] delivered to real-time preemption callbacks.
pub type PreemptionTrigger = PreemptionEvent;

/// Errors produced by native capture backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureError {
    /// Screen Recording permission is denied.
    PermissionDenied,
    /// Screen Recording permission expired (e.g. macOS 15–26 `SC_STREAM_ERROR_USER_DECLINED = -3801`).
    PermissionExpired(i32),
    /// Capture daemon (`replayd` / portal / DXGI) timed out.
    Timeout(u64),
    /// Requested display ID was not found.
    DisplayNotFound(String),
    /// Private-mode target process exited or its PID was recycled (start time mismatch).
    PrivateTargetLost { pid: u32 },
    /// Interactive desktop is unavailable (e.g. Windows UAC secure desktop, lock screen, or disconnected RDP).
    DesktopUnavailable(String),
    /// Pixel conversion or JPEG encoding failed.
    EncodingFailed(String),
    /// Encoded JPEG exceeded [`MAX_VIDEO_FRAME_BYTES`].
    OversizedFrame { actual: usize, max: usize },
    /// Platform or runtime configuration does not support this operation.
    Unsupported(String),
    /// Backend OS error.
    Backend(String),
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PermissionDenied => write!(f, "screen capture permission denied"),
            Self::PermissionExpired(code) => write!(
                f,
                "screen capture permission expired or declined by user (code {code}); renew permission"
            ),
            Self::Timeout(ms) => write!(f, "screen capture timed out after {ms} ms"),
            Self::DisplayNotFound(id) => write!(f, "display not found: {id}"),
            Self::PrivateTargetLost { pid } => {
                write!(f, "private capture target pid {pid} exited or was recycled")
            }
            Self::DesktopUnavailable(msg) => {
                write!(f, "interactive desktop unavailable: {msg}")
            }
            Self::EncodingFailed(msg) => write!(f, "frame encoding failed: {msg}"),
            Self::OversizedFrame { actual, max } => {
                write!(f, "encoded JPEG frame ({actual} B) exceeds {max} B cap")
            }
            Self::Unsupported(msg) => write!(f, "unsupported capture operation: {msg}"),
            Self::Backend(msg) => write!(f, "native capture error: {msg}"),
        }
    }
}

impl std::error::Error for CaptureError {}

/// General driver error for input dispatch, overlay canvas, and preemption monitors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverError {
    PermissionDenied(String),
    DisabledByFlag(&'static str),
    SecureInputActive,
    /// Target window runs at a higher UIPI privilege level (e.g. elevated Admin process).
    ElevatedTargetBlocked(String),
    InvalidInput(String),
    Unsupported(String),
    Backend(String),
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PermissionDenied(msg) => write!(f, "permission denied: {msg}"),
            Self::DisabledByFlag(flag) => write!(f, "disabled by runtime flag {flag}=0"),
            Self::SecureInputActive => {
                write!(
                    f,
                    "blocked: OS Secure Event Input is active (password field)"
                )
            }
            Self::ElevatedTargetBlocked(msg) => {
                write!(f, "blocked by UIPI: elevated target window ({msg})")
            }
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported platform operation: {msg}"),
            Self::Backend(msg) => write!(f, "native driver error: {msg}"),
        }
    }
}

impl std::error::Error for DriverError {}

/// Cross-platform native screen capture driver trait.
pub trait NativeCaptureDriver: Send + Sync {
    /// Enumerate all active OS displays with geometry and DPI scale metadata.
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError>;

    /// Capture a single frame from `display_id` (or the primary display if `None`).
    fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError>;

    /// Stop any idle capture stream so OS recording indicators (e.g. macOS pill) clear.
    fn stop_idle_stream(&self) -> Result<(), CaptureError>;

    /// Report current Screen Recording permission state.
    fn screen_capture_permission(&self) -> PermissionState;
}

/// Cross-platform native HID synthetic input driver trait.
pub trait NativeInputDriver: Send + Sync {
    /// Dispatch a tagged synthetic mouse or keyboard action.
    fn dispatch(&self, action: &InputAction, displays: &[DisplayInfo]) -> Result<(), DriverError>;

    /// Report current Accessibility / HID injection permission state.
    fn accessibility_permission(&self) -> PermissionState;

    /// Return `true` when OS Secure Event Input (password field) is active.
    fn is_secure_input_active(&self) -> bool;
}

/// Cross-platform native 2D overlay canvas trait (border + vector annotations).
pub trait NativeOverlayCanvas: Send + Sync {
    /// Update the 1.5px 4-state trust perimeter border on the target display.
    fn set_trust_border(
        &self,
        display_id: &str,
        state: TrustBorderState,
    ) -> Result<(), DriverError>;

    /// Replace the active 2D annotation shapes rendered on the target display.
    fn set_shapes(&self, display_id: &str, shapes: Vec<CanvasShape>) -> Result<(), DriverError>;

    /// Clear all borders and shapes across all tracked displays.
    fn clear(&self) -> Result<(), DriverError>;

    /// Toggle reduced-motion rendering (disables pulse/shimmer animations).
    fn set_reduced_motion(&self, reduced: bool);

    /// Return `true` if native overlay rendering is active (not disabled by `PRAISONAI_NATIVE_OVERLAY=0`).
    fn is_native_enabled(&self) -> bool;
}

/// Cross-platform passive preemption monitor trait (Double-Esc + physical mouse takeover).
pub trait NativePreemptionMonitor: Send + Sync {
    /// Start monitoring physical user input without modifying or swallowing events.
    fn start(&self) -> Result<(), DriverError>;

    /// Stop monitoring and release any OS hooks/taps.
    fn stop(&self) -> Result<(), DriverError>;

    /// Return `true` while monitoring is active.
    fn is_running(&self) -> bool;

    /// Pop the next queued preemption event, if any.
    fn poll_event(&self) -> Option<PreemptionEvent>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_feature_flags_default_true_and_honor_kill_switches() {
        let defaults = RuntimeFeatureFlags::from_lookup(|_| None);
        assert_eq!(defaults, RuntimeFeatureFlags::default());
        assert!(defaults.native_overlay);
        assert!(defaults.native_driver);
        assert!(defaults.aec_enabled);

        let all_off = RuntimeFeatureFlags::from_lookup(|key| match key {
            ENV_NATIVE_OVERLAY => Some("0".to_string()),
            ENV_NATIVE_DRIVER => Some("false".to_string()),
            ENV_AEC_ENABLED => Some("FALSE".to_string()),
            _ => None,
        });
        assert!(!all_off.native_overlay);
        assert!(!all_off.native_driver);
        assert!(!all_off.aec_enabled);

        let mixed = RuntimeFeatureFlags::from_lookup(|key| match key {
            ENV_NATIVE_OVERLAY => Some(" off ".to_string()),
            ENV_NATIVE_DRIVER => Some("1".to_string()),
            ENV_AEC_ENABLED => Some("true".to_string()),
            _ => None,
        });
        assert!(!mixed.native_overlay);
        assert!(mixed.native_driver);
        assert!(mixed.aec_enabled);
    }

    #[test]
    fn display_info_norm1000_handles_mixed_dpi_and_negative_origins() {
        let secondary = DisplayInfo {
            id: "display-2".to_string(),
            numeric_id: 2,
            name: "External 4K".to_string(),
            origin_x: -1920.0,
            origin_y: 120.0,
            width_pt: 1920.0,
            height_pt: 1080.0,
            pixel_width: 3840,
            pixel_height: 2160,
            scale_factor: 2.0,
            is_primary: false,
        };

        let (cx, cy) = secondary.norm1000_to_point(500.0, 500.0);
        assert!((cx - (-960.0)).abs() < 1e-6);
        assert!((cy - 660.0).abs() < 1e-6);

        let (nx, ny) = secondary.point_to_norm1000(cx, cy);
        assert!((nx - 500.0).abs() < 1e-6);
        assert!((ny - 500.0).abs() < 1e-6);

        // Out-of-bounds and NaN inputs clamp safely, keeping 1000.0 inside the last physical
        // pixel (`width_pt - 1/scale`) so right/bottom edges never leak onto an adjacent monitor.
        assert_eq!(secondary.norm1000_to_point(-50.0, 2000.0), (-1920.0, 1199.5));
        assert_eq!(secondary.norm1000_to_point(1000.0, 1000.0), (-0.5, 1199.5));
        assert_eq!(
            secondary.norm1000_to_point(f64::NAN, f64::INFINITY),
            (-1920.0, 120.0)
        );
    }

    #[test]
    fn captured_frame_encodes_rgba_and_bgra_to_valid_jpeg_with_cap() {
        let width = 32u32;
        let height = 24u32;
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                rgba.push((x * 8) as u8);
                rgba.push((y * 10) as u8);
                rgba.push(128);
                rgba.push(255);
            }
        }
        let frame_rgba = CapturedFrame {
            display_id: "display-1".to_string(),
            width,
            height,
            stride: (width * 4) as usize,
            format: PixelFormat::Rgba8,
            pixels: rgba.clone(),
            timestamp_ms: 1_700_000_000_000,
            scale_factor: 2.0,
        };
        let jpg = frame_rgba.encode_jpeg(72).expect("encode RGBA JPEG");
        assert!(jpg.len() > 32);
        assert!(jpg.len() <= MAX_VIDEO_JPEG_PAYLOAD_BYTES);
        assert_eq!(
            MAX_VIDEO_JPEG_PAYLOAD_BYTES + MEDIA_FRAME_HEADER_LEN,
            MAX_VIDEO_FRAME_BYTES
        );
        // JPEG SOI (FF D8) and EOI (FF D9) markers.
        assert_eq!(&jpg[..2], &[0xFF, 0xD8]);
        assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9]);

        // Test padded stride + BGRA format.
        let padded_stride = (width * 4 + 16) as usize;
        let mut bgra_padded = vec![0xAAu8; padded_stride * height as usize];
        for y in 0..(height as usize) {
            let src_start = y * (width * 4) as usize;
            let dst_start = y * padded_stride;
            bgra_padded[dst_start..dst_start + (width * 4) as usize]
                .copy_from_slice(&rgba[src_start..src_start + (width * 4) as usize]);
        }
        let frame_bgra = CapturedFrame {
            display_id: "display-1".to_string(),
            width,
            height,
            stride: padded_stride,
            format: PixelFormat::Bgra8,
            pixels: bgra_padded,
            timestamp_ms: 1_700_000_000_001,
            scale_factor: 2.0,
        };
        let jpg_bgra = frame_bgra.encode_jpeg(72).expect("encode BGRA padded JPEG");
        assert_eq!(&jpg_bgra[..2], &[0xFF, 0xD8]);
        assert_eq!(&jpg_bgra[jpg_bgra.len() - 2..], &[0xFF, 0xD9]);
    }

    #[test]
    fn captured_frame_downscales_preserving_aspect_ratio() {
        let width = 200u32;
        let height = 100u32;
        let frame = CapturedFrame {
            display_id: "main".to_string(),
            width,
            height,
            stride: (width * 4) as usize,
            format: PixelFormat::Rgba8,
            pixels: vec![120u8; (width * height * 4) as usize],
            timestamp_ms: 42,
            scale_factor: 2.0,
        };
        let scaled = frame.downscale_to_max_edge(100).expect("downscale");
        assert_eq!(scaled.width, 100);
        assert_eq!(scaled.height, 50);
        assert_eq!(scaled.stride, 400);
        assert_eq!(scaled.pixels.len(), 100 * 50 * 4);
        assert!((scaled.scale_factor - 1.0).abs() < 1e-6);
    }

    #[test]
    fn captured_frame_jpeg_cap_leaves_room_for_13_byte_media_frame_header() {
        use crate::ipc::{MediaFrame, MediaFrameKind};

        assert_eq!(MEDIA_FRAME_HEADER_LEN, 13);
        assert_eq!(MAX_VIDEO_JPEG_PAYLOAD_BYTES, MAX_VIDEO_FRAME_BYTES - 13);

        // A maximum-sized JPEG payload encoded as a MediaFrame fits within MAX_VIDEO_FRAME_BYTES.
        let wire = MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: 1.0,
            seq: 1,
            payload: vec![0xAA; MAX_VIDEO_JPEG_PAYLOAD_BYTES],
        }
        .encode()
        .expect("encode max video media frame");
        assert_eq!(wire.len(), MAX_VIDEO_FRAME_BYTES);
    }

    #[test]
    fn permission_state_helpers() {
        assert!(PermissionState::Granted.is_usable());
        assert!(!PermissionState::Granted.needs_user_action());
        assert!(!PermissionState::Denied.is_usable());
        assert!(PermissionState::Denied.needs_user_action());
        assert!(!PermissionState::GrantedNeedsRestart.is_usable());
        assert!(PermissionState::GrantedNeedsRestart.needs_user_action());
        assert!(!PermissionState::RevokedButCached.is_usable());
        assert!(PermissionState::RevokedButCached.needs_user_action());
        assert!(!PermissionState::Unknown.is_usable());
        assert!(!PermissionState::Unknown.needs_user_action());
    }
}
