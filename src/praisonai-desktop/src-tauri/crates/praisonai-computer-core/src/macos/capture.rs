//! macOS native screen capture driver (`MacCaptureDriver`).
//!
//! Features:
//! - Configurable `MacCaptureConfig` (`max_edge: 1280`, `jpeg_quality: 72`,
//!   `replayd_timeout_ms: 12_000`, `max_concurrent_captures: 2`).
//! - Serializer mutex + Tokio semaphore concurrency guard to prevent wedging `replayd`.
//! - Explicit handling of `SC_STREAM_ERROR_USER_DECLINED = -3801` (macOS 15–26 monthly
//!   Screen Recording TCC consent expiry) → immediate `CaptureError::PermissionExpired(-3801)`
//!   so the UI shows the friendly "Renew Permission" card instead of retrying for 12s.
//! - Idle stream stop so the macOS Screen Recording status pill clears promptly.
//! - Private-mode `(pid, start_time)` process identity verification (guards against PID reuse).
//! - Live CoreGraphics display capture + secure-rect masking + proportional downscale +
//!   pure-Rust SIMD `jpeg-encoder` path on macOS.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
#[cfg(target_os = "macos")]
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

use crate::driver::{
    CaptureError, CapturedFrame, DisplayInfo, NativeCaptureDriver, PermissionState,
    RuntimeFeatureFlags,
};
#[cfg(target_os = "macos")]
use crate::driver::PixelFormat;
use crate::macos::permissions::check_screen_capture_permission;
use crate::macos::security::{mask_frame_secure_rects, SecureRect};

/// ScreenCaptureKit `SCStreamErrorUserDeclined` (`-3801`) returned when macOS 15–26
/// monthly Screen Recording consent has expired or been declined by the user.
pub const SC_STREAM_ERROR_USER_DECLINED: i32 = -3801;

/// ScreenCaptureKit `SCStreamErrorFailedToStart` (`-3802`).
pub const SC_STREAM_ERROR_FAILED_TO_START: i32 = -3802;

/// ScreenCaptureKit `SCStreamErrorMissingEntitlements` (`-3803`).
pub const SC_STREAM_ERROR_MISSING_ENTITLEMENTS: i32 = -3803;

/// ScreenCaptureKit `SCStreamErrorAttemptToStartStreamState` (`-3804`).
pub const SC_STREAM_ERROR_ATTEMPT_TO_START_STATE: i32 = -3804;

/// Configuration for [`MacCaptureDriver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacCaptureConfig {
    /// Maximum longest-edge dimension (in pixels) before downscaling.
    pub max_edge: u32,
    /// JPEG encoder quality (`1..=100`).
    pub jpeg_quality: u8,
    /// Maximum wait duration for `replayd` / ScreenCaptureKit stream responses (ms).
    pub replayd_timeout_ms: u64,
    /// Maximum concurrent capture permits guarding against wedged `replayd` IPC.
    pub max_concurrent_captures: usize,
}

impl Default for MacCaptureConfig {
    fn default() -> Self {
        Self {
            max_edge: 1280,
            jpeg_quality: 72,
            replayd_timeout_ms: 12_000,
            max_concurrent_captures: 2,
        }
    }
}

/// Resolve a display identifier consistently across capture and input drivers.
///
/// Accepts `None` / empty / `"primary"` / `"display-main"` (resolving to the primary
/// display), exact `"display-{cg_id}"` or `"{cg_id}"` matches, case-insensitive `id`
/// matches, and 0-based `"display-{idx}"` / `"{idx}"` index fallbacks.
pub fn find_display_by_id<'a>(
    displays: &'a [DisplayInfo],
    display_id: Option<&str>,
) -> Option<&'a DisplayInfo> {
    let wanted = display_id.map(str::trim).filter(|s| !s.is_empty());
    let Some(wanted) = wanted else {
        return displays
            .iter()
            .find(|d| d.is_primary)
            .or_else(|| displays.first());
    };

    if wanted.eq_ignore_ascii_case("primary") || wanted.eq_ignore_ascii_case("display-main") {
        return displays
            .iter()
            .find(|d| d.is_primary)
            .or_else(|| displays.first());
    }

    if let Some(exact) = displays
        .iter()
        .find(|d| d.id == wanted || d.numeric_id.to_string() == wanted)
    {
        return Some(exact);
    }

    if let Some(ci) = displays.iter().find(|d| d.id.eq_ignore_ascii_case(wanted)) {
        return Some(ci);
    }

    let wanted_lower = wanted.to_ascii_lowercase();
    let idx_str = wanted_lower
        .strip_prefix("display-")
        .unwrap_or(wanted_lower.as_str());
    if let Ok(idx) = idx_str.parse::<usize>() {
        if let Some(by_idx) = displays.get(idx) {
            return Some(by_idx);
        }
    }

    None
}

fn display_contains_point_half_open(d: &DisplayInfo, x: f64, y: f64) -> bool {
    if !x.is_finite()
        || !y.is_finite()
        || !d.origin_x.is_finite()
        || !d.origin_y.is_finite()
        || !d.width_pt.is_finite()
        || !d.height_pt.is_finite()
        || d.width_pt <= 0.0
        || d.height_pt <= 0.0
    {
        return false;
    }
    x >= d.origin_x
        && x < d.origin_x + d.width_pt
        && y >= d.origin_y
        && y < d.origin_y + d.height_pt
}

fn display_contains_point_closed(d: &DisplayInfo, x: f64, y: f64) -> bool {
    if !x.is_finite()
        || !y.is_finite()
        || !d.origin_x.is_finite()
        || !d.origin_y.is_finite()
        || !d.width_pt.is_finite()
        || !d.height_pt.is_finite()
        || d.width_pt <= 0.0
        || d.height_pt <= 0.0
    {
        return false;
    }
    x >= d.origin_x
        && x <= d.origin_x + d.width_pt
        && y >= d.origin_y
        && y <= d.origin_y + d.height_pt
}

fn find_display_containing_point(
    displays: &[DisplayInfo],
    point: (f64, f64),
) -> Option<&DisplayInfo> {
    displays
        .iter()
        .find(|d| display_contains_point_half_open(d, point.0, point.1))
        .or_else(|| {
            displays
                .iter()
                .find(|d| display_contains_point_closed(d, point.0, point.1))
        })
}

/// Select the active display when the caller does not specify an explicit `display_id`.
///
/// Precedence:
/// 1. Display containing `focused_window_center` (frontmost non-PraisonAI app window).
/// 2. Display containing `cursor_pos` (current global OS cursor location).
/// 3. Primary display (`is_primary == true`), or the first display if none is marked primary.
pub fn select_active_display(
    displays: &[DisplayInfo],
    focused_window_center: Option<(f64, f64)>,
    cursor_pos: Option<(f64, f64)>,
) -> Option<&DisplayInfo> {
    if let Some(center) = focused_window_center {
        if let Some(d) = find_display_containing_point(displays, center) {
            return Some(d);
        }
    }
    if let Some(cursor) = cursor_pos {
        if let Some(d) = find_display_containing_point(displays, cursor) {
            return Some(d);
        }
    }
    displays
        .iter()
        .find(|d| d.is_primary)
        .or_else(|| displays.first())
}

#[cfg(target_os = "macos")]
fn cursor_location_macos() -> Option<(f64, f64)> {
    use objc2_core_graphics::CGEvent;
    let ev = CGEvent::new(None)?;
    let loc = CGEvent::location(Some(&ev));
    (loc.x.is_finite() && loc.y.is_finite()).then_some((loc.x, loc.y))
}

/// Resolve the active macOS display ID using the frontmost non-PraisonAI app's focused window
/// center, falling back to the global cursor position and then the primary display.
#[cfg(target_os = "macos")]
pub fn active_display_id_macos(displays: &[DisplayInfo]) -> Option<String> {
    let focused_center = crate::macos::a11y::focused_window_center_macos();
    let cursor_pos = cursor_location_macos();
    select_active_display(displays, focused_center, cursor_pos).map(|d| d.id.clone())
}

#[cfg(not(target_os = "macos"))]
pub fn active_display_id_macos(displays: &[DisplayInfo]) -> Option<String> {
    select_active_display(displays, None, None).map(|d| d.id.clone())
}

/// Resolve the active macOS display for an optional target PID (preferring that PID's topmost
/// window center, then the frontmost non-PraisonAI window center, then cursor, then primary).
#[cfg(target_os = "macos")]
pub fn active_display_for_pid_macos(
    displays: &[DisplayInfo],
    pid: Option<u32>,
) -> Option<&DisplayInfo> {
    let window_center = pid
        .filter(|&p| p > 0)
        .and_then(crate::macos::a11y::window_center_for_pid_macos)
        .or_else(crate::macos::a11y::focused_window_center_macos);
    let cursor_pos = cursor_location_macos();
    select_active_display(displays, window_center, cursor_pos)
}

#[cfg(not(target_os = "macos"))]
pub fn active_display_for_pid_macos(
    displays: &[DisplayInfo],
    _pid: Option<u32>,
) -> Option<&DisplayInfo> {
    select_active_display(displays, None, None)
}

/// Classify a ScreenCaptureKit `SCStreamError` code into a structured [`CaptureError`].
///
/// Crucially maps [`SC_STREAM_ERROR_USER_DECLINED`] (`-3801`) directly to
/// [`CaptureError::PermissionExpired`] so callers fail fast and prompt permission renewal
/// rather than retrying until the 12-second `replayd` timeout expires.
pub fn classify_sc_stream_error(code: i32, replayd_timeout_ms: u64) -> CaptureError {
    match code {
        SC_STREAM_ERROR_USER_DECLINED => CaptureError::PermissionExpired(code),
        SC_STREAM_ERROR_MISSING_ENTITLEMENTS => CaptureError::PermissionDenied,
        SC_STREAM_ERROR_FAILED_TO_START => CaptureError::Backend(format!(
            "SCStream failed to start (code {code}); replayd timeout budget {replayd_timeout_ms} ms"
        )),
        SC_STREAM_ERROR_ATTEMPT_TO_START_STATE => {
            CaptureError::Backend(format!("SCStream invalid start state (code {code})"))
        }
        other => CaptureError::Backend(format!("SCStream error code {other}")),
    }
}

/// Process identity tuple `(pid, start_time)` used in Private Mode to ensure a captured
/// target window still belongs to the original process and was not recycled by the OS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrivateTargetIdentity {
    pub pid: u32,
    pub start_time_secs: i64,
    pub start_time_usecs: i32,
}

impl PrivateTargetIdentity {
    pub const fn new(pid: u32, start_time_secs: i64, start_time_usecs: i32) -> Self {
        Self {
            pid,
            start_time_secs,
            start_time_usecs,
        }
    }

    /// Verify that `observed` still matches this exact `(pid, start_time)` pair.
    pub fn verify_ownership(&self, observed: Option<Self>) -> Result<(), CaptureError> {
        match observed {
            Some(cur)
                if cur.pid == self.pid
                    && cur.start_time_secs == self.start_time_secs
                    && cur.start_time_usecs == self.start_time_usecs =>
            {
                Ok(())
            }
            _ => Err(CaptureError::PrivateTargetLost { pid: self.pid }),
        }
    }
}

/// Query the live `(pid, start_time)` process identity via `proc_pidinfo(PROC_PIDTBSDINFO)`.
#[cfg(target_os = "macos")]
pub fn query_process_identity(pid: u32) -> Option<PrivateTargetIdentity> {
    use std::mem::size_of;

    if pid == 0 {
        return None;
    }

    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let expected_size = size_of::<libc::proc_bsdinfo>() as libc::c_int;
    let written = unsafe {
        libc::proc_pidinfo(
            pid as libc::c_int,
            libc::PROC_PIDTBSDINFO,
            0,
            (&mut info as *mut libc::proc_bsdinfo).cast::<libc::c_void>(),
            expected_size,
        )
    };
    if written < expected_size {
        return None;
    }

    Some(PrivateTargetIdentity::new(
        pid,
        info.pbi_start_tvsec as i64,
        info.pbi_start_tvusec as i32,
    ))
}

#[cfg(not(target_os = "macos"))]
pub fn query_process_identity(_pid: u32) -> Option<PrivateTargetIdentity> {
    None
}

/// Native macOS screen capture driver with `replayd` concurrency guards and idle stream stop.
pub struct MacCaptureDriver {
    config: MacCaptureConfig,
    flags: RuntimeFeatureFlags,
    /// Serializer mutex preventing overlapping synchronous CoreGraphics/SC captures.
    capture_mutex: Mutex<()>,
    /// Bounded semaphore (`max_concurrent_captures`) protecting `replayd` from request storms.
    concurrency_semaphore: Arc<Semaphore>,
    /// Tracks whether an active capture stream is holding the macOS recording status pill.
    stream_active: AtomicBool,
    /// Optional Private-mode target identity validated before every capture.
    private_target: Mutex<Option<PrivateTargetIdentity>>,
}

impl Default for MacCaptureDriver {
    fn default() -> Self {
        Self::new(MacCaptureConfig::default())
    }
}

impl MacCaptureDriver {
    pub fn new(config: MacCaptureConfig) -> Self {
        Self::with_flags(config, RuntimeFeatureFlags::from_env())
    }

    pub fn with_flags(config: MacCaptureConfig, flags: RuntimeFeatureFlags) -> Self {
        let permits = config.max_concurrent_captures.max(1);
        Self {
            config,
            flags,
            capture_mutex: Mutex::new(()),
            concurrency_semaphore: Arc::new(Semaphore::new(permits)),
            stream_active: AtomicBool::new(false),
            private_target: Mutex::new(None),
        }
    }

    pub const fn config(&self) -> MacCaptureConfig {
        self.config
    }

    /// Return `true` when `PRAISONAI_NATIVE_DRIVER` is enabled.
    pub const fn is_native_driver_enabled(&self) -> bool {
        self.flags.native_driver
    }

    /// Return `true` if a stream is currently marked active (recording pill visible).
    pub fn is_stream_active(&self) -> bool {
        self.stream_active.load(Ordering::SeqCst)
    }

    /// Expose the bounded `replayd` concurrency semaphore for async callers.
    pub fn concurrency_semaphore(&self) -> Arc<Semaphore> {
        Arc::clone(&self.concurrency_semaphore)
    }

    /// Acquire a bounded async permit respecting `replayd_timeout_ms`.
    pub async fn acquire_capture_permit(&self) -> Result<tokio::sync::OwnedSemaphorePermit, CaptureError> {
        let timeout = Duration::from_millis(self.config.replayd_timeout_ms);
        tokio::time::timeout(
            timeout,
            Arc::clone(&self.concurrency_semaphore).acquire_owned(),
        )
        .await
        .map_err(|_| CaptureError::Timeout(self.config.replayd_timeout_ms))?
        .map_err(|_| CaptureError::Backend("capture semaphore closed".to_string()))
    }

    /// Synchronously acquire a bounded capture permit, polling `try_acquire()` in short
    /// bounded sleeps up to `config.replayd_timeout_ms` before reporting [`CaptureError::Timeout`].
    fn acquire_capture_permit_blocking(
        &self,
    ) -> Result<tokio::sync::SemaphorePermit<'_>, CaptureError> {
        let timeout = Duration::from_millis(self.config.replayd_timeout_ms);
        let deadline = Instant::now() + timeout;
        loop {
            match self.concurrency_semaphore.try_acquire() {
                Ok(permit) => return Ok(permit),
                Err(tokio::sync::TryAcquireError::Closed) => {
                    return Err(CaptureError::Backend(
                        "capture semaphore closed".to_string(),
                    ));
                }
                Err(tokio::sync::TryAcquireError::NoPermits) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(CaptureError::Timeout(self.config.replayd_timeout_ms));
                    }
                    let remaining = deadline.saturating_duration_since(now);
                    std::thread::sleep(remaining.min(Duration::from_millis(5)));
                }
            }
        }
    }

    /// Bind Private Mode to a specific `(pid, start_time)` process identity.
    pub fn set_private_target(&self, target: Option<PrivateTargetIdentity>) {
        if let Ok(mut guard) = self.private_target.lock() {
            *guard = target;
        }
    }

    /// Verify that any configured Private Mode target still owns its PID.
    pub fn verify_private_target_with<F>(&self, resolver: F) -> Result<(), CaptureError>
    where
        F: FnOnce(u32) -> Option<PrivateTargetIdentity>,
    {
        let target = self
            .private_target
            .lock()
            .map_err(|_| CaptureError::Backend("private target lock poisoned".to_string()))?
            .to_owned();
        if let Some(expected) = target {
            expected.verify_ownership(resolver(expected.pid))?;
        }
        Ok(())
    }

    /// Capture a display, mask any secure password rectangles, downscale to `config.max_edge`,
    /// and encode to JPEG via pure-Rust SIMD `jpeg-encoder`.
    pub fn capture_display_jpeg(
        &self,
        display_id: Option<&str>,
        secure_rects: &[SecureRect],
    ) -> Result<Vec<u8>, CaptureError> {
        let mut frame = self.capture_display(display_id)?;
        if !secure_rects.is_empty() {
            mask_frame_secure_rects(&mut frame, secure_rects);
        }
        let scaled = frame.downscale_to_max_edge(self.config.max_edge)?;
        scaled.encode_jpeg(self.config.jpeg_quality)
    }
}

impl NativeCaptureDriver for MacCaptureDriver {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(
                "disabled by PRAISONAI_NATIVE_DRIVER=0".to_string(),
            ));
        }
        #[cfg(target_os = "macos")]
        {
            list_macos_displays_live()
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(CaptureError::Unsupported(
                "MacCaptureDriver requires macOS".to_string(),
            ))
        }
    }

    fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(
                "disabled by PRAISONAI_NATIVE_DRIVER=0".to_string(),
            ));
        }

        // Enforce Private Mode (pid, start_time) ownership before touching framebuffers.
        let private_target_bound = {
            let target = self
                .private_target
                .lock()
                .map_err(|_| CaptureError::Backend("private target lock poisoned".to_string()))?
                .to_owned();
            if let Some(expected) = target {
                expected.verify_ownership(query_process_identity(expected.pid))?;
                true
            } else {
                false
            }
        };
        if private_target_bound {
            return Err(CaptureError::Unsupported(
                "private window-scoped capture requires ScreenCaptureKit window filter; refusing full-display capture to prevent cross-app leakage".into(),
            ));
        }

        // Guard against overlapping captures and wedged replayd pipelines while enforcing
        // `replayd_timeout_ms` instead of failing immediately at 0 ms.
        let _permit = self.acquire_capture_permit_blocking()?;
        let _guard = self
            .capture_mutex
            .lock()
            .map_err(|_| CaptureError::Backend("capture serializer lock poisoned".to_string()))?;

        #[cfg(target_os = "macos")]
        {
            self.stream_active.store(true, Ordering::SeqCst);
            let result = capture_macos_display_live(display_id);
            // Stop idle stream immediately after single-shot capture so the macOS
            // Screen Recording pill does not linger when idle.
            self.stream_active.store(false, Ordering::SeqCst);
            result
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = display_id;
            Err(CaptureError::Unsupported(
                "MacCaptureDriver requires macOS".to_string(),
            ))
        }
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        self.stream_active.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn screen_capture_permission(&self) -> PermissionState {
        check_screen_capture_permission()
    }
}

#[cfg(target_os = "macos")]
fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn list_macos_displays_live() -> Result<Vec<DisplayInfo>, CaptureError> {
    use objc2_core_graphics::{
        CGDirectDisplayID, CGDisplayBounds, CGDisplayCopyDisplayMode, CGDisplayMode,
        CGGetActiveDisplayList, CGMainDisplayID,
    };

    const MAX_DISPLAYS: u32 = 16;
    let mut ids = [0 as CGDirectDisplayID; MAX_DISPLAYS as usize];
    let mut count: u32 = 0;

    let err = unsafe { CGGetActiveDisplayList(MAX_DISPLAYS, ids.as_mut_ptr(), &mut count) };
    if err.0 != 0 {
        return Err(CaptureError::Backend(format!(
            "CGGetActiveDisplayList failed with CGError {}",
            err.0
        )));
    }

    let main_id = CGMainDisplayID();
    let mut displays = Vec::with_capacity(count as usize);

    for (idx, &cg_id) in ids.iter().take(count as usize).enumerate() {
        let bounds = CGDisplayBounds(cg_id);
        let width_pt = bounds.size.width.max(1.0);
        let height_pt = bounds.size.height.max(1.0);

        let (pixel_width, pixel_height) = CGDisplayCopyDisplayMode(cg_id)
            .map(|mode| {
                let pw = CGDisplayMode::pixel_width(Some(&mode)) as u32;
                let ph = CGDisplayMode::pixel_height(Some(&mode)) as u32;
                (pw.max(1), ph.max(1))
            })
            .unwrap_or((width_pt.round() as u32, height_pt.round() as u32));

        let scale_factor = (f64::from(pixel_width) / width_pt).max(1.0);
        displays.push(DisplayInfo {
            id: format!("display-{cg_id}"),
            numeric_id: cg_id,
            name: if cg_id == main_id {
                "Primary Display".to_string()
            } else {
                format!("Display {}", idx + 1)
            },
            origin_x: bounds.origin.x,
            origin_y: bounds.origin.y,
            width_pt,
            height_pt,
            pixel_width,
            pixel_height,
            scale_factor,
            is_primary: cg_id == main_id,
        });
    }

    Ok(displays)
}

#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn capture_macos_display_live(display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
    use objc2_core_graphics::{
        CGDataProvider, CGDisplayBounds, CGDisplayCreateImage, CGImage, CGImageByteOrderInfo,
    };

    let displays = list_macos_displays_live()?;
    let requested = display_id.map(str::trim).filter(|s| !s.is_empty());
    let active_id = if requested.is_none() {
        active_display_id_macos(&displays)
    } else {
        None
    };
    let target = find_display_by_id(&displays, requested.or(active_id.as_deref()))
        .cloned()
        .ok_or_else(|| {
            CaptureError::DisplayNotFound(requested.unwrap_or("primary").to_string())
        })?;

    let image = CGDisplayCreateImage(target.numeric_id).ok_or_else(|| {
        match check_screen_capture_permission() {
            PermissionState::RevokedButCached => {
                CaptureError::PermissionExpired(SC_STREAM_ERROR_USER_DECLINED)
            }
            PermissionState::Denied | PermissionState::GrantedNeedsRestart => {
                CaptureError::PermissionDenied
            }
            _ => CaptureError::Backend(format!(
                "CGDisplayCreateImage returned null for display {}",
                target.id
            )),
        }
    })?;

    let width = CGImage::width(Some(&image)) as u32;
    let height = CGImage::height(Some(&image)) as u32;
    let stride = CGImage::bytes_per_row(Some(&image));
    let byte_order = CGImage::byte_order_info(Some(&image));
    let format = if byte_order == CGImageByteOrderInfo::Order32Little {
        PixelFormat::Bgra8
    } else {
        PixelFormat::Rgba8
    };

    let provider = CGImage::data_provider(Some(&image)).ok_or_else(|| {
        CaptureError::Backend("CGImage has no CGDataProvider".to_string())
    })?;
    let cf_data = CGDataProvider::data(Some(&provider)).ok_or_else(|| {
        CaptureError::Backend("CGDataProvider::data returned null".to_string())
    })?;
    let pixels = cf_data.to_vec();

    let bounds = CGDisplayBounds(target.numeric_id);
    let scale_factor = if bounds.size.width > 0.0 {
        (f64::from(width) / bounds.size.width).max(1.0)
    } else {
        target.scale_factor
    };

    Ok(CapturedFrame {
        display_id: target.id,
        width,
        height,
        stride,
        format,
        pixels,
        timestamp_ms: now_epoch_ms(),
        scale_factor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sc_stream_error_3801_maps_to_permission_expired_without_waiting() {
        let err = classify_sc_stream_error(SC_STREAM_ERROR_USER_DECLINED, 12_000);
        assert_eq!(err, CaptureError::PermissionExpired(-3801));
        assert!(err.to_string().contains("-3801"));
    }

    #[test]
    fn default_config_matches_spec_values() {
        let cfg = MacCaptureConfig::default();
        assert_eq!(cfg.max_edge, 1280);
        assert_eq!(cfg.jpeg_quality, 72);
        assert_eq!(cfg.replayd_timeout_ms, 12_000);
        assert_eq!(cfg.max_concurrent_captures, 2);
    }

    #[test]
    fn private_target_identity_rejects_recycled_pid() {
        let expected = PrivateTargetIdentity::new(4200, 1_700_000_100, 500_000);
        assert!(expected.verify_ownership(Some(expected)).is_ok());

        // Same PID, different start_time (PID recycled by OS) -> PrivateTargetLost!
        let recycled = PrivateTargetIdentity::new(4200, 1_700_000_999, 100);
        assert_eq!(
            expected.verify_ownership(Some(recycled)),
            Err(CaptureError::PrivateTargetLost { pid: 4200 })
        );
        assert_eq!(
            expected.verify_ownership(None),
            Err(CaptureError::PrivateTargetLost { pid: 4200 })
        );
    }

    #[test]
    fn idle_stream_stop_clears_recording_pill_flag() {
        let driver = MacCaptureDriver::default();
        driver.stream_active.store(true, Ordering::SeqCst);
        assert!(driver.is_stream_active());
        driver.stop_idle_stream().expect("stop idle stream");
        assert!(!driver.is_stream_active());
    }

    #[tokio::test]
    async fn concurrency_semaphore_enforces_max_concurrent_captures() {
        let cfg = MacCaptureConfig {
            replayd_timeout_ms: 40,
            max_concurrent_captures: 2,
            ..MacCaptureConfig::default()
        };
        let driver = MacCaptureDriver::new(cfg);

        let p1 = driver.acquire_capture_permit().await.expect("permit 1");
        let p2 = driver.acquire_capture_permit().await.expect("permit 2");
        let p3 = driver.acquire_capture_permit().await;
        assert_eq!(p3.unwrap_err(), CaptureError::Timeout(40));

        drop(p1);
        let p4 = driver
            .acquire_capture_permit()
            .await
            .expect("permit after release");
        drop(p2);
        drop(p4);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn query_current_process_identity_succeeds_on_macos() {
        let self_pid = std::process::id();
        let ident = query_process_identity(self_pid).expect("self process identity");
        assert_eq!(ident.pid, self_pid);
        assert!(ident.start_time_secs > 0);
        assert!(ident.verify_ownership(Some(ident)).is_ok());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn private_mode_capture_refuses_full_display_fallback_fail_closed() {
        let driver = MacCaptureDriver::with_flags(
            MacCaptureConfig::default(),
            RuntimeFeatureFlags::default(),
        );
        let self_ident = query_process_identity(std::process::id()).expect("self identity");
        driver.set_private_target(Some(self_ident));

        let err = driver.capture_display(None).unwrap_err();
        assert_eq!(
            err,
            CaptureError::Unsupported(
                "private window-scoped capture requires ScreenCaptureKit window filter; refusing full-display capture to prevent cross-app leakage".to_string()
            )
        );
    }

    #[test]
    fn blocking_permit_waits_for_replayd_timeout_and_succeeds_on_release() {
        let cfg = MacCaptureConfig {
            replayd_timeout_ms: 80,
            max_concurrent_captures: 1,
            ..MacCaptureConfig::default()
        };
        let driver = Arc::new(MacCaptureDriver::with_flags(cfg, RuntimeFeatureFlags::default()));

        // Case 1: permit stays held -> waits ~replayd_timeout_ms and returns Timeout(80).
        let held = driver
            .concurrency_semaphore()
            .try_acquire_owned()
            .expect("hold sole permit");
        let start = Instant::now();
        let err = driver.acquire_capture_permit_blocking().unwrap_err();
        let elapsed = start.elapsed();
        assert_eq!(err, CaptureError::Timeout(80));
        assert!(
            elapsed >= Duration::from_millis(60),
            "expected blocking acquire to wait for replayd_timeout_ms, returned after {elapsed:?}"
        );
        drop(held);

        // Case 2: permit released before timeout -> succeeds cleanly.
        // Use a generous timeout and barrier-sync thread startup so CI scheduler
        // jitter on shared macOS runners cannot trip a false timeout.
        let cfg2 = MacCaptureConfig {
            replayd_timeout_ms: 2_000,
            max_concurrent_captures: 1,
            ..MacCaptureConfig::default()
        };
        let driver2 = Arc::new(MacCaptureDriver::with_flags(
            cfg2,
            RuntimeFeatureFlags::default(),
        ));
        let held2 = driver2
            .concurrency_semaphore()
            .try_acquire_owned()
            .expect("hold sole permit 2");
        let ready = Arc::new(std::sync::Barrier::new(2));
        let ready_worker = Arc::clone(&ready);
        let releaser = std::thread::spawn(move || {
            ready_worker.wait();
            std::thread::sleep(Duration::from_millis(20));
            drop(held2);
        });
        ready.wait();
        let acquired = driver2
            .acquire_capture_permit_blocking()
            .expect("permit acquired after release");
        drop(acquired);
        releaser.join().expect("join releaser");
    }

    #[test]
    fn find_display_by_id_handles_primary_cg_id_and_index_aliases() {
        let displays = vec![
            DisplayInfo {
                id: "display-69733248".to_string(),
                numeric_id: 69_733_248,
                name: "Primary 1080p".to_string(),
                origin_x: 0.0,
                origin_y: 0.0,
                width_pt: 1920.0,
                height_pt: 1080.0,
                pixel_width: 1920,
                pixel_height: 1080,
                scale_factor: 1.0,
                is_primary: true,
            },
            DisplayInfo {
                id: "display-459012".to_string(),
                numeric_id: 459_012,
                name: "Ultrawide".to_string(),
                origin_x: 1920.0,
                origin_y: 0.0,
                width_pt: 3440.0,
                height_pt: 1440.0,
                pixel_width: 3440,
                pixel_height: 1440,
                scale_factor: 1.0,
                is_primary: false,
            },
            DisplayInfo {
                id: "display-2".to_string(),
                numeric_id: 2,
                name: "4K Retina".to_string(),
                origin_x: 5360.0,
                origin_y: 0.0,
                width_pt: 1920.0,
                height_pt: 1080.0,
                pixel_width: 3840,
                pixel_height: 2160,
                scale_factor: 2.0,
                is_primary: false,
            },
        ];

        assert_eq!(
            find_display_by_id(&displays, None).map(|d| d.id.as_str()),
            Some("display-69733248")
        );
        assert_eq!(
            find_display_by_id(&displays, Some("primary")).map(|d| d.id.as_str()),
            Some("display-69733248")
        );
        assert_eq!(
            find_display_by_id(&displays, Some("display-main")).map(|d| d.id.as_str()),
            Some("display-69733248")
        );
        assert_eq!(
            find_display_by_id(&displays, Some("display-459012")).map(|d| d.id.as_str()),
            Some("display-459012")
        );
        assert_eq!(
            find_display_by_id(&displays, Some("459012")).map(|d| d.id.as_str()),
            Some("display-459012")
        );
        // Exact CG ID "display-2" resolves to the 4K display (index 2).
        assert_eq!(
            find_display_by_id(&displays, Some("display-2")).map(|d| d.numeric_id),
            Some(2)
        );
        // 0-based index fallback resolves display-0 and display-1 cleanly.
        assert_eq!(
            find_display_by_id(&displays, Some("display-0")).map(|d| d.id.as_str()),
            Some("display-69733248")
        );
        assert_eq!(
            find_display_by_id(&displays, Some("display-1")).map(|d| d.id.as_str()),
            Some("display-459012")
        );
        // Mixed-case `"Display-*"` index aliases behave identically to lowercase.
        assert_eq!(
            find_display_by_id(&displays, Some("Display-1")).map(|d| d.id.as_str()),
            Some("display-459012")
        );
        assert_eq!(
            find_display_by_id(&displays, Some("DiSpLaY-0")).map(|d| d.id.as_str()),
            Some("display-69733248")
        );
        assert_eq!(
            find_display_by_id(&displays, Some("1")).map(|d| d.id.as_str()),
            Some("display-459012")
        );
        assert!(find_display_by_id(&displays, Some("display-999")).is_none());
    }

    #[test]
    fn select_active_display_prefers_focused_window_then_cursor_then_primary() {
        // 3-monitor layout: 1080p Primary + 3440x1440 Ultrawide + 4K Retina.
        let displays = vec![
            DisplayInfo {
                id: "display-1080p".to_string(),
                numeric_id: 1,
                name: "Primary 1080p".to_string(),
                origin_x: 0.0,
                origin_y: 0.0,
                width_pt: 1920.0,
                height_pt: 1080.0,
                pixel_width: 1920,
                pixel_height: 1080,
                scale_factor: 1.0,
                is_primary: true,
            },
            DisplayInfo {
                id: "display-ultrawide".to_string(),
                numeric_id: 2,
                name: "Ultrawide 3440x1440".to_string(),
                origin_x: 1920.0,
                origin_y: 0.0,
                width_pt: 3440.0,
                height_pt: 1440.0,
                pixel_width: 3440,
                pixel_height: 1440,
                scale_factor: 1.0,
                is_primary: false,
            },
            DisplayInfo {
                id: "display-4k".to_string(),
                numeric_id: 3,
                name: "4K Retina".to_string(),
                origin_x: 5360.0,
                origin_y: 0.0,
                width_pt: 1920.0,
                height_pt: 1080.0,
                pixel_width: 3840,
                pixel_height: 2160,
                scale_factor: 2.0,
                is_primary: false,
            },
        ];

        // 1. Focused window on Monitor 2 (Ultrawide) wins even when cursor is on Monitor 3.
        assert_eq!(
            select_active_display(&displays, Some((3600.0, 700.0)), Some((6000.0, 500.0)))
                .map(|d| d.id.as_str()),
            Some("display-ultrawide")
        );

        // 2. No focused window + cursor on Monitor 3 (4K) selects Monitor 3.
        assert_eq!(
            select_active_display(&displays, None, Some((5360.0, 540.0))).map(|d| d.id.as_str()),
            Some("display-4k")
        );

        // 3. Neither focused window nor cursor (or out-of-bounds coordinates) falls back to Primary.
        assert_eq!(
            select_active_display(&displays, None, None).map(|d| d.id.as_str()),
            Some("display-1080p")
        );
        assert_eq!(
            select_active_display(&displays, Some((99_999.0, 99_999.0)), Some((f64::NAN, 0.0)))
                .map(|d| d.id.as_str()),
            Some("display-1080p")
        );
    }
}
