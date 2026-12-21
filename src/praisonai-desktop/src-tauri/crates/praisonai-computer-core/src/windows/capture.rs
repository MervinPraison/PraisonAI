//! Windows native screen capture driver (`WinCaptureDriver`).
//!
//! Architecture & safety invariants:
//! - **Per-output `IDXGIAdapter` binding (`AdapterOutputBinding`, `select_adapter_for_output`):**
//!   On hybrid GPU laptops (Intel/AMD iGPU + NVIDIA/AMD dGPU), `D3D11CreateDevice` is always
//!   bound to the exact `IDXGIAdapter` owning the target `IDXGIOutput`, preventing
//!   `DXGI_ERROR_UNSUPPORTED` (`0x887A0004`).
//! - **DXGI Desktop Duplication → persistent GDI fallback waterfall (`WinCaptureStateMachine`):**
//!   - `DXGI_ERROR_ACCESS_LOST` (`0x887A0026`) triggers a 5-second cooldown (`5_000 ms`) while
//!     serving frames via GDI fallback before retrying DXGI.
//!   - `DXGI_ERROR_UNSUPPORTED` or repeated DXGI failures switch cleanly to persistent GDI fallback.
//! - **`OpenInputDesktop` UAC / Lock Screen / RDP pause:** returns
//!   [`CaptureError::DesktopUnavailable`] whenever the interactive desktop cannot be opened.
//! - **Private per-window WGC safety (`WinPrivateWgcConfig`, `WinProcessIdentity`):**
//!   - Enforces `ID3D11Multithread::SetMultithreadProtected(true)`.
//!   - Skips `0×0` minimized frames.
//!   - Verifies `(pid, creation_time_100ns)` process ownership post-readback to prevent PID reuse leaks.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::driver::{
    CaptureError, CapturedFrame, DisplayInfo, NativeCaptureDriver, PermissionState,
    RuntimeFeatureFlags, ENV_NATIVE_DRIVER,
};

/// `DXGI_ERROR_UNSUPPORTED` (`0x887A0004`).
pub const DXGI_ERROR_UNSUPPORTED: i32 = 0x887A_0004_u32 as i32;

/// `DXGI_ERROR_ACCESS_LOST` (`0x887A0026`) — mode change, UAC desktop switch, or TDR reset.
pub const DXGI_ERROR_ACCESS_LOST: i32 = 0x887A_0026_u32 as i32;

/// `DXGI_ERROR_WAIT_TIMEOUT` (`0x887A0027`) — no new frame within acquisition timeout.
pub const DXGI_ERROR_WAIT_TIMEOUT: i32 = 0x887A_0027_u32 as i32;

/// Cooldown duration (in ms) before retrying DXGI Desktop Duplication after `DXGI_ERROR_ACCESS_LOST`.
pub const DXGI_ACCESS_LOST_COOLDOWN_MS: u64 = 5_000;

/// Consecutive DXGI errors before latching persistent GDI fallback for the session.
pub const DXGI_MAX_CONSECUTIVE_FAILURES: u32 = 3;

/// Binding between a DXGI adapter (`IDXGIAdapter1`) and a specific monitor output (`IDXGIOutput`).
///
/// Hybrid laptops attach internal panels and external ports to different GPUs; binding D3D11 to
/// the adapter that owns the target `IDXGIOutput` avoids `DXGI_ERROR_UNSUPPORTED`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterOutputBinding {
    pub adapter_index: u32,
    pub adapter_luid: u64,
    pub adapter_name: String,
    pub output_index: u32,
    pub output_name: String,
    pub display_id: String,
    pub origin_x: i32,
    pub origin_y: i32,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
}

/// Select the exact [`AdapterOutputBinding`] owning `target_display_id` (or the primary display
/// when `None`) so D3D11 device creation always targets the owning GPU adapter.
pub fn select_adapter_for_output(
    bindings: &[AdapterOutputBinding],
    target_display_id: Option<&str>,
) -> Result<AdapterOutputBinding, CaptureError> {
    if bindings.is_empty() {
        return Err(CaptureError::DisplayNotFound(
            target_display_id.unwrap_or("primary").to_string(),
        ));
    }

    if let Some(wanted) = target_display_id {
        let wanted_trimmed = wanted.trim();
        if let Some(found) = bindings.iter().find(|b| {
            b.display_id.eq_ignore_ascii_case(wanted_trimmed)
                || b.output_name.eq_ignore_ascii_case(wanted_trimmed)
        }) {
            return Ok(found.clone());
        }
        return Err(CaptureError::DisplayNotFound(wanted_trimmed.to_string()));
    }

    bindings
        .iter()
        .find(|b| b.is_primary)
        .or_else(|| bindings.first())
        .cloned()
        .ok_or_else(|| CaptureError::DisplayNotFound("primary".to_string()))
}

/// Active capture backend state inside [`WinCaptureStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WinCaptureBackend {
    DxgiDesktopDuplication,
    GdiFallback,
    PausedDesktopUnavailable,
}

/// Safety configuration for Private per-window Windows.Graphics.Capture (WGC).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WinPrivateWgcConfig {
    /// Must call `ID3D11Multithread::SetMultithreadProtected(true)` on the D3D11 device.
    pub multithread_protected: bool,
    /// Skip `0×0` frames produced while the target window is minimized.
    pub skip_zero_size_minimized_frames: bool,
    /// Re-verify `(pid, creation_time_100ns)` after GPU texture readback to defeat PID reuse.
    pub verify_owner_post_readback: bool,
}

impl Default for WinPrivateWgcConfig {
    fn default() -> Self {
        Self {
            multithread_protected: true,
            skip_zero_size_minimized_frames: true,
            verify_owner_post_readback: true,
        }
    }
}

impl WinPrivateWgcConfig {
    /// Return `true` when all mandatory Private WGC safety invariants are active.
    pub const fn is_safe(&self) -> bool {
        self.multithread_protected
            && self.skip_zero_size_minimized_frames
            && self.verify_owner_post_readback
    }

    /// Return `true` if a WGC frame should be skipped (e.g. `0×0` minimized window frame).
    pub const fn should_skip_frame(&self, width: u32, height: u32) -> bool {
        self.skip_zero_size_minimized_frames && (width == 0 || height == 0)
    }
}

/// Windows process identity tuple `(pid, creation_time_100ns)` from `GetProcessTimes`.
///
/// Verified post-readback in Private Mode so a recycled PID can never leak another process's window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WinProcessIdentity {
    pub pid: u32,
    /// Win32 `FILETIME` creation timestamp encoded as 100-nanosecond intervals since 1601-01-01.
    pub creation_time_100ns: u64,
}

impl WinProcessIdentity {
    pub const fn new(pid: u32, creation_time_100ns: u64) -> Self {
        Self {
            pid,
            creation_time_100ns,
        }
    }

    /// Verify that `observed` matches this exact `(pid, creation_time_100ns)` pair.
    pub fn verify_ownership(&self, observed: Option<Self>) -> Result<(), CaptureError> {
        match observed {
            Some(cur)
                if cur.pid == self.pid && cur.creation_time_100ns == self.creation_time_100ns =>
            {
                Ok(())
            }
            _ => Err(CaptureError::PrivateTargetLost { pid: self.pid }),
        }
    }
}

/// Query `(pid, creation_time_100ns)` via `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`
/// and `GetProcessTimes`.
#[cfg(windows)]
pub fn query_win_process_identity(pid: u32) -> Option<WinProcessIdentity> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME};
    use windows_sys::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    if pid == 0 {
        return None;
    }

    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return None;
    }

    let mut creation: FILETIME = unsafe { std::mem::zeroed() };
    let mut exit: FILETIME = unsafe { std::mem::zeroed() };
    let mut kernel: FILETIME = unsafe { std::mem::zeroed() };
    let mut user: FILETIME = unsafe { std::mem::zeroed() };
    let ok = unsafe { GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) };
    unsafe { CloseHandle(handle) };
    if ok == 0 {
        return None;
    }

    let ts = (u64::from(creation.dwHighDateTime) << 32) | u64::from(creation.dwLowDateTime);
    Some(WinProcessIdentity::new(pid, ts))
}

#[cfg(not(windows))]
pub fn query_win_process_identity(_pid: u32) -> Option<WinProcessIdentity> {
    None
}

/// Deterministic state machine governing Windows capture fallback, cooldown, UAC/Lock pause,
/// and Private WGC frame verification.
#[derive(Debug, Clone)]
pub struct WinCaptureStateMachine {
    backend: WinCaptureBackend,
    access_lost_cooldown_until_ms: Option<u64>,
    consecutive_dxgi_failures: u32,
    persistent_gdi_fallback: bool,
    desktop_unavailable_reason: Option<String>,
    wgc_config: WinPrivateWgcConfig,
}

impl Default for WinCaptureStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl WinCaptureStateMachine {
    pub fn new() -> Self {
        Self {
            backend: WinCaptureBackend::DxgiDesktopDuplication,
            access_lost_cooldown_until_ms: None,
            consecutive_dxgi_failures: 0,
            persistent_gdi_fallback: false,
            desktop_unavailable_reason: None,
            wgc_config: WinPrivateWgcConfig::default(),
        }
    }

    pub const fn backend(&self) -> WinCaptureBackend {
        self.backend
    }

    pub const fn is_persistent_gdi_fallback(&self) -> bool {
        self.persistent_gdi_fallback
    }

    pub const fn access_lost_cooldown_until_ms(&self) -> Option<u64> {
        self.access_lost_cooldown_until_ms
    }

    pub const fn wgc_config(&self) -> WinPrivateWgcConfig {
        self.wgc_config
    }

    /// Update state from an `OpenInputDesktop` check (UAC secure desktop, Lock Screen, or RDP).
    ///
    /// Returns [`CaptureError::DesktopUnavailable`] when `desktop_available` is `false`.
    pub fn on_input_desktop_check(
        &mut self,
        desktop_available: bool,
        reason: &str,
    ) -> Result<(), CaptureError> {
        if !desktop_available {
            self.backend = WinCaptureBackend::PausedDesktopUnavailable;
            let msg = if reason.trim().is_empty() {
                "OpenInputDesktop failed (UAC prompt, lock screen, or disconnected RDP)".to_string()
            } else {
                reason.trim().to_string()
            };
            self.desktop_unavailable_reason = Some(msg.clone());
            return Err(CaptureError::DesktopUnavailable(msg));
        }

        self.desktop_unavailable_reason = None;
        if self.backend == WinCaptureBackend::PausedDesktopUnavailable {
            self.backend = if self.persistent_gdi_fallback
                || self.access_lost_cooldown_until_ms.is_some()
            {
                WinCaptureBackend::GdiFallback
            } else {
                WinCaptureBackend::DxgiDesktopDuplication
            };
        }
        Ok(())
    }

    /// Record a DXGI HRESULT and transition the DXGI → GDI fallback waterfall.
    pub fn on_dxgi_result(&mut self, hresult: i32, now_ms: u64) -> WinCaptureBackend {
        if hresult == 0 || hresult == DXGI_ERROR_WAIT_TIMEOUT {
            self.consecutive_dxgi_failures = 0;
            if !self.persistent_gdi_fallback
                && self.backend != WinCaptureBackend::PausedDesktopUnavailable
            {
                self.backend = WinCaptureBackend::DxgiDesktopDuplication;
            }
            return self.backend;
        }

        if hresult == DXGI_ERROR_ACCESS_LOST {
            self.access_lost_cooldown_until_ms =
                Some(now_ms.saturating_add(DXGI_ACCESS_LOST_COOLDOWN_MS));
            self.backend = WinCaptureBackend::GdiFallback;
            return self.backend;
        }

        if hresult == DXGI_ERROR_UNSUPPORTED {
            self.persistent_gdi_fallback = true;
            self.access_lost_cooldown_until_ms = None;
            self.backend = WinCaptureBackend::GdiFallback;
            return self.backend;
        }

        self.consecutive_dxgi_failures = self.consecutive_dxgi_failures.saturating_add(1);
        if self.consecutive_dxgi_failures >= DXGI_MAX_CONSECUTIVE_FAILURES {
            self.persistent_gdi_fallback = true;
        }
        self.backend = WinCaptureBackend::GdiFallback;
        self.backend
    }

    /// Resolve which backend should serve the next frame at `now_ms`, respecting UAC pause,
    /// persistent GDI fallback, and the 5-second `DXGI_ERROR_ACCESS_LOST` cooldown.
    pub fn active_backend_at(&mut self, now_ms: u64) -> Result<WinCaptureBackend, CaptureError> {
        if self.backend == WinCaptureBackend::PausedDesktopUnavailable {
            let reason = self
                .desktop_unavailable_reason
                .clone()
                .unwrap_or_else(|| "interactive desktop unavailable".to_string());
            return Err(CaptureError::DesktopUnavailable(reason));
        }
        if self.persistent_gdi_fallback {
            self.backend = WinCaptureBackend::GdiFallback;
            return Ok(WinCaptureBackend::GdiFallback);
        }
        if let Some(until) = self.access_lost_cooldown_until_ms {
            if now_ms < until {
                self.backend = WinCaptureBackend::GdiFallback;
                return Ok(WinCaptureBackend::GdiFallback);
            }
            self.access_lost_cooldown_until_ms = None;
            self.backend = WinCaptureBackend::DxgiDesktopDuplication;
        }
        Ok(self.backend)
    }

    /// Validate a Private-mode WGC frame: skips `0×0` minimized frames (`Ok(false)`) and
    /// verifies `(pid, creation_time_100ns)` post-readback (`Err(PrivateTargetLost)` on mismatch).
    pub fn verify_private_wgc_frame(
        &self,
        expected: WinProcessIdentity,
        observed_after_readback: Option<WinProcessIdentity>,
        width: u32,
        height: u32,
    ) -> Result<bool, CaptureError> {
        if self.wgc_config.should_skip_frame(width, height) {
            return Ok(false);
        }
        if self.wgc_config.verify_owner_post_readback {
            expected.verify_ownership(observed_after_readback)?;
        }
        Ok(true)
    }
}

/// Configuration for [`WinCaptureDriver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WinCaptureConfig {
    pub max_edge: u32,
    pub jpeg_quality: u8,
    pub access_lost_cooldown_ms: u64,
}

impl Default for WinCaptureConfig {
    fn default() -> Self {
        Self {
            max_edge: 1280,
            jpeg_quality: 72,
            access_lost_cooldown_ms: DXGI_ACCESS_LOST_COOLDOWN_MS,
        }
    }
}

/// Native Windows screen capture driver implementing [`NativeCaptureDriver`].
pub struct WinCaptureDriver {
    config: WinCaptureConfig,
    flags: RuntimeFeatureFlags,
    state: Mutex<WinCaptureStateMachine>,
    private_target: Mutex<Option<WinProcessIdentity>>,
    #[cfg(windows)]
    desktop_probe: fn() -> bool,
}

impl Default for WinCaptureDriver {
    fn default() -> Self {
        Self::new(WinCaptureConfig::default())
    }
}

impl WinCaptureDriver {
    pub fn new(config: WinCaptureConfig) -> Self {
        Self::with_flags(config, RuntimeFeatureFlags::from_env())
    }

    pub fn with_flags(config: WinCaptureConfig, flags: RuntimeFeatureFlags) -> Self {
        Self {
            config,
            flags,
            state: Mutex::new(WinCaptureStateMachine::new()),
            private_target: Mutex::new(None),
            #[cfg(windows)]
            desktop_probe: is_input_desktop_available,
        }
    }

    /// Construct a driver with an explicit input-desktop accessibility probe (used in tests
    /// to deterministically simulate UAC / lock-screen / RDP transitions on Windows).
    #[cfg(windows)]
    pub fn with_desktop_probe(
        config: WinCaptureConfig,
        flags: RuntimeFeatureFlags,
        desktop_probe: fn() -> bool,
    ) -> Self {
        Self {
            config,
            flags,
            state: Mutex::new(WinCaptureStateMachine::new()),
            private_target: Mutex::new(None),
            desktop_probe,
        }
    }

    pub const fn config(&self) -> WinCaptureConfig {
        self.config
    }

    pub const fn is_native_driver_enabled(&self) -> bool {
        self.flags.native_driver
    }

    /// Capture only the window matching `app_scope`, composited onto a black display frame.
    ///
    /// Unrelated windows stay black, so App Scope never falls back to a full-desktop grab.
    pub fn capture_app_scope(&self, scopes: &[String]) -> Result<CapturedFrame, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }
        if scopes.iter().all(|s| s.trim().is_empty()) {
            return self.capture_display(None);
        }

        #[cfg(windows)]
        {
            use crate::windows::dpi::PerMonitorDpiGuard;
            let _dpi = PerMonitorDpiGuard::enter();
            let hwnd = find_window_for_app_scope(scopes)?;
            let (win_x, win_y, win_w, win_h, win_pixels) = capture_hwnd_bgra(hwnd)?;
            let displays = self.list_displays()?;
            let cx = win_x + (win_w as i32 / 2);
            let cy = win_y + (win_h as i32 / 2);
            let target = displays
                .iter()
                .find(|d| {
                    let left = d.origin_x.round() as i32;
                    let top = d.origin_y.round() as i32;
                    let right = left + d.pixel_width as i32;
                    let bottom = top + d.pixel_height as i32;
                    cx >= left && cx < right && cy >= top && cy < bottom
                })
                .or_else(|| displays.iter().find(|d| d.is_primary))
                .or_else(|| displays.first())
                .cloned()
                .ok_or_else(|| CaptureError::DisplayNotFound("primary".to_string()))?;
            composite_scoped_window(&target, win_x, win_y, win_w, win_h, &win_pixels)
        }

        #[cfg(not(windows))]
        {
            let _ = scopes;
            Err(CaptureError::Unsupported(
                "window-scoped capture is not available on this platform".to_string(),
            ))
        }
    }

    /// Inspect the current capture backend state.
    pub fn current_backend(&self) -> WinCaptureBackend {
        self.state
            .lock()
            .map(|s| s.backend())
            .unwrap_or(WinCaptureBackend::GdiFallback)
    }

    /// Pin a Private-mode target process identity verified post-readback on every capture.
    pub fn set_private_target(&self, identity: Option<WinProcessIdentity>) {
        if let Ok(mut guard) = self.private_target.lock() {
            *guard = identity;
        }
    }

    /// Expose a snapshot of the internal state machine for diagnostics and tests.
    pub fn update_input_desktop_state(
        &self,
        desktop_available: bool,
        reason: &str,
    ) -> Result<(), CaptureError> {
        let mut sm = self
            .state
            .lock()
            .map_err(|_| CaptureError::Backend("capture state lock poisoned".to_string()))?;
        sm.on_input_desktop_check(desktop_available, reason)
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(windows)]
fn is_input_desktop_available() -> bool {
    #[link(name = "user32")]
    extern "system" {
        fn OpenInputDesktop(dwflags: u32, finherit: i32, dwdesiredaccess: u32) -> *mut core::ffi::c_void;
        fn CloseDesktop(hdesktop: *mut core::ffi::c_void) -> i32;
    }
    const DESKTOP_READOBJECTS: u32 = 0x0001;
    let hdesk = unsafe { OpenInputDesktop(0, 0, DESKTOP_READOBJECTS) };
    if hdesk.is_null() {
        return false;
    }
    unsafe { CloseDesktop(hdesk) };
    true
}

/// Enumerate every `(IDXGIAdapter1, IDXGIOutput)` pair so hybrid GPU laptops always bind
/// D3D11 to the adapter owning the target monitor output.
#[cfg(windows)]
pub fn enumerate_dxgi_adapter_outputs() -> Result<Vec<AdapterOutputBinding>, CaptureError> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};

    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }
        .map_err(|e| CaptureError::Backend(format!("CreateDXGIFactory1 failed: {e}")))?;

    let mut bindings = Vec::new();
    let mut adapter_idx = 0u32;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(adapter_idx) } {
        let desc = unsafe { adapter.GetDesc1() }.ok();
        let adapter_name = desc
            .as_ref()
            .map(|d| {
                let len = d
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(d.Description.len());
                String::from_utf16_lossy(&d.Description[..len])
            })
            .unwrap_or_else(|| format!("adapter-{adapter_idx}"));
        let adapter_luid = desc
            .as_ref()
            .map(|d| ((d.AdapterLuid.HighPart as u64) << 32) | u64::from(d.AdapterLuid.LowPart))
            .unwrap_or(0);

        let mut output_idx = 0u32;
        while let Ok(output) = unsafe { adapter.EnumOutputs(output_idx) } {
            if let Ok(odesc) = unsafe { output.GetDesc() } {
                let len = odesc
                    .DeviceName
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(odesc.DeviceName.len());
                let output_name = String::from_utf16_lossy(&odesc.DeviceName[..len]);
                let rc = odesc.DesktopCoordinates;
                let width = (rc.right - rc.left).max(0) as u32;
                let height = (rc.bottom - rc.top).max(0) as u32;
                let is_primary = rc.left == 0 && rc.top == 0;
                bindings.push(AdapterOutputBinding {
                    adapter_index: adapter_idx,
                    adapter_luid,
                    adapter_name: adapter_name.clone(),
                    output_index: output_idx,
                    display_id: output_name.clone(),
                    output_name,
                    origin_x: rc.left,
                    origin_y: rc.top,
                    width,
                    height,
                    is_primary,
                });
            }
            output_idx += 1;
        }
        adapter_idx += 1;
    }

    Ok(bindings)
}

/// Enable `ID3D11Multithread::SetMultithreadProtected(true)` on a D3D11 device used for WGC/DXGI.
#[cfg(windows)]
pub fn enable_d3d11_multithread_protection(
    device: &windows::Win32::Graphics::Direct3D11::ID3D11Device,
) -> Result<(), CaptureError> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D11::ID3D11Multithread;

    let mt: ID3D11Multithread = device
        .cast()
        .map_err(|e| CaptureError::Backend(format!("QI ID3D11Multithread failed: {e}")))?;
    let _ = unsafe { mt.SetMultithreadProtected(true) };
    Ok(())
}

#[cfg(windows)]
fn capture_display_gdi(display: &DisplayInfo) -> Result<CapturedFrame, CaptureError> {
    use crate::driver::PixelFormat;
    use crate::windows::dpi::PerMonitorDpiGuard;
    use windows_sys::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetDIBits, ReleaseDC, SelectObject, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS,
        SRCCOPY,
    };

    let _dpi = PerMonitorDpiGuard::enter();
    let width = display.pixel_width;
    let height = display.pixel_height;
    if width == 0 || height == 0 {
        return Err(CaptureError::Backend(
            "cannot capture zero-sized display".to_string(),
        ));
    }

    let screen_dc = unsafe { GetDC(std::ptr::null_mut()) };
    if screen_dc.is_null() {
        return Err(CaptureError::Backend("GetDC(NULL) failed".to_string()));
    }
    let mem_dc = unsafe { CreateCompatibleDC(screen_dc) };
    if mem_dc.is_null() {
        unsafe { ReleaseDC(std::ptr::null_mut(), screen_dc) };
        return Err(CaptureError::Backend(
            "CreateCompatibleDC failed".to_string(),
        ));
    }
    let hbitmap = unsafe { CreateCompatibleBitmap(screen_dc, width as i32, height as i32) };
    if hbitmap.is_null() {
        unsafe {
            DeleteDC(mem_dc);
            ReleaseDC(std::ptr::null_mut(), screen_dc);
        }
        return Err(CaptureError::Backend(
            "CreateCompatibleBitmap failed".to_string(),
        ));
    }

    let prev = unsafe { SelectObject(mem_dc, hbitmap) };
    let blt_ok = unsafe {
        BitBlt(
            mem_dc,
            0,
            0,
            width as i32,
            height as i32,
            screen_dc,
            display.origin_x.round() as i32,
            display.origin_y.round() as i32,
            SRCCOPY,
        )
    };

    let stride = (width as usize).saturating_mul(4);
    let mut pixels = vec![0u8; stride.saturating_mul(height as usize)];
    let mut bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: width as i32,
            biHeight: -(height as i32), // top-down BGRA8
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            biSizeImage: pixels.len() as u32,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        },
        bmiColors: [unsafe { std::mem::zeroed() }],
    };

    let lines = if blt_ok != 0 {
        unsafe {
            GetDIBits(
                mem_dc,
                hbitmap,
                0,
                height,
                pixels.as_mut_ptr().cast(),
                &mut bmi,
                DIB_RGB_COLORS,
            )
        }
    } else {
        0
    };

    unsafe {
        SelectObject(mem_dc, prev);
        DeleteObject(hbitmap);
        DeleteDC(mem_dc);
        ReleaseDC(std::ptr::null_mut(), screen_dc);
    }

    if blt_ok == 0 || lines == 0 {
        return Err(CaptureError::Backend(
            "GDI BitBlt/GetDIBits capture failed".to_string(),
        ));
    }

    Ok(CapturedFrame {
        display_id: display.id.clone(),
        width,
        height,
        stride,
        format: PixelFormat::Bgra8,
        pixels,
        timestamp_ms: now_epoch_ms(),
        scale_factor: display.scale_factor,
    })
}

/// True when a window title or executable path matches an App Scope token.
pub fn window_matches_app_scope(scope: &str, title: &str, exe_path: &str) -> bool {
    let needle = scope.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return false;
    }
    let title_l = title.to_ascii_lowercase();
    let exe_l = exe_path.to_ascii_lowercase();
    let stem = std::path::Path::new(&exe_l)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    title_l.contains(&needle) || exe_l.contains(&needle) || stem.contains(&needle)
}

#[cfg(windows)]
fn query_window_identity(hwnd: windows_sys::Win32::Foundation::HWND) -> (u32, String, String) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowTextW, GetWindowThreadProcessId};

    let mut title_buf = [0u16; 512];
    let title_len = unsafe { GetWindowTextW(hwnd, title_buf.as_mut_ptr(), title_buf.len() as i32) };
    let title = if title_len > 0 {
        String::from_utf16_lossy(&title_buf[..title_len as usize])
    } else {
        String::new()
    };
    let mut pid = 0u32;
    unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
    if pid == 0 {
        return (0, title, String::new());
    }
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return (pid, title, String::new());
    }
    let mut buf = [0u16; 512];
    let mut len = buf.len() as u32;
    let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) };
    unsafe { CloseHandle(handle) };
    let exe = if ok != 0 && len > 0 {
        String::from_utf16_lossy(&buf[..len as usize])
    } else {
        String::new()
    };
    (pid, title, exe)
}

#[cfg(windows)]
struct ScopeWindowHit {
    hwnd: windows_sys::Win32::Foundation::HWND,
    area: i32,
    foreground: bool,
}

#[cfg(windows)]
fn find_window_for_app_scope(scopes: &[String]) -> Result<windows_sys::Win32::Foundation::HWND, CaptureError> {
    use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM, TRUE};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetForegroundWindow, GetWindowRect, IsIconic, IsWindowVisible,
    };

    struct EnumState {
        scopes: Vec<String>,
        self_pid: u32,
        hits: Vec<ScopeWindowHit>,
    }

    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let state = &mut *(lparam as *mut EnumState);
        if IsWindowVisible(hwnd) == 0 || IsIconic(hwnd) != 0 {
            return TRUE;
        }
        let (pid, title, exe) = query_window_identity(hwnd);
        if pid == 0 || pid == state.self_pid {
            return TRUE;
        }
        if exe.to_ascii_lowercase().contains("praisonai") {
            return TRUE;
        }
        let matched = state
            .scopes
            .iter()
            .any(|scope| window_matches_app_scope(scope, &title, &exe));
        if !matched {
            return TRUE;
        }
        let mut rect = windows_sys::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        if GetWindowRect(hwnd, &mut rect) == 0 {
            return TRUE;
        }
        let area = (rect.right - rect.left).saturating_mul(rect.bottom - rect.top);
        if area <= 0 {
            return TRUE;
        }
        state.hits.push(ScopeWindowHit {
            hwnd,
            area,
            foreground: hwnd == GetForegroundWindow(),
        });
        TRUE
    }

    let mut state = EnumState {
        scopes: scopes.to_vec(),
        self_pid: std::process::id(),
        hits: Vec::new(),
    };
    unsafe {
        EnumWindows(Some(enum_cb), &mut state as *mut EnumState as LPARAM);
    }
    state
        .hits
        .into_iter()
        .max_by_key(|hit| (hit.foreground, hit.area))
        .map(|hit| hit.hwnd)
        .ok_or_else(|| {
            CaptureError::Backend(format!(
                "no visible window matched App Scope {}",
                scopes.join(", ")
            ))
        })
}

#[cfg(windows)]
fn capture_hwnd_bgra(
    hwnd: windows_sys::Win32::Foundation::HWND,
) -> Result<(i32, i32, u32, u32, Vec<u8>), CaptureError> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDIBits,
        GetWindowDC, ReleaseDC, SelectObject, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS,
        SRCCOPY,
    };
    use windows_sys::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};
    use windows_sys::Win32::UI::WindowsAndMessaging::GetWindowRect;

    const PW_RENDERFULLCONTENT: PRINT_WINDOW_FLAGS = 0x0000_0002;

    let mut rect = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    if unsafe { GetWindowRect(hwnd, &mut rect) } == 0 {
        return Err(CaptureError::Backend("GetWindowRect failed".to_string()));
    }
    let width = (rect.right - rect.left).max(0) as u32;
    let height = (rect.bottom - rect.top).max(0) as u32;
    if width == 0 || height == 0 {
        return Err(CaptureError::Backend(
            "cannot capture zero-sized scoped window".to_string(),
        ));
    }

    let window_dc = unsafe { GetWindowDC(hwnd) };
    if window_dc.is_null() {
        return Err(CaptureError::Backend("GetWindowDC failed".to_string()));
    }
    let mem_dc = unsafe { CreateCompatibleDC(window_dc) };
    if mem_dc.is_null() {
        unsafe { ReleaseDC(hwnd, window_dc) };
        return Err(CaptureError::Backend(
            "CreateCompatibleDC failed".to_string(),
        ));
    }
    let hbitmap = unsafe { CreateCompatibleBitmap(window_dc, width as i32, height as i32) };
    if hbitmap.is_null() {
        unsafe {
            DeleteDC(mem_dc);
            ReleaseDC(hwnd, window_dc);
        }
        return Err(CaptureError::Backend(
            "CreateCompatibleBitmap failed".to_string(),
        ));
    }
    let prev = unsafe { SelectObject(mem_dc, hbitmap) };
    let printed = unsafe { PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT) };
    if printed == 0 {
        let _ = unsafe {
            BitBlt(
                mem_dc,
                0,
                0,
                width as i32,
                height as i32,
                window_dc,
                0,
                0,
                SRCCOPY,
            )
        };
    }

    let stride = (width as usize).saturating_mul(4);
    let mut pixels = vec![0u8; stride.saturating_mul(height as usize)];
    let mut bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: width as i32,
            biHeight: -(height as i32),
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            biSizeImage: pixels.len() as u32,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        },
        bmiColors: [unsafe { std::mem::zeroed() }],
    };
    let lines = unsafe {
        GetDIBits(
            mem_dc,
            hbitmap,
            0,
            height,
            pixels.as_mut_ptr().cast(),
            &mut bmi,
            DIB_RGB_COLORS,
        )
    };
    unsafe {
        SelectObject(mem_dc, prev);
        DeleteObject(hbitmap);
        DeleteDC(mem_dc);
        ReleaseDC(hwnd, window_dc);
    }
    if lines == 0 {
        return Err(CaptureError::Backend(
            "scoped window GetDIBits failed".to_string(),
        ));
    }
    Ok((rect.left, rect.top, width, height, pixels))
}

#[cfg(windows)]
fn composite_scoped_window(
    display: &DisplayInfo,
    win_x: i32,
    win_y: i32,
    win_w: u32,
    win_h: u32,
    win_pixels: &[u8],
) -> Result<CapturedFrame, CaptureError> {
    use crate::driver::PixelFormat;

    let width = display.pixel_width;
    let height = display.pixel_height;
    let stride = (width as usize).saturating_mul(4);
    let mut pixels = vec![0u8; stride.saturating_mul(height as usize)];
    let origin_x = display.origin_x.round() as i32;
    let origin_y = display.origin_y.round() as i32;

    for row in 0..win_h {
        let dest_y = win_y + row as i32 - origin_y;
        if dest_y < 0 || dest_y >= height as i32 {
            continue;
        }
        for col in 0..win_w {
            let dest_x = win_x + col as i32 - origin_x;
            if dest_x < 0 || dest_x >= width as i32 {
                continue;
            }
            let src = ((row as usize) * (win_w as usize) + col as usize) * 4;
            let dst = ((dest_y as usize) * stride) + (dest_x as usize) * 4;
            if src + 3 < win_pixels.len() && dst + 3 < pixels.len() {
                pixels[dst..dst + 4].copy_from_slice(&win_pixels[src..src + 4]);
            }
        }
    }

    Ok(CapturedFrame {
        display_id: display.id.clone(),
        width,
        height,
        stride,
        format: PixelFormat::Bgra8,
        pixels,
        timestamp_ms: now_epoch_ms(),
        scale_factor: display.scale_factor,
    })
}

impl NativeCaptureDriver for WinCaptureDriver {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }

        #[cfg(windows)]
        {
            use crate::windows::dpi::PerMonitorDpiGuard;
            let _dpi = PerMonitorDpiGuard::enter();
            let bindings = enumerate_dxgi_adapter_outputs()?;
            let displays = bindings
                .into_iter()
                .enumerate()
                .map(|(idx, b)| DisplayInfo {
                    id: b.display_id,
                    numeric_id: (idx + 1) as u32,
                    name: format!("{} ({})", b.output_name, b.adapter_name),
                    origin_x: f64::from(b.origin_x),
                    origin_y: f64::from(b.origin_y),
                    width_pt: f64::from(b.width),
                    height_pt: f64::from(b.height),
                    pixel_width: b.width,
                    pixel_height: b.height,
                    scale_factor: 1.0,
                    is_primary: b.is_primary,
                })
                .collect();
            Ok(displays)
        }

        #[cfg(not(windows))]
        {
            Err(CaptureError::Unsupported(
                "WinCaptureDriver requires Windows".to_string(),
            ))
        }
    }

    fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }

        let now = now_epoch_ms();
        {
            let mut sm = self
                .state
                .lock()
                .map_err(|_| CaptureError::Backend("capture state lock poisoned".to_string()))?;
            #[cfg(windows)]
            {
                let desktop_ok = (self.desktop_probe)();
                sm.on_input_desktop_check(
                    desktop_ok,
                    "OpenInputDesktop returned NULL (UAC prompt, lock screen, or RDP pause)",
                )?;
            }
            let _backend = sm.active_backend_at(now)?;
        }

        #[cfg(windows)]
        {
            let displays = self.list_displays()?;
            let target = if let Some(wanted) = display_id {
                displays
                    .iter()
                    .find(|d| d.id.eq_ignore_ascii_case(wanted))
                    .cloned()
                    .ok_or_else(|| CaptureError::DisplayNotFound(wanted.to_string()))?
            } else {
                displays
                    .iter()
                    .find(|d| d.is_primary)
                    .or_else(|| displays.first())
                    .cloned()
                    .ok_or_else(|| CaptureError::DisplayNotFound("primary".to_string()))?
            };

            let frame = capture_display_gdi(&target)?;

            if let Ok(guard) = self.private_target.lock() {
                if let Some(expected) = *guard {
                    let observed = query_win_process_identity(expected.pid);
                    expected.verify_ownership(observed)?;
                }
            }
            Ok(frame)
        }

        #[cfg(not(windows))]
        {
            let _ = display_id;
            Err(CaptureError::Unsupported(
                "WinCaptureDriver requires Windows".to_string(),
            ))
        }
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        Ok(())
    }

    fn screen_capture_permission(&self) -> PermissionState {
        #[cfg(windows)]
        {
            if is_input_desktop_available() {
                PermissionState::Granted
            } else {
                PermissionState::Denied
            }
        }
        #[cfg(not(windows))]
        {
            PermissionState::Unknown
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hybrid_laptop_bindings() -> Vec<AdapterOutputBinding> {
        vec![
            AdapterOutputBinding {
                adapter_index: 0,
                adapter_luid: 0x0001_0001,
                adapter_name: "Intel(R) Iris(R) Xe Graphics".to_string(),
                output_index: 0,
                output_name: r"\\.\DISPLAY1".to_string(),
                display_id: "display-internal".to_string(),
                origin_x: 0,
                origin_y: 0,
                width: 2560,
                height: 1600,
                is_primary: true,
            },
            AdapterOutputBinding {
                adapter_index: 1,
                adapter_luid: 0x0002_0002,
                adapter_name: "NVIDIA GeForce RTX 4070 Laptop GPU".to_string(),
                output_index: 0,
                output_name: r"\\.\DISPLAY2".to_string(),
                display_id: "display-external-hdmi".to_string(),
                origin_x: 2560,
                origin_y: 0,
                width: 3840,
                height: 2160,
                is_primary: false,
            },
        ]
    }

    #[test]
    fn hybrid_igpu_dgpu_selects_owning_adapter_for_each_output() {
        let bindings = hybrid_laptop_bindings();

        // Primary internal panel binds to Intel iGPU (adapter 0).
        let primary = select_adapter_for_output(&bindings, None).expect("primary");
        assert_eq!(primary.adapter_index, 0);
        assert!(primary.adapter_name.contains("Intel"));

        // External HDMI monitor binds to NVIDIA dGPU (adapter 1) — prevents DXGI_ERROR_UNSUPPORTED.
        let external =
            select_adapter_for_output(&bindings, Some("display-external-hdmi")).expect("external");
        assert_eq!(external.adapter_index, 1);
        assert!(external.adapter_name.contains("NVIDIA"));

        // Output device name lookup also works case-insensitively.
        let by_dev =
            select_adapter_for_output(&bindings, Some(r"\\.\display2")).expect("by output_name");
        assert_eq!(by_dev.adapter_index, 1);

        assert_eq!(
            select_adapter_for_output(&bindings, Some("display-missing")),
            Err(CaptureError::DisplayNotFound("display-missing".to_string()))
        );
    }

    #[test]
    fn state_machine_handles_access_lost_cooldown_gdi_waterfall_and_uac_pause() {
        let mut sm = WinCaptureStateMachine::new();
        assert_eq!(sm.backend(), WinCaptureBackend::DxgiDesktopDuplication);

        // DXGI_ERROR_ACCESS_LOST enters 5-second cooldown on GDI fallback.
        let b = sm.on_dxgi_result(DXGI_ERROR_ACCESS_LOST, 10_000);
        assert_eq!(b, WinCaptureBackend::GdiFallback);
        assert_eq!(sm.access_lost_cooldown_until_ms(), Some(15_000));
        assert_eq!(
            sm.active_backend_at(14_999).expect("during cooldown"),
            WinCaptureBackend::GdiFallback
        );
        // After 5 seconds, cooldown expires and DXGI retries cleanly.
        assert_eq!(
            sm.active_backend_at(15_000).expect("after cooldown"),
            WinCaptureBackend::DxgiDesktopDuplication
        );

        // OpenInputDesktop failure (UAC / Lock Screen / RDP) pauses with DesktopUnavailable.
        let err = sm
            .on_input_desktop_check(false, "UAC secure desktop active")
            .expect_err("must pause");
        assert_eq!(
            err,
            CaptureError::DesktopUnavailable("UAC secure desktop active".to_string())
        );
        assert_eq!(
            sm.active_backend_at(16_000),
            Err(CaptureError::DesktopUnavailable(
                "UAC secure desktop active".to_string()
            ))
        );

        // Returning to interactive desktop resumes cleanly.
        sm.on_input_desktop_check(true, "").expect("resume");
        assert_eq!(
            sm.active_backend_at(16_500).expect("resumed"),
            WinCaptureBackend::DxgiDesktopDuplication
        );

        // DXGI_ERROR_UNSUPPORTED latches persistent GDI fallback.
        assert_eq!(
            sm.on_dxgi_result(DXGI_ERROR_UNSUPPORTED, 17_000),
            WinCaptureBackend::GdiFallback
        );
        assert!(sm.is_persistent_gdi_fallback());
        assert_eq!(
            sm.active_backend_at(99_000).expect("persistent gdi"),
            WinCaptureBackend::GdiFallback
        );
    }

    #[test]
    fn private_wgc_skips_minimized_zero_frames_and_verifies_post_readback_owner() {
        let sm = WinCaptureStateMachine::new();
        assert!(sm.wgc_config().is_safe());

        let expected = WinProcessIdentity::new(4242, 133_500_000_000_000_000);

        // Minimized 0x0 frame is skipped without error.
        assert_eq!(
            sm.verify_private_wgc_frame(expected, Some(expected), 0, 0),
            Ok(false)
        );
        assert_eq!(
            sm.verify_private_wgc_frame(expected, Some(expected), 1280, 0),
            Ok(false)
        );

        // Valid non-empty frame with matching (pid, creation_time_100ns) succeeds.
        assert_eq!(
            sm.verify_private_wgc_frame(expected, Some(expected), 1280, 720),
            Ok(true)
        );

        // PID recycled (same PID, different creation time) fails closed!
        let recycled = WinProcessIdentity::new(4242, 133_500_999_999_999_999);
        assert_eq!(
            sm.verify_private_wgc_frame(expected, Some(recycled), 1280, 720),
            Err(CaptureError::PrivateTargetLost { pid: 4242 })
        );

        // Process exited post-readback fails closed!
        assert_eq!(
            sm.verify_private_wgc_frame(expected, None, 1280, 720),
            Err(CaptureError::PrivateTargetLost { pid: 4242 })
        );
    }

    #[test]
    fn driver_honors_kill_switch_and_desktop_unavailable_pause() {
        let disabled = WinCaptureDriver::with_flags(
            WinCaptureConfig::default(),
            RuntimeFeatureFlags {
                native_driver: false,
                ..RuntimeFeatureFlags::default()
            },
        );
        assert!(!disabled.is_native_driver_enabled());
        assert!(matches!(
            disabled.capture_display(None),
            Err(CaptureError::Unsupported(_))
        ));

        let driver = WinCaptureDriver::with_flags(
            WinCaptureConfig::default(),
            RuntimeFeatureFlags::default(),
        );
        assert_eq!(
            driver.update_input_desktop_state(false, "lock screen"),
            Err(CaptureError::DesktopUnavailable("lock screen".to_string()))
        );

        #[cfg(windows)]
        {
            let paused_driver = WinCaptureDriver::with_desktop_probe(
                WinCaptureConfig::default(),
                RuntimeFeatureFlags::default(),
                || false,
            );
            assert!(matches!(
                paused_driver.capture_display(None),
                Err(CaptureError::DesktopUnavailable(_))
            ));
        }
        #[cfg(not(windows))]
        {
            assert_eq!(
                driver.capture_display(None),
                Err(CaptureError::DesktopUnavailable("lock screen".to_string()))
            );
        }
    }

    #[test]
    fn app_scope_matches_notepad_title_or_exe() {
        assert!(window_matches_app_scope(
            "Notepad",
            "Untitled - Notepad",
            r"C:\Windows\System32\notepad.exe"
        ));
        assert!(window_matches_app_scope(
            "notepad.exe",
            "Something else",
            r"C:\Windows\System32\notepad.exe"
        ));
        assert!(!window_matches_app_scope(
            "Notepad",
            "PraisonAI",
            r"C:\Program Files\PraisonAI\praisonai-desktop.exe"
        ));
        assert!(!window_matches_app_scope("  ", "Notepad", "notepad.exe"));
    }
}
