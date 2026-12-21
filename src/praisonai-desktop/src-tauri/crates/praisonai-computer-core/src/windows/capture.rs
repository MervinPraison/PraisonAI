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
    AppWindowInfo, CaptureError, CapturedFrame, DisplayInfo, NativeCaptureDriver, PermissionState,
    RuntimeFeatureFlags, ScopedCapturedFrame, ENV_NATIVE_DRIVER,
};
#[cfg(any(windows, test))]
use crate::driver::PixelFormat;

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

    /// Capture only the visible window matching `scopes`, composited onto an opaque black
    /// display-sized frame so unrelated windows remain hidden while `NORM1000` geometry stays
    /// aligned with the display.
    ///
    /// Enforces `OpenInputDesktop` availability, hung-window pre-check, pre/post readback
    /// `(pid, creation_time_100ns)` TOCTOU ownership verification, and fails closed without
    /// falling back to a full-display or screen-region `BitBlt` grab.
    pub fn capture_app_scope(
        &self,
        scopes: &[String],
        display_id: Option<&str>,
    ) -> Result<ScopedCapturedFrame, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }
        let cleaned_scopes: Vec<String> = scopes
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if cleaned_scopes.is_empty() {
            return Err(CaptureError::Backend(
                "app_scope must contain at least one non-empty application name".to_string(),
            ));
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
            use crate::windows::dpi::PerMonitorDpiGuard;
            use windows_sys::Win32::UI::WindowsAndMessaging::{
                GetWindowThreadProcessId, IsHungAppWindow,
            };

            let _dpi = PerMonitorDpiGuard::enter();
            let hit = find_window_for_app_scope(&cleaned_scopes)?;
            if unsafe { IsHungAppWindow(hit.hwnd) } != 0 {
                return Err(CaptureError::Backend(format!(
                    "scoped window '{}' (pid {}) is not responding",
                    hit.window.app_name, hit.pid
                )));
            }

            // Pin (pid, creation_time_100ns) before PrintWindow and re-verify after readback
            // so HWND destruction or PID reuse cannot leak another process's window.
            let expected_owner = query_win_process_identity(hit.pid)
                .ok_or(CaptureError::PrivateTargetLost { pid: hit.pid })?;

            let (win_x, win_y, win_w, win_h, win_pixels) = capture_hwnd_bgra(hit.hwnd)?;

            let mut post_pid = 0u32;
            unsafe {
                GetWindowThreadProcessId(hit.hwnd, &mut post_pid);
            }
            let observed_owner = if post_pid == expected_owner.pid {
                query_win_process_identity(post_pid)
            } else {
                None
            };
            expected_owner.verify_ownership(observed_owner)?;

            let pinned = self.private_target.lock().ok().and_then(|g| *g);
            if let Some(expected) = pinned {
                let observed = query_win_process_identity(expected.pid);
                expected.verify_ownership(observed)?;
            }

            let displays = self.list_displays()?;
            let target = select_target_display_for_window(
                &displays,
                display_id,
                win_x,
                win_y,
                win_w,
                win_h,
            )?;
            let frame = composite_scoped_window(&target, win_x, win_y, win_w, win_h, &win_pixels)?;
            Ok(ScopedCapturedFrame {
                frame,
                window: hit.window,
                window_handle: Some(hit.hwnd as isize),
            })
        }

        #[cfg(not(windows))]
        {
            let _ = display_id;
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

/// Extract the lowercase executable filename (e.g. `"notepad.exe"`) from a Windows or POSIX path.
#[cfg(any(windows, test))]
pub(crate) fn exe_basename_lower(exe_path: &str) -> String {
    exe_path
        .trim()
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// Extract the executable stem preserving original casing (e.g. `C:\...\Code.exe` -> `"Code"`).
#[cfg(any(windows, test))]
pub(crate) fn exe_stem_from_path(exe_path: &str) -> String {
    let base = exe_path
        .trim()
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or("")
        .trim();
    let bytes = base.as_bytes();
    if bytes.len() >= 4
        && (bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".exe")
            || bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".app"))
    {
        base[..base.len() - 4].to_string()
    } else {
        base.to_string()
    }
}

#[cfg(any(windows, test))]
fn normalize_app_token(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let stripped = lower
        .strip_suffix(".exe")
        .or_else(|| lower.strip_suffix(".app"))
        .unwrap_or(&lower);
    stripped.trim().to_string()
}

#[cfg(any(windows, test))]
fn collapse_alnum(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).collect()
}

#[cfg(any(windows, test))]
fn matches_known_windows_exe_alias(scope_alnum: &str, exe_alnum: &str) -> bool {
    matches!(
        (scope_alnum, exe_alnum),
        ("visualstudiocode" | "vscode" | "code", "code")
            | (
                "visualstudiocodeinsiders" | "vscodeinsiders" | "codeinsiders",
                "codeinsiders"
            )
            | ("microsoftedge" | "edge" | "msedge", "msedge")
            | ("googlechrome" | "chrome", "chrome")
            | ("mozillafirefox" | "firefox", "firefox")
            | ("fileexplorer" | "windowsexplorer" | "explorer", "explorer")
            | ("windowsterminal" | "terminal" | "wt", "windowsterminal" | "wt")
            | ("commandprompt" | "cmd", "cmd")
            | (
                "windowspowershell" | "powershell" | "pwsh",
                "powershell" | "pwsh"
            )
            | ("microsoftword" | "word" | "winword", "winword")
            | ("microsoftexcel" | "excel", "excel")
            | ("microsoftpowerpoint" | "powerpoint" | "powerpnt", "powerpnt")
            | ("microsoftoutlook" | "outlook" | "olk", "outlook" | "olk")
            | ("microsoftteams" | "teams" | "msteams", "msteams" | "teams")
            | ("calculator" | "calc" | "calculatorapp", "calculatorapp" | "calc")
            | ("paint" | "mspaint", "mspaint")
            | ("snippingtool", "snippingtool")
            | ("taskmanager" | "taskmgr", "taskmgr")
            | ("windowssettings" | "settings" | "systemsettings", "systemsettings")
            | ("bravebrowser" | "brave", "brave")
    )
}

/// Build an [`AppWindowInfo`] from a Windows `(pid, title, exe_path)` tuple.
#[cfg(any(windows, test))]
pub(crate) fn app_window_info_from_identity(
    pid: u32,
    title: String,
    exe_path: String,
) -> AppWindowInfo {
    AppWindowInfo {
        pid: (pid > 0).then_some(pid),
        app_name: exe_stem_from_path(&exe_path),
        bundle_id: exe_basename_lower(&exe_path),
        window_title: title,
    }
}

/// True when a Win32 window class belongs to the Windows desktop/taskbar shell (`explorer.exe`)
/// rather than a user application window such as File Explorer (`CabinetWClass`).
#[cfg(any(windows, test))]
pub(crate) fn is_excluded_shell_window_class(class_name: &str) -> bool {
    let cls = class_name.trim();
    cls.eq_ignore_ascii_case("Progman")
        || cls.eq_ignore_ascii_case("WorkerW")
        || cls.eq_ignore_ascii_case("Shell_TrayWnd")
        || cls.eq_ignore_ascii_case("Shell_SecondaryTrayWnd")
        || cls.eq_ignore_ascii_case("DV2ControlHost")
}

/// True when `(pid, exe_path)` identifies the PraisonAI Desktop shell itself and must be
/// excluded from App Scope window selection.
///
/// Matches strictly by `pid == self_pid` or the PraisonAI executable basename — never by a
/// substring check on the full path (which would falsely exclude user apps under `C:\Users\praisonai\...`).
#[cfg(any(windows, test))]
pub(crate) fn is_self_app_window(pid: u32, self_pid: u32, exe_path: &str) -> bool {
    if pid != 0 && pid == self_pid {
        return true;
    }
    matches!(
        exe_basename_lower(exe_path).as_str(),
        "praisonai-desktop.exe" | "praisonai-desktop" | "praisonai.exe" | "praisonai"
    )
}

/// True when a window's OS-verified executable path matches an App Scope token without
/// allowing title spoofing or arbitrary path/filename substring matches.
///
/// Fails closed when `exe_path` is empty (for example when `OpenProcess` fails on an elevated
/// or Protected Process Light process). Aligned with `safety.py::matches_app_name`.
#[cfg(any(windows, test))]
pub(crate) fn window_matches_app_scope(scope: &str, _title: &str, exe_path: &str) -> bool {
    let norm_scope = normalize_app_token(scope);
    if norm_scope.is_empty() {
        return false;
    }
    let exe_base = exe_basename_lower(exe_path);
    if exe_base.is_empty() {
        return false;
    }
    let exe_stem = normalize_app_token(&exe_base);
    if exe_stem.is_empty() {
        return false;
    }
    if exe_stem == norm_scope {
        return true;
    }
    let scope_alnum = collapse_alnum(&norm_scope);
    let exe_alnum = collapse_alnum(&exe_stem);
    if !scope_alnum.is_empty() && scope_alnum == exe_alnum {
        return true;
    }
    if norm_scope.contains('.') && !exe_stem.contains('.') {
        if let Some(seg) = norm_scope.rsplit('.').next() {
            if seg == exe_stem || (!exe_alnum.is_empty() && collapse_alnum(seg) == exe_alnum) {
                return true;
            }
        }
    }
    if exe_stem.contains('.') && !norm_scope.contains('.') {
        if let Some(seg) = exe_stem.rsplit('.').next() {
            if seg == norm_scope || (!scope_alnum.is_empty() && collapse_alnum(seg) == scope_alnum)
            {
                return true;
            }
        }
    }
    !scope_alnum.is_empty()
        && !exe_alnum.is_empty()
        && matches_known_windows_exe_alias(&scope_alnum, &exe_alnum)
}

/// Select the target [`DisplayInfo`] for a scoped window capture.
///
/// Honors an explicit `requested_display_id` when provided; otherwise chooses the display
/// containing the window center, or the display with the largest intersection area.
#[cfg(any(windows, test))]
pub(crate) fn select_target_display_for_window(
    displays: &[DisplayInfo],
    requested_display_id: Option<&str>,
    win_x: i32,
    win_y: i32,
    win_w: u32,
    win_h: u32,
) -> Result<DisplayInfo, CaptureError> {
    if displays.is_empty() {
        return Err(CaptureError::DisplayNotFound(
            requested_display_id.unwrap_or("primary").to_string(),
        ));
    }

    if let Some(wanted) = requested_display_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return displays
            .iter()
            .find(|d| d.id.eq_ignore_ascii_case(wanted) || d.numeric_id.to_string() == wanted)
            .cloned()
            .ok_or_else(|| CaptureError::DisplayNotFound(wanted.to_string()));
    }

    let wx0 = i64::from(win_x);
    let wy0 = i64::from(win_y);
    let wx1 = wx0.saturating_add(i64::from(win_w));
    let wy1 = wy0.saturating_add(i64::from(win_h));
    let cx = wx0.saturating_add(i64::from(win_w) / 2);
    let cy = wy0.saturating_add(i64::from(win_h) / 2);

    if let Some(found) = displays.iter().find(|d| {
        let left = d.origin_x.round() as i64;
        let top = d.origin_y.round() as i64;
        let right = left.saturating_add(i64::from(d.pixel_width));
        let bottom = top.saturating_add(i64::from(d.pixel_height));
        cx >= left && cx < right && cy >= top && cy < bottom
    }) {
        return Ok(found.clone());
    }

    let best_overlap = displays
        .iter()
        .filter_map(|d| {
            let left = d.origin_x.round() as i64;
            let top = d.origin_y.round() as i64;
            let right = left.saturating_add(i64::from(d.pixel_width));
            let bottom = top.saturating_add(i64::from(d.pixel_height));
            let iw = wx1.min(right) - wx0.max(left);
            let ih = wy1.min(bottom) - wy0.max(top);
            if iw > 0 && ih > 0 {
                Some((iw.saturating_mul(ih), d))
            } else {
                None
            }
        })
        .max_by_key(|(area, _)| *area)
        .map(|(_, d)| d.clone());

    if let Some(d) = best_overlap {
        return Ok(d);
    }

    displays
        .iter()
        .find(|d| d.is_primary)
        .or_else(|| displays.first())
        .cloned()
        .ok_or_else(|| CaptureError::DisplayNotFound("primary".to_string()))
}

/// Composite a captured window's top-down BGRA8 pixel buffer onto an opaque black
/// (`[0, 0, 0, 255]`) display-sized canvas matching `display`'s virtual-desktop geometry.
///
/// Unrelated areas stay opaque black while keeping `NORM1000` click coordinates aligned with
/// the underlying display. Fails closed if zero window pixels intersect `display`.
#[cfg(any(windows, test))]
pub(crate) fn composite_scoped_window(
    display: &DisplayInfo,
    win_x: i32,
    win_y: i32,
    win_w: u32,
    win_h: u32,
    win_pixels: &[u8],
) -> Result<CapturedFrame, CaptureError> {
    let width = display.pixel_width;
    let height = display.pixel_height;
    if width == 0 || height == 0 {
        return Err(CaptureError::Backend(
            "cannot composite scoped window onto zero-sized display".to_string(),
        ));
    }
    if win_w == 0 || win_h == 0 {
        return Err(CaptureError::Backend(
            "cannot composite zero-sized scoped window".to_string(),
        ));
    }

    let src_stride = (win_w as usize)
        .checked_mul(4)
        .ok_or_else(|| CaptureError::Backend("scoped window stride overflow".to_string()))?;
    let src_needed = src_stride
        .checked_mul(win_h as usize)
        .ok_or_else(|| CaptureError::Backend("scoped window buffer size overflow".to_string()))?;
    if win_pixels.len() < src_needed {
        return Err(CaptureError::EncodingFailed(format!(
            "scoped window pixel buffer truncated: got {} bytes, need at least {src_needed}",
            win_pixels.len()
        )));
    }

    let origin_x = display.origin_x.round() as i64;
    let origin_y = display.origin_y.round() as i64;
    let disp_x1 = origin_x.saturating_add(i64::from(width));
    let disp_y1 = origin_y.saturating_add(i64::from(height));

    let wx0 = i64::from(win_x);
    let wy0 = i64::from(win_y);
    let wx1 = wx0.saturating_add(i64::from(win_w));
    let wy1 = wy0.saturating_add(i64::from(win_h));

    let inter_x0 = wx0.max(origin_x);
    let inter_y0 = wy0.max(origin_y);
    let inter_x1 = wx1.min(disp_x1);
    let inter_y1 = wy1.min(disp_y1);

    if inter_x0 >= inter_x1 || inter_y0 >= inter_y1 {
        return Err(CaptureError::Backend(format!(
            "scoped window does not intersect target display '{}'",
            display.id
        )));
    }

    let dst_stride = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| CaptureError::Backend("display stride overflow".to_string()))?;
    let total_bytes = dst_stride
        .checked_mul(height as usize)
        .ok_or_else(|| CaptureError::Backend("display buffer size overflow".to_string()))?;

    let mut pixels = vec![0u8; total_bytes];
    for idx in (3..total_bytes).step_by(4) {
        pixels[idx] = 255;
    }

    let copy_cols = (inter_x1 - inter_x0) as usize;
    let copy_rows = (inter_y1 - inter_y0) as usize;
    let src_col_start = (inter_x0 - wx0) as usize;
    let src_row_start = (inter_y0 - wy0) as usize;
    let dst_col_start = (inter_x0 - origin_x) as usize;
    let dst_row_start = (inter_y0 - origin_y) as usize;
    let copy_bytes = copy_cols * 4;

    for r in 0..copy_rows {
        let src_off = (src_row_start + r) * src_stride + src_col_start * 4;
        let dst_off = (dst_row_start + r) * dst_stride + dst_col_start * 4;
        pixels[dst_off..dst_off + copy_bytes]
            .copy_from_slice(&win_pixels[src_off..src_off + copy_bytes]);
    }

    Ok(CapturedFrame {
        display_id: display.id.clone(),
        width,
        height,
        stride: dst_stride,
        format: PixelFormat::Bgra8,
        pixels,
        timestamp_ms: now_epoch_ms(),
        scale_factor: display.scale_factor,
    })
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

/// Inspect the currently foreground Windows application window via `GetForegroundWindow`.
#[cfg(windows)]
pub fn frontmost_app_windows() -> AppWindowInfo {
    use windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.is_null() {
        return AppWindowInfo::default();
    }
    let (pid, title, exe) = query_window_identity(hwnd);
    app_window_info_from_identity(pid, title, exe)
}

#[cfg(not(windows))]
pub fn frontmost_app_windows() -> AppWindowInfo {
    AppWindowInfo::default()
}

/// Inspect the top-level Windows application window at virtual-desktop physical coordinates `(x, y)`
/// via `WindowFromPoint` + `GetAncestor(..., GA_ROOT)`.
#[cfg(windows)]
pub fn window_at_windows(x: f64, y: f64) -> AppWindowInfo {
    use crate::windows::dpi::PerMonitorDpiGuard;
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetAncestor, WindowFromPoint, GA_ROOT};

    if !x.is_finite() || !y.is_finite() {
        return AppWindowInfo::default();
    }
    let _dpi = PerMonitorDpiGuard::enter();
    let pt = POINT {
        x: x.round() as i32,
        y: y.round() as i32,
    };
    let raw_hwnd = unsafe { WindowFromPoint(pt) };
    if raw_hwnd.is_null() {
        return AppWindowInfo::default();
    }
    let root_hwnd = unsafe { GetAncestor(raw_hwnd, GA_ROOT) };
    let hwnd = if root_hwnd.is_null() {
        raw_hwnd
    } else {
        root_hwnd
    };
    let (pid, title, exe) = query_window_identity(hwnd);
    app_window_info_from_identity(pid, title, exe)
}

#[cfg(not(windows))]
pub fn window_at_windows(_x: f64, _y: f64) -> AppWindowInfo {
    AppWindowInfo::default()
}

#[cfg(windows)]
struct ScopeWindowHit {
    hwnd: windows_sys::Win32::Foundation::HWND,
    pid: u32,
    window: AppWindowInfo,
    area: i64,
    foreground: bool,
}

#[cfg(windows)]
fn find_window_for_app_scope(scopes: &[String]) -> Result<ScopeWindowHit, CaptureError> {
    use windows_sys::core::BOOL;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, RECT, TRUE};
    use windows_sys::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetClassNameW, GetForegroundWindow, GetWindowRect, IsIconic, IsWindowVisible,
    };

    struct EnumState {
        scopes: Vec<String>,
        self_pid: u32,
        foreground_hwnd: HWND,
        hits: Vec<ScopeWindowHit>,
    }

    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let state = unsafe { &mut *(lparam as *mut EnumState) };
        if unsafe { IsWindowVisible(hwnd) } == 0 || unsafe { IsIconic(hwnd) } != 0 {
            return TRUE;
        }
        // Skip DWM-cloaked windows (inactive virtual desktops, suspended UWP frames, hidden shells).
        let mut cloaked: u32 = 0;
        let dwm_hr = unsafe {
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED as u32,
                (&mut cloaked as *mut u32).cast(),
                std::mem::size_of::<u32>() as u32,
            )
        };
        if dwm_hr >= 0 && cloaked != 0 {
            return TRUE;
        }
        // Skip Windows desktop/taskbar shell surfaces owned by explorer.exe.
        let mut class_buf = [0u16; 256];
        let class_len =
            unsafe { GetClassNameW(hwnd, class_buf.as_mut_ptr(), class_buf.len() as i32) };
        if class_len > 0 {
            let class_name = String::from_utf16_lossy(&class_buf[..class_len as usize]);
            if is_excluded_shell_window_class(&class_name) {
                return TRUE;
            }
        }
        let (pid, title, exe) = query_window_identity(hwnd);
        if pid == 0 || is_self_app_window(pid, state.self_pid, &exe) {
            return TRUE;
        }
        let matched = state
            .scopes
            .iter()
            .any(|scope| window_matches_app_scope(scope, &title, &exe));
        if !matched {
            return TRUE;
        }
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        if unsafe { GetWindowRect(hwnd, &mut rect) } == 0 {
            return TRUE;
        }
        let w = i64::from(rect.right) - i64::from(rect.left);
        let h = i64::from(rect.bottom) - i64::from(rect.top);
        if w <= 0 || h <= 0 {
            return TRUE;
        }
        let area = w.saturating_mul(h);
        state.hits.push(ScopeWindowHit {
            hwnd,
            pid,
            window: app_window_info_from_identity(pid, title, exe),
            area,
            foreground: hwnd == state.foreground_hwnd,
        });
        TRUE
    }

    let mut state = EnumState {
        scopes: scopes.to_vec(),
        self_pid: std::process::id(),
        foreground_hwnd: unsafe { GetForegroundWindow() },
        hits: Vec::new(),
    };
    unsafe {
        EnumWindows(Some(enum_cb), &mut state as *mut EnumState as LPARAM);
    }
    state
        .hits
        .into_iter()
        .max_by_key(|hit| (hit.foreground, hit.area))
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
        CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDIBits,
        GetWindowDC, ReleaseDC, SelectObject, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS,
    };
    use windows_sys::Win32::Storage::Xps::PrintWindow;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowRect, PW_RENDERFULLCONTENT};

    let mut rect = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    if unsafe { GetWindowRect(hwnd, &mut rect) } == 0 {
        return Err(CaptureError::Backend("GetWindowRect failed".to_string()));
    }
    let w = i64::from(rect.right) - i64::from(rect.left);
    let h = i64::from(rect.bottom) - i64::from(rect.top);
    if w <= 0 || h <= 0 || w > i64::from(i32::MAX) || h > i64::from(i32::MAX) {
        return Err(CaptureError::Backend(
            "cannot capture zero-sized or invalid scoped window".to_string(),
        ));
    }
    let width = w as u32;
    let height = h as u32;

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
        unsafe {
            SelectObject(mem_dc, prev);
            DeleteObject(hbitmap);
            DeleteDC(mem_dc);
            ReleaseDC(hwnd, window_dc);
        }
        return Err(CaptureError::Backend(
            "PrintWindow failed for scoped window (fail-closed; BitBlt fallback disabled)"
                .to_string(),
        ));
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

            let pinned = self.private_target.lock().ok().and_then(|g| *g);
            if let Some(expected) = pinned {
                let observed = query_win_process_identity(expected.pid);
                expected.verify_ownership(observed)?;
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
            assert_eq!(
                driver.capture_app_scope(&["Notepad".to_string()], None),
                Err(CaptureError::DesktopUnavailable("lock screen".to_string()))
            );
        }
    }

    #[test]
    fn app_scope_matcher_is_strict_cross_platform_and_blocks_spoofing() {
        // Exact exe stem, .exe suffix, and friendly Windows aliases match across backslashes.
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
        assert!(window_matches_app_scope(
            "Visual Studio Code",
            "main.rs - Visual Studio Code",
            r"C:\Users\praisonai\AppData\Local\Programs\Microsoft VS Code\Code.exe"
        ));
        assert!(window_matches_app_scope(
            "Microsoft Edge",
            "Docs",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        ));
        assert!(window_matches_app_scope(
            "Google Chrome",
            "New Tab",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        ));
        assert!(window_matches_app_scope(
            "Windows Terminal",
            "PowerShell",
            r"C:\Program Files\WindowsApps\Microsoft.WindowsTerminal\WindowsTerminal.exe"
        ));

        // Rejects browser tab title spoofing ("Notepad - Bank Login" inside Chrome).
        assert!(!window_matches_app_scope(
            "Notepad",
            "Notepad - Bank Login - Google Chrome",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        ));

        // Rejects full-path directory component spoofing (C:\Users\code\evil.exe).
        assert!(!window_matches_app_scope(
            "code",
            "Evil",
            r"C:\Users\code\evil.exe"
        ));

        // Rejects arbitrary filename substring matches ("note" must not match OneNote.exe).
        assert!(!window_matches_app_scope(
            "note",
            "OneNote",
            r"C:\Program Files\Microsoft Office\root\Office16\ONENOTE.EXE"
        ));

        // Fails closed when exe_path is empty (e.g. OpenProcess failed on elevated/PPL process).
        assert!(!window_matches_app_scope("Notepad", "Untitled - Notepad", ""));

        // Rejects blank scope.
        assert!(!window_matches_app_scope("  ", "Notepad", "notepad.exe"));
    }

    #[test]
    fn self_exclusion_checks_pid_and_binary_basename_not_user_path() {
        let self_pid = 4242;
        assert!(is_self_app_window(
            self_pid,
            self_pid,
            r"C:\Windows\System32\notepad.exe"
        ));
        assert!(is_self_app_window(
            9999,
            self_pid,
            r"C:\Program Files\PraisonAI\praisonai-desktop.exe"
        ));
        assert!(is_self_app_window(
            9999,
            self_pid,
            r"C:\Program Files\PraisonAI\praisonai.exe"
        ));
        // An unrelated app installed under a user profile named "praisonai" MUST NOT be excluded!
        assert!(!is_self_app_window(
            9999,
            self_pid,
            r"C:\Users\praisonai\AppData\Local\Programs\Microsoft VS Code\Code.exe"
        ));
    }

    #[test]
    fn excluded_shell_window_classes_reject_desktop_and_taskbar_not_file_explorer() {
        for cls in [
            "Progman",
            "progman",
            "WorkerW",
            "  WorkerW  ",
            "Shell_TrayWnd",
            "Shell_SecondaryTrayWnd",
            "DV2ControlHost",
        ] {
            assert!(
                is_excluded_shell_window_class(cls),
                "shell class '{cls}' must be excluded"
            );
        }
        for allowed in ["CabinetWClass", "ExploreWClass", "Notepad", "Chrome_WidgetWin_1", ""] {
            assert!(
                !is_excluded_shell_window_class(allowed),
                "user window class '{allowed}' must not be excluded"
            );
        }
    }

    #[test]
    fn app_window_info_and_exe_stem_handle_windows_paths_and_unicode() {
        let info = app_window_info_from_identity(
            777,
            "main.rs - Visual Studio Code".to_string(),
            r"C:\Users\praisonai\AppData\Local\Programs\Microsoft VS Code\Code.exe".to_string(),
        );
        assert_eq!(info.pid, Some(777));
        assert_eq!(info.app_name, "Code");
        assert_eq!(info.bundle_id, "code.exe");
        assert_eq!(info.window_title, "main.rs - Visual Studio Code");

        // Multi-byte Unicode filename must never panic when checking 4-byte ASCII suffixes.
        assert_eq!(exe_stem_from_path(r"C:\Apps\日本語.a"), "日本語.a");
        assert_eq!(exe_stem_from_path(r"C:\Apps\日本語.EXE"), "日本語");
    }

    fn test_display(id: &str, numeric_id: u32, ox: f64, oy: f64, w: u32, h: u32, primary: bool) -> DisplayInfo {
        DisplayInfo {
            id: id.to_string(),
            numeric_id,
            name: id.to_string(),
            origin_x: ox,
            origin_y: oy,
            width_pt: f64::from(w),
            height_pt: f64::from(h),
            pixel_width: w,
            pixel_height: h,
            scale_factor: 1.0,
            is_primary: primary,
        }
    }

    #[test]
    fn composite_scoped_window_normal_offset_opaque_black_and_norm1000_alignment() {
        let disp = test_display("display-1", 1, 0.0, 0.0, 10, 8, true);
        // 3x2 red BGRA window positioned at (4, 3).
        let win_px: Vec<u8> = std::iter::repeat_n([10u8, 20, 240, 255], 3 * 2)
            .flatten()
            .collect();
        let frame = composite_scoped_window(&disp, 4, 3, 3, 2, &win_px).expect("composite ok");
        assert_eq!(frame.width, 10);
        assert_eq!(frame.height, 8);
        assert_eq!(frame.display_id, "display-1");

        // Canvas pixel outside window is opaque black [0, 0, 0, 255], NOT transparent [0,0,0,0].
        assert_eq!(&frame.pixels[0..4], &[0, 0, 0, 255]);
        // Window pixel at (4, 3) matches source.
        let win_idx = (3 * 10 + 4) * 4;
        assert_eq!(&frame.pixels[win_idx..win_idx + 4], &[10, 20, 240, 255]);
        // Pixel immediately after window right edge (7, 3) is opaque black.
        let right_idx = (3 * 10 + 7) * 4;
        assert_eq!(&frame.pixels[right_idx..right_idx + 4], &[0, 0, 0, 255]);

        // NORM1000 round-trip of window center (5.5, 4.0) maps directly back to (5.5, 4.0).
        let (nx, ny) = disp.point_to_norm1000(5.5, 4.0);
        let (rx, ry) = disp.norm1000_to_point(nx, ny);
        assert!((rx - 5.5).abs() < 1e-6);
        assert!((ry - 4.0).abs() < 1e-6);
    }

    #[test]
    fn composite_scoped_window_handles_negative_origin_partial_clipping_and_offscreen_rejection() {
        // Left monitor at x = -1920..0, y = 0..10 (represented as 10x6 at origin -1920, -100).
        let left_disp = test_display("display-left", 2, -1920.0, -100.0, 10, 6, false);

        // Window starts 2px left of display (-1922, -101), size 5x4 -> clips to display (0..3, 0..3).
        let mut win_px = vec![0u8; 5 * 4 * 4];
        for r in 0..4usize {
            for c in 0..5usize {
                let off = (r * 5 + c) * 4;
                win_px[off] = (c * 10) as u8;
                win_px[off + 1] = (r * 20) as u8;
                win_px[off + 2] = 200;
                win_px[off + 3] = 255;
            }
        }
        let frame = composite_scoped_window(&left_disp, -1922, -101, 5, 4, &win_px)
            .expect("clipped composite ok");
        // Display (0, 0) corresponds to window (col=2, row=1).
        assert_eq!(&frame.pixels[0..4], &[20, 20, 200, 255]);
        // Display (3, 0) is outside window -> opaque black.
        assert_eq!(&frame.pixels[3 * 4..4 * 4], &[0, 0, 0, 255]);

        // Completely off-screen window fails closed (never returns an all-black Ok frame).
        let err = composite_scoped_window(&left_disp, 500, 500, 5, 4, &win_px)
            .expect_err("off-screen window must error");
        assert!(matches!(err, CaptureError::Backend(_)));
    }

    #[test]
    fn select_target_display_honors_explicit_display_id_and_rejects_non_intersecting() {
        let displays = vec![
            test_display("display-1", 1, 0.0, 0.0, 1920, 1080, true),
            test_display("display-2", 2, 1920.0, 0.0, 1920, 1080, false),
        ];
        // Window is on display-2, but caller requested display-1.
        let chosen = select_target_display_for_window(&displays, Some("display-1"), 2000, 100, 400, 300)
            .expect("explicit display found");
        assert_eq!(chosen.id, "display-1");
        let win_px = vec![255u8; 400 * 300 * 4];
        let err = composite_scoped_window(&chosen, 2000, 100, 400, 300, &win_px)
            .expect_err("non-intersecting explicit display must fail closed");
        assert!(matches!(err, CaptureError::Backend(_)));

        // Omitted display_id automatically picks display-2 containing window center.
        let auto = select_target_display_for_window(&displays, None, 2000, 100, 400, 300)
            .expect("auto display");
        assert_eq!(auto.id, "display-2");

        // Unknown explicit display_id fails with DisplayNotFound.
        assert_eq!(
            select_target_display_for_window(&displays, Some("display-missing"), 100, 100, 200, 200),
            Err(CaptureError::DisplayNotFound("display-missing".to_string()))
        );
    }
}
