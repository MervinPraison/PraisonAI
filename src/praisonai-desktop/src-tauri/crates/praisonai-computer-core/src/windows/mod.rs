//! Windows native Computer Use driver and Direct2D/layered overlay canvas (PR 2C.2).
//!
//! Modules:
//! - [`dpi`]: RAII Per-Monitor V2 DPI awareness guard + exact virtual-desktop pixel-center math.
//! - [`capture`]: Per-output `IDXGIAdapter` binding, DXGI → GDI fallback state machine,
//!   `OpenInputDesktop` UAC/Lock/RDP pause, and Private WGC owner verification.
//! - [`input`]: Tagged `SendInput` (`MOUSEEVENTF_VIRTUALDESK`), partial UTF-16 UIPI recovery,
//!   15 ms Win11 Notepad pacing, UIPI `TokenElevation` pre-check, extended scancodes, and UWP routing.
//! - [`uia`]: Dedicated MTA COM `CUIAutomation` descriptor, fail-closed `CachedIsPassword`
//!   classifier, and pre-JPEG password rectangle masking.
//! - [`hooks`]: `WH_KEYBOARD_LL`/`WH_MOUSE_LL` preemption monitor with `GetMessageW == -1`
//!   fail-safe, 5-second hook rotation, and CJK IME / Gamepad filters.
//! - [`canvas_d2d`]: Native layered click-through overlay canvas with `UpdateLayeredWindowIndirect`
//!   dirty bands, `GetWindowDisplayAffinity` verification, 1.5px 4-state border, and reduced motion.
//! - [`permissions`]: Windows microphone privacy consent AND-gate and WinMM capture-device check.

pub mod canvas_d2d;
pub mod capture;
pub mod dpi;
pub mod hooks;
pub mod input;
pub(crate) mod permissions;
pub mod uia;

pub use canvas_d2d::WinOverlayCanvas;
pub use capture::{
    app_window_info_from_identity, composite_scoped_window, exe_basename_lower, exe_stem_from_path,
    frontmost_app_windows, is_self_app_window, select_adapter_for_output,
    select_target_display_for_window, window_at_windows, window_matches_app_scope,
    AdapterOutputBinding, WinCaptureConfig, WinCaptureDriver, WinCaptureStateMachine,
    WinPrivateWgcConfig, WinProcessIdentity,
};
pub use dpi::{virtual_desk_normalized_coord, PerMonitorDpiGuard, VirtualDesktopBounds};
pub use hooks::{should_rotate_hook, WinHookMonitor, WinHookStateMachine};
pub use input::{
    is_extended_scancode, notepad_pacing_delay_ms, should_block_uipi, utf16_recovery_keyups,
    WinInputDriver,
};
pub use uia::{
    is_password_uia_node, mask_uia_password_rects, scan_foreground_password_nodes_windows,
    UiaAutomationDescriptor, UiaPasswordScanResult,
};

use crate::driver::{
    CaptureError, CapturedFrame, DisplayInfo, DriverError, InputAction, NativeCaptureDriver,
    NativeInputDriver, PermissionState,
};

/// Backwards-compatible wrapper delegating to [`WinCaptureDriver`] and [`WinInputDriver`].
#[derive(Default)]
pub struct WindowsDriverStub {
    capture: WinCaptureDriver,
    input: WinInputDriver,
}

impl NativeCaptureDriver for WindowsDriverStub {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        self.capture.list_displays()
    }

    fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        self.capture.capture_display(display_id)
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        self.capture.stop_idle_stream()
    }

    fn screen_capture_permission(&self) -> PermissionState {
        self.capture.screen_capture_permission()
    }
}

impl NativeInputDriver for WindowsDriverStub {
    fn dispatch(
        &self,
        action: &InputAction,
        displays: &[DisplayInfo],
    ) -> Result<(), DriverError> {
        self.input.dispatch(action, displays)
    }

    fn accessibility_permission(&self) -> PermissionState {
        self.input.accessibility_permission()
    }

    fn is_secure_input_active(&self) -> bool {
        self.input.is_secure_input_active()
    }
}
