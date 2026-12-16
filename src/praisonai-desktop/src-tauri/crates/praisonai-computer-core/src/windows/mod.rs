//! Windows native driver module stub (implemented in PR 2C.2).
//!
//! Will provide DXGI Desktop Duplication capture, `SendInput` tagged HID dispatch,
//! `WH_KEYBOARD_LL`/`WH_MOUSE_LL` preemption hooks, UIAutomation password masking,
//! and Direct2D/DirectComposition overlay canvas.

use crate::driver::{
    CaptureError, CapturedFrame, DisplayInfo, DriverError, InputAction, NativeCaptureDriver,
    NativeInputDriver, PermissionState,
};

/// Placeholder Windows capture/input driver stub until PR 2C.2 lands.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowsDriverStub;

impl NativeCaptureDriver for WindowsDriverStub {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        Err(CaptureError::Unsupported(
            "Windows native capture driver lands in PR 2C.2".to_string(),
        ))
    }

    fn capture_display(&self, _display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        Err(CaptureError::Unsupported(
            "Windows native capture driver lands in PR 2C.2".to_string(),
        ))
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        Ok(())
    }

    fn screen_capture_permission(&self) -> PermissionState {
        PermissionState::Unknown
    }
}

impl NativeInputDriver for WindowsDriverStub {
    fn dispatch(
        &self,
        _action: &InputAction,
        _displays: &[DisplayInfo],
    ) -> Result<(), DriverError> {
        Err(DriverError::Unsupported(
            "Windows native input driver lands in PR 2C.2".to_string(),
        ))
    }

    fn accessibility_permission(&self) -> PermissionState {
        PermissionState::Unknown
    }

    fn is_secure_input_active(&self) -> bool {
        false
    }
}
