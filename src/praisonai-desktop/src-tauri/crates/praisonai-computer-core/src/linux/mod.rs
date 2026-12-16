//! Linux native driver module stub (implemented in PR 2C.3).
//!
//! Will provide XDG Desktop Portal (`ashpd`) / `x11rb` SHM capture, `reis`/XTEST input,
//! passive XInput2/libei preemption, and native overlay canvas backends.

use crate::driver::{
    CaptureError, CapturedFrame, DisplayInfo, DriverError, InputAction, NativeCaptureDriver,
    NativeInputDriver, PermissionState,
};

/// Placeholder Linux capture/input driver stub until PR 2C.3 lands.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxDriverStub;

impl NativeCaptureDriver for LinuxDriverStub {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        Err(CaptureError::Unsupported(
            "Linux native capture driver lands in PR 2C.3".to_string(),
        ))
    }

    fn capture_display(&self, _display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        Err(CaptureError::Unsupported(
            "Linux native capture driver lands in PR 2C.3".to_string(),
        ))
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        Ok(())
    }

    fn screen_capture_permission(&self) -> PermissionState {
        PermissionState::Unknown
    }
}

impl NativeInputDriver for LinuxDriverStub {
    fn dispatch(
        &self,
        _action: &InputAction,
        _displays: &[DisplayInfo],
    ) -> Result<(), DriverError> {
        Err(DriverError::Unsupported(
            "Linux native input driver lands in PR 2C.3".to_string(),
        ))
    }

    fn accessibility_permission(&self) -> PermissionState {
        PermissionState::Unknown
    }

    fn is_secure_input_active(&self) -> bool {
        false
    }
}
