//! macOS native hot path: ScreenCaptureKit/CoreGraphics capture, tagged `CGEvent` input,
//! UTF-16 surrogate-safe keyboard chunking, passive `kCGEventTapOptionListenOnly` preemption,
//! 4-state SkyLight TCC permissions, Microphone TCC checks, Accessibility snapshots,
//! Secure Event Input masking, and `CALayer` overlay canvas.

pub mod a11y;
pub mod canvas_layer;
pub mod capture;
pub mod input;
pub mod keyboard;
pub mod permissions;
pub mod security;
pub mod tap;

pub use a11y::{
    frontmost_app_macos, scan_secure_rects_macos_for_display, should_prune_secure_scan_role,
    snapshot_a11y_macos, snapshot_a11y_macos_for_display, window_at_macos, SecureRectScanResult,
};
pub use capture::find_display_by_id;
pub use permissions::{
    check_accessibility_permission, check_microphone_permission, check_screen_capture_permission,
    inspect_macos_signing_info, probe_permissions_fast_json, request_accessibility_permission,
    request_microphone_permission, request_screen_capture_permission, reset_macos_permission,
    MacosSigningInfo, MicrophonePermissionState,
};
pub use tap::{MacPreemptionMonitor, PreemptionTrigger};
