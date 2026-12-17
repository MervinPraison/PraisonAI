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
    frontmost_app_macos, snapshot_a11y_macos, snapshot_a11y_macos_for_display, window_at_macos,
};
pub use permissions::{
    check_microphone_permission, request_microphone_permission, MicrophonePermissionState,
};
pub use tap::{MacPreemptionMonitor, PreemptionTrigger};
