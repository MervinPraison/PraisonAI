//! Decoupled core IPC wire protocol, shared schemas, and native Computer Use drivers.
//!
//! This crate intentionally has zero GUI framework (`tauri`, `wry`, `tao`) or C++
//! (`webrtc-audio-processing`) dependencies so protocol codecs, authentication helpers,
//! native capture/input/preemption drivers, and cross-language contract schemas can be
//! tested and reused independently of the desktop shell runtime.

pub mod audio;
pub mod driver;
pub mod ipc;
pub mod linux;
pub mod macos;
pub mod schema;
pub mod windows;

pub use audio::{compute_rms_i16, resample_mono_i16, AudioDuplexEngine, AudioEngineStatus};
pub use driver::{
    A11yNodeInfo, A11ySnapshot, AppWindowInfo, NormalizedRect, PreemptionTrigger,
    ScopedCapturedFrame,
};
pub use macos::a11y::{
    frontmost_app_macos, snapshot_a11y_macos, snapshot_a11y_macos_for_display, window_at_macos,
};
pub use macos::permissions::{
    check_microphone_permission, request_microphone_permission, MicrophonePermissionState,
};
pub use windows::{frontmost_app_windows, window_at_windows};

#[cfg(test)]
mod tests {
    #[test]
    fn core_crate_has_zero_gui_framework_dependencies() {
        let manifest = include_str!("../Cargo.toml").to_ascii_lowercase();
        for forbidden in ["tauri", "wry", "tao", "webrtc-audio-processing"] {
            assert!(
                !manifest.contains(forbidden),
                "praisonai-computer-core/Cargo.toml must not depend on `{forbidden}`"
            );
        }
    }
}
