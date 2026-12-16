//! Decoupled core IPC wire protocol and shared schemas for PraisonAI Computer Use.
//!
//! This crate intentionally has zero GUI or windowing dependencies so protocol
//! codecs, authentication helpers, and cross-language contract schemas can be
//! tested and reused independently of the desktop shell runtime.

pub mod ipc;
pub mod schema;

#[cfg(test)]
mod tests {
    #[test]
    fn core_crate_has_zero_gui_framework_dependencies() {
        let manifest = include_str!("../Cargo.toml").to_ascii_lowercase();
        for forbidden in ["tauri", "wry", "tao"] {
            assert!(
                !manifest.contains(forbidden),
                "praisonai-computer-core/Cargo.toml must not depend on `{forbidden}`"
            );
        }
    }
}
