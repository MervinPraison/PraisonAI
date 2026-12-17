//! Computer-use IPC transport, Tokio bridge server, native overlay panels,
//! Linux WebKit bootstrap, and multi-monitor overlay orchestration.

pub mod bridge_server;
pub mod ipc;
pub mod linux_webkit_env;
pub mod overlay;
pub mod panel_macos;
pub mod panel_win32;
