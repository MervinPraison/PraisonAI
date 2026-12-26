//! The PraisonAI desktop shell.
//!
//! Deliberately thin. Every decision worth testing lives in the pure modules of
//! `praisonai_desktop_core`, which have no I/O and no Tauri dependency; this file
//! only supplies the real filesystem and the window.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use praisonai_computer_core::audio::{
    list_audio_devices, AudioDeviceInfo, AudioDuplexEngine, AudioEngineStatus, AudioPipelineConfig,
};
use praisonai_computer_core::driver::{
    A11ySnapshot, AppWindowInfo, CaptureError, CapturedFrame, DisplayInfo, DriverError,
    InputAction, KeyModifier, MouseButton, NativeCaptureDriver, NativeInputDriver, NormalizedRect,
    ScopedCapturedFrame,
};
#[cfg(any(target_os = "macos", test))]
use praisonai_computer_core::driver::PermissionState;
use praisonai_computer_core::schema::ConfirmPillPayload;
use praisonai_computer_core::{
    check_microphone_permission, request_microphone_permission, MicrophonePermissionState,
};
use praisonai_desktop_core::adopt::{Decision, Observed};
use praisonai_desktop_core::computer::bridge_server::{
    BridgeHandler, BridgeServer, BridgeServerConfig, BridgeServerHandle,
};
use praisonai_desktop_core::computer::ipc::{
    current_ipc_endpoint, generate_token, IpcEndpoint, JsonRpcRequest, JsonRpcResponse, MediaFrame,
    MediaFrameKind,
};
use praisonai_desktop_core::computer::overlay::{
    self, ConfirmDecision, ConfirmPillRequest, HudTrustState, OverlayState, OverlayStatus,
    CANVAS_LABEL, CANVAS_LABEL_PREFIX, CONFIRM_LABEL, HUD_LABEL,
};
use praisonai_desktop_core::engine_paths::{
    app_bundle, data_dir, python_candidates, resolve_engine, RealFs as PathFs,
};
use praisonai_desktop_core::lockfile::{parse, LockState};
use praisonai_desktop_core::platform::{terminal_candidates, Platform};
use praisonai_desktop_core::provision::PreflightResult;
use praisonai_desktop_core::reclaim::{
    adopt_engine_token, kill_pid, lock_path, no_console, observe, probe_authenticated, reclaim,
    remove_engine_token, write_engine_token,
};
use praisonai_desktop_core::supervisor::{self, Engine, RestartBudget, StartError};
use praisonai_desktop_core::tray::{
    self, ComputerTrayStatus, TrayAction,
};
use praisonai_desktop_core::venv_resolve::{spawn_env, venv_root_for_python, RealFs};
use serde::Serialize;
use tauri::{Emitter, Manager};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};
use tauri_plugin_opener::OpenerExt;
use tauri_plugin_updater::UpdaterExt;
use tauri_plugin_window_state::{AppHandleExt, StateFlags};

/// Default GitHub Releases updater manifest endpoint (channel-aware via `PRAISONAI_UPDATE_ENDPOINT`).
const DEFAULT_UPDATER_ENDPOINT: &str =
    "https://github.com/MervinPraison/PraisonAI/releases/latest/download/latest.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum SignedUpdateStatus {
    /// Auto-updates are disabled (for example on ad-hoc signed macOS builds, where
    /// replacing the bundle would invalidate Screen Recording & Accessibility TCC).
    Disabled { reason: String },
    /// Current version is already up to date.
    UpToDate,
    /// A cryptographically signed update is available from the configured endpoint.
    Available {
        version: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        body: Option<String>,
    },
}

/// Resolve the auto-updater signing gate.
///
/// Refuses to enable auto-updates when:
/// - `PRAISONAI_UPDATER_PUBKEY` is missing/empty (no verifying key bundled), OR
/// - running on macOS without a Developer-ID signed build (`PRAISONAI_MACOS_SIGNED_BUILD=1`),
///   because replacing an ad-hoc signed `.app` wipes macOS Screen Recording and Accessibility
///   TCC grants.
fn resolve_signed_updater_pubkey(
    is_macos: bool,
    pubkey: Option<&str>,
    macos_signed_flag: Option<&str>,
) -> Result<String, String> {
    let key = pubkey.map(str::trim).filter(|s| !s.is_empty());
    let Some(key) = key else {
        return Err(
            "Auto-update is disabled: PRAISONAI_UPDATER_PUBKEY is not configured for this build."
                .into(),
        );
    };
    if is_macos {
        let is_signed = macos_signed_flag
            .map(str::trim)
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if !is_signed {
            return Err(
                "Auto-update is disabled on ad-hoc signed macOS builds to preserve Screen Recording and Accessibility TCC permissions."
                    .into(),
            );
        }
    }
    Ok(key.to_string())
}

fn runtime_or_compile_env(
    compile_val: Option<&'static str>,
    runtime_key: &str,
) -> Option<String> {
    #[cfg(any(debug_assertions, test))]
    {
        if let Some(val) = std::env::var(runtime_key)
            .ok()
            .filter(|s| !s.trim().is_empty())
        {
            return Some(val);
        }
    }
    #[cfg(not(any(debug_assertions, test)))]
    {
        let _ = runtime_key;
    }
    compile_val
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty())
}

enum SignedUpdaterGate {
    Disabled(String),
    Ready(Box<tauri_plugin_updater::Updater>),
}

/// Apply the signed-build + pubkey gate and construct the configured updater.
fn resolve_signed_updater(app: &tauri::AppHandle) -> Result<SignedUpdaterGate, String> {
    let pubkey_env =
        runtime_or_compile_env(option_env!("PRAISONAI_UPDATER_PUBKEY"), "PRAISONAI_UPDATER_PUBKEY");
    let signed_env = runtime_or_compile_env(
        option_env!("PRAISONAI_MACOS_SIGNED_BUILD"),
        "PRAISONAI_MACOS_SIGNED_BUILD",
    );

    let pubkey = match resolve_signed_updater_pubkey(
        cfg!(target_os = "macos"),
        pubkey_env.as_deref(),
        signed_env.as_deref(),
    ) {
        Ok(k) => k,
        Err(reason) => return Ok(SignedUpdaterGate::Disabled(reason)),
    };

    let endpoint_str = runtime_or_compile_env(
        option_env!("PRAISONAI_UPDATE_ENDPOINT"),
        "PRAISONAI_UPDATE_ENDPOINT",
    )
    .unwrap_or_else(|| DEFAULT_UPDATER_ENDPOINT.to_string());
    let endpoint = tauri::Url::parse(&endpoint_str)
        .map_err(|e| format!("invalid updater endpoint {endpoint_str}: {e}"))?;

    let updater = app
        .updater_builder()
        .pubkey(pubkey)
        .endpoints(vec![endpoint])
        .map_err(|e| format!("failed to configure updater endpoints: {e}"))?
        .build()
        .map_err(|e| format!("failed to build updater: {e}"))?;

    Ok(SignedUpdaterGate::Ready(Box::new(updater)))
}

/// Non-blocking check for signed updates. Always refuses ad-hoc signed macOS builds.
async fn check_signed_update_inner(app: &tauri::AppHandle) -> Result<SignedUpdateStatus, String> {
    let updater = match resolve_signed_updater(app)? {
        SignedUpdaterGate::Disabled(reason) => return Ok(SignedUpdateStatus::Disabled { reason }),
        SignedUpdaterGate::Ready(u) => u,
    };

    match updater
        .check()
        .await
        .map_err(|e| format!("update check failed: {e}"))?
    {
        Some(update) => Ok(SignedUpdateStatus::Available {
            version: update.version,
            body: update.body,
        }),
        None => Ok(SignedUpdateStatus::UpToDate),
    }
}

/// Global emergency-stop hotkey (`Cmd+Shift+.` on macOS, `Ctrl+Shift+.` on Windows/Linux).
const HOTKEY_EMERGENCY_STOP: &str = "CmdOrCtrl+Shift+.";
/// Global Live Guide toggle hotkey (`Cmd+Shift+G` / `Ctrl+Shift+G` — avoids hijacking CJK `Ctrl+Space` IME switching).
const HOTKEY_TOGGLE_GUIDE: &str = "CmdOrCtrl+Shift+G";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlobalHotkeyAction {
    EmergencyStop,
    ToggleGuide,
}

fn hotkey_action_for_event(
    shortcut_id: u32,
    state: ShortcutState,
    emergency_id: Option<u32>,
    guide_id: Option<u32>,
) -> Option<GlobalHotkeyAction> {
    if state != ShortcutState::Pressed {
        return None;
    }
    if Some(shortcut_id) == emergency_id {
        Some(GlobalHotkeyAction::EmergencyStop)
    } else if Some(shortcut_id) == guide_id {
        Some(GlobalHotkeyAction::ToggleGuide)
    } else {
        None
    }
}

#[derive(Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum EngineStatus {
    /// Confirmed listening. The webview streams from this port directly.
    Ready {
        port: u16,
        python: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        token: Option<String>,
        safe_mode: bool,
    },
    /// Distinguishable failures, each with the child's own output attached --
    /// a bare exit code is the least useful thing to show a user.
    Failed {
        reason: String,
        detail: String,
        tail: String,
        safe_mode: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct VoiceHudSnapshot {
    active: bool,
    voice_state: String,
    caption: String,
}

impl Default for VoiceHudSnapshot {
    fn default() -> Self {
        Self {
            active: false,
            voice_state: "off".to_string(),
            caption: String::new(),
        }
    }
}

struct AppState {
    /// The child is *held*, not forgotten. `std::mem::forget` left one orphaned
    /// Python per launch: quitting the app dropped every handle to it without
    /// ever waiting on it, so `pgrep python` grew by one each time.
    engine: Mutex<Option<Engine>>,
    /// Port of an adopted engine process not owned as a direct child.
    adopted_port: Mutex<Option<u16>>,
    /// Per-session 256-bit Bearer token passed to the Python engine via env
    /// (`PRAISONAI_ENGINE_TOKEN`) and exposed only to the trusted `main` webview.
    /// Guarded by a Mutex so adopting an existing engine updates the active token.
    engine_token: Mutex<String>,
    /// Per-session 256-bit token authenticating the Rust computer-use bridge.
    computer_token: String,
    /// Resolved socket path / Windows named pipe string for the live bridge.
    computer_socket: String,
    /// Running Tokio IPC bridge server handle (shut down cleanly on app exit).
    bridge_server: Mutex<Option<Arc<BridgeServerHandle>>>,
    /// Full-duplex pure-Rust audio engine (`cpal` + `aec3`).
    audio: Arc<AudioDuplexEngine>,
    /// Live voice HUD state snapshot (`{ active, voice_state, caption }`).
    voice_state: Mutex<VoiceHudSnapshot>,
    /// Passive macOS `CGEventTap` preemption monitor (started while overlay is active).
    #[cfg(target_os = "macos")]
    preemption_monitor: Arc<praisonai_computer_core::macos::tap::MacPreemptionMonitor>,
    /// Epoch-ms deadline while native input actions are actively driving pointer/keyboard.
    motor_active_until_ms: AtomicU64,
    /// Epoch-ms grace deadline after session start/resume suppressing false mouse takeovers.
    resume_grace_until_ms: AtomicU64,
    /// True when Startup Safe Mode was triggered by 2+ consecutive fast crashes.
    safe_mode: bool,
    /// Tracks dynamically spawned computer overlay windows and ConfirmPill state.
    overlay: OverlayState,
    /// Active provisioning child process PID so `provision_cancel` can stop it.
    provision_child_pid: Mutex<Option<u32>>,
    /// Flag set by `provision_cancel` to abort an in-flight provisioning run.
    provision_cancelled: AtomicBool,
    /// Suppresses watchdog auto-restart during intentional app shutdown.
    shutting_down: AtomicBool,
    /// Suppresses watchdog auto-restart and enforces single-flight `restart_engine`.
    restarting: Arc<AtomicBool>,
    /// Sliding-window restart budget (3 attempts / 5 min, 1s -> 3s -> 5s).
    watchdog_budget: Mutex<RestartBudget>,
    /// Set by Emergency Stop to reject native input dispatch until an explicit restart.
    emergency_stopped: Arc<AtomicBool>,
    /// Tracks display-layout fingerprint + monotonic frame fence generation (>= 1).
    layout_fence: Mutex<(Option<String>, u64)>,
    /// Tiny leaf mutex guarding the monotonic session lifecycle epoch and
    /// synchronized updates to `emergency_stopped`.
    ///
    /// Lock ordering invariant (strict, deadlock-free):
    /// - `lifecycle_lock` is ONLY ever acquired on background/`spawn_blocking` threads
    ///   (never on the AppKit main thread).
    /// - `session_gate` is strictly a leaf lock (~10ns, NEVER acquires `lifecycle_lock`
    ///   and NEVER performs AppKit, Tauri, or I/O operations).
    session_gate: Mutex<u64>,
    /// Serializes session lifecycle transitions (open/start vs. stop/close).
    lifecycle_lock: Mutex<()>,
}

/// Reserve a fresh monotonic session epoch under the leaf `session_gate` lock.
///
/// Safe to invoke inline on the AppKit main thread before queueing a
/// `spawn_blocking` lifecycle task so any newer Emergency Stop immediately
/// supersedes older queued transitions.
fn issue_session_epoch(session_gate: &Mutex<u64>) -> u64 {
    let mut epoch = session_gate.lock().unwrap_or_else(|e| e.into_inner());
    *epoch += 1;
    *epoch
}

/// Atomically advance the session epoch and (when `is_emergency` is true) latch
/// `emergency_stopped = true` under the ~10ns leaf `session_gate` lock.
///
/// Because `clear_emergency_stop_for_epoch` also holds `session_gate`, there is
/// zero TOCTOU window between a racing Emergency Stop and an older resume/start.
fn latch_emergency_stop_atomic(
    session_gate: &Mutex<u64>,
    emergency_stopped: &AtomicBool,
    is_emergency: bool,
) -> u64 {
    let mut epoch = session_gate.lock().unwrap_or_else(|e| e.into_inner());
    *epoch += 1;
    if is_emergency {
        emergency_stopped.store(true, Ordering::SeqCst);
    }
    *epoch
}

/// Clear `emergency_stopped` ONLY if the session epoch under `session_gate`
/// still equals `expected_epoch`.
///
/// Zero TOCTOU window: holding the leaf `session_gate` lock serializes this
/// check-and-clear with `latch_emergency_stop_atomic`, so a racing Emergency
/// Stop can never be cleared even transiently.
fn clear_emergency_stop_for_epoch(
    session_gate: &Mutex<u64>,
    emergency_stopped: &AtomicBool,
    expected_epoch: u64,
) -> bool {
    let epoch = session_gate.lock().unwrap_or_else(|e| e.into_inner());
    if *epoch == expected_epoch {
        emergency_stopped.store(false, Ordering::SeqCst);
        true
    } else {
        false
    }
}

/// Read the current session epoch under the leaf `session_gate` lock.
fn current_session_epoch(session_gate: &Mutex<u64>) -> u64 {
    *session_gate.lock().unwrap_or_else(|e| e.into_inner())
}

/// Return `true` iff the current session epoch under `session_gate` equals `expected_epoch`.
fn is_current_session_epoch(session_gate: &Mutex<u64>, expected_epoch: u64) -> bool {
    current_session_epoch(session_gate) == expected_epoch
}

/// Execute `f` while holding `lifecycle_lock` ONLY if no newer transition has
/// advanced `session_gate` past `expected_epoch` (or if `expected_epoch == 0`
/// for direct legacy callers). Returns `Some(r)` if `f` ran, or `None` if skipped.
fn run_for_epoch<F, R>(
    lifecycle_lock: &Mutex<()>,
    session_gate: &Mutex<u64>,
    expected_epoch: u64,
    f: F,
) -> Option<R>
where
    F: FnOnce() -> R,
{
    let _guard = lifecycle_lock.lock().unwrap_or_else(|e| e.into_inner());
    if expected_epoch != 0 && !is_current_session_epoch(session_gate, expected_epoch) {
        return None;
    }
    Some(f())
}

/// Acquire `lifecycle_lock` and advance the session epoch under `session_gate`
/// for synchronous background-thread session transitions.
fn begin_session_transition<'a>(
    lifecycle_lock: &'a Mutex<()>,
    session_gate: &Mutex<u64>,
) -> (std::sync::MutexGuard<'a, ()>, u64) {
    let guard = lifecycle_lock.lock().unwrap_or_else(|e| e.into_inner());
    let epoch = issue_session_epoch(session_gate);
    (guard, epoch)
}

#[cfg(any(target_os = "macos", test))]
fn permission_state_to_str(state: PermissionState) -> &'static str {
    match state {
        PermissionState::Granted => "granted",
        PermissionState::GrantedNeedsRestart => "granted_needs_restart",
        PermissionState::RevokedButCached => "revoked_but_cached",
        PermissionState::Denied => "denied",
        PermissionState::Unknown => "prompt",
    }
}

#[cfg(any(target_os = "macos", test))]
fn screen_recording_status_and_restart(state: PermissionState) -> (&'static str, bool) {
    match state {
        PermissionState::Granted => ("granted", false),
        PermissionState::GrantedNeedsRestart => ("granted_needs_restart", true),
        PermissionState::RevokedButCached => ("revoked_but_cached", true),
        PermissionState::Denied => ("denied", false),
        PermissionState::Unknown => ("prompt", false),
    }
}

fn mic_permission_to_str(state: MicrophonePermissionState) -> &'static str {
    match state {
        MicrophonePermissionState::Granted => "granted",
        MicrophonePermissionState::Denied => "denied",
        MicrophonePermissionState::NotDetermined => "not_determined",
        MicrophonePermissionState::Restricted => "restricted",
        MicrophonePermissionState::Unavailable => "unavailable",
    }
}

#[cfg(any(not(target_os = "macos"), test))]
fn os_permissions_snapshot_non_macos_json(mic: MicrophonePermissionState) -> serde_json::Value {
    serde_json::json!({
        "platform": std::env::consts::OS,
        "screen_recording": "granted",
        "accessibility": "granted",
        "microphone": mic_permission_to_str(mic),
        "needs_restart": false,
    })
}

fn os_permissions_snapshot_json() -> serde_json::Value {
    #[cfg(target_os = "macos")]
    {
        use praisonai_computer_core::macos::permissions::{
            check_accessibility_permission, check_screen_capture_permission,
            inspect_macos_signing_info,
        };

        let screen = check_screen_capture_permission();
        let (screen_str, needs_restart) = screen_recording_status_and_restart(screen);
        let a11y = check_accessibility_permission();
        let mic = check_microphone_permission();
        let signing = inspect_macos_signing_info();
        serde_json::json!({
            "platform": "darwin",
            "screen_recording": screen_str,
            "accessibility": permission_state_to_str(a11y),
            "microphone": mic_permission_to_str(mic),
            "needs_restart": needs_restart,
            "signing": signing,
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        os_permissions_snapshot_non_macos_json(check_microphone_permission())
    }
}

#[cfg(target_os = "macos")]
fn open_macos_settings_url(url: &str) -> bool {
    let mut cmd = std::process::Command::new("/usr/bin/open");
    no_console(&mut cmd);
    cmd.arg(url)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(not(target_os = "macos"))]
fn open_non_macos_permission_settings(kind: &str) -> bool {
    let Ok(target) = resolve_permission_settings_target(kind, std::env::consts::OS) else {
        return false;
    };
    match target {
        PermissionSettingsTarget::Uri(uri) => {
            #[cfg(target_os = "windows")]
            {
                let mut cmd = std::process::Command::new("explorer.exe");
                no_console(&mut cmd);
                cmd.arg(uri).spawn().is_ok()
            }
            #[cfg(not(target_os = "windows"))]
            {
                let mut cmd = std::process::Command::new("xdg-open");
                no_console(&mut cmd);
                cmd.arg(uri).spawn().is_ok()
            }
        }
        PermissionSettingsTarget::LinuxPanel(panel) => {
            let mut cmd = std::process::Command::new("gnome-control-center");
            no_console(&mut cmd);
            if cmd.arg(panel).spawn().is_ok() {
                return true;
            }
            let mut fallback = std::process::Command::new("xdg-open");
            no_console(&mut fallback);
            fallback.arg("settings://privacy").spawn().is_ok()
        }
    }
}

fn request_os_permission(kind: &str) -> serde_json::Value {
    let normalized = kind.trim().to_ascii_lowercase();
    #[cfg(target_os = "macos")]
    {
        use praisonai_computer_core::macos::permissions::{
            request_accessibility_permission, request_screen_capture_permission,
        };

        let opened = match normalized.as_str() {
            "screen_recording" => {
                let _ = request_screen_capture_permission();
                open_macos_settings_url(
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
                )
            }
            "accessibility" => {
                let _ = request_accessibility_permission();
                open_macos_settings_url(
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
                )
            }
            _ => {
                return serde_json::json!({
                    "ok": false,
                    "opened_settings": false,
                    "error": "Unsupported permission kind",
                });
            }
        };
        serde_json::json!({
            "ok": true,
            "kind": normalized,
            "opened_settings": opened,
            "permissions": os_permissions_snapshot_json(),
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        if !matches!(normalized.as_str(), "screen_recording" | "accessibility") {
            return serde_json::json!({
                "ok": false,
                "opened_settings": false,
                "error": "Unsupported permission kind",
            });
        }
        let opened = open_non_macos_permission_settings(&normalized);
        serde_json::json!({
            "ok": true,
            "kind": normalized,
            "opened_settings": opened,
            "permissions": os_permissions_snapshot_json(),
        })
    }
}

fn reset_os_permission(kind: &str) -> serde_json::Value {
    let normalized = kind.trim().to_ascii_lowercase();
    #[cfg(target_os = "macos")]
    {
        use praisonai_computer_core::macos::permissions::{
            request_accessibility_permission, request_screen_capture_permission,
            reset_macos_permission,
        };

        match reset_macos_permission(&normalized) {
            Ok(service) => {
                let opened = match service.as_str() {
                    "ScreenCapture" => {
                        let _ = request_screen_capture_permission();
                        open_macos_settings_url(
                            "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
                        )
                    }
                    "Accessibility" => {
                        let _ = request_accessibility_permission();
                        open_macos_settings_url(
                            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
                        )
                    }
                    "Microphone" => {
                        let _ = request_microphone_permission();
                        open_macos_settings_url(
                            "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
                        )
                    }
                    "All" => {
                        let _ = request_screen_capture_permission();
                        let _ = request_accessibility_permission();
                        open_macos_settings_url(
                            "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
                        )
                    }
                    _ => false,
                };
                serde_json::json!({
                    "ok": true,
                    "kind": normalized,
                    "reset_service": service,
                    "opened_settings": opened,
                    "permissions": os_permissions_snapshot_json(),
                })
            }
            Err(e) => serde_json::json!({
                "ok": false,
                "kind": normalized,
                "error": e,
                "permissions": os_permissions_snapshot_json(),
            }),
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        serde_json::json!({
            "ok": false,
            "kind": normalized,
            "error": "Permission reset is only supported on macOS",
        })
    }
}

fn apply_voice_state_update(
    tracker: &Mutex<VoiceHudSnapshot>,
    params: &serde_json::Value,
) -> (VoiceHudSnapshot, serde_json::Value, Option<serde_json::Value>) {
    let mut cur = tracker.lock().unwrap_or_else(|e| e.into_inner());

    let raw_voice = params
        .get("voice_state")
        .or_else(|| params.get("state"))
        .or_else(|| params.get("status"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let explicit_active = params.get("active").and_then(|v| v.as_bool());
    let next_active = if let Some(a) = explicit_active {
        a
    } else if let Some(ref rv) = raw_voice {
        match rv.as_str() {
            "listening" | "thinking" | "speaking" | "active" | "ready" => true,
            "off" | "idle" | "stopped" | "mic_denied" | "no_stt" => false,
            _ => cur.active,
        }
    } else {
        cur.active
    };

    let next_voice_state = if let Some(rv) = raw_voice {
        rv
    } else if next_active != cur.active {
        if next_active {
            "listening".to_string()
        } else {
            "off".to_string()
        }
    } else {
        cur.voice_state.clone()
    };

    let provided_caption = params
        .get("caption")
        .or_else(|| params.get("transcript"))
        .or_else(|| params.get("text"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string());

    cur.active = next_active;
    cur.voice_state = next_voice_state;
    if let Some(cap) = provided_caption {
        cur.caption = cap;
    } else if !cur.active {
        cur.caption.clear();
    }

    let snap = cur.clone();
    drop(cur);

    let state_event = serde_json::json!({
        "active": snap.active,
        "voice_state": snap.voice_state,
        "state": snap.voice_state,
        "caption": snap.caption,
    });

    let transcript_event = if !snap.caption.is_empty() {
        let mut obj = serde_json::Map::new();
        obj.insert("text".into(), serde_json::Value::String(snap.caption.clone()));
        obj.insert(
            "transcript".into(),
            serde_json::Value::String(snap.caption.clone()),
        );
        obj.insert(
            "caption".into(),
            serde_json::Value::String(snap.caption.clone()),
        );
        for key in ["role", "is_final", "ttl_ms"] {
            if let Some(v) = params.get(key) {
                obj.insert(key.into(), v.clone());
            }
        }
        Some(serde_json::Value::Object(obj))
    } else {
        None
    };

    (snap, state_event, transcript_event)
}

/// Active motor window (ms) after dispatching a real native input action during which
/// physical mouse takeover preemption is armed.
const MOTOR_ACTIVE_WINDOW_MS: u64 = 3_000;

/// Grace window (ms) after session start or resume during which physical mouse takeover
/// preemption is suppressed while the user releases the mouse.
const RESUME_GRACE_WINDOW_MS: u64 = 1_500;

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn mark_motor_active(state: &AppState) {
    let deadline = now_unix_ms().saturating_add(MOTOR_ACTIVE_WINDOW_MS);
    state
        .motor_active_until_ms
        .fetch_max(deadline, Ordering::SeqCst);
}

fn reset_preemption_for_session_resume(state: &AppState) {
    #[cfg(target_os = "macos")]
    state.preemption_monitor.reset_run_state();
    let grace_deadline = now_unix_ms().saturating_add(RESUME_GRACE_WINDOW_MS);
    state
        .resume_grace_until_ms
        .fetch_max(grace_deadline, Ordering::SeqCst);
}

/// Decide whether an observed native preemption trigger should pause the active session.
///
/// - `DoubleEscape` (and other explicit non-mouse triggers) stay ALWAYS armed whenever
///   `overlay::should_preempt_for_state(trust_state, has_confirm)` is true.
/// - `PhysicalMouseTakeover` ONLY fires when `should_preempt_for_state` is true AND
///   `now_ms >= resume_grace_until_ms` AND `now_ms <= motor_active_until_ms` (with a
///   non-zero motor window) AND voice is NOT actively `"listening"` or `"speaking"`.
#[cfg(any(target_os = "macos", test))]
fn should_dispatch_preemption_trigger(
    trigger: &praisonai_computer_core::driver::PreemptionEvent,
    trust_state: &str,
    has_confirm: bool,
    now_ms: u64,
    resume_grace_until_ms: u64,
    motor_active_until_ms: u64,
    active_voice_state: Option<&str>,
) -> bool {
    use praisonai_computer_core::driver::PreemptionEvent;

    if matches!(trigger, PreemptionEvent::TapReenabledAfterTimeout) {
        return false;
    }
    if !overlay::should_preempt_for_state(trust_state, has_confirm) {
        return false;
    }
    if matches!(trigger, PreemptionEvent::PhysicalMouseTakeover { .. }) {
        if now_ms < resume_grace_until_ms {
            return false;
        }
        if motor_active_until_ms == 0 || now_ms > motor_active_until_ms {
            return false;
        }
        if let Some(vs) = active_voice_state {
            let norm = vs.trim().to_ascii_lowercase();
            if matches!(norm.as_str(), "listening" | "speaking") {
                return false;
            }
        }
    }
    true
}

/// Register PraisonAI Desktop's own windows with the passive macOS preemption monitor so
/// pointer events over them are ignored for mouse-takeover detection.
///
/// The `"main"` window is explicitly exempted alongside the HUD and ConfirmPill overlays so
/// interacting with PraisonAI Desktop's own UI (Start/Mic/Resume controls) never falsely
/// triggers `physical_mouse_takeover`, while `DoubleEscape` remains armed globally in Drive mode.
#[cfg(target_os = "macos")]
fn register_overlay_windows_for_preemption(
    app: &tauri::AppHandle,
    monitor: &praisonai_computer_core::macos::tap::MacPreemptionMonitor,
) {
    use praisonai_desktop_core::computer::panel_macos::macos_window_number;

    for label in ["main", HUD_LABEL, CONFIRM_LABEL] {
        if let Some(win) = app.get_webview_window(label) {
            if let Some(win_num) = macos_window_number(&win) {
                monitor.register_own_hud_window(win_num);
            }
        }
    }
}

fn active_engine_target(state: &AppState) -> Option<(u16, String)> {
    let port = state
        .engine
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|e| e.port)
        .or_else(|| {
            *state
                .adopted_port
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        })?;
    let tok = state
        .engine_token
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Some((port, tok))
}

#[cfg(target_os = "macos")]
fn start_macos_preemption_monitor(
    app: &tauri::AppHandle,
    monitor: &praisonai_computer_core::macos::tap::MacPreemptionMonitor,
) {
    use praisonai_computer_core::driver::PreemptionEvent;

    register_overlay_windows_for_preemption(app, monitor);

    let app_cb = app.clone();
    let on_preempt: Arc<dyn Fn(praisonai_computer_core::PreemptionTrigger) + Send + Sync> =
        Arc::new(move |trigger| {
            let (reason, trigger_kind) = match &trigger {
                PreemptionEvent::DoubleEscape { .. } => ("double_escape", "double_escape"),
                PreemptionEvent::PhysicalMouseTakeover { .. } => {
                    ("physical_mouse_takeover", "physical_mouse_takeover")
                }
                PreemptionEvent::PhysicalKeyInterrupt { .. } => {
                    ("physical_key_interrupt", "physical_key_interrupt")
                }
                PreemptionEvent::SecureInputActivated => ("secure_input", "secure_input"),
                PreemptionEvent::TapReenabledAfterTimeout => return,
            };

            let Some(st) = app_cb.try_state::<AppState>() else {
                return;
            };

            let hud_state = st.overlay.hud_state();
            let voice_snap = st
                .voice_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let now_ms = now_unix_ms();
            let resume_grace_until_ms = st.resume_grace_until_ms.load(Ordering::SeqCst);
            let motor_active_until_ms = st.motor_active_until_ms.load(Ordering::SeqCst);
            let active_voice_state = voice_snap
                .active
                .then_some(voice_snap.voice_state.as_str());
            if !st.overlay.is_drive_mode_active()
                || !should_dispatch_preemption_trigger(
                    &trigger,
                    &hud_state.state,
                    st.overlay.has_active_confirm(),
                    now_ms,
                    resume_grace_until_ms,
                    motor_active_until_ms,
                    active_voice_state,
                )
            {
                return;
            }

            let _ = release_all_modifiers_native();

            let engine_pause_target = active_engine_target(&st);
            let _ = overlay::emit_hud_state(
                &app_cb,
                &st.overlay,
                &serde_json::json!({
                    "state": "paused",
                    "paused": true,
                    "message": "Paused — you have control",
                }),
            );
            send_bridge_notification(
                &st,
                JsonRpcRequest::new(
                    None,
                    "preempt",
                    serde_json::json!({
                        "reason": reason,
                        "trigger": trigger_kind,
                        "detail": trigger,
                    }),
                ),
            );

            if let Some((port, token)) = engine_pause_target {
                let reason_owned = reason.to_string();
                std::thread::spawn(move || {
                    let body = serde_json::json!({
                        "action": "pause",
                        "state": "paused",
                        "reason": reason_owned,
                    });
                    let _ = post_engine_json(
                        port,
                        "/computer/session",
                        &token,
                        &body,
                        Duration::from_secs(2),
                    );
                });
            }

            tray::set_computer_status(&app_cb, ComputerTrayStatus::Paused);
            let _ = app_cb.emit_to(
                "main",
                "computer-preempt",
                serde_json::json!({
                    "reason": reason,
                    "trigger": trigger_kind,
                    "paused": true,
                    "synced": true,
                }),
            );
        });

    if let Err(err) = monitor.start_with_callback(on_preempt) {
        if err != "accessibility_required" {
            eprintln!("[praisonai] macOS preemption monitor unavailable: {err}");
        }
    }
}

#[cfg(target_os = "macos")]
fn stop_macos_preemption_monitor(
    monitor: &praisonai_computer_core::macos::tap::MacPreemptionMonitor,
) {
    use praisonai_computer_core::driver::NativePreemptionMonitor;
    let _ = monitor.stop();
}

fn display_layout_fingerprint(displays: &[DisplayInfo]) -> String {
    let mut parts: Vec<String> = displays
        .iter()
        .map(|d| {
            format!(
                "{}:{:.1},{:.1}:{}x{}@{:.2}:{}",
                d.id,
                d.origin_x,
                d.origin_y,
                d.pixel_width,
                d.pixel_height,
                d.scale_factor,
                d.is_primary as u8
            )
        })
        .collect();
    parts.sort();
    parts.join("|")
}

fn advance_layout_fence(tracker: &Mutex<(Option<String>, u64)>, displays: &[DisplayInfo]) -> u64 {
    let fp = display_layout_fingerprint(displays);
    let mut guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
    match guard.0.as_deref() {
        None => {
            guard.0 = Some(fp);
            if guard.1 < 1 {
                guard.1 = 1;
            }
            guard.1
        }
        Some(prev) if prev == fp => {
            if guard.1 < 1 {
                guard.1 = 1;
            }
            guard.1
        }
        Some(_) => {
            guard.0 = Some(fp);
            guard.1 = guard.1.saturating_add(1).max(1);
            guard.1
        }
    }
}

/// Return the active layout fence generation if at least one layout has been captured,
/// advancing it when the display layout changed since the last capture.
fn current_layout_fence_if_captured(
    tracker: &Mutex<(Option<String>, u64)>,
    displays: &[DisplayInfo],
) -> Option<u64> {
    let mut guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
    let prev_fp = guard.0.as_deref()?;
    if !displays.is_empty() {
        let fp = display_layout_fingerprint(displays);
        if prev_fp != fp {
            guard.0 = Some(fp);
            guard.1 = guard.1.saturating_add(1).max(1);
        }
    }
    Some(guard.1.max(1))
}

/// Send a high-priority JSON-RPC notification to all authenticated IPC bridge peers.
fn send_bridge_notification(state: &AppState, req: JsonRpcRequest) {
    if let Some(handle) = state
        .bridge_server
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        if let Err(e) = handle.send_notification(req) {
            eprintln!("[praisonai] computer bridge notification failed: {e}");
        }
    }
}

/// Inline Emergency Stop latch safe to invoke directly on the AppKit main
/// thread (tray, global hotkey, or Tauri command entry). Atomically advances
/// the session epoch and gates native input dispatch under the ~10ns leaf
/// `session_gate` lock so off-main-thread teardown can run under `lifecycle_lock`
/// without deadlocking or racing with older queued starts/resumes.
fn latch_computer_emergency_stop_immediate(app: &tauri::AppHandle) -> u64 {
    if let Some(state) = app.try_state::<AppState>() {
        // Atomically advance epoch and gate native input dispatch until an explicit restart/resume clears it.
        let token = latch_emergency_stop_atomic(
            &state.session_gate,
            &state.emergency_stopped,
            true,
        );
        tray::set_computer_status(app, ComputerTrayStatus::Idle);
        return token;
    }
    0
}

/// Blocking off-main-thread Emergency Stop teardown: acquires `lifecycle_lock`
/// via `run_for_epoch`, tears down all `computer-*` overlays,
/// broadcasts an async `stop` notification over `BridgeServerHandle`, resets
/// tray status to `Idle`, and notifies the `main` window with `computer-emergency-stop`.
///
/// MUST NEVER be called synchronously on the macOS AppKit main thread.
fn run_computer_emergency_stop_teardown(
    app: &tauri::AppHandle,
    source: &str,
    stop_token: u64,
) -> OverlayStatus {
    let mut engine_stop_target: Option<(u16, String)> = None;
    let mut ran_teardown = true;
    let overlay_status = if let Some(state) = app.try_state::<AppState>() {
        let torn_down_status = run_for_epoch(
            &state.lifecycle_lock,
            &state.session_gate,
            stop_token,
            || {
                // `run_for_epoch` holds `lifecycle_lock` and verified
                // `session_gate == stop_token` (or legacy `stop_token == 0`).
                // Ensuring `emergency_stopped` is latched under `session_gate`
                // handles legacy `stop_token == 0` callers and can never undo a
                // newer resume.
                {
                    let epoch = state
                        .session_gate
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if stop_token == 0 || *epoch == stop_token {
                        state.emergency_stopped.store(true, Ordering::SeqCst);
                    }
                }
                let _ = release_all_modifiers_native();
                let _ = state.audio.stop();
                #[cfg(target_os = "macos")]
                stop_macos_preemption_monitor(&state.preemption_monitor);
                overlay::close_overlay_stopped(app, &state.overlay)
                    .unwrap_or_else(|_| overlay::status(app, &state.overlay))
            },
        );
        ran_teardown = torn_down_status.is_some();
        if let Some(status) = torn_down_status {
            send_bridge_notification(&state, JsonRpcRequest::stop("global", source));
            engine_stop_target = active_engine_target(&state);
            status
        } else {
            overlay::status(app, &state.overlay)
        }
    } else {
        OverlayStatus {
            active: false,
            canvas_open: false,
            hud_open: false,
            confirm_open: false,
            confirm_pill_active: false,
            canvas_count: 0,
            generation_id: 0,
        }
    };

    if !ran_teardown {
        return overlay_status;
    }

    if let Some((port, token)) = engine_stop_target {
        let reason = source.to_string();
        std::thread::spawn(move || {
            let body = serde_json::json!({
                "action": "stop",
                "state": "stopped",
                "reason": reason,
            });
            let _ = post_engine_json(port, "/computer/session", &token, &body, Duration::from_secs(2));
        });
    }

    tray::set_computer_status(app, ComputerTrayStatus::Idle);
    let _ = app.emit_to(
        "main",
        "computer-emergency-stop",
        serde_json::json!({
            "session_id": "global",
            "reason": source,
            "source": source,
            "status": ComputerTrayStatus::Idle.as_str(),
        }),
    );
    overlay_status
}

/// Non-blocking main-thread entrypoint for tray/hotkey Emergency Stop: atomically
/// latches `emergency_stopped` and advances `session_gate` inline (~10ns) and
/// offloads `lifecycle_lock` + overlay teardown onto `spawn_blocking`.
fn trigger_computer_emergency_stop(app: &tauri::AppHandle, source: &str) {
    let stop_token = latch_computer_emergency_stop_immediate(app);
    let app_handle = app.clone();
    let src = source.to_string();
    tauri::async_runtime::spawn_blocking(move || {
        let _ = run_computer_emergency_stop_teardown(&app_handle, &src, stop_token);
    });
}

/// Toggle Live Guide overlay + IPC bridge notification + `main` window event.
///
/// Reserves a monotonic `request_epoch` inline BEFORE queueing `spawn_blocking`
/// so a subsequent Emergency Stop supersedes any queued guide toggle before it
/// can clear `emergency_stopped`, open overlays, or emit `computer-toggle-guide`.
fn trigger_computer_toggle_guide(app: &tauri::AppHandle, source: &str) {
    let next = tray::current_computer_status().toggle_guide();
    let starting = next != ComputerTrayStatus::Idle;
    let request_epoch = if let Some(state) = app.try_state::<AppState>() {
        if state.safe_mode && starting {
            eprintln!("[praisonai] live guide disabled in Safe Mode");
            return;
        }
        // Decide toggle direction and update tray status inline alongside epoch
        // reservation so a rapid second toggle sees the pending state and turns
        // Guide OFF instead of reading stale Idle and starting it again.
        let epoch = issue_session_epoch(&state.session_gate);
        tray::set_computer_status(app, next);
        epoch
    } else {
        tray::set_computer_status(app, next);
        0
    };
    let app_handle = app.clone();
    let src = source.to_string();
    tauri::async_runtime::spawn_blocking(move || {
        let (next, starting) = if let Some(state) = app_handle.try_state::<AppState>() {
            let ran = run_for_epoch(
                &state.lifecycle_lock,
                &state.session_gate,
                request_epoch,
                || -> Option<(ComputerTrayStatus, bool)> {
                    if starting {
                        if state.safe_mode {
                            eprintln!("[praisonai] live guide disabled in Safe Mode");
                            if is_current_session_epoch(&state.session_gate, request_epoch) {
                                tray::set_computer_status(&app_handle, ComputerTrayStatus::Idle);
                            }
                            return None;
                        }
                        if !clear_emergency_stop_for_epoch(
                            &state.session_gate,
                            &state.emergency_stopped,
                            request_epoch,
                        ) {
                            return None;
                        }
                        if !is_current_session_epoch(&state.session_gate, request_epoch) {
                            return None;
                        }
                        if let Err(e) = overlay::open_overlay(&app_handle, &state.overlay) {
                            eprintln!("[praisonai] could not open overlay for live guide: {e}");
                            if is_current_session_epoch(&state.session_gate, request_epoch) {
                                tray::set_computer_status(&app_handle, ComputerTrayStatus::Idle);
                            }
                            return None;
                        } else if !is_current_session_epoch(&state.session_gate, request_epoch) {
                            // Emergency Stop or a second toggle arrived while overlay windows
                            // were opening: tear them down without touching the newer state.
                            let _ = overlay::close_overlay_stopped(&app_handle, &state.overlay);
                            return None;
                        } else {
                            reset_preemption_for_session_resume(&state);
                            #[cfg(target_os = "macos")]
                            start_macos_preemption_monitor(&app_handle, &state.preemption_monitor);
                        }
                    } else {
                        #[cfg(target_os = "macos")]
                        stop_macos_preemption_monitor(&state.preemption_monitor);
                        let _ = overlay::close_overlay(&app_handle, &state.overlay);
                    }
                    if !is_current_session_epoch(&state.session_gate, request_epoch) {
                        if starting {
                            #[cfg(target_os = "macos")]
                            stop_macos_preemption_monitor(&state.preemption_monitor);
                            let _ = overlay::close_overlay_stopped(&app_handle, &state.overlay);
                        }
                        return None;
                    }
                    tray::set_computer_status(&app_handle, next);
                    Some((next, starting))
                },
            )
            .flatten();

            let Some((next, starting)) = ran else {
                return;
            };
            if !is_current_session_epoch(&state.session_gate, request_epoch) {
                return;
            }

            send_bridge_notification(
                &state,
                JsonRpcRequest::new(
                    None,
                    "computer.toggle_guide",
                    serde_json::json!({
                        "action": if starting { "start" } else { "stop" },
                        "active": starting,
                        "source": &src,
                    }),
                ),
            );
            (next, starting)
        } else {
            (next, starting)
        };

        if let Some(state) = app_handle.try_state::<AppState>() {
            if request_epoch != 0 && !is_current_session_epoch(&state.session_gate, request_epoch) {
                return;
            }
        }
        let _ = app_handle.emit_to(
            "main",
            "computer-toggle-guide",
            serde_json::json!({
                "action": if starting { "start" } else { "stop" },
                "active": starting,
                "source": src,
                "status": next.as_str(),
            }),
        );
    });
}

/// Toggle Computer Use pause/resume + IPC bridge notification + `main` window event.
fn trigger_computer_toggle_pause(app: &tauri::AppHandle, source: &str) {
    let next = tray::current_computer_status().toggle_pause();
    let paused = next == ComputerTrayStatus::Paused;

    if let Some(state) = app.try_state::<AppState>() {
        if paused {
            overlay::cancel_pending_confirm(app, &state.overlay, "paused");
        }
        send_bridge_notification(
            &state,
            JsonRpcRequest::new(
                None,
                "computer.toggle_pause",
                serde_json::json!({
                    "action": if paused { "pause" } else { "resume" },
                    "paused": paused,
                    "source": source,
                }),
            ),
        );
    }

    tray::set_computer_status(app, next);
    let _ = app.emit_to(
        "main",
        "computer-toggle-pause",
        serde_json::json!({
            "action": if paused { "pause" } else { "resume" },
            "paused": paused,
            "source": source,
            "status": next.as_str(),
        }),
    );
}

/// Route Computer Use tray menu items through the exact same helpers as global hotkeys.
fn handle_computer_tray_action(app: &tauri::AppHandle, action: TrayAction) {
    match action {
        TrayAction::ComputerToggleGuide => trigger_computer_toggle_guide(app, "tray"),
        TrayAction::ComputerTogglePause => trigger_computer_toggle_pause(app, "tray"),
        TrayAction::ComputerEmergencyStop => trigger_computer_emergency_stop(app, "tray"),
        TrayAction::Show | TrayAction::Settings | TrayAction::Quit => {}
    }
}

/// Register the global shortcut plugin and bind Computer Use hotkeys non-fatally so
/// Wayland, sandboxed, or headless environments never fail startup.
fn register_computer_hotkeys(app: &tauri::AppHandle) {
    let emergency_shortcut = match Shortcut::from_str(HOTKEY_EMERGENCY_STOP) {
        Ok(s) => Some(s),
        Err(e) => {
            eprintln!("[praisonai] invalid emergency stop shortcut {HOTKEY_EMERGENCY_STOP}: {e}");
            None
        }
    };
    let guide_shortcut = match Shortcut::from_str(HOTKEY_TOGGLE_GUIDE) {
        Ok(s) => Some(s),
        Err(e) => {
            eprintln!("[praisonai] invalid live guide shortcut {HOTKEY_TOGGLE_GUIDE}: {e}");
            None
        }
    };

    let emergency_id = emergency_shortcut.map(|s| s.id());
    let guide_id = guide_shortcut.map(|s| s.id());

    let plugin = tauri_plugin_global_shortcut::Builder::new()
        .with_handler(move |app, shortcut, event| {
            match hotkey_action_for_event(shortcut.id(), event.state, emergency_id, guide_id) {
                Some(GlobalHotkeyAction::EmergencyStop) => {
                    trigger_computer_emergency_stop(app, "hotkey");
                }
                Some(GlobalHotkeyAction::ToggleGuide) => {
                    trigger_computer_toggle_guide(app, "hotkey");
                }
                None => {}
            }
        })
        .build();

    if let Err(e) = app.plugin(plugin) {
        eprintln!("[praisonai] global shortcuts unavailable, continuing without them: {e}");
        return;
    }

    if let Some(shortcut) = emergency_shortcut {
        if let Err(e) = app.global_shortcut().register(shortcut) {
            eprintln!(
                "[praisonai] could not register global shortcut {HOTKEY_EMERGENCY_STOP}: {e}"
            );
        }
    }
    if let Some(shortcut) = guide_shortcut {
        if let Err(e) = app.global_shortcut().register(shortcut) {
            eprintln!(
                "[praisonai] could not register global shortcut {HOTKEY_TOGGLE_GUIDE}: {e}"
            );
        }
    }
}

/// Build the ConfirmPill-scoped passive Escape callback that routes through the
/// exact same `respond_confirm` denial path as clicking Deny.
fn make_escape_cancel_callback(
    app: tauri::AppHandle,
    action_id: String,
) -> Arc<dyn Fn() + Send + Sync + 'static> {
    Arc::new(move || {
        if let Some(state) = app.try_state::<AppState>() {
            let _ = overlay::respond_confirm(
                &app,
                &state.overlay,
                &action_id,
                false,
                Some("escape".into()),
            );
        }
    })
}

/// Default maximum longest edge (px) when JPEG-encoding bridge screenshots so 3440×1440
/// ultrawide and 4K/5K displays keep small UI text legible while staying below the 4 MiB cap.
const BRIDGE_CAPTURE_MAX_EDGE: u32 = 1920;
/// Default JPEG quality for bridge screenshots.
const BRIDGE_CAPTURE_JPEG_QUALITY: u8 = 80;

/// Pure-Rust RFC 4648 standard base64 encoder matching Python `base64.b64decode`.
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Serialize a [`DisplayInfo`] into the wire JSON object consumed by `bridge.py`.
fn display_info_to_json(d: &DisplayInfo) -> serde_json::Value {
    serde_json::json!({
        "display_id": d.id,
        "x": d.origin_x,
        "y": d.origin_y,
        "width_pt": d.width_pt,
        "height_pt": d.height_pt,
        "width_px": d.pixel_width,
        "height_px": d.pixel_height,
        "scale_factor": d.scale_factor,
        "is_primary": d.is_primary,
    })
}

/// Map a [`CaptureError`] to a deterministic JSON-RPC error code.
fn capture_error_code(err: &CaptureError) -> i32 {
    match err {
        CaptureError::PermissionDenied | CaptureError::PermissionExpired(_) => -32010,
        CaptureError::Timeout(_) => -32011,
        CaptureError::DisplayNotFound(_) => -32012,
        CaptureError::DesktopUnavailable(_) => -32013,
        CaptureError::OversizedFrame { .. } => -32014,
        CaptureError::Unsupported(_) => -32015,
        CaptureError::PrivateTargetLost { .. }
        | CaptureError::EncodingFailed(_)
        | CaptureError::Backend(_) => -32000,
    }
}

/// Map a [`DriverError`] to a stable `blocked_reason` string for `bridge.py`'s `ActionResult`.
fn driver_error_blocked_reason(err: &DriverError) -> &'static str {
    match err {
        DriverError::SecureInputActive => "secure_input_active",
        DriverError::PermissionDenied(_) => "permission_denied",
        DriverError::DisabledByFlag(_) => "disabled_by_flag",
        DriverError::ElevatedTargetBlocked(_) => "elevated_target_blocked",
        DriverError::InvalidInput(_) => "invalid_input",
        DriverError::Unsupported(_) => "unsupported",
        DriverError::Backend(msg) if msg.contains("emergency stop") => "emergency_stop",
        DriverError::Backend(_) => "driver_error",
    }
}

/// Map a HUD trust state string to its corresponding [`ComputerTrayStatus`].
fn tray_status_for_hud_state(state: &str) -> ComputerTrayStatus {
    match state.trim().to_ascii_lowercase().as_str() {
        "paused" => ComputerTrayStatus::Paused,
        "drive" | "acting" | "active" | "running" => ComputerTrayStatus::Acting,
        "idle" | "stopped" => ComputerTrayStatus::Idle,
        _ => ComputerTrayStatus::Observing,
    }
}

/// Build the `overlay_status` JSON response combining window presence and live HUD trust state.
fn overlay_status_response_json(st: &OverlayStatus, hud: &HudTrustState) -> serde_json::Value {
    serde_json::json!({
        "ok": true,
        "active": st.active,
        "canvas_open": st.canvas_open,
        "hud_open": st.hud_open,
        "hud_visible": st.hud_open,
        "confirm_open": st.confirm_open,
        "confirm_pill_active": st.confirm_pill_active,
        "canvas_count": st.canvas_count,
        "generation_id": st.generation_id,
        "state": hud.state,
        "message": hud.message,
        "privacy_masked": hud.privacy_masked,
    })
}

/// Split a `+`-delimited key combination string while preserving a literal trailing `+`
/// key (e.g. `"cmd++"` -> `["cmd", "+"]`, `"ctrl+shift++"` -> `["ctrl", "shift", "+"]`).
fn split_key_combo_tokens(raw_key: &str) -> Vec<String> {
    let trimmed = raw_key.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed == "+" {
        return vec!["+".to_string()];
    }
    let mut trailing_plus = false;
    let prefix = if let Some(stripped) = trimmed.strip_suffix('+') {
        let stripped_end = stripped.trim_end();
        if let Some(before_sep) = stripped_end.strip_suffix('+') {
            trailing_plus = true;
            before_sep
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    let mut tokens: Vec<String> = prefix
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if trailing_plus {
        tokens.push("+".to_string());
    }
    tokens
}

/// Maximum duration allowed for an `execute_action` `"wait"` verb (5 seconds).
const MAX_WAIT_ACTION_MS: u64 = 5_000;

/// Parse a `"wait"` action duration in milliseconds, clamped to `[0, MAX_WAIT_ACTION_MS]`.
fn parse_wait_duration_ms(params: &serde_json::Value) -> u64 {
    if let Some(ms) = params
        .get("duration_ms")
        .or_else(|| params.get("ms"))
        .and_then(|v| v.as_u64())
    {
        return ms.min(MAX_WAIT_ACTION_MS);
    }
    if let Some(ms_f) = params
        .get("duration_ms")
        .or_else(|| params.get("ms"))
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v >= 0.0)
    {
        return (ms_f.round() as u64).min(MAX_WAIT_ACTION_MS);
    }
    if let Some(secs) = params
        .get("seconds")
        .or_else(|| params.get("duration_s"))
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v >= 0.0)
    {
        return ((secs * 1000.0).round() as u64).min(MAX_WAIT_ACTION_MS);
    }
    0
}

/// Maximum length of an application name accepted by the `"launch"` verb.
const MAX_LAUNCH_APP_NAME_CHARS: usize = 128;

/// Strictly validate an application name for `execute_action` `"launch"` so no
/// flag injection (`-a`), path traversal (`..`, `/`, `\`), or shell metacharacters can pass.
fn validate_launch_app_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("launch requires a non-empty 'app_name'".to_string());
    }
    if trimmed.chars().count() > MAX_LAUNCH_APP_NAME_CHARS {
        return Err(format!(
            "launch app_name exceeds {MAX_LAUNCH_APP_NAME_CHARS} characters"
        ));
    }
    if trimmed.starts_with('-')
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        return Err("launch app_name contains forbidden path or flag characters".to_string());
    }
    if !trimmed.chars().all(|c| {
        c.is_ascii_alphanumeric() || matches!(c, ' ' | '.' | '_' | '+' | '(' | ')' | '-')
    }) {
        return Err("launch app_name contains unsupported characters".to_string());
    }
    Ok(trimmed.to_string())
}

/// Poll interval (ms) after launching an application on macOS while waiting for activation.
#[cfg(target_os = "macos")]
const LAUNCH_ACTIVATE_POLL_INTERVAL_MS: u64 = 75;
/// Maximum wall-clock wait (ms) for a launched macOS application to become frontmost.
#[cfg(target_os = "macos")]
const LAUNCH_ACTIVATE_TIMEOUT_MS: u64 = 1_500;

/// Check whether `frontmost` matches a requested application name (case-insensitive,
/// stripping optional `.app` suffix and accepting localized name or bundle ID containment).
#[cfg(any(target_os = "macos", test))]
fn launch_target_matches_frontmost(requested: &str, frontmost: &AppWindowInfo) -> bool {
    let trimmed = requested.trim();
    let req_base = trimmed
        .strip_suffix(".app")
        .or_else(|| trimmed.strip_suffix(".APP"))
        .unwrap_or(trimmed)
        .trim()
        .to_ascii_lowercase();
    if req_base.is_empty() {
        return false;
    }
    let front_name = frontmost.app_name.trim().to_ascii_lowercase();
    if !front_name.is_empty()
        && (front_name == req_base
            || front_name.contains(&req_base)
            || (front_name.len() >= 3 && req_base.contains(&front_name)))
    {
        return true;
    }
    let front_bundle = frontmost.bundle_id.trim().to_ascii_lowercase();
    !front_bundle.is_empty() && front_bundle.contains(&req_base)
}

/// Launch a validated native desktop application by name and wait briefly for activation.
fn launch_application_native(
    app_name: &str,
    cancel_flag: Option<&AtomicBool>,
) -> Result<(), DriverError> {
    let clean_name = validate_launch_app_name(app_name).map_err(DriverError::InvalidInput)?;
    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("/usr/bin/open");
        no_console(&mut cmd);
        cmd.arg("-a").arg(&clean_name);
        let status = cmd
            .status()
            .map_err(|e| DriverError::Backend(format!("failed to launch '{clean_name}': {e}")))?;
        if !status.success() {
            return Err(DriverError::Backend(format!(
                "failed to launch '{clean_name}' (exit status: {status})"
            )));
        }
        let deadline = Instant::now() + Duration::from_millis(LAUNCH_ACTIVATE_TIMEOUT_MS);
        while Instant::now() < deadline {
            if cancel_flag.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                return Err(DriverError::Backend(
                    "emergency stop active — launch activation wait aborted".to_string(),
                ));
            }
            let frontmost = praisonai_computer_core::frontmost_app_macos();
            if launch_target_matches_frontmost(&clean_name, &frontmost) {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            std::thread::sleep(remaining.min(Duration::from_millis(LAUNCH_ACTIVATE_POLL_INTERVAL_MS)));
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = cancel_flag;
        Err(DriverError::Unsupported(format!(
            "native launch verb is unsupported on {} for '{clean_name}'",
            std::env::consts::OS
        )))
    }
}

#[cfg_attr(test, derive(Debug, PartialEq))]
enum ParsedExecuteAction {
    Input(InputAction),
    Wait(u64),
    Launch(String),
}

fn parse_execute_action_or_wait(params: &serde_json::Value) -> Result<ParsedExecuteAction, String> {
    let verb = params
        .get("verb")
        .or_else(|| params.get("action"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "execute_action requires a non-empty 'verb'".to_string())?;
    if verb == "wait" {
        return Ok(ParsedExecuteAction::Wait(parse_wait_duration_ms(params)));
    }
    if verb == "launch" {
        let raw_app = ["app_name", "target", "text"]
            .iter()
            .find_map(|k| {
                params
                    .get(*k)
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or("");
        return validate_launch_app_name(raw_app).map(ParsedExecuteAction::Launch);
    }
    parse_execute_action(params).map(ParsedExecuteAction::Input)
}

fn parse_key_modifier(token: &str) -> Option<KeyModifier> {
    match token.trim().to_ascii_lowercase().as_str() {
        "shift" | "lshift" | "rshift" | "shift_l" | "shift_r" => Some(KeyModifier::Shift),
        "ctrl" | "control" | "lctrl" | "rctrl" | "control_l" | "control_r" => {
            Some(KeyModifier::Control)
        }
        "alt" | "option" | "opt" | "lalt" | "ralt" | "alt_l" | "alt_r" => {
            Some(KeyModifier::OptionAlt)
        }
        "cmd" | "command" | "super" | "meta" | "win" | "gui" | "super_l" | "super_r" => {
            Some(KeyModifier::CommandSuper)
        }
        _ => None,
    }
}

fn extract_xy(obj: &serde_json::Value) -> Option<(f64, f64)> {
    let x = obj.get("x").and_then(|v| v.as_f64())?;
    let y = obj.get("y").and_then(|v| v.as_f64())?;
    if x.is_finite() && y.is_finite() {
        Some((x, y))
    } else {
        None
    }
}

/// Parse an `execute_action` JSON-RPC parameter object (matching `bridge.py:1564`)
/// into a strongly typed [`InputAction`].
fn parse_execute_action(params: &serde_json::Value) -> Result<InputAction, String> {
    let verb = params
        .get("verb")
        .or_else(|| params.get("action"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "execute_action requires a non-empty 'verb'".to_string())?;

    let display_id = params
        .get("display_id")
        .or_else(|| params.get("metadata").and_then(|m| m.get("display_id")))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    // `bridge.py` sends NORM1000 coordinates (`NormPoint`) by default.
    let normalized = params
        .get("normalized")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let point = params
        .get("point")
        .and_then(extract_xy)
        .or_else(|| extract_xy(params));

    match verb.as_str() {
        "click" | "left_click" => {
            let (x, y) = point.ok_or_else(|| format!("{verb} requires 'point' {{x, y}}"))?;
            Ok(InputAction::MouseClick {
                x,
                y,
                button: MouseButton::Left,
                clicks: 1,
                display_id,
                normalized,
            })
        }
        "double_click" => {
            let (x, y) = point.ok_or_else(|| "double_click requires 'point' {x, y}".to_string())?;
            Ok(InputAction::MouseClick {
                x,
                y,
                button: MouseButton::Left,
                clicks: 2,
                display_id,
                normalized,
            })
        }
        "triple_click" => {
            let (x, y) = point.ok_or_else(|| "triple_click requires 'point' {x, y}".to_string())?;
            Ok(InputAction::MouseClick {
                x,
                y,
                button: MouseButton::Left,
                clicks: 3,
                display_id,
                normalized,
            })
        }
        "right_click" => {
            let (x, y) = point.ok_or_else(|| "right_click requires 'point' {x, y}".to_string())?;
            Ok(InputAction::MouseClick {
                x,
                y,
                button: MouseButton::Right,
                clicks: 1,
                display_id,
                normalized,
            })
        }
        "middle_click" => {
            let (x, y) = point.ok_or_else(|| "middle_click requires 'point' {x, y}".to_string())?;
            Ok(InputAction::MouseClick {
                x,
                y,
                button: MouseButton::Middle,
                clicks: 1,
                display_id,
                normalized,
            })
        }
        "move" | "mouse_move" | "hover" => {
            let (x, y) = point.ok_or_else(|| format!("{verb} requires 'point' {{x, y}}"))?;
            Ok(InputAction::MouseMove {
                x,
                y,
                display_id,
                normalized,
            })
        }
        "drag" | "mouse_drag" => {
            let (from_x, from_y) =
                point.ok_or_else(|| format!("{verb} requires 'point' {{x, y}}"))?;
            let (to_x, to_y) = params
                .get("end_point")
                .and_then(extract_xy)
                .ok_or_else(|| format!("{verb} requires 'end_point' {{x, y}}"))?;
            let duration_ms = params
                .get("duration_ms")
                .and_then(|v| v.as_u64())
                .filter(|&ms| ms > 0)
                .unwrap_or(180);
            Ok(InputAction::MouseDrag {
                from_x,
                from_y,
                to_x,
                to_y,
                button: MouseButton::Left,
                duration_ms,
                display_id,
                normalized,
            })
        }
        "scroll" | "mouse_scroll" => {
            let (x, y) = point.unwrap_or((500.0, 500.0));
            let delta_x = params
                .get("delta_x")
                .and_then(|v| v.as_i64())
                .unwrap_or(0)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            let delta_y = params
                .get("delta_y")
                .and_then(|v| v.as_i64())
                .unwrap_or(0)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            Ok(InputAction::MouseScroll {
                x,
                y,
                delta_x,
                delta_y,
                display_id,
                normalized,
            })
        }
        "type" | "type_text" => {
            let text = params
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{verb} requires 'text' string"))?;
            Ok(InputAction::TypeText {
                text: text.to_string(),
            })
        }
        "press" | "key" | "key_press" | "key_combo" | "hotkey" => {
            let mut modifiers: Vec<KeyModifier> = Vec::new();
            let mut primary_key: Option<String> = None;

            if let Some(keys) = params.get("keys").and_then(|v| v.as_array()) {
                for raw in keys.iter().filter_map(|v| v.as_str()) {
                    let tok = raw.trim();
                    if tok.is_empty() {
                        continue;
                    }
                    if let Some(m) = parse_key_modifier(tok) {
                        if !modifiers.contains(&m) {
                            modifiers.push(m);
                        }
                    } else {
                        primary_key = Some(tok.to_string());
                    }
                }
            }

            if let Some(raw_key) = params
                .get("key")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if raw_key.contains('+') && raw_key.len() > 1 {
                    for tok in split_key_combo_tokens(raw_key) {
                        if let Some(m) = parse_key_modifier(&tok) {
                            if !modifiers.contains(&m) {
                                modifiers.push(m);
                            }
                        } else {
                            primary_key = Some(tok);
                        }
                    }
                } else {
                    primary_key = Some(raw_key.to_string());
                }
            }

            let key = primary_key
                .ok_or_else(|| format!("{verb} requires a non-empty 'key' or 'keys'"))?;
            Ok(InputAction::KeyCombo { key, modifiers })
        }
        other => Err(format!("unsupported action verb: {other}")),
    }
}

/// Release any held OS keyboard modifier keys so emergency stops never leave stuck modifiers.
fn release_all_modifiers_native() -> Result<(), DriverError> {
    #[cfg(target_os = "macos")]
    {
        use objc2_core_graphics::{
            CGEvent, CGEventField, CGEventFlags, CGEventSource, CGEventSourceStateID,
            CGEventTapLocation,
        };
        use praisonai_computer_core::schema::event_tag_for_pid;

        let Some(source) = CGEventSource::new(CGEventSourceStateID::HIDSystemState) else {
            return Ok(());
        };
        let tag = event_tag_for_pid(std::process::id());
        CGEventSource::set_local_events_suppression_interval(Some(&source), 0.0);
        CGEventSource::set_user_data(Some(&source), tag);
        // Command (L/R), Shift (L/R), Option (L/R), Control (L/R).
        for keycode in [55u16, 54, 56, 60, 58, 61, 59, 62] {
            if let Some(ev) = CGEvent::new_keyboard_event(Some(&source), keycode, false) {
                CGEvent::set_flags(Some(&ev), CGEventFlags(0));
                CGEvent::set_integer_value_field(
                    Some(&ev),
                    CGEventField::EventSourceUserData,
                    tag,
                );
                CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&ev));
            }
        }
        Ok(())
    }

    #[cfg(windows)]
    {
        use praisonai_computer_core::schema::event_tag_for_pid;
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, VK_CONTROL,
            VK_LWIN, VK_MENU, VK_RWIN, VK_SHIFT,
        };

        let tag = event_tag_for_pid(std::process::id()) as usize;
        let vks = [VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN];
        let mut inputs: Vec<INPUT> = vks
            .iter()
            .map(|&vk| INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: vk,
                        wScan: 0,
                        dwFlags: KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: tag,
                    },
                },
            })
            .collect();
        unsafe {
            let _ = SendInput(
                inputs.len() as u32,
                inputs.as_mut_ptr(),
                std::mem::size_of::<INPUT>() as i32,
            );
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", windows)))]
    {
        Ok(())
    }
}

/// Result of pixel-masking secure accessibility rects on a captured frame before JPEG encoding.
#[derive(Debug, Clone, Default)]
struct SecureMaskResult {
    masked: bool,
    count: usize,
    truncated: bool,
    masked_rects: Vec<serde_json::Value>,
}

/// Abstract bridge backend used by [`dispatch_bridge_rpc`] so all RPC routing logic is
/// directly unit-testable without requiring a live GUI session or real display server.
trait BridgeRpcBackend {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError>;
    fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError>;
    fn capture_app_scope(
        &self,
        _scopes: &[String],
        _display_id: Option<&str>,
    ) -> Result<ScopedCapturedFrame, CaptureError> {
        Err(CaptureError::Unsupported(
            "window-scoped capture is not available on this platform".into(),
        ))
    }
    fn mask_capture_secure_rects(
        &self,
        _frame: &mut CapturedFrame,
        _displays: &[DisplayInfo],
        _scoped_window_handle: Option<isize>,
    ) -> SecureMaskResult {
        SecureMaskResult::default()
    }
    fn dispatch_input(
        &self,
        action: &InputAction,
        displays: &[DisplayInfo],
        target_pid: Option<u32>,
    ) -> Result<(), DriverError>;
    fn release_all_modifiers(&self) -> Result<(), DriverError>;
    fn is_secure_input_active(&self) -> bool;
    fn frontmost_app(&self) -> AppWindowInfo {
        AppWindowInfo::default()
    }
    fn window_at(&self, _x: f64, _y: f64) -> AppWindowInfo {
        AppWindowInfo::default()
    }
    fn resolve_a11y_display_bounds(
        &self,
        displays: &[DisplayInfo],
        display_id: Option<&str>,
        _pid: Option<u32>,
    ) -> (f64, f64, f64, f64) {
        resolve_display_bounds(displays, display_id)
    }
    fn snapshot_a11y(
        &self,
        _pid: Option<u32>,
        _max_nodes: usize,
        _origin_x: f64,
        _origin_y: f64,
        _display_width: f64,
        _display_height: f64,
    ) -> A11ySnapshot {
        A11ySnapshot::default()
    }
    fn launch_application(&self, _app_name: &str) -> Result<(), DriverError> {
        Err(DriverError::Unsupported(
            "application launch unavailable".into(),
        ))
    }
    fn audio_start(&self, _aec_enabled: Option<bool>) -> Result<AudioEngineStatus, String> {
        Err("audio engine unavailable".into())
    }
    fn audio_stop(&self) -> AudioEngineStatus {
        AudioEngineStatus {
            running: false,
            input_device: None,
            output_device: None,
            input_sample_rate: praisonai_computer_core::audio::AUDIO_IN_SAMPLE_RATE_HZ,
            output_sample_rate: praisonai_computer_core::audio::AUDIO_OUT_SAMPLE_RATE_HZ,
            rms_level: 0.0,
            aec_enabled: true,
            generation: 0,
            last_error: None,
        }
    }
    fn audio_barge_in(&self) -> u64 {
        0
    }
    fn audio_devices(&self) -> Result<Vec<AudioDeviceInfo>, String> {
        Ok(Vec::new())
    }
    fn audio_status(&self) -> AudioEngineStatus {
        self.audio_stop()
    }
    fn voice_status_update(
        &self,
        _params: &serde_json::Value,
    ) -> Result<VoiceHudSnapshot, (i32, String)> {
        Err((-32000, "voice state unavailable".into()))
    }
    fn permissions_status(&self) -> serde_json::Value {
        os_permissions_snapshot_json()
    }
    fn request_permission(&self, kind: &str) -> serde_json::Value {
        request_os_permission(kind)
    }
    fn reset_permission(&self, kind: &str) -> serde_json::Value {
        reset_os_permission(kind)
    }
    fn park_hud_for_target(&self, _x: f64, _y: f64) -> bool {
        false
    }
    fn park_hud_for_targets(&self, targets: &[(f64, f64)]) -> bool {
        let mut parked = false;
        for &(x, y) in targets {
            if self.park_hud_for_target(x, y) {
                parked = true;
            }
        }
        parked
    }
    fn microphone_permission_status(&self) -> MicrophonePermissionState {
        check_microphone_permission()
    }
    fn request_microphone_permission_status(&self) -> MicrophonePermissionState {
        request_microphone_permission()
    }
    fn overlay_status_query(&self) -> Result<(OverlayStatus, HudTrustState), (i32, String)>;
    fn overlay_status_update(
        &self,
        params: &serde_json::Value,
    ) -> Result<(OverlayStatus, HudTrustState), (i32, String)>;
    fn is_emergency_stopped(&self) -> bool {
        false
    }
    fn current_generation_for_displays(&self, _displays: &[DisplayInfo]) -> u64 {
        1
    }
    fn active_layout_generation(&self, _displays: &[DisplayInfo]) -> Option<u64> {
        None
    }
}

fn app_window_info_to_json(info: &AppWindowInfo) -> serde_json::Value {
    serde_json::json!({
        "pid": info.pid,
        "app_name": info.app_name,
        "bundle_id": info.bundle_id,
        "window_title": info.window_title,
    })
}

fn a11y_snapshot_to_json(
    snap: &A11ySnapshot,
    origin_x: f64,
    origin_y: f64,
    display_width: f64,
    display_height: f64,
) -> serde_json::Value {
    let ox = if origin_x.is_finite() { origin_x } else { 0.0 };
    let oy = if origin_y.is_finite() { origin_y } else { 0.0 };
    let nodes: Vec<serde_json::Value> = snap
        .nodes
        .iter()
        .map(|node| {
            let bounds = NormalizedRect::from_logical_bounds(
                node.x - ox,
                node.y - oy,
                node.width,
                node.height,
                display_width,
                display_height,
            );
            serde_json::json!({
                "node_id": node.node_id,
                "ref_id": node.node_id,
                "role": node.role,
                "title": node.title,
                "name": node.title,
                "value": node.value,
                "x": node.x,
                "y": node.y,
                "width": node.width,
                "height": node.height,
                "bounds": bounds,
                "enabled": node.enabled,
                "focused": node.focused,
                "secure": node.secure,
                "pid": snap.pid,
            })
        })
        .collect();
    serde_json::json!({
        "app_name": snap.app_name,
        "bundle_id": snap.bundle_id,
        "pid": snap.pid,
        "nodes": nodes,
        "truncated": snap.truncated,
        "secure_rects": snap.secure_rects,
    })
}

fn display_bounds_tuple(d: &DisplayInfo) -> Option<(f64, f64, f64, f64)> {
    if d.width_pt.is_finite()
        && d.width_pt > 0.0
        && d.height_pt.is_finite()
        && d.height_pt > 0.0
    {
        let ox = if d.origin_x.is_finite() { d.origin_x } else { 0.0 };
        let oy = if d.origin_y.is_finite() { d.origin_y } else { 0.0 };
        Some((ox, oy, d.width_pt, d.height_pt))
    } else {
        None
    }
}

fn resolve_display_bounds(
    displays: &[DisplayInfo],
    display_id: Option<&str>,
) -> (f64, f64, f64, f64) {
    let target = praisonai_computer_core::macos::find_display_by_id(displays, display_id)
        .or_else(|| displays.iter().find(|d| d.is_primary))
        .or_else(|| displays.first());
    target
        .and_then(display_bounds_tuple)
        .unwrap_or((0.0, 0.0, 1440.0, 900.0))
}

/// When `display_id` was omitted, refine normalization bounds to the display containing the
/// snapshot's actual UI nodes so Monitor 2/3 windows never have their bounds wiped to `None`.
fn refine_a11y_bounds_for_nodes(
    displays: &[DisplayInfo],
    display_id: Option<&str>,
    snap: &A11ySnapshot,
    fallback: (f64, f64, f64, f64),
) -> (f64, f64, f64, f64) {
    if display_id.is_some() || displays.len() <= 1 {
        return fallback;
    }
    let first_center = snap.nodes.iter().find_map(|n| {
        (n.x.is_finite()
            && n.y.is_finite()
            && n.width.is_finite()
            && n.height.is_finite()
            && n.width > 0.0
            && n.height > 0.0)
            .then_some((n.x + n.width * 0.5, n.y + n.height * 0.5))
    });
    first_center
        .and_then(|center| {
            praisonai_computer_core::macos::select_active_display(displays, Some(center), None)
        })
        .and_then(display_bounds_tuple)
        .unwrap_or(fallback)
}

type LogicalPointPair = (Option<(f64, f64)>, Option<(f64, f64)>);

/// Resolve the logical desktop coordinate target(s) for pointer [`InputAction`] variants
/// so the floating HUD pill can park away before synthetic input is injected.
fn resolve_input_action_logical_targets(
    action: &InputAction,
    displays: &[DisplayInfo],
) -> LogicalPointPair {
    let to_logical = |x: f64, y: f64, display_id: Option<&str>, normalized: bool| {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        if normalized {
            let target = praisonai_computer_core::macos::find_display_by_id(displays, display_id)
                .or_else(|| displays.iter().find(|d| d.is_primary))
                .or_else(|| displays.first());
            target.map(|d| d.norm1000_to_point(x, y))
        } else {
            Some((x, y))
        }
    };

    match action {
        InputAction::MouseClick {
            x,
            y,
            display_id,
            normalized,
            ..
        }
        | InputAction::MouseMove {
            x,
            y,
            display_id,
            normalized,
        }
        | InputAction::MouseScroll {
            x,
            y,
            display_id,
            normalized,
            ..
        } => (to_logical(*x, *y, display_id.as_deref(), *normalized), None),
        InputAction::MouseDrag {
            from_x,
            from_y,
            to_x,
            to_y,
            display_id,
            normalized,
            ..
        } => (
            to_logical(*from_x, *from_y, display_id.as_deref(), *normalized),
            to_logical(*to_x, *to_y, display_id.as_deref(), *normalized),
        ),
        InputAction::TypeText { .. } | InputAction::KeyCombo { .. } => (None, None),
    }
}

/// Strictly parse the `app_scope` parameter for `capture_frame`.
///
/// Fails closed with a `-32602` invalid-params error if `app_scope` is neither `null`, a string,
/// nor an array consisting exclusively of strings — preventing malformed scopes like `[42]` or
/// `{"app": "Notepad"}` from silently degrading to a full-display capture.
fn parse_app_scope(raw: Option<&serde_json::Value>) -> Result<Vec<String>, String> {
    match raw {
        None | Some(serde_json::Value::Null) => Ok(Vec::new()),
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![trimmed.to_string()])
            }
        }
        Some(serde_json::Value::Array(items)) => {
            let mut scopes = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    serde_json::Value::String(s) => {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            scopes.push(trimmed.to_string());
                        }
                    }
                    _ => {
                        return Err(
                            "Invalid app_scope: expected string or array of strings".to_string(),
                        );
                    }
                }
            }
            Ok(scopes)
        }
        Some(_) => Err("Invalid app_scope: expected string or array of strings".to_string()),
    }
}

/// Dispatch Computer Use driver & HUD-state bridge RPCs against `backend`.
///
/// Unknown methods always fail closed with JSON-RPC `-32601` (`method not found`).
fn dispatch_bridge_rpc<B: BridgeRpcBackend>(
    backend: &B,
    req: JsonRpcRequest,
) -> JsonRpcResponse {
    match req.method.as_str() {
        "ping" => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
        "list_displays" => match backend.list_displays() {
            Ok(displays) => {
                let items: Vec<serde_json::Value> =
                    displays.iter().map(display_info_to_json).collect();
                JsonRpcResponse::ok(req.id, serde_json::Value::Array(items))
            }
            Err(e) => JsonRpcResponse::err(req.id, capture_error_code(&e), e.to_string()),
        },
        "capture_frame" => {
            // Strictly validate app_scope: malformed values fail closed with -32602, and
            // non-empty scopes must use window-scoped capture (never a full-display grab).
            let app_scopes = match parse_app_scope(req.params.get("app_scope")) {
                Ok(scopes) => scopes,
                Err(msg) => return JsonRpcResponse::err(req.id, -32602, msg),
            };
            let display_id = req
                .params
                .get("display_id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let (mut frame, scoped_window, scoped_window_handle) = if !app_scopes.is_empty() {
                match backend.capture_app_scope(&app_scopes, display_id) {
                    Ok(scoped) => (scoped.frame, Some(scoped.window), scoped.window_handle),
                    Err(e) => {
                        return JsonRpcResponse::err(
                            req.id,
                            if matches!(e, CaptureError::Unsupported(_)) {
                                -32004
                            } else {
                                capture_error_code(&e)
                            },
                            e.to_string(),
                        );
                    }
                }
            } else {
                match backend.capture_display(display_id) {
                    Ok(f) => (f, None, None),
                    Err(e) => {
                        return JsonRpcResponse::err(req.id, capture_error_code(&e), e.to_string());
                    }
                }
            };
            let displays = backend.list_displays().unwrap_or_default();
            // Redact password/secure fields in the raw RGBA/BGRA buffer BEFORE downscale/JPEG.
            let mask_res =
                backend.mask_capture_secure_rects(&mut frame, &displays, scoped_window_handle);
            let scaled = match frame.downscale_to_max_edge(BRIDGE_CAPTURE_MAX_EDGE) {
                Ok(s) => s,
                Err(e) => {
                    return JsonRpcResponse::err(req.id, capture_error_code(&e), e.to_string());
                }
            };
            let jpeg = match scaled.encode_jpeg(BRIDGE_CAPTURE_JPEG_QUALITY) {
                Ok(bytes) => bytes,
                Err(e) => {
                    return JsonRpcResponse::err(req.id, capture_error_code(&e), e.to_string());
                }
            };
            let generation_id = backend.current_generation_for_displays(&displays).max(1);
            let geom_json = displays
                .iter()
                .find(|d| d.id == frame.display_id || d.numeric_id.to_string() == frame.display_id)
                .or_else(|| displays.iter().find(|d| d.is_primary))
                .or_else(|| displays.first())
                .map(display_info_to_json)
                .unwrap_or_else(|| {
                    let scale = if frame.scale_factor.is_finite() && frame.scale_factor > 0.0 {
                        frame.scale_factor
                    } else {
                        1.0
                    };
                    serde_json::json!({
                        "display_id": frame.display_id,
                        "x": 0.0,
                        "y": 0.0,
                        "width_pt": f64::from(frame.width) / scale,
                        "height_pt": f64::from(frame.height) / scale,
                        "width_px": frame.width,
                        "height_px": frame.height,
                        "scale_factor": scale,
                        "is_primary": true,
                    })
                });
            let image_b64 = base64_encode(&jpeg);
            let mut payload = serde_json::json!({
                "geometry": geom_json,
                "image_b64": image_b64,
                "mime_type": "image/jpeg",
                "width": scaled.width,
                "height": scaled.height,
                "generation_id": generation_id,
                "capture_ntp_ms": frame.timestamp_ms,
                "display_id": frame.display_id,
                "secure_rects_masked": mask_res.masked,
                "secure_rects_count": mask_res.count,
                "secure_rects_truncated": mask_res.truncated,
                "masked_secure_rects": mask_res.masked_rects,
            });
            if let (Some(win), Some(obj)) = (scoped_window, payload.as_object_mut()) {
                obj.insert("scoped_window".to_string(), app_window_info_to_json(&win));
            }
            JsonRpcResponse::ok(req.id, payload)
        }
        "snapshot_a11y" => {
            let max_nodes = req
                .params
                .get("max_nodes")
                .and_then(|v| v.as_u64())
                .map(|n| (n as usize).clamp(1, 512))
                .unwrap_or(128);
            let pid = req
                .params
                .get("pid")
                .and_then(|v| v.as_u64())
                .and_then(|p| u32::try_from(p).ok())
                .filter(|&p| p > 0);
            let display_id = req
                .params
                .get("display_id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let displays = backend.list_displays().unwrap_or_default();
            let (ox, oy, w, h) = backend.resolve_a11y_display_bounds(&displays, display_id, pid);
            let snap = backend.snapshot_a11y(pid, max_nodes, ox, oy, w, h);
            let (ox, oy, w, h) =
                refine_a11y_bounds_for_nodes(&displays, display_id, &snap, (ox, oy, w, h));
            JsonRpcResponse::ok(req.id, a11y_snapshot_to_json(&snap, ox, oy, w, h))
        }
        "execute_action" => {
            let action_id = req
                .params
                .get("action_id")
                .or_else(|| req.params.get("metadata").and_then(|m| m.get("action_id")))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if backend.is_emergency_stopped() {
                let _ = backend.release_all_modifiers();
                return JsonRpcResponse::ok(
                    req.id,
                    serde_json::json!({
                        "success": false,
                        "action_id": action_id,
                        "message": "Emergency Stop active — input blocked until explicit restart",
                        "delivered_via": "native_driver",
                        "stale_fence": false,
                        "blocked_reason": "emergency_stop",
                        "metadata": {},
                    }),
                );
            }
            let parsed = match parse_execute_action_or_wait(&req.params) {
                Ok(a) => a,
                Err(e) => return JsonRpcResponse::err(req.id, -32602, e),
            };
            let action = match parsed {
                ParsedExecuteAction::Wait(ms) => {
                    let deadline = Instant::now() + Duration::from_millis(ms);
                    while Instant::now() < deadline {
                        if backend.is_emergency_stopped() {
                            return JsonRpcResponse::ok(
                                req.id,
                                serde_json::json!({
                                    "ok": false,
                                    "success": false,
                                    "action_id": action_id,
                                    "message": "Emergency Stop active — wait aborted",
                                    "delivered_via": "native_driver",
                                    "stale_fence": false,
                                    "blocked_reason": "emergency_stop",
                                    "metadata": {},
                                }),
                            );
                        }
                        let rem = deadline.saturating_duration_since(Instant::now());
                        std::thread::sleep(rem.min(Duration::from_millis(50)));
                    }
                    return JsonRpcResponse::ok(
                        req.id,
                        serde_json::json!({
                            "ok": true,
                            "success": true,
                            "action_id": action_id,
                            "message": "ok",
                            "delivered_via": "native_driver",
                            "stale_fence": false,
                            "blocked_reason": "",
                            "metadata": { "waited_ms": ms },
                        }),
                    );
                }
                ParsedExecuteAction::Launch(app_name) => {
                    return match backend.launch_application(&app_name) {
                        Ok(()) => JsonRpcResponse::ok(
                            req.id,
                            serde_json::json!({
                                "ok": true,
                                "success": true,
                                "action_id": action_id,
                                "message": "ok",
                                "delivered_via": "native_driver",
                                "stale_fence": false,
                                "blocked_reason": "",
                                "metadata": { "app_name": app_name },
                            }),
                        ),
                        Err(err) => JsonRpcResponse::ok(
                            req.id,
                            serde_json::json!({
                                "ok": false,
                                "success": false,
                                "action_id": action_id,
                                "message": err.to_string(),
                                "delivered_via": "native_driver",
                                "stale_fence": false,
                                "blocked_reason": driver_error_blocked_reason(&err),
                                "metadata": { "app_name": app_name },
                            }),
                        ),
                    };
                }
                ParsedExecuteAction::Input(a) => a,
            };
            let target_pid = req
                .params
                .get("target_pid")
                .and_then(|v| v.as_u64())
                .and_then(|p| u32::try_from(p).ok())
                .filter(|&p| p > 0);
            let displays = backend.list_displays().unwrap_or_default();
            let requested_generation = req
                .params
                .get("generation_id")
                .or_else(|| {
                    req.params
                        .get("metadata")
                        .and_then(|m| m.get("generation_id"))
                })
                .and_then(|v| v.as_u64())
                .filter(|&g| g > 0);
            if let (Some(req_gen), Some(cur_gen)) = (
                requested_generation,
                backend.active_layout_generation(&displays),
            ) {
                if req_gen != cur_gen {
                    return JsonRpcResponse::ok(
                        req.id,
                        serde_json::json!({
                            "success": false,
                            "action_id": action_id,
                            "message": "stale_generation_id",
                            "delivered_via": "native_driver",
                            "stale_fence": true,
                            "blocked_reason": "stale_fence",
                            "metadata": {
                                "expected_generation_id": cur_gen,
                                "received_generation_id": req_gen,
                            },
                        }),
                    );
                }
            }
            // Park the floating HUD pill away from all pointer targets (both endpoints
            // for drags) BEFORE injecting synthetic input so the capsule never swallows
            // clicks or drag destinations.
            match resolve_input_action_logical_targets(&action, &displays) {
                (Some(p1), Some(p2)) => {
                    let _ = backend.park_hud_for_targets(&[p1, p2]);
                }
                (Some(p1), None) => {
                    let _ = backend.park_hud_for_targets(&[p1]);
                }
                (None, Some(p2)) => {
                    let _ = backend.park_hud_for_targets(&[p2]);
                }
                (None, None) => {}
            }
            match backend.dispatch_input(&action, &displays, target_pid) {
                Ok(()) => JsonRpcResponse::ok(
                    req.id,
                    serde_json::json!({
                        "success": true,
                        "action_id": action_id,
                        "message": "ok",
                        "delivered_via": "native_driver",
                        "stale_fence": false,
                        "blocked_reason": "",
                        "metadata": {},
                    }),
                ),
                Err(err) => JsonRpcResponse::ok(
                    req.id,
                    serde_json::json!({
                        "success": false,
                        "action_id": action_id,
                        "message": err.to_string(),
                        "delivered_via": "native_driver",
                        "stale_fence": false,
                        "blocked_reason": driver_error_blocked_reason(&err),
                        "metadata": {},
                    }),
                ),
            }
        }
        "release_all_modifiers" => match backend.release_all_modifiers() {
            Ok(()) => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
            Err(e) => JsonRpcResponse::err(req.id, -32000, e.to_string()),
        },
        "is_secure_input_active" => {
            JsonRpcResponse::ok(req.id, serde_json::Value::Bool(backend.is_secure_input_active()))
        }
        "frontmost_app" => {
            let info = backend.frontmost_app();
            JsonRpcResponse::ok(req.id, app_window_info_to_json(&info))
        }
        "window_at" => {
            let raw_pt = req
                .params
                .get("point")
                .and_then(extract_xy)
                .or_else(|| extract_xy(&req.params));
            let Some((raw_x, raw_y)) = raw_pt else {
                return JsonRpcResponse::ok(req.id, app_window_info_to_json(&AppWindowInfo::default()));
            };
            let normalized = req.params.get("normalized").and_then(|v| v.as_bool());
            let should_convert_norm = match normalized {
                Some(true) => true,
                Some(false) => false,
                None => (0.0..=1000.0).contains(&raw_x) && (0.0..=1000.0).contains(&raw_y),
            };
            let (lx, ly) = if should_convert_norm {
                let display_id = req
                    .params
                    .get("display_id")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let displays = backend.list_displays().unwrap_or_default();
                let target =
                    praisonai_computer_core::macos::find_display_by_id(&displays, display_id)
                        .or_else(|| displays.iter().find(|d| d.is_primary))
                        .or_else(|| displays.first());
                match target {
                    Some(d) => d.norm1000_to_point(raw_x, raw_y),
                    None => (raw_x, raw_y),
                }
            } else {
                (raw_x, raw_y)
            };
            let info = backend.window_at(lx, ly);
            JsonRpcResponse::ok(req.id, app_window_info_to_json(&info))
        }
        "audio_start" | "start_audio" => {
            let aec_enabled = req.params.get("aec_enabled").and_then(|v| v.as_bool());
            match backend.audio_start(aec_enabled) {
                Ok(st) => JsonRpcResponse::ok(
                    req.id,
                    serde_json::to_value(st)
                        .unwrap_or_else(|_| serde_json::json!({ "running": true })),
                ),
                Err(e) => JsonRpcResponse::err(req.id, -32000, e),
            }
        }
        "audio_stop" | "stop_audio" => {
            let st = backend.audio_stop();
            JsonRpcResponse::ok(
                req.id,
                serde_json::to_value(st)
                    .unwrap_or_else(|_| serde_json::json!({ "running": false })),
            )
        }
        "audio_barge_in" | "barge_in_audio" => {
            let generation = backend.audio_barge_in();
            JsonRpcResponse::ok(
                req.id,
                serde_json::json!({ "ok": true, "generation": generation }),
            )
        }
        "audio_devices" => match backend.audio_devices() {
            Ok(devices) => JsonRpcResponse::ok(
                req.id,
                serde_json::to_value(devices).unwrap_or_else(|_| serde_json::json!([])),
            ),
            Err(e) => JsonRpcResponse::err(req.id, -32000, e),
        },
        "audio_status" => {
            let st = backend.audio_status();
            JsonRpcResponse::ok(
                req.id,
                serde_json::to_value(st)
                    .unwrap_or_else(|_| serde_json::json!({ "running": false })),
            )
        }
        "voice_status" | "overlay_voice" => match backend.voice_status_update(&req.params) {
            Ok(snap) => JsonRpcResponse::ok(
                req.id,
                serde_json::json!({
                    "ok": true,
                    "active": snap.active,
                    "voice_state": snap.voice_state,
                    "caption": snap.caption,
                }),
            ),
            Err((code, msg)) => JsonRpcResponse::err(req.id, code, msg),
        },
        "permissions" | "get_permissions" => {
            JsonRpcResponse::ok(req.id, backend.permissions_status())
        }
        "request_permission" => {
            let kind = req
                .params
                .get("kind")
                .or_else(|| req.params.get("permission"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("");
            JsonRpcResponse::ok(req.id, backend.request_permission(kind))
        }
        "reset_permission" => {
            let kind = req
                .params
                .get("kind")
                .or_else(|| req.params.get("permission"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("");
            JsonRpcResponse::ok(req.id, backend.reset_permission(kind))
        }
        "microphone_permission" => {
            let mic = backend.microphone_permission_status();
            JsonRpcResponse::ok(
                req.id,
                serde_json::json!({
                    "microphone": mic_permission_to_str(mic),
                    "granted": mic == MicrophonePermissionState::Granted,
                }),
            )
        }
        "request_microphone_permission" => {
            let mic = backend.request_microphone_permission_status();
            JsonRpcResponse::ok(
                req.id,
                serde_json::json!({
                    "microphone": mic_permission_to_str(mic),
                    "granted": mic == MicrophonePermissionState::Granted,
                }),
            )
        }
        "overlay_status" | "overlay.status" => {
            let res = if overlay::has_hud_state_update(&req.params) {
                backend.overlay_status_update(&req.params)
            } else {
                backend.overlay_status_query()
            };
            match res {
                Ok((st, hud)) => {
                    JsonRpcResponse::ok(req.id, overlay_status_response_json(&st, &hud))
                }
                Err((code, msg)) => JsonRpcResponse::err(req.id, code, msg),
            }
        }
        "overlay_set_state" | "overlay.set_state" | "hud_state" => {
            match backend.overlay_status_update(&req.params) {
                Ok((st, hud)) => {
                    JsonRpcResponse::ok(req.id, overlay_status_response_json(&st, &hud))
                }
                Err((code, msg)) => JsonRpcResponse::err(req.id, code, msg),
            }
        }
        other => JsonRpcResponse::err(req.id, -32601, format!("method not found: {other}")),
    }
}

/// Serialize a [`ConfirmDecision`] into the JSON-RPC `confirm_request` response shape.
fn confirm_decision_to_json(decision: &ConfirmDecision) -> serde_json::Value {
    let timed_out = decision.reason == "timeout";
    let decision_str = if decision.approved {
        "allow"
    } else if timed_out {
        "timeout"
    } else {
        "deny"
    };
    serde_json::json!({
        "action_id": decision.action_id,
        "request_id": decision.action_id,
        "approved": decision.approved,
        "decision": decision_str,
        "timed_out": timed_out,
        "physical_verified": decision.approved,
        "reason": decision.reason,
    })
}

/// Default bridge handler wired to the live Tokio `BridgeServer`.
/// Holds long-lived platform capture/input drivers initialized once at startup.
struct DesktopBridgeHandler {
    app: tauri::AppHandle,
    audio: Arc<AudioDuplexEngine>,
    bridge_handle: OnceLock<Weak<BridgeServerHandle>>,
    #[cfg(target_os = "macos")]
    preemption_monitor: Arc<praisonai_computer_core::macos::tap::MacPreemptionMonitor>,
    #[cfg(target_os = "macos")]
    capture: praisonai_computer_core::macos::capture::MacCaptureDriver,
    #[cfg(target_os = "macos")]
    input: praisonai_computer_core::macos::input::MacInputDriver,
    #[cfg(windows)]
    capture: praisonai_computer_core::windows::WinCaptureDriver,
    #[cfg(windows)]
    input: praisonai_computer_core::windows::WinInputDriver,
    #[cfg(target_os = "linux")]
    driver: praisonai_computer_core::linux::LinuxDriver,
}

impl DesktopBridgeHandler {
    fn new(
        app: tauri::AppHandle,
        audio: Arc<AudioDuplexEngine>,
        #[cfg(target_os = "macos")] preemption_monitor: Arc<
            praisonai_computer_core::macos::tap::MacPreemptionMonitor,
        >,
        #[cfg(target_os = "macos")] emergency_stopped: Arc<AtomicBool>,
    ) -> Self {
        Self {
            app,
            audio,
            bridge_handle: OnceLock::new(),
            #[cfg(target_os = "macos")]
            preemption_monitor,
            #[cfg(target_os = "macos")]
            capture: praisonai_computer_core::macos::capture::MacCaptureDriver::default(),
            #[cfg(target_os = "macos")]
            input: praisonai_computer_core::macos::input::MacInputDriver::default()
                .with_cancel_flag(emergency_stopped),
            #[cfg(windows)]
            capture: praisonai_computer_core::windows::WinCaptureDriver::default(),
            #[cfg(windows)]
            input: praisonai_computer_core::windows::WinInputDriver::default(),
            #[cfg(target_os = "linux")]
            driver: praisonai_computer_core::linux::LinuxDriver::default(),
        }
    }

    fn set_bridge_handle(&self, handle: Weak<BridgeServerHandle>) {
        let _ = self.bridge_handle.set(handle);
    }
}

/// Finalize `(secure_rects_masked, masked_count)` after an Accessibility secure-field scan.
///
/// Any discovered secure rects are always redacted in-place, but if the scan was truncated
/// (`truncated == true`), completeness cannot be guaranteed so `secure_rects_masked` must
/// report `false` fail-closed.
#[cfg(any(target_os = "macos", windows, test))]
const fn finalize_secure_rect_mask_status(truncated: bool, masked_count: usize) -> (bool, usize) {
    (!truncated, masked_count)
}

/// Finalize `(secure_rects_masked, masked_count, truncated)` for Windows UIA masking.
///
/// Scoped single-window captures scan the exact captured HWND, so completeness equals `!truncated`.
/// Full-display captures only scan the foreground window and cannot guarantee coverage of other
/// visible windows, so any discovered foreground rects are redacted while `masked` stays `false`.
#[cfg(any(windows, test))]
const fn finalize_windows_secure_mask_status(
    is_scoped_window: bool,
    scan_truncated: bool,
    masked_count: usize,
) -> (bool, usize, bool) {
    if is_scoped_window {
        let (masked, count) = finalize_secure_rect_mask_status(scan_truncated, masked_count);
        (masked, count, scan_truncated)
    } else {
        (false, masked_count, scan_truncated)
    }
}

impl BridgeRpcBackend for DesktopBridgeHandler {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        #[cfg(target_os = "macos")]
        {
            self.capture.list_displays()
        }
        #[cfg(windows)]
        {
            self.capture.list_displays()
        }
        #[cfg(target_os = "linux")]
        {
            self.driver.list_displays()
        }
        #[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
        {
            Err(CaptureError::Unsupported(
                "native capture driver unavailable on this platform".into(),
            ))
        }
    }

    fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        #[cfg(target_os = "macos")]
        {
            self.capture.capture_display(display_id)
        }
        #[cfg(windows)]
        {
            self.capture.capture_display(display_id)
        }
        #[cfg(target_os = "linux")]
        {
            self.driver.capture_display(display_id)
        }
        #[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
        {
            let _ = display_id;
            Err(CaptureError::Unsupported(
                "native capture driver unavailable on this platform".into(),
            ))
        }
    }

    fn capture_app_scope(
        &self,
        scopes: &[String],
        display_id: Option<&str>,
    ) -> Result<ScopedCapturedFrame, CaptureError> {
        #[cfg(windows)]
        {
            self.capture.capture_app_scope(scopes, display_id)
        }
        #[cfg(not(windows))]
        {
            let _ = (scopes, display_id);
            Err(CaptureError::Unsupported(
                "window-scoped capture is not available on this platform".into(),
            ))
        }
    }

    fn mask_capture_secure_rects(
        &self,
        frame: &mut CapturedFrame,
        displays: &[DisplayInfo],
        scoped_window_handle: Option<isize>,
    ) -> SecureMaskResult {
        #[cfg(target_os = "macos")]
        {
            let _ = scoped_window_handle;
            use praisonai_computer_core::macos::permissions::check_accessibility_permission;
            use praisonai_computer_core::macos::security::{mask_frame_secure_rects, SecureRect};

            if check_accessibility_permission() != PermissionState::Granted {
                return SecureMaskResult::default();
            }
            let (origin_x, origin_y, disp_w, disp_h) = displays
                .iter()
                .find(|d| d.id == frame.display_id || d.numeric_id.to_string() == frame.display_id)
                .or_else(|| displays.iter().find(|d| d.is_primary))
                .or_else(|| displays.first())
                .map(|d| (d.origin_x, d.origin_y, d.width_pt, d.height_pt))
                .unwrap_or_else(|| {
                    let scale = if frame.scale_factor.is_finite() && frame.scale_factor > 0.0 {
                        frame.scale_factor
                    } else {
                        1.0
                    };
                    (
                        0.0,
                        0.0,
                        f64::from(frame.width) / scale,
                        f64::from(frame.height) / scale,
                    )
                });
            let scan = praisonai_computer_core::macos::scan_secure_rects_macos_for_display(
                None,
                (origin_x, origin_y, disp_w, disp_h),
            );
            let truncated = scan.truncated;
            if scan.secure_rects.is_empty() {
                let (masked, count) = finalize_secure_rect_mask_status(truncated, 0);
                return SecureMaskResult {
                    masked,
                    count,
                    truncated,
                    masked_rects: Vec::new(),
                };
            }
            let mut pixel_rects: Vec<SecureRect> = Vec::with_capacity(scan.secure_rects.len());
            let mut masked_rects: Vec<serde_json::Value> =
                Vec::with_capacity(scan.secure_rects.len());
            for nr in scan.secure_rects {
                let (px, py, pw, ph) = nr.to_pixel_bounds(frame.width, frame.height);
                if pw > 0 && ph > 0 {
                    pixel_rects.push(SecureRect::new(px, py, pw, ph));
                    masked_rects.push(serde_json::json!({
                        "x": nr.x,
                        "y": nr.y,
                        "width": nr.width,
                        "height": nr.height,
                    }));
                }
            }
            let masked_count = pixel_rects.len();
            if masked_count > 0 {
                mask_frame_secure_rects(frame, &pixel_rects);
            }
            let (masked, count) = finalize_secure_rect_mask_status(truncated, masked_count);
            SecureMaskResult {
                masked,
                count,
                truncated,
                masked_rects,
            }
        }
        #[cfg(windows)]
        {
            use praisonai_computer_core::windows::uia::{
                mask_uia_password_rects, scan_window_password_nodes_windows,
                uia_password_rects_to_norm1000,
            };

            let target_display = displays
                .iter()
                .find(|d| d.id == frame.display_id || d.numeric_id.to_string() == frame.display_id)
                .or_else(|| displays.iter().find(|d| d.is_primary))
                .or_else(|| displays.first());
            let (origin_x, origin_y) = target_display
                .map(|d| (d.origin_x.round() as i32, d.origin_y.round() as i32))
                .unwrap_or((0, 0));

            let is_scoped = scoped_window_handle.is_some();
            let scan = scan_window_password_nodes_windows(scoped_window_handle);
            if scan.nodes.is_empty() {
                let (masked, count, truncated) =
                    finalize_windows_secure_mask_status(is_scoped, scan.truncated, 0);
                return SecureMaskResult {
                    masked,
                    count,
                    truncated,
                    masked_rects: Vec::new(),
                };
            }
            let _ = mask_uia_password_rects(frame, origin_x, origin_y, &scan.nodes);
            let norm_rects = uia_password_rects_to_norm1000(
                &scan.nodes,
                target_display,
                frame.width,
                frame.height,
            );
            let masked_rects: Vec<serde_json::Value> = norm_rects
                .into_iter()
                .map(|nr| {
                    serde_json::json!({
                        "x": nr.x,
                        "y": nr.y,
                        "width": nr.width,
                        "height": nr.height,
                    })
                })
                .collect();
            let (masked, count, truncated) = finalize_windows_secure_mask_status(
                is_scoped,
                scan.truncated,
                masked_rects.len(),
            );
            SecureMaskResult {
                masked,
                count,
                truncated,
                masked_rects,
            }
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            let _ = (frame, displays, scoped_window_handle);
            SecureMaskResult::default()
        }
    }

    fn frontmost_app(&self) -> AppWindowInfo {
        #[cfg(target_os = "macos")]
        {
            praisonai_computer_core::frontmost_app_macos()
        }
        #[cfg(windows)]
        {
            praisonai_computer_core::frontmost_app_windows()
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            AppWindowInfo::default()
        }
    }

    fn window_at(&self, x: f64, y: f64) -> AppWindowInfo {
        #[cfg(target_os = "macos")]
        {
            praisonai_computer_core::window_at_macos(x, y)
        }
        #[cfg(windows)]
        {
            praisonai_computer_core::window_at_windows(x, y)
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            let _ = (x, y);
            AppWindowInfo::default()
        }
    }

    fn resolve_a11y_display_bounds(
        &self,
        displays: &[DisplayInfo],
        display_id: Option<&str>,
        pid: Option<u32>,
    ) -> (f64, f64, f64, f64) {
        if display_id.is_some() {
            return resolve_display_bounds(displays, display_id);
        }
        #[cfg(target_os = "macos")]
        {
            if let Some(active) =
                praisonai_computer_core::macos::active_display_for_pid_macos(displays, pid)
            {
                if let Some(bounds) = display_bounds_tuple(active) {
                    return bounds;
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = pid;
        resolve_display_bounds(displays, None)
    }

    fn snapshot_a11y(
        &self,
        pid: Option<u32>,
        max_nodes: usize,
        origin_x: f64,
        origin_y: f64,
        display_width: f64,
        display_height: f64,
    ) -> A11ySnapshot {
        #[cfg(target_os = "macos")]
        {
            praisonai_computer_core::snapshot_a11y_macos_for_display(
                pid,
                max_nodes,
                origin_x,
                origin_y,
                display_width,
                display_height,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (pid, max_nodes, origin_x, origin_y, display_width, display_height);
            A11ySnapshot::default()
        }
    }

    fn launch_application(&self, app_name: &str) -> Result<(), DriverError> {
        let cancel_flag = self
            .app
            .try_state::<AppState>()
            .map(|s| Arc::clone(&s.emergency_stopped));
        launch_application_native(app_name, cancel_flag.as_deref())
    }

    fn audio_start(&self, aec_enabled: Option<bool>) -> Result<AudioEngineStatus, String> {
        let app_state = self.app.try_state::<AppState>();
        let _lifecycle_guard = app_state
            .as_ref()
            .map(|state| begin_session_transition(&state.lifecycle_lock, &state.session_gate));
        if let Some(enabled) = aec_enabled {
            self.audio.set_aec_enabled(enabled);
        }
        let weak_handle = self.bridge_handle.get().cloned();
        let app = self.app.clone();
        let on_mic_frame: Arc<dyn Fn(MediaFrame) + Send + Sync> = Arc::new(move |frame| {
            if let Some(handle) = weak_handle.as_ref().and_then(Weak::upgrade) {
                let _ = handle.send_audio(frame);
                return;
            }
            if let Some(state) = app.try_state::<AppState>() {
                if let Some(handle) = state
                    .bridge_server
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                {
                    let _ = handle.send_audio(frame);
                }
            }
        });
        self.audio.start(on_mic_frame)
    }

    fn audio_stop(&self) -> AudioEngineStatus {
        self.audio.stop()
    }

    fn audio_barge_in(&self) -> u64 {
        self.audio.flush_barge_in()
    }

    fn audio_devices(&self) -> Result<Vec<AudioDeviceInfo>, String> {
        list_audio_devices()
    }

    fn audio_status(&self) -> AudioEngineStatus {
        self.audio.status()
    }

    fn voice_status_update(
        &self,
        params: &serde_json::Value,
    ) -> Result<VoiceHudSnapshot, (i32, String)> {
        let Some(state) = self.app.try_state::<AppState>() else {
            return Err((-32000, "app state unavailable".into()));
        };
        let (snap, state_event, transcript_event) =
            apply_voice_state_update(&state.voice_state, params);
        if snap.active && !state.safe_mode && self.app.get_webview_window(HUD_LABEL).is_none() {
            let (_lifecycle_guard, epoch) =
                begin_session_transition(&state.lifecycle_lock, &state.session_gate);
            if self.app.get_webview_window(HUD_LABEL).is_none() {
                let opened = overlay::open_overlay(&self.app, &state.overlay).is_ok();
                if opened && !is_current_session_epoch(&state.session_gate, epoch) {
                    let _ = overlay::close_overlay_stopped(&self.app, &state.overlay);
                } else if opened {
                    reset_preemption_for_session_resume(&state);
                    #[cfg(target_os = "macos")]
                    register_overlay_windows_for_preemption(&self.app, &self.preemption_monitor);
                }
            }
        }
        let _ = self
            .app
            .emit_to(HUD_LABEL, "computer-voice-state", &state_event);
        let _ = self
            .app
            .emit_to("main", "computer-voice-state", &state_event);
        if let Some(ref tr_event) = transcript_event {
            let _ = self
                .app
                .emit_to(HUD_LABEL, "computer-voice-transcript", tr_event);
            let _ = self
                .app
                .emit_to("main", "computer-voice-transcript", tr_event);
        }
        Ok(snap)
    }

    fn park_hud_for_target(&self, x: f64, y: f64) -> bool {
        self.park_hud_for_targets(&[(x, y)])
    }

    fn park_hud_for_targets(&self, targets: &[(f64, f64)]) -> bool {
        self.app
            .try_state::<AppState>()
            .and_then(|state| {
                #[cfg(target_os = "windows")]
                {
                    let scale = state.overlay.primary_scale_factor();
                    let scaled: Vec<(f64, f64)> = targets
                        .iter()
                        .map(|&(x, y)| overlay::scale_physical_target_to_logical(x, y, scale))
                        .collect();
                    overlay::park_hud_for_targets(&self.app, &state.overlay, &scaled)
                }
                #[cfg(not(target_os = "windows"))]
                {
                    overlay::park_hud_for_targets(&self.app, &state.overlay, targets)
                }
            })
            .is_some()
    }

    fn dispatch_input(
        &self,
        action: &InputAction,
        displays: &[DisplayInfo],
        target_pid: Option<u32>,
    ) -> Result<(), DriverError> {
        if let Some(state) = self.app.try_state::<AppState>() {
            mark_motor_active(&state);
        }
        let result = {
            #[cfg(target_os = "macos")]
            {
                if let Some(pid) = target_pid {
                    self.input
                        .clone()
                        .with_private_target(pid, None)
                        .dispatch(action, displays)
                } else {
                    self.input.dispatch(action, displays)
                }
            }
            #[cfg(windows)]
            {
                let _ = target_pid;
                self.input.dispatch(action, displays)
            }
            #[cfg(target_os = "linux")]
            {
                let _ = target_pid;
                self.driver.dispatch(action, displays)
            }
            #[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
            {
                let _ = (action, displays, target_pid);
                Err(DriverError::Unsupported(
                    "native input driver unavailable on this platform".into(),
                ))
            }
        };
        if result.is_ok() {
            if let Some(state) = self.app.try_state::<AppState>() {
                mark_motor_active(&state);
            }
        }
        result
    }

    fn release_all_modifiers(&self) -> Result<(), DriverError> {
        release_all_modifiers_native()
    }

    fn is_secure_input_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.input.is_secure_input_active()
        }
        #[cfg(windows)]
        {
            self.input.is_secure_input_active()
        }
        #[cfg(target_os = "linux")]
        {
            self.driver.is_secure_input_active()
        }
        #[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
        {
            false
        }
    }

    fn overlay_status_query(&self) -> Result<(OverlayStatus, HudTrustState), (i32, String)> {
        let Some(state) = self.app.try_state::<AppState>() else {
            return Err((-32000, "app state unavailable".into()));
        };
        Ok((
            overlay::status(&self.app, &state.overlay),
            state.overlay.hud_state(),
        ))
    }

    fn overlay_status_update(
        &self,
        params: &serde_json::Value,
    ) -> Result<(OverlayStatus, HudTrustState), (i32, String)> {
        let Some(state) = self.app.try_state::<AppState>() else {
            return Err((-32000, "app state unavailable".into()));
        };
        let prev_state = state.overlay.hud_state().state;
        let hud = overlay::emit_hud_state(&self.app, &state.overlay, params);
        if hud.state == "drive" && prev_state != "drive" {
            reset_preemption_for_session_resume(&state);
        }
        // Never clear `emergency_stopped` from untrusted bridge RPCs; only latch it on stop.
        if hud.state == "stopped" {
            let _epoch = state
                .session_gate
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.emergency_stopped.store(true, Ordering::SeqCst);
        }
        tray::set_computer_status(&self.app, tray_status_for_hud_state(&hud.state));
        Ok((overlay::status(&self.app, &state.overlay), hud))
    }

    fn is_emergency_stopped(&self) -> bool {
        self.app
            .try_state::<AppState>()
            .is_some_and(|s| s.emergency_stopped.load(Ordering::SeqCst))
    }

    fn current_generation_for_displays(&self, displays: &[DisplayInfo]) -> u64 {
        self.app
            .try_state::<AppState>()
            .map(|s| advance_layout_fence(&s.layout_fence, displays))
            .unwrap_or(1)
    }

    fn active_layout_generation(&self, displays: &[DisplayInfo]) -> Option<u64> {
        self.app
            .try_state::<AppState>()
            .and_then(|s| current_layout_fence_if_captured(&s.layout_fence, displays))
    }
}

impl BridgeHandler for DesktopBridgeHandler {
    fn on_rpc(&self, req: JsonRpcRequest) -> JsonRpcResponse {
        match req.method.as_str() {
            "stop" => {
                let session_id = req
                    .params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let reason = req
                    .params
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("rpc");
                let stop_token = self.on_stop_immediate(session_id, reason);
                self.on_stop_with_token(session_id, reason, stop_token);
                JsonRpcResponse::ok(req.id, serde_json::json!({ "stopped": true }))
            }
            "overlay_open" | "overlay.open" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                if state.safe_mode {
                    return JsonRpcResponse::err(req.id, -32003, "overlay disabled in safe mode");
                }
                let (_lifecycle_guard, epoch) =
                    begin_session_transition(&state.lifecycle_lock, &state.session_gate);
                match overlay::open_overlay(&self.app, &state.overlay) {
                    Ok(st) => {
                        if !is_current_session_epoch(&state.session_gate, epoch) {
                            let _ = overlay::close_overlay_stopped(&self.app, &state.overlay);
                            return JsonRpcResponse::err(
                                req.id,
                                -32004,
                                "overlay open superseded by newer stop or session transition",
                            );
                        }
                        if tray::current_computer_status() == ComputerTrayStatus::Idle {
                            tray::set_computer_status(&self.app, ComputerTrayStatus::Observing);
                        }
                        reset_preemption_for_session_resume(&state);
                        #[cfg(target_os = "macos")]
                        start_macos_preemption_monitor(&self.app, &self.preemption_monitor);
                        JsonRpcResponse::ok(
                            req.id,
                            serde_json::to_value(st)
                                .unwrap_or_else(|_| serde_json::json!({ "ok": true })),
                        )
                    }
                    Err(e) => JsonRpcResponse::err(req.id, -32000, e),
                }
            }
            "overlay_close" | "overlay.close" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                let (_lifecycle_guard, _epoch) =
                    begin_session_transition(&state.lifecycle_lock, &state.session_gate);
                #[cfg(target_os = "macos")]
                stop_macos_preemption_monitor(&self.preemption_monitor);
                match overlay::close_overlay(&self.app, &state.overlay) {
                    Ok(st) => {
                        tray::set_computer_status(&self.app, ComputerTrayStatus::Idle);
                        JsonRpcResponse::ok(
                            req.id,
                            serde_json::to_value(st)
                                .unwrap_or_else(|_| serde_json::json!({ "ok": true })),
                        )
                    }
                    Err(e) => JsonRpcResponse::err(req.id, -32000, e),
                }
            }
            "overlay_annotate" | "overlay.annotate" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                if state.safe_mode {
                    return JsonRpcResponse::err(req.id, -32003, "overlay disabled in safe mode");
                }
                match overlay::emit_annotation(&self.app, &state.overlay, req.params) {
                    Ok(()) => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
                    Err(e) => JsonRpcResponse::err(req.id, -32000, e),
                }
            }
            "overlay_highlight" | "overlay.highlight" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                if state.safe_mode {
                    return JsonRpcResponse::err(req.id, -32003, "overlay disabled in safe mode");
                }
                let mut payload = req.params;
                if let Some(obj) = payload.as_object_mut() {
                    if !obj.contains_key("type") && !obj.contains_key("kind") {
                        obj.insert("type".into(), serde_json::Value::String("highlight".into()));
                    }
                }
                match overlay::emit_annotation(&self.app, &state.overlay, payload) {
                    Ok(()) => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
                    Err(e) => JsonRpcResponse::err(req.id, -32000, e),
                }
            }
            "overlay_point" | "overlay.point" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                if state.safe_mode {
                    return JsonRpcResponse::err(req.id, -32003, "overlay disabled in safe mode");
                }
                let mut payload = req.params;
                if let Some(obj) = payload.as_object_mut() {
                    if !obj.contains_key("type") && !obj.contains_key("kind") {
                        obj.insert("type".into(), serde_json::Value::String("point".into()));
                    }
                }
                match overlay::emit_annotation(&self.app, &state.overlay, payload) {
                    Ok(()) => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
                    Err(e) => JsonRpcResponse::err(req.id, -32000, e),
                }
            }
            "overlay_cursor" | "overlay.cursor" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                if state.safe_mode {
                    return JsonRpcResponse::err(req.id, -32003, "overlay disabled in safe mode");
                }
                match overlay::emit_cursor(&self.app, &state.overlay, req.params) {
                    Ok(()) => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
                    Err(e) => JsonRpcResponse::err(req.id, -32000, e),
                }
            }
            "overlay_clear" | "overlay.clear" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                let display_id = req.params.get("display_id").and_then(|v| v.as_str());
                let annotation_id = req
                    .params
                    .get("annotation_id")
                    .or_else(|| req.params.get("id"))
                    .and_then(|v| v.as_str());
                match overlay::emit_clear(&self.app, &state.overlay, display_id, annotation_id) {
                    Ok(()) => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
                    Err(e) => JsonRpcResponse::err(req.id, -32000, e),
                }
            }
            "confirm_request" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                if state.safe_mode {
                    return JsonRpcResponse::err(req.id, -32003, "overlay disabled in safe mode");
                }
                let payload = match serde_json::from_value::<ConfirmPillPayload>(req.params.clone())
                {
                    Ok(p) => p.normalized(),
                    Err(e) => {
                        return JsonRpcResponse::err(
                            req.id,
                            -32602,
                            format!("invalid confirm_request params: {e}"),
                        );
                    }
                };
                let action_id = payload.effective_id().to_string();
                let timeout = Duration::from_secs_f64(payload.timeout_s.clamp(0.1, 300.0));
                let on_escape = make_escape_cancel_callback(self.app.clone(), action_id.clone());

                let (rx, mut restored_pid_rx) = match overlay::show_confirm_pill(
                    &self.app,
                    &state.overlay,
                    payload,
                    on_escape,
                ) {
                    Ok((_st, rx, restored_pid_rx)) => (rx, restored_pid_rx),
                    Err(e) => return JsonRpcResponse::err(req.id, -32000, e),
                };
                #[cfg(target_os = "macos")]
                register_overlay_windows_for_preemption(&self.app, &self.preemption_monitor);

                let waited =
                    tauri::async_runtime::block_on(async move { tokio::time::timeout(timeout, rx).await });
                let decision = match waited {
                    Ok(Ok(dec)) => dec,
                    Ok(Err(_)) => ConfirmDecision {
                        action_id,
                        approved: false,
                        reason: "cancelled".into(),
                    },
                    Err(_elapsed) => {
                        overlay::cancel_pending_confirm_if_matches(
                            &self.app,
                            &state.overlay,
                            &action_id,
                            "timeout",
                        );
                        ConfirmDecision {
                            action_id,
                            approved: false,
                            reason: "timeout".into(),
                        }
                    }
                };
                if decision.approved {
                    if let Some(restored_pid) = restored_pid_rx.try_recv().ok().flatten() {
                        let _ = praisonai_desktop_core::computer::panel_macos::wait_for_frontmost_pid(
                            restored_pid,
                            Duration::from_millis(300),
                        );
                    }
                }
                JsonRpcResponse::ok(req.id, confirm_decision_to_json(&decision))
            }
            "dismiss_confirm" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                let reason = req
                    .params
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("dismissed");
                let target_id = req
                    .params
                    .get("action_id")
                    .or_else(|| req.params.get("request_id"))
                    .and_then(|v| v.as_str());
                let cancelled = match target_id {
                    Some(id) if !id.is_empty() => overlay::cancel_pending_confirm_if_matches(
                        &self.app,
                        &state.overlay,
                        id,
                        reason,
                    ),
                    _ => overlay::cancel_pending_confirm(&self.app, &state.overlay, reason),
                };
                JsonRpcResponse::ok(
                    req.id,
                    serde_json::json!({ "ok": true, "dismissed": cancelled.is_some() }),
                )
            }
            "overlay.confirm" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                if state.safe_mode {
                    return JsonRpcResponse::err(req.id, -32003, "overlay disabled in safe mode");
                }
                match serde_json::from_value::<ConfirmPillRequest>(req.params.clone()) {
                    Ok(confirm_req) => {
                        let on_escape = make_escape_cancel_callback(
                            self.app.clone(),
                            confirm_req.action_id.clone(),
                        );
                        match overlay::show_confirm(
                            &self.app,
                            &state.overlay,
                            confirm_req,
                            on_escape,
                        ) {
                            Ok(st) => JsonRpcResponse::ok(
                                req.id,
                                serde_json::to_value(st)
                                    .unwrap_or_else(|_| serde_json::json!({ "ok": true })),
                            ),
                            Err(e) => JsonRpcResponse::err(req.id, -32000, e),
                        }
                    }
                    Err(e) => {
                        JsonRpcResponse::err(req.id, -32602, format!("invalid confirm params: {e}"))
                    }
                }
            }
            _ => dispatch_bridge_rpc(self, req),
        }
    }

    fn on_stop_immediate(&self, _session_id: &str, reason: &str) -> u64 {
        let is_emergency = !is_normal_user_stop_reason(reason);
        if let Some(state) = self.app.try_state::<AppState>() {
            return latch_emergency_stop_atomic(
                &state.session_gate,
                &state.emergency_stopped,
                is_emergency,
            );
        }
        0
    }

    fn on_stop(&self, session_id: &str, reason: &str) {
        self.on_stop_with_token(session_id, reason, 0);
    }

    fn on_stop_with_token(&self, session_id: &str, reason: &str, stop_token: u64) {
        let is_emergency = !is_normal_user_stop_reason(reason);
        let app_state = self.app.try_state::<AppState>();
        let ran_teardown = if let Some(ref state) = app_state {
            run_for_epoch(
                &state.lifecycle_lock,
                &state.session_gate,
                stop_token,
                || {
                    // `run_for_epoch` holds `lifecycle_lock` and verified that
                    // no newer session transition advanced `session_gate` past
                    // `stop_token` (or `stop_token == 0` for legacy callers).
                    // Re-checking under `session_gate` ensures a legacy
                    // `stop_token == 0` caller still latches while guaranteeing
                    // we can never undo a newer resume.
                    if is_emergency {
                        let epoch = state
                            .session_gate
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if stop_token == 0 || *epoch == stop_token {
                            state.emergency_stopped.store(true, Ordering::SeqCst);
                        }
                    }
                    let _ = self.audio.stop();
                    #[cfg(target_os = "macos")]
                    stop_macos_preemption_monitor(&self.preemption_monitor);
                    let _ = release_all_modifiers_native();
                    if is_emergency || state.emergency_stopped.load(Ordering::SeqCst) {
                        let _ = overlay::close_overlay_stopped(&self.app, &state.overlay);
                    } else {
                        let _ = overlay::close_overlay(&self.app, &state.overlay);
                    }
                    tray::set_computer_status(&self.app, ComputerTrayStatus::Idle);
                },
            )
            .is_some()
        } else {
            let _ = self.audio.stop();
            #[cfg(target_os = "macos")]
            stop_macos_preemption_monitor(&self.preemption_monitor);
            let _ = release_all_modifiers_native();
            tray::set_computer_status(&self.app, ComputerTrayStatus::Idle);
            true
        };
        if !ran_teardown {
            return;
        }
        let _ = self.app.emit_to(
            "main",
            "computer-stop",
            serde_json::json!({
                "session_id": session_id,
                "reason": reason,
            }),
        );
    }

    fn on_media(&self, frame: MediaFrame) {
        if frame.kind == MediaFrameKind::Pcm24kOut {
            if let Err(err) = self.audio.enqueue_playback_media_frame(&frame) {
                eprintln!("[praisonai] failed to enqueue playback PCM24k frame: {err}");
            }
        }
    }
}

/// Returns `true` for normal, non-emergency session stop reasons (such as the user
/// clicking Stop in the session controls) so they do not latch a stale `emergency_stopped`
/// flag across future sessions, while real emergency stops (`emergency_stop`, `hotkey`,
/// `tray`, `hud`, `command`, `rpc`, etc.) always latch fail-closed.
fn is_normal_user_stop_reason(reason: &str) -> bool {
    matches!(
        reason.trim().to_ascii_lowercase().as_str(),
        "user" | "normal" | "session_stop" | "completed"
    )
}

fn endpoint_to_string(endpoint: &IpcEndpoint) -> String {
    match endpoint {
        IpcEndpoint::UnixSocket(path) => path.display().to_string(),
        IpcEndpoint::WindowsNamedPipe(name) => name.clone(),
    }
}

fn require_main_window(window: &tauri::WebviewWindow) -> Result<(), String> {
    if window.label() != "main" {
        return Err("forbidden: main window only".into());
    }
    Ok(())
}

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn launch_health_file() -> PathBuf {
    let base = user_data_dir().unwrap_or_else(std::env::temp_dir);
    praisonai_desktop_core::startup_log::launch_health_path(&base)
}

fn mark_launch_ready() {
    use praisonai_desktop_core::startup_log::{
        load_launch_health, record_ready, save_launch_health,
    };
    let path = launch_health_file();
    let mut health = load_launch_health(&path);
    record_ready(&mut health);
    let _ = save_launch_health(&path, &health);
}

fn mark_launch_crash() {
    use praisonai_desktop_core::startup_log::{
        load_launch_health, record_crash, save_launch_health,
    };
    let path = launch_health_file();
    let mut health = load_launch_health(&path);
    record_crash(&mut health, now_unix_secs());
    let _ = save_launch_health(&path, &health);
}

fn mark_clean_exit() {
    use praisonai_desktop_core::startup_log::{
        load_launch_health, record_clean_exit, save_launch_health,
    };
    let path = launch_health_file();
    let mut health = load_launch_health(&path);
    record_clean_exit(&mut health);
    let _ = save_launch_health(&path, &health);
}

/// The checkout this binary was built in -- development fallback only, and
/// only when it still exists. `resolve_engine` consults it last.
fn checkout_root() -> Option<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)?
        .to_path_buf();
    root.is_dir().then_some(root)
}

/// Say what happened to the previous run's engine. Silence here is how an
/// orphan goes unnoticed for weeks.
fn log_decision(d: &Decision) {
    eprintln!("[praisonai] previous engine: {d:?}");
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Pick the interpreter, and prove it owns its own site-packages before using it.
fn resolve_python(user_data: Option<&Path>) -> Result<PathBuf, String> {
    let candidates = python_candidates(
        env_path("PRAISONAI_PYTHON").as_deref(),
        user_data,
        checkout_root().as_deref(),
        Platform::current(),
    );
    let mut tried = Vec::new();
    for candidate in candidates {
        if !candidate.is_file() {
            tried.push(candidate.display().to_string());
            continue;
        }
        // Keep looking. Returning on the first bad candidate let a
        // half-built user-space venv permanently mask a working checkout one.
        match venv_root_for_python(&candidate, &RealFs, Platform::current()) {
            Ok(layout) if layout.site_packages.starts_with(&layout.root) => return Ok(candidate),
            Ok(layout) => tried.push(format!(
                "{} (site-packages outside its venv: {})",
                candidate.display(),
                layout.site_packages.display()
            )),
            Err(e) => tried.push(format!("{} ({:?})", candidate.display(), e)),
        }
    }
    Err(format!(
        "no usable Python found. Tried: {}",
        tried.join("; ")
    ))
}

/// Verify a candidate executable is a real file, executable and not
/// world-writable on Unix, and not sitting inside a world-writable directory
/// where another user could plant or overwrite a binary.
fn is_trusted_executable(path: &Path) -> bool {
    #[cfg(not(unix))]
    {
        path.is_file()
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if !path.is_file() {
            return false;
        }
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        let mode = meta.permissions().mode();
        if mode & 0o111 == 0 || mode & 0o002 != 0 {
            return false;
        }
        let Some(parent) = path.parent() else {
            return false;
        };
        let Ok(parent_meta) = std::fs::metadata(parent) else {
            return false;
        };
        parent_meta.permissions().mode() & 0o002 == 0
    }
}

/// Strip inherited interpreter-poisoning variables and disable user-site
/// packages so probes and pip repairs act strictly on the target venv.
fn isolate_python_command(command: &mut std::process::Command) {
    command
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONSTARTUP")
        .env("PYTHONNOUSERSITE", "1");
}

/// Read installed `praisonai` / `praisonaiagents` versions from the engine venv.
///
/// Returns `None` when the probe subprocess itself failed to run or exited
/// non-zero, distinguishing probe failure from a successful probe that found
/// missing packages (`Some((None, None))`).
fn probe_engine_package_versions(python: &Path) -> Option<(Option<String>, Option<String>)> {
    let mut command = std::process::Command::new(python);
    no_console(&mut command);
    isolate_python_command(&mut command);
    command.args([
        "-c",
        "import importlib.metadata as m\n\
         for name in ('praisonai', 'praisonaiagents'):\n\
         \ttry:\n\
         \t\tprint(m.version(name))\n\
         \texcept Exception:\n\
         \t\tprint('')",
    ]);
    let out = command.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut lines = text.lines();
    let praisonai = lines
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let agents = lines
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    Some((praisonai, agents))
}

/// Ensure `pip` is available in the engine venv before running the pip fallback.
///
/// Venvs created by `uv venv` omit `pip` by default, so bootstrap it via
/// `python -m ensurepip --upgrade` when `python -m pip --version` fails.
fn ensure_venv_pip(python: &Path) -> Result<(), String> {
    let mut check = std::process::Command::new(python);
    no_console(&mut check);
    isolate_python_command(&mut check);
    let has_pip = check
        .args(["-m", "pip", "--version"])
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false);
    if has_pip {
        return Ok(());
    }
    let mut ensure = std::process::Command::new(python);
    no_console(&mut ensure);
    isolate_python_command(&mut ensure);
    match ensure.args(["-m", "ensurepip", "--upgrade"]).output() {
        Ok(out) if out.status.success() => Ok(()),
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let err_line = stderr
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("ensurepip exited with an error")
                .trim();
            Err(format!("could not bootstrap pip via ensurepip: {err_line}"))
        }
        Err(e) => Err(format!("could not run ensurepip to bootstrap pip: {e}")),
    }
}

/// Bring an existing venv up to the current `ENGINE_PACKAGES` if it drifted.
///
/// Emits non-blocking `reconcile-status` events while running so the UI can
/// surface package updates without stalling startup.
fn reconcile_engine_packages(data: &Path, python: &Path, app: &tauri::AppHandle) -> bool {
    use praisonai_desktop_core::provision::{
        deps_step, installed_below_engine_floors, locate_uv, needs_reprovision, pip_install_step,
        stamp_contents, stamp_path, uv_candidates_with_path, uv_env, venv_python, Uv,
        ENGINE_PACKAGES,
    };
    // Only reconcile the venv we own and provisioned. If startup picked some
    // other interpreter, its packages are not ours to rewrite.
    if python != venv_python(data, Platform::current()) {
        return false;
    }
    let stamp = std::fs::read_to_string(stamp_path(data)).ok();
    let stamp_drift = needs_reprovision(stamp.as_deref(), ENGINE_PACKAGES);
    let needs_update = stamp_drift
        || match probe_engine_package_versions(python) {
            Some((praisonai_ver, agents_ver)) => {
                installed_below_engine_floors(praisonai_ver.as_deref(), agents_ver.as_deref())
            }
            // Probe subprocess failed; treat as unknown rather than forcing a
            // network reinstall on every launch when the stamp already matches.
            None => false,
        };
    if !needs_update {
        return false;
    }
    let Some(home) = home_dir() else { return false };
    let platform = Platform::current();
    let path_var = std::env::var_os("PATH");
    let uv = locate_uv(
        &uv_candidates_with_path(&home, data, platform, path_var.as_deref()),
        is_trusted_executable,
    );
    let _ = app.emit(
        "reconcile-status",
        serde_json::json!({
            "state": "updating",
            "detail": "Updating PraisonAI packages\u{2026}",
        }),
    );
    // "updating…" is shown only around the install that is actually running,
    // and "starting…" restored before returning -- so no path out of here
    // leaves the tray claiming an update that has finished or never ran.
    praisonai_desktop_core::tray::set_engine_label(app, "Engine: updating\u{2026}");
    let mut command = match uv {
        Uv::Found(uv_path) => {
            let step = deps_step(&uv_path, data, ENGINE_PACKAGES, platform);
            let mut cmd = std::process::Command::new(&step.program);
            no_console(&mut cmd);
            for (k, v) in uv_env(data) {
                cmd.env(k, v);
            }
            cmd.args(&step.args);
            cmd
        }
        // Upgrade path: the venv already exists. Fall back to that interpreter's
        // pip instead of skipping repair just because uv is not in the usual dirs.
        Uv::Fetch => {
            if let Err(detail) = ensure_venv_pip(python) {
                eprintln!("[praisonai] {detail}");
                let _ = app.emit(
                    "reconcile-status",
                    serde_json::json!({
                        "state": "failed",
                        "detail": detail,
                    }),
                );
                praisonai_desktop_core::tray::set_engine_label(app, "Engine: starting\u{2026}");
                return false;
            }
            let step = pip_install_step(python, ENGINE_PACKAGES);
            let mut cmd = std::process::Command::new(&step.program);
            no_console(&mut cmd);
            isolate_python_command(&mut cmd);
            cmd.args(&step.args);
            cmd
        }
    };
    let installed = match command.output() {
        Ok(out) if out.status.success() => match probe_engine_package_versions(python) {
            Some((after_praisonai, after_agents))
                if !installed_below_engine_floors(
                    after_praisonai.as_deref(),
                    after_agents.as_deref(),
                ) =>
            {
                // Stamp only after installed versions actually meet the floors.
                let _ = std::fs::write(stamp_path(data), stamp_contents(ENGINE_PACKAGES));
                let _ = app.emit(
                    "reconcile-status",
                    serde_json::json!({
                        "state": "updated",
                        "detail": "Packages up to date",
                    }),
                );
                true
            }
            Some((after_praisonai, after_agents)) => {
                let detail = format!(
                    "packages still below floors after update (praisonai={}, praisonaiagents={})",
                    after_praisonai.as_deref().unwrap_or("missing"),
                    after_agents.as_deref().unwrap_or("missing")
                );
                eprintln!("[praisonai] {detail}");
                let _ = app.emit(
                    "reconcile-status",
                    serde_json::json!({
                        "state": "failed",
                        "detail": detail,
                    }),
                );
                false
            }
            None => {
                let detail = "could not verify installed package versions after update";
                eprintln!("[praisonai] {detail}");
                let _ = app.emit(
                    "reconcile-status",
                    serde_json::json!({
                        "state": "failed",
                        "detail": detail,
                    }),
                );
                false
            }
        },
        Ok(out) => {
            let err_line = String::from_utf8_lossy(&out.stderr)
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("")
                .trim()
                .to_string();
            eprintln!(
                "[praisonai] package update failed, starting with what is installed: {err_line}"
            );
            let _ = app.emit(
                "reconcile-status",
                serde_json::json!({
                    "state": "failed",
                    "detail": err_line,
                }),
            );
            false
        }
        Err(e) => {
            eprintln!("[praisonai] could not run package update: {e}");
            let _ = app.emit(
                "reconcile-status",
                serde_json::json!({
                    "state": "failed",
                    "detail": e.to_string(),
                }),
            );
            false
        }
    };
    praisonai_desktop_core::tray::set_engine_label(app, "Engine: starting\u{2026}");
    installed
}

/// The user's home directory, under whichever variable this platform uses.
fn home_dir() -> Option<PathBuf> {
    let platform = Platform::current();
    non_empty(platform.home_var()).or_else(|| non_empty("HOME"))
}

/// An environment variable as a path, treating empty exactly like unset.
fn non_empty(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// %APPDATA% on Windows, $XDG_DATA_HOME on Linux, neither on macOS.
fn app_data_root() -> Option<PathBuf> {
    match Platform::current() {
        Platform::Windows => non_empty("APPDATA"),
        Platform::Linux => non_empty("XDG_DATA_HOME"),
        Platform::Mac => None,
    }
}

fn user_data_dir() -> Option<PathBuf> {
    data_dir(
        env_path("PRAISONAI_DESKTOP_HOME").as_deref(),
        home_dir().as_deref(),
        Platform::current(),
        app_data_root().as_deref(),
    )
}

/// Fast `<400 ms` first-run preflight check (disk space, network reachability,
/// and whether `uv` / Python are already present).
#[tauri::command]
async fn provision_preflight(window: tauri::WebviewWindow) -> Result<PreflightResult, String> {
    require_main_window(&window)?;
    tauri::async_runtime::spawn_blocking(move || {
        use praisonai_desktop_core::provision::{
            free_disk_mb, locate_uv, probe_network_status, uv_candidates_with_path, Uv,
            MIN_FREE_DISK_MB,
        };

        let platform = Platform::current();
        let home = home_dir().unwrap_or_else(std::env::temp_dir);
        let data = user_data_dir().unwrap_or_else(|| home.clone());

        let free_mb = free_disk_mb(&data).unwrap_or(0);
        let disk_ok = free_mb >= MIN_FREE_DISK_MB;
        let path_var = std::env::var_os("PATH");
        let has_uv = matches!(
            locate_uv(
                &uv_candidates_with_path(&home, &data, platform, path_var.as_deref()),
                is_trusted_executable,
            ),
            Uv::Found(_)
        );
        let has_python = resolve_python(Some(&data)).is_ok();
        let network_status = probe_network_status(Duration::from_millis(320)).to_string();

        PreflightResult {
            disk_ok,
            free_mb,
            network_status,
            has_uv,
            has_python,
        }
    })
    .await
    .map_err(|e| format!("preflight task failed: {e}"))
}

/// Terminate an in-flight provisioning subprocess cleanly when the user clicks Cancel.
#[tauri::command]
fn provision_cancel(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<bool, String> {
    require_main_window(&window)?;
    state.provision_cancelled.store(true, Ordering::SeqCst);
    let killed = if let Some(pid) = state
        .provision_child_pid
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        kill_pid(pid);
        true
    } else {
        false
    };
    let _ = app.emit(
        "provision",
        serde_json::json!({
            "id": "cancel",
            "label": "Setup cancelled",
            "state": "cancelled",
            "pct": 0,
            "detail": "Cancelled by user",
        }),
    );
    Ok(killed)
}

/// Stream stdout + stderr from a provisioning command line-by-line, emitting
/// backward-compatible `provision` events `{ id, label, state, pct, detail }`
/// and tracking the active PID for `provision_cancel`.
fn run_streaming_provision_command(
    app: &tauri::AppHandle,
    step_id: &str,
    step_label: &str,
    mut command: std::process::Command,
    stdin_payload: Option<&[u8]>,
    current_pct: &mut u8,
) -> Result<(), String> {
    use praisonai_desktop_core::provision::{parse_progress_line, step_pct_band};
    use std::io::Write;
    use std::process::Stdio;

    let state = app
        .try_state::<AppState>()
        .ok_or_else(|| "app state unavailable".to_string())?;
    if state.provision_cancelled.load(Ordering::SeqCst) {
        return Err("Setup cancelled by user".into());
    }

    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_payload.is_some() {
        command.stdin(Stdio::piped());
    } else {
        command.stdin(Stdio::null());
    }

    let mut child = command
        .spawn()
        .map_err(|e| format!("{step_label}: {e}"))?;
    {
        let mut pid_guard = state
            .provision_child_pid
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *pid_guard = Some(child.id());
    }

    if let Some(bytes) = stdin_payload {
        if let Some(mut stdin) = child.stdin.take() {
            if let Err(e) = stdin.write_all(bytes) {
                let _ = child.kill();
                let _ = child.wait();
                *state
                    .provision_child_pid
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = None;
                return Err(format!("{step_label}: failed writing input: {e}"));
            }
        }
    }

    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let (tx, rx) = std::sync::mpsc::channel::<(bool, String)>();

    let tx_out = tx.clone();
    let h_out = std::thread::spawn(move || {
        for line in supervisor::read_lines_lossy(stdout) {
            if tx_out.send((false, line)).is_err() {
                break;
            }
        }
    });
    let h_err = std::thread::spawn(move || {
        for line in supervisor::read_lines_lossy(stderr) {
            if tx.send((true, line)).is_err() {
                break;
            }
        }
    });

    let mut last_stderr = String::new();
    let mut last_emit = Instant::now() - Duration::from_secs(1);

    for (is_stderr, line) in rx {
        if is_stderr && !line.trim().is_empty() {
            last_stderr = line.trim().to_string();
        }
        if let Some(update) = parse_progress_line(step_id, &line, *current_pct) {
            let pct_changed = update.pct > *current_pct;
            *current_pct = update.pct;
            if pct_changed || last_emit.elapsed() >= Duration::from_millis(120) {
                last_emit = Instant::now();
                let _ = app.emit(
                    "provision",
                    serde_json::json!({
                        "id": step_id,
                        "label": step_label,
                        "state": "running",
                        "pct": *current_pct,
                        "detail": update.detail,
                    }),
                );
            }
        }
    }

    let status = child
        .wait()
        .map_err(|e| format!("{step_label}: {e}"))?;
    let _ = h_out.join();
    let _ = h_err.join();
    *state
        .provision_child_pid
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;

    if state.provision_cancelled.load(Ordering::SeqCst) {
        return Err("Setup cancelled by user".into());
    }

    if !status.success() {
        let _ = app.emit(
            "provision",
            serde_json::json!({
                "id": step_id,
                "label": step_label,
                "state": "failed",
                "pct": *current_pct,
                "detail": last_stderr,
            }),
        );
        return Err(format!("{step_label} failed. {last_stderr}"));
    }

    *current_pct = (*current_pct).max(step_pct_band(step_id).1);
    Ok(())
}

#[tauri::command]
async fn provision_engine(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<String, String> {
    require_main_window(&window)?;
    if let Some(state) = app.try_state::<AppState>() {
        state.provision_cancelled.store(false, Ordering::SeqCst);
        *state
            .provision_child_pid
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    tauri::async_runtime::spawn_blocking(move || provision_engine_blocking(&app))
        .await
        .map_err(|e| format!("provisioning task failed: {e}"))?
}

fn provision_engine_blocking(app: &tauri::AppHandle) -> Result<String, String> {
    use praisonai_desktop_core::provision::{
        load_checkpoint, locate_uv, plan_with_clear, save_checkpoint, should_clear_venv,
        stamp_contents, stamp_path, step_pct_band, uv_candidates_with_path, uv_env, uv_installer,
        venv_python, Uv, ENGINE_PACKAGES,
    };

    let platform = Platform::current();
    let home = home_dir().ok_or_else(|| "no home directory".to_string())?;
    let data = user_data_dir().ok_or_else(|| "no data directory".to_string())?;
    std::fs::create_dir_all(&data)
        .map_err(|e| format!("cannot create {}: {e}", data.display()))?;

    let say = |id: &str, label: &str, state: &str, pct: u8, detail: &str| {
        let _ = app.emit(
            "provision",
            serde_json::json!({
                "id": id,
                "label": label,
                "state": state,
                "pct": pct,
                "detail": detail,
            }),
        );
    };

    let mut checkpoint = load_checkpoint(&data);
    let mut current_pct: u8;

    let path_var = std::env::var_os("PATH");
    let uv = match locate_uv(
        &uv_candidates_with_path(&home, &data, platform, path_var.as_deref()),
        is_trusted_executable,
    ) {
        Uv::Found(p) => {
            checkpoint.uv_done = true;
            let _ = save_checkpoint(&data, &checkpoint);
            current_pct = step_pct_band("uv").1;
            say("uv", "Fetching the installer", "done", current_pct, "");
            p
        }
        Uv::Fetch => {
            current_pct = step_pct_band("uv").0;
            say("uv", "Fetching the installer", "running", current_pct, "");
            let installer = uv_installer(platform, &data.join(platform.venv_bin_rel()));
            let mut command = std::process::Command::new(&installer.program);
            command.args(&installer.args);
            for (key, value) in &installer.env {
                command.env(key, value);
            }
            no_console(&mut command);

            let fetched_script = if let Some(url) = &installer.script_on_stdin {
                // Downloaded separately and piped in, so "could not reach
                // astral.sh" is distinguishable from "the installer failed".
                let mut fetch = std::process::Command::new("curl");
                fetch.args(["-fsSL", url]);
                no_console(&mut fetch);
                let script = fetch
                    .output()
                    .map_err(|e| format!("could not reach astral.sh: {e}"))?;
                if !script.status.success() {
                    say(
                        "uv",
                        "Fetching the installer",
                        "failed",
                        current_pct,
                        "could not download the installer",
                    );
                    return Err("could not download the installer".into());
                }
                Some(script.stdout)
            } else {
                None
            };

            run_streaming_provision_command(
                app,
                "uv",
                "Fetching the installer",
                command,
                fetched_script.as_deref(),
                &mut current_pct,
            )?;

            let installed = data.join(platform.venv_bin_rel()).join(platform.uv_exe());
            if !installed.is_file() {
                return Err(format!(
                    "the uv installer reported success but left nothing at {}",
                    installed.display()
                ));
            }
            checkpoint.uv_done = true;
            let _ = save_checkpoint(&data, &checkpoint);
            say("uv", "Fetching the installer", "done", current_pct, "");
            installed
        }
    };

    let existing_stamp = std::fs::read_to_string(stamp_path(&data)).ok();
    let clear_venv = should_clear_venv(existing_stamp.as_deref(), ENGINE_PACKAGES);
    let extra_uv_env = uv_env(&data);

    for step in plan_with_clear(&uv, &data, ENGINE_PACKAGES, platform, clear_venv) {
        if let Some(state) = app.try_state::<AppState>() {
            if state.provision_cancelled.load(Ordering::SeqCst) {
                return Err("Setup cancelled by user".into());
            }
        }

        // Resume cleanly from `.provision-checkpoint.json` when previous steps completed.
        if step.id == "python" && checkpoint.python_done {
            current_pct = current_pct.max(step_pct_band("python").1);
            say(step.id, step.label, "done", current_pct, "");
            continue;
        }
        if step.id == "venv" && checkpoint.venv_done && venv_python(&data, platform).is_file() {
            current_pct = current_pct.max(step_pct_band("venv").1);
            say(step.id, step.label, "done", current_pct, "");
            continue;
        }

        current_pct = current_pct.max(step_pct_band(step.id).0);
        say(step.id, step.label, "running", current_pct, "");

        let mut step_command = std::process::Command::new(&step.program);
        no_console(&mut step_command);
        step_command.args(&step.args);
        for (k, v) in &extra_uv_env {
            step_command.env(k, v);
        }

        run_streaming_provision_command(
            app,
            step.id,
            step.label,
            step_command,
            None,
            &mut current_pct,
        )?;

        if step.id == "python" {
            checkpoint.python_done = true;
            let _ = save_checkpoint(&data, &checkpoint);
        } else if step.id == "venv" {
            checkpoint.venv_done = true;
            let _ = save_checkpoint(&data, &checkpoint);
        }
        say(step.id, step.label, "done", current_pct, "");
    }

    let py = venv_python(&data, platform);
    if !py.is_file() {
        return Err(format!("finished, but {} is not there", py.display()));
    }
    let _ = std::fs::write(stamp_path(&data), stamp_contents(ENGINE_PACKAGES));
    Ok(py.display().to_string())
}

/// Main-window-guarded relaunch command used by the macOS `GrantedNeedsRestart`
/// 1-click "Relaunch to Apply" CTA. Tears down overlays and the child engine
/// cleanly before restarting the desktop shell.
#[tauri::command]
fn relaunch_app(window: tauri::WebviewWindow, app: tauri::AppHandle) -> Result<(), String> {
    require_main_window(&window)?;
    let _ = app.save_window_state(persisted_window_state_flags());
    mark_clean_exit();
    if let Some(state) = app.try_state::<AppState>() {
        state.shutting_down.store(true, Ordering::SeqCst);
        let _ = state.audio.stop();
        #[cfg(target_os = "macos")]
        stop_macos_preemption_monitor(&state.preemption_monitor);
        let _ = overlay::close_overlay(&app, &state.overlay);
        if let Some(handle) = state
            .bridge_server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            handle.shutdown();
        }
        if let Some(mut engine) = state
            .engine
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            engine.shutdown();
            if let Some(dir) = user_data_dir() {
                remove_engine_token(&dir);
            }
        }
    }
    app.restart();
}

/// Main-window-guarded non-blocking signed update check. Refuses to auto-update
/// ad-hoc signed macOS builds so Screen Recording & Accessibility TCC grants
/// are never invalidated.
#[tauri::command]
async fn check_signed_update(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<SignedUpdateStatus, String> {
    require_main_window(&window)?;
    check_signed_update_inner(&app).await
}

/// Main-window-guarded signed update downloader & installer running the exact same
/// signed-build + pubkey gate as [`check_signed_update_inner`].
#[tauri::command]
async fn install_signed_update(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<serde_json::Value, String> {
    require_main_window(&window)?;
    let updater = match resolve_signed_updater(&app)? {
        SignedUpdaterGate::Disabled(reason) => return Err(reason),
        SignedUpdaterGate::Ready(u) => u,
    };

    match updater
        .check()
        .await
        .map_err(|e| format!("update check failed: {e}"))?
    {
        Some(update) => {
            let version = update.version.clone();
            update
                .download_and_install(|_, _| {}, || {})
                .await
                .map_err(|e| format!("update install failed: {e}"))?;
            Ok(serde_json::json!({
                "installed": true,
                "version": version,
            }))
        }
        None => Ok(serde_json::json!({
            "installed": false,
            "available": false,
        })),
    }
}

/// Return the per-session engine Bearer token to the trusted `main` webview only.
#[tauri::command]
fn engine_auth_token(
    window: tauri::WebviewWindow,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    require_main_window(&window)?;
    Ok(state
        .engine_token
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone())
}

/// Dynamically open the two-window computer-use overlay split (`computer-canvas` + `computer-hud`).
#[tauri::command]
async fn computer_overlay_open(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<OverlayStatus, String> {
    require_main_window(&window)?;
    if state.safe_mode {
        return Err("Computer overlay is disabled in Safe Mode".into());
    }
    let request_epoch = issue_session_epoch(&state.session_gate);
    let app_handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let Some(state) = app_handle.try_state::<AppState>() else {
            return Err("app state unavailable".into());
        };
        let Some(res) = run_for_epoch(
            &state.lifecycle_lock,
            &state.session_gate,
            request_epoch,
            || -> Result<OverlayStatus, String> {
                if !clear_emergency_stop_for_epoch(
                    &state.session_gate,
                    &state.emergency_stopped,
                    request_epoch,
                ) {
                    return Err(
                        "computer_overlay_open superseded by a newer stop or session transition"
                            .into(),
                    );
                }
                let st = overlay::open_overlay(&app_handle, &state.overlay)?;
                if !is_current_session_epoch(&state.session_gate, request_epoch) {
                    let _ = overlay::close_overlay_stopped(&app_handle, &state.overlay);
                    return Err(
                        "computer_overlay_open superseded by a newer stop or session transition"
                            .into(),
                    );
                }
                if tray::current_computer_status() == ComputerTrayStatus::Idle {
                    tray::set_computer_status(&app_handle, ComputerTrayStatus::Observing);
                }
                reset_preemption_for_session_resume(&state);
                #[cfg(target_os = "macos")]
                {
                    start_macos_preemption_monitor(&app_handle, &state.preemption_monitor);
                    if !is_current_session_epoch(&state.session_gate, request_epoch) {
                        stop_macos_preemption_monitor(&state.preemption_monitor);
                        let _ = overlay::close_overlay_stopped(&app_handle, &state.overlay);
                        return Err(
                            "computer_overlay_open superseded by a newer stop or session transition"
                                .into(),
                        );
                    }
                }
                Ok(st)
            },
        ) else {
            return Err(
                "computer_overlay_open superseded by a newer stop or session transition".into(),
            );
        };
        res
    })
    .await
    .map_err(|e| format!("computer_overlay_open task failed: {e}"))?
}

/// Close all computer-use overlay windows and clear atomic state flags.
#[tauri::command]
async fn computer_overlay_close(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<OverlayStatus, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer_overlay_close is not permitted from this window".into());
    }
    let request_epoch = app
        .try_state::<AppState>()
        .map(|state| issue_session_epoch(&state.session_gate))
        .ok_or_else(|| "app state unavailable".to_string())?;
    let app_handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let Some(state) = app_handle.try_state::<AppState>() else {
            return Err("app state unavailable".into());
        };
        match run_for_epoch(
            &state.lifecycle_lock,
            &state.session_gate,
            request_epoch,
            || -> Result<OverlayStatus, String> {
                #[cfg(target_os = "macos")]
                stop_macos_preemption_monitor(&state.preemption_monitor);
                let st = overlay::close_overlay(&app_handle, &state.overlay)?;
                if is_current_session_epoch(&state.session_gate, request_epoch) {
                    tray::set_computer_status(&app_handle, ComputerTrayStatus::Idle);
                }
                Ok(st)
            },
        ) {
            Some(res) => res,
            None => Ok(overlay::status(&app_handle, &state.overlay)),
        }
    })
    .await
    .map_err(|e| format!("computer_overlay_close task failed: {e}"))?
}

/// Emergency stop (permitted from `main`, floating `HUD`, or `ConfirmPill` windows)
/// that tears down overlays, releases modifiers, broadcasts `stop` over the IPC bridge,
/// resets tray status, and emits `computer-emergency-stop`.
#[tauri::command]
async fn computer_emergency_stop(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    reason: Option<String>,
) -> Result<OverlayStatus, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer_emergency_stop is not permitted from this window".into());
    }
    let src = reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("command")
        .to_string();
    let stop_token = latch_computer_emergency_stop_immediate(&app);
    let app_handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        run_computer_emergency_stop_teardown(&app_handle, &src, stop_token)
    })
    .await
    .map_err(|e| format!("computer_emergency_stop task failed: {e}"))
}

/// Main-window-guarded explicit user resume clearing an active Emergency Stop latch.
#[tauri::command]
async fn computer_resume(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<serde_json::Value, String> {
    require_main_window(&window)?;
    let request_epoch = app
        .try_state::<AppState>()
        .map(|state| issue_session_epoch(&state.session_gate))
        .ok_or_else(|| "app state unavailable".to_string())?;
    let app_handle = app.clone();
    let (cleared, emergency_stopped) = tauri::async_runtime::spawn_blocking(move || {
        let Some(state) = app_handle.try_state::<AppState>() else {
            return Err("app state unavailable".to_string());
        };
        let cleared = run_for_epoch(
            &state.lifecycle_lock,
            &state.session_gate,
            request_epoch,
            || {
                clear_emergency_stop_for_epoch(
                    &state.session_gate,
                    &state.emergency_stopped,
                    request_epoch,
                )
            },
        )
        .unwrap_or(false);
        if cleared {
            reset_preemption_for_session_resume(&state);
        }
        Ok((cleared, state.emergency_stopped.load(Ordering::SeqCst)))
    })
    .await
    .map_err(|e| format!("computer_resume task failed: {e}"))??;
    Ok(serde_json::json!({
        "ok": cleared && !emergency_stopped,
        "emergency_stopped": emergency_stopped,
    }))
}

/// Report current overlay window and ConfirmPill status.
#[tauri::command]
fn computer_overlay_status(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> OverlayStatus {
    overlay::status(&app, &state.overlay)
}

/// Show or reposition the target-anchored `ConfirmPill` (`computer-confirm`).
#[tauri::command]
async fn computer_confirm_show(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    request: ConfirmPillRequest,
) -> Result<OverlayStatus, String> {
    require_main_window(&window)?;
    if state.safe_mode {
        return Err("Computer overlay is disabled in Safe Mode".into());
    }
    let on_escape = make_escape_cancel_callback(app.clone(), request.action_id.clone());
    let st = overlay::show_confirm(&app, &state.overlay, request, on_escape)?;
    #[cfg(target_os = "macos")]
    register_overlay_windows_for_preemption(&app, &state.preemption_monitor);
    Ok(st)
}

/// Pull the current HUD & voice state snapshot on cold mount so `overlay-hud.js`
/// renders the live trust state, sigil, privacy shield, and voice status immediately.
#[tauri::command]
fn computer_hud_current_state(
    window: tauri::WebviewWindow,
    state: tauri::State<'_, AppState>,
) -> Result<serde_json::Value, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer_hud_current_state is not permitted from this window".into());
    }
    let hud = state.overlay.hud_state();
    let voice = state
        .voice_state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Ok(serde_json::json!({
        "trust_state": hud.state,
        "state": hud.state,
        "mode": hud.state,
        "status": hud.message,
        "message": hud.message,
        "session_sigil": hud.session_sigil,
        "paused": hud.state == "paused",
        "privacy_masked": hud.privacy_masked,
        "voice_active": voice.active,
        "voice_state": voice.voice_state,
        "caption": voice.caption,
    }))
}

/// Pull the current canvas display identity and trust state on cold mount so
/// `overlay-canvas.js` renders the perimeter border and accepts annotations immediately.
#[tauri::command]
fn computer_canvas_current_state(
    window: tauri::WebviewWindow,
    state: tauri::State<'_, AppState>,
) -> Result<serde_json::Value, String> {
    let label = window.label();
    let allowed = label == "main"
        || label == CANVAS_LABEL
        || label.starts_with(CANVAS_LABEL_PREFIX);
    if !allowed {
        return Err("computer_canvas_current_state is not permitted from this window".into());
    }
    let hud = state.overlay.hud_state();
    let display_id = state.overlay.canonical_display_id_for_label(label);
    let mut obj = serde_json::Map::new();
    if let Some(did) = display_id {
        obj.insert("display_id".into(), serde_json::Value::String(did));
    }
    obj.insert("trust_state".into(), serde_json::Value::String(hud.state.clone()));
    obj.insert("state".into(), serde_json::Value::String(hud.state.clone()));
    obj.insert("mode".into(), serde_json::Value::String(hud.state));
    Ok(serde_json::Value::Object(obj))
}

/// Toggle live voice capture from the floating HUD or main window.
#[tauri::command]
fn computer_voice_toggle(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    active: bool,
) -> Result<serde_json::Value, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer_voice_toggle is not permitted from this window".into());
    }
    let next_voice_state = if active { "listening" } else { "off" };
    let (snap, state_event, _transcript_event) = apply_voice_state_update(
        &state.voice_state,
        &serde_json::json!({
            "active": active,
            "voice_state": next_voice_state,
        }),
    );
    let _ = app.emit_to(
        "main",
        "computer-voice-toggle",
        serde_json::json!({
            "source": "hud",
            "active": snap.active,
        }),
    );
    let _ = app.emit_to(HUD_LABEL, "computer-voice-state", &state_event);
    let _ = app.emit_to("main", "computer-voice-state", &state_event);
    send_bridge_notification(
        &state,
        JsonRpcRequest::new(
            None,
            "computer.voice_toggle",
            serde_json::json!({
                "source": "hud",
                "active": snap.active,
                "voice_state": snap.voice_state,
            }),
        ),
    );
    Ok(serde_json::json!({
        "active": snap.active,
        "voice_state": snap.voice_state,
    }))
}

/// Check OS microphone TCC permission state (`granted`, `denied`, `not_determined`, `restricted`, `unavailable`).
#[tauri::command]
fn computer_microphone_permission(
    window: tauri::WebviewWindow,
) -> Result<serde_json::Value, String> {
    if !matches!(window.label(), "main" | HUD_LABEL) {
        return Err("computer_microphone_permission is not permitted from this window".into());
    }
    let mic = check_microphone_permission();
    Ok(serde_json::json!({
        "microphone": mic_permission_to_str(mic),
    }))
}

/// Trigger OS microphone TCC permission prompt and return the updated permission state.
#[tauri::command]
fn computer_request_microphone_permission(
    window: tauri::WebviewWindow,
) -> Result<serde_json::Value, String> {
    if !matches!(window.label(), "main" | HUD_LABEL) {
        return Err(
            "computer_request_microphone_permission is not permitted from this window".into(),
        );
    }
    let mic = request_microphone_permission();
    Ok(serde_json::json!({
        "microphone": mic_permission_to_str(mic),
    }))
}

/// Pull the active `ConfirmPillPayload` on cold mount so `overlay-hud.js` never misses it.
#[tauri::command]
fn computer_confirm_pending(
    window: tauri::WebviewWindow,
    state: tauri::State<'_, AppState>,
) -> Result<Option<ConfirmPillPayload>, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer_confirm_pending is not permitted from this window".into());
    }
    Ok(overlay::pending_confirm(&state.overlay))
}

/// Loopback authenticated HTTP POST helper returning parsed JSON on 2xx responses.
fn post_engine_json(
    port: u16,
    path: &str,
    token: &str,
    payload: &serde_json::Value,
    timeout: Duration,
) -> Result<serde_json::Value, String> {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("could not connect to local engine on :{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let body = payload.to_string();
    let trimmed_token = token.trim();
    let auth_headers = if trimmed_token.is_empty() {
        String::new()
    } else {
        format!(
            "Authorization: Bearer {trimmed_token}\r\nX-PraisonAI-Token: {trimmed_token}\r\n"
        )
    };
    let request = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Origin: tauri://localhost\r\n\
         {auth_headers}\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("failed sending request to local engine: {e}"))?;

    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .map_err(|e| format!("failed reading response from local engine: {e}"))?;
    let status = response
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    let raw_body = response.split("\r\n\r\n").nth(1).unwrap_or("").trim();
    if !(200..300).contains(&status) {
        return Err(format!("local engine returned HTTP {status}: {raw_body}"));
    }
    let parsed = if raw_body.is_empty() {
        serde_json::json!({ "ok": true })
    } else {
        serde_json::from_str::<serde_json::Value>(raw_body)
            .unwrap_or_else(|_| serde_json::json!({ "ok": true, "raw": raw_body }))
    };
    if parsed.get("ok").and_then(|v| v.as_bool()) == Some(false) {
        let err_msg = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("engine rejected session update");
        return Err(err_msg.to_string());
    }
    Ok(parsed)
}

async fn hud_set_session_paused(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    paused: bool,
) -> Result<serde_json::Value, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer HUD pause/resume is not permitted from this window".into());
    }
    let (active_port, engine_token, pre_rpc_epoch) = {
        let state = app
            .try_state::<AppState>()
            .ok_or_else(|| "app state unavailable".to_string())?;
        let port = state
            .engine
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|e| e.port)
            .or_else(|| {
                *state
                    .adopted_port
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
            });
        let tok = state
            .engine_token
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let pre_epoch = current_session_epoch(&state.session_gate);
        (port, tok, pre_epoch)
    };
    let port = active_port.ok_or_else(|| "Computer engine is not running".to_string())?;
    let action = if paused { "pause" } else { "resume" };
    let target_session_state = if paused { "paused" } else { "running" };
    let req_body = serde_json::json!({
        "action": action,
        "state": target_session_state,
    });

    let engine_resp = tauri::async_runtime::spawn_blocking(move || {
        post_engine_json(
            port,
            "/computer/session",
            &engine_token,
            &req_body,
            Duration::from_secs(3),
        )
    })
    .await
    .map_err(|e| format!("HUD {action} task failed: {e}"))??;

    if !paused {
        let request_epoch = {
            let state = app
                .try_state::<AppState>()
                .ok_or_else(|| "app state unavailable".to_string())?;
            let mut epoch = state
                .session_gate
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *epoch != pre_rpc_epoch && state.emergency_stopped.load(Ordering::SeqCst) {
                return Err("HUD resume superseded by Emergency Stop".into());
            }
            *epoch += 1;
            *epoch
        };
        let app_for_resume = app.clone();
        let cleared = tauri::async_runtime::spawn_blocking(move || {
            let Some(state) = app_for_resume.try_state::<AppState>() else {
                return false;
            };
            run_for_epoch(
                &state.lifecycle_lock,
                &state.session_gate,
                request_epoch,
                || {
                    clear_emergency_stop_for_epoch(
                        &state.session_gate,
                        &state.emergency_stopped,
                        request_epoch,
                    )
                },
            )
            .unwrap_or(false)
        })
        .await
        .map_err(|e| format!("HUD resume lifecycle task failed: {e}"))?;
        if !cleared {
            return Err("HUD resume superseded by a newer stop or session transition".into());
        }
    }

    let mut hud_state_name = if paused { "paused" } else { "drive" }.to_string();
    if let Some(state) = app.try_state::<AppState>() {
        if paused {
            overlay::cancel_pending_confirm(&app, &state.overlay, "paused");
        } else {
            reset_preemption_for_session_resume(&state);
        }
        let target_hud_state = if paused {
            "paused".to_string()
        } else {
            let prev = state.overlay.last_active_hud_state();
            if prev.is_empty() || prev == "paused" || prev == "stopped" {
                "drive".to_string()
            } else {
                prev
            }
        };
        let hud = overlay::emit_hud_state(
            &app,
            &state.overlay,
            &serde_json::json!({
                "state": target_hud_state,
                "paused": paused,
                "message": "",
            }),
        );
        hud_state_name = hud.state.clone();
        send_bridge_notification(
            &state,
            JsonRpcRequest::new(
                None,
                "computer.toggle_pause",
                serde_json::json!({
                    "action": action,
                    "paused": paused,
                    "source": "hud",
                }),
            ),
        );
    }

    let tray_next = if paused {
        ComputerTrayStatus::Paused
    } else {
        tray_status_for_hud_state(&hud_state_name)
    };
    tray::set_computer_status(&app, tray_next);
    let _ = app.emit_to(
        "main",
        "computer-toggle-pause",
        serde_json::json!({
            "action": action,
            "paused": paused,
            "source": "hud",
            "status": tray_next.as_str(),
            "synced": true,
        }),
    );

    Ok(serde_json::json!({
        "ok": true,
        "paused": paused,
        "state": target_session_state,
        "hud_state": hud_state_name,
        "engine": engine_resp,
    }))
}

/// Pause the active Computer Use session from the HUD capsule or main window.
#[tauri::command]
async fn computer_hud_pause(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<serde_json::Value, String> {
    hud_set_session_paused(window, app, true).await
}

/// Resume the active Computer Use session from the HUD capsule or main window.
#[tauri::command]
async fn computer_hud_resume(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<serde_json::Value, String> {
    hud_set_session_paused(window, app, false).await
}

/// Fixed OS target for opening system permission settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermissionSettingsTarget {
    Uri(&'static str),
    LinuxPanel(&'static str),
}

/// Strict allowlist mapping a Computer Use permission key to a fixed OS settings target.
///
/// Rejects arbitrary URLs, schemes, or unrecognized permission names.
fn resolve_permission_settings_target(
    permission: &str,
    os: &str,
) -> Result<PermissionSettingsTarget, String> {
    let key = permission.trim();
    match (key, os) {
        ("screen_recording", "macos") => Ok(PermissionSettingsTarget::Uri(
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        )),
        ("accessibility", "macos") => Ok(PermissionSettingsTarget::Uri(
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        )),
        ("microphone", "macos") => Ok(PermissionSettingsTarget::Uri(
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
        )),
        ("screen_recording", "windows") => Ok(PermissionSettingsTarget::Uri("ms-settings:privacy")),
        ("accessibility", "windows") => {
            Ok(PermissionSettingsTarget::Uri("ms-settings:easeofaccess"))
        }
        ("microphone", "windows") => {
            Ok(PermissionSettingsTarget::Uri("ms-settings:privacy-microphone"))
        }
        ("screen_recording", "linux") => Ok(PermissionSettingsTarget::LinuxPanel("privacy")),
        ("accessibility", "linux") => Ok(PermissionSettingsTarget::LinuxPanel("universal-access")),
        ("microphone", "linux") => Ok(PermissionSettingsTarget::LinuxPanel("sound")),
        ("screen_recording" | "accessibility" | "microphone", other_os) => Err(format!(
            "unsupported OS for opening permission settings: {other_os}"
        )),
        _ => Err(format!(
            "unsupported permission '{key}': expected one of screen_recording, accessibility, microphone"
        )),
    }
}

/// Main-window-guarded command that opens the OS System Settings pane for an allowlisted
/// Computer Use permission (`screen_recording`, `accessibility`, `microphone`).
#[tauri::command]
fn open_permission_settings(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    permission: String,
) -> Result<serde_json::Value, String> {
    require_main_window(&window)?;
    let trimmed = permission.trim().to_string();
    let target = resolve_permission_settings_target(&trimmed, std::env::consts::OS)?;
    match target {
        PermissionSettingsTarget::Uri(uri) => {
            app.opener()
                .open_url(uri, None::<&str>)
                .map_err(|e| format!("failed to open system settings for {trimmed}: {e}"))?;
        }
        PermissionSettingsTarget::LinuxPanel(panel) => {
            let mut cmd = std::process::Command::new("gnome-control-center");
            no_console(&mut cmd);
            let launched = cmd.arg(panel).spawn().is_ok();
            if !launched {
                app.opener()
                    .open_url("settings://privacy", None::<&str>)
                    .map_err(|e| format!("failed to open Linux settings for {trimmed}: {e}"))?;
            }
        }
    }
    Ok(serde_json::json!({
        "ok": true,
        "permission": trimmed,
    }))
}

/// The folder open in the workspace pane, from the `workspace.json` the engine
/// writes in `data_dir`. Checked again here, because the folder can be deleted
/// and the file edited after the engine accepted it.
fn workspace_folder(data_dir: &Path) -> Result<String, String> {
    let root = std::fs::read_to_string(data_dir.join("workspace.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|state| state.get("root")?.as_str().map(str::to_string))
        .filter(|root| !root.is_empty())
        .ok_or("No workspace folder is open.")?;
    let path = Path::new(&root);
    if path.is_absolute() && path.is_dir() {
        Ok(root)
    } else {
        Err("The workspace folder was not found.".into())
    }
}

/// `program` in the absolute entries of `path`. The terminal starts inside the
/// workspace folder, so a relative entry (`.` or an empty one) would find a
/// program planted there.
fn program_on_path(program: &str, path: &std::ffi::OsStr) -> Option<PathBuf> {
    std::env::split_paths(path)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(program))
        .find(|candidate| candidate.is_file())
}

/// The command that starts `program` in `folder`. Of the environment variables
/// `env_names`, it leaves out the `PRAISONAI_` ones, which are for this app.
fn terminal_command(
    program: PathBuf,
    args: Vec<String>,
    folder: &str,
    env_names: impl Iterator<Item = std::ffi::OsString>,
) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    // Not `no_console`, which the lint in reclaim.rs looks for: here the
    // console window is what the user asked for.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
        cmd.creation_flags(CREATE_NEW_CONSOLE);
    }
    cmd.args(args).current_dir(folder);
    for name in env_names {
        if name.to_string_lossy().starts_with("PRAISONAI_") {
            cmd.env_remove(name);
        }
    }
    cmd
}

/// Main-window-guarded command that opens the system's own terminal in the
/// workspace folder. It takes no path from the page, and the app does not run
/// anything in the terminal, read from it or stop it.
///
/// `async` keeps a slow network folder from freezing the window.
#[tauri::command(async)]
fn open_workspace_terminal(window: tauri::WebviewWindow) -> Result<(), String> {
    require_main_window(&window)?;
    let data_dir = user_data_dir().ok_or("The data folder was not found.")?;
    let folder = workspace_folder(&data_dir)?;
    let platform = Platform::current();
    let path = std::env::var_os("PATH").unwrap_or_default();
    for (program, args) in terminal_candidates(platform, &folder) {
        // macOS has a full path, and Windows does not search the child's folder.
        let program = if platform == Platform::Linux {
            match program_on_path(&program, &path) {
                Some(found) => found,
                None => continue,
            }
        } else {
            PathBuf::from(program)
        };
        let env_names = std::env::vars_os().map(|(name, _)| name);
        if let Ok(mut child) = terminal_command(program, args, &folder, env_names).spawn() {
            // Only collects the exit status, so that no zombie stays behind.
            std::thread::spawn(move || {
                let _ = child.wait();
            });
            return Ok(());
        }
    }
    Err("No terminal program was found.".into())
}

/// Main-window-guarded command that triggers the OS permission prompt and opens
/// the matching System Settings pane (`screen_recording`, `accessibility`).
#[tauri::command]
async fn request_permission(
    window: tauri::WebviewWindow,
    kind: Option<String>,
    permission: Option<String>,
) -> Result<serde_json::Value, String> {
    require_main_window(&window)?;
    let resolved = kind
        .as_deref()
        .or(permission.as_deref())
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    tauri::async_runtime::spawn_blocking(move || request_os_permission(&resolved))
        .await
        .map_err(|e| format!("request_permission task failed: {e}"))
}

/// Main-window-guarded command that resets stale macOS TCC entries (`tccutil reset`),
/// immediately re-triggers the OS permission prompt for the current build's `CDHash`,
/// and opens the matching System Settings pane.
#[tauri::command]
async fn reset_permission(
    window: tauri::WebviewWindow,
    kind: Option<String>,
    permission: Option<String>,
) -> Result<serde_json::Value, String> {
    require_main_window(&window)?;
    let resolved = kind
        .as_deref()
        .or(permission.as_deref())
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    tauri::async_runtime::spawn_blocking(move || reset_os_permission(&resolved))
        .await
        .map_err(|e| format!("reset_permission task failed: {e}"))
}

/// Resolve the active `ConfirmPill` waiter, stop Escape monitoring, and hide `computer-confirm`.
#[tauri::command]
fn computer_confirm_respond(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    action_id: String,
    approved: bool,
    reason: Option<String>,
) -> Result<ConfirmDecision, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer_confirm_respond is not permitted from this window".into());
    }
    overlay::respond_confirm(&app, &state.overlay, &action_id, approved, reason)
}

/// Export a scrubbed diagnostic bundle JSON file (works even when the engine is dead).
#[tauri::command]
async fn export_diagnostic_bundle(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<serde_json::Value, String> {
    require_main_window(&window)?;
    let desktop_version = app.package_info().version.to_string();
    let (safe_mode, active_port, engine_token) = {
        let state = app
            .try_state::<AppState>()
            .ok_or_else(|| "app state unavailable".to_string())?;
        let port = state
            .engine
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|e| e.port)
            .or_else(|| {
                *state
                    .adopted_port
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
            });
        let tok = state
            .engine_token
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        (state.safe_mode, port, tok)
    };

    tauri::async_runtime::spawn_blocking(move || {
        use praisonai_desktop_core::startup_log::{log_path, scrub_diagnostics, tail_lines};

        let ts = now_unix_secs();
        let startup_log_raw = std::fs::read_to_string(log_path(&std::env::temp_dir()))
            .unwrap_or_default();
        let startup_tail = tail_lines(&startup_log_raw, 200);

        let engine_health = active_port.and_then(|port| {
            supervisor::http_get_json(port, "/health", Some(&engine_token), Duration::from_secs(2))
        });
        let computer_diagnostics = active_port.and_then(|port| {
            supervisor::http_get_json(
                port,
                "/computer/diagnostics",
                Some(&engine_token),
                Duration::from_secs(2),
            )
        });

        let payload = serde_json::json!({
            "generated_at_unix": ts,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "desktop_version": desktop_version,
            "safe_mode": safe_mode,
            "engine_port": active_port,
            "startup_log_tail": startup_tail,
            "engine_health": engine_health,
            "computer_diagnostics": computer_diagnostics,
        });

        let raw_json = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed to serialize diagnostics: {e}"))?;
        let home = home_dir();
        let home_str = home.as_ref().map(|p| p.display().to_string());
        let scrubbed = scrub_diagnostics(&raw_json, home_str.as_deref());

        let out_dir = choose_diagnostics_dir(home.as_deref());
        std::fs::create_dir_all(&out_dir)
            .map_err(|e| format!("cannot create diagnostics directory {}: {e}", out_dir.display()))?;
        let out_path = out_dir.join(format!("praisonai-diagnostics-{ts}.json"));
        std::fs::write(&out_path, scrubbed)
            .map_err(|e| format!("failed writing diagnostics bundle: {e}"))?;

        Ok(serde_json::json!({ "path": out_path.display().to_string() }))
    })
    .await
    .map_err(|e| format!("diagnostics task failed: {e}"))?
}

fn choose_diagnostics_dir(home: Option<&Path>) -> PathBuf {
    if let Some(h) = home {
        let downloads = h.join("Downloads");
        if downloads.is_dir() {
            return downloads;
        }
        let desktop = h.join("Desktop");
        if desktop.is_dir() {
            return desktop;
        }
    }
    user_data_dir().unwrap_or_else(std::env::temp_dir)
}

/// Kill whatever process is named in `engine.lock` and clear both `engine.lock`
/// and `engine.token`.
fn kill_and_clear_lockfile(dir: &Path) {
    let lock_path = dir.join("engine.lock");
    let contents = std::fs::read_to_string(&lock_path).ok();
    if let LockState::Present(lock) = parse(contents.as_deref()) {
        kill_pid(lock.pid);
    }
    let _ = std::fs::remove_file(lock_path);
    remove_engine_token(dir);
}

/// Inject `PRAISONAI_COMPUTER_SOCKET` / `PRAISONAI_COMPUTER_TOKEN` when the bridge is active,
/// and explicitly scrub any inherited values when in Safe Mode or when the bridge is unavailable.
fn apply_computer_bridge_env(
    spawn: &mut std::collections::BTreeMap<String, String>,
    safe_mode: bool,
    computer_socket: &str,
    computer_token: &str,
) {
    if !safe_mode && !computer_socket.is_empty() && !computer_token.is_empty() {
        spawn.insert("PRAISONAI_COMPUTER_SOCKET".into(), computer_socket.to_string());
        spawn.insert("PRAISONAI_COMPUTER_TOKEN".into(), computer_token.to_string());
    } else {
        spawn.remove("PRAISONAI_COMPUTER_SOCKET");
        spawn.remove("PRAISONAI_COMPUTER_TOKEN");
    }
}

/// Core engine spawn / deterministic adoption flow shared by `engine_status`,
/// `restart_engine`, and the background runtime watchdog.
fn start_or_adopt_engine(
    app: &tauri::AppHandle,
    state: &AppState,
    allow_adopt: bool,
) -> EngineStatus {
    let user_data = user_data_dir();
    let resource_dir = app.path().resource_dir().ok();

    praisonai_desktop_core::tray::set_engine_label(app, "Engine: starting\u{2026}");
    let python = match resolve_python(user_data.as_deref()) {
        Ok(p) => p,
        Err(e) => {
            praisonai_desktop_core::tray::set_engine_label(app, "Engine: no Python found");
            return EngineStatus::Failed {
                reason: "No usable Python".into(),
                detail: e,
                tail: String::new(),
                safe_mode: state.safe_mode,
            };
        }
    };
    let shell_version = app.package_info().version.to_string();
    let reinstalled = match user_data.as_deref() {
        Some(dir) => reconcile_engine_packages(dir, &python, app),
        None => false,
    };
    if allow_adopt {
        if let Some(dir) = user_data.as_deref() {
            let venv = venv_root_for_python(&python, &RealFs, Platform::current())
                .map(|l| l.root.display().to_string())
                .unwrap_or_default();
            let decision = reclaim(
                dir,
                &python.display().to_string(),
                &venv,
                |port| !reinstalled && supervisor::probe_health(port, &shell_version),
                kill_pid,
            );
            match decision {
                Decision::Adopt { port } => {
                    // Deterministic authenticated adoption: require persisted `engine.token`,
                    // a 200 OK authenticated probe, and (outside Safe Mode) a 200 OK
                    // authenticated `POST /computer/bridge-rebind`. Otherwise kill the stale
                    // engine, wait for PID exit, clear lock/token, and respawn fresh.
                    let expected_proc = std::fs::read_to_string(lock_path(dir))
                        .ok()
                        .and_then(|c| match parse(Some(&c)) {
                            LockState::Present(l) => Some((l.pid, l.start_time)),
                            _ => None,
                        });
                    if let Some(adopted_token) = adopt_engine_token(
                        dir,
                        port,
                        |p, tok| {
                            probe_authenticated(p, tok)
                                && (state.safe_mode
                                    || state.computer_socket.is_empty()
                                    || state.computer_token.is_empty()
                                    || supervisor::rebind_bridge(
                                        p,
                                        tok,
                                        &state.computer_socket,
                                        &state.computer_token,
                                    ))
                        },
                        |pid| {
                            kill_pid(pid);
                            if let Some((expected_pid, start_time)) = expected_proc {
                                if expected_pid == pid {
                                    for _ in 0..20 {
                                        if !matches!(
                                            observe(pid),
                                            Observed::Running { start_time: s } if s == start_time
                                        ) {
                                            break;
                                        }
                                        std::thread::sleep(Duration::from_millis(50));
                                    }
                                }
                            }
                        },
                    ) {
                        log_decision(&Decision::Adopt { port });
                        *state
                            .engine_token
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = adopted_token.clone();
                        *state.engine.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        *state
                            .adopted_port
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(port);
                        mark_launch_ready();
                        praisonai_desktop_core::tray::set_engine_label(
                            app,
                            &format!("Engine: adopted on :{port}"),
                        );
                        return EngineStatus::Ready {
                            port,
                            python: python.display().to_string(),
                            token: Some(adopted_token),
                            safe_mode: state.safe_mode,
                        };
                    }
                    eprintln!(
                        "[praisonai] stale engine on :{port} failed authenticated/bridge-rebind verification; respawning"
                    );
                    *state
                        .engine_token
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = generate_token();
                }
                other => log_decision(&other),
            }
        }
    }

    let layout = match resolve_engine(
        env_path("PRAISONAI_ENGINE").as_deref(),
        resource_dir.as_deref(),
        checkout_root().as_deref(),
        &PathFs,
    ) {
        Ok(l) => l,
        Err(e) => {
            return EngineStatus::Failed {
                reason: "Engine not found".into(),
                detail: e,
                tail: String::new(),
                safe_mode: state.safe_mode,
            };
        }
    };

    match std::env::current_exe().ok().as_deref().and_then(app_bundle) {
        Some(b) => std::env::set_var("PRAISONAI_APP_BUNDLE", b),
        None => std::env::remove_var("PRAISONAI_APP_BUNDLE"),
    }

    let inherited: std::collections::BTreeMap<String, String> = std::env::vars_os()
        .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
        .collect();
    let mut spawn = venv_root_for_python(&python, &RealFs, Platform::current())
        .map(|layout| spawn_env(&layout, &inherited, Platform::current()))
        .unwrap_or(inherited);
    let current_token = state
        .engine_token
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    spawn.insert("PRAISONAI_ENGINE_TOKEN".into(), current_token.clone());
    spawn.insert("EXIT_WITH_PARENT".into(), "1".into());
    apply_computer_bridge_env(
        &mut spawn,
        state.safe_mode,
        &state.computer_socket,
        &state.computer_token,
    );

    if let Some(dir) = user_data.as_deref() {
        if let Err(e) = write_engine_token(dir, &current_token) {
            eprintln!("[praisonai] could not write engine.token: {e}");
        }
    }
    match supervisor::start(
        &python.display().to_string(),
        &layout.script.display().to_string(),
        Duration::from_secs(30),
        &shell_version,
        &spawn,
    ) {
        Ok(engine) => {
            let port = engine.port;
            *state.engine.lock().unwrap_or_else(|e| e.into_inner()) = Some(engine);
            *state
                .adopted_port
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
            mark_launch_ready();
            praisonai_desktop_core::tray::set_engine_label(
                app,
                &format!("Engine: ready on :{port}"),
            );
            EngineStatus::Ready {
                port,
                python: python.display().to_string(),
                token: Some(current_token),
                safe_mode: state.safe_mode,
            }
        }
        Err(e) => {
            if let Some(dir) = user_data.as_deref() {
                remove_engine_token(dir);
            }
            mark_launch_crash();
            let (reason, detail, tail) = match e {
                StartError::Spawn(m) => ("Could not start Python".into(), m, String::new()),
                StartError::ExitedEarly { status, tail } => {
                    ("Engine exited before it was ready".into(), status, tail)
                }
                StartError::Crashed { reason, tail } => ("Engine crashed".into(), reason, tail),
                StartError::Announce(a) => (
                    "Bad port announcement".into(),
                    format!("{a:?}"),
                    String::new(),
                ),
                StartError::Timeout { tail } => (
                    "Engine did not report ready in time".into(),
                    "30s".into(),
                    tail,
                ),
            };
            praisonai_desktop_core::tray::set_engine_label(app, &format!("Engine: {reason}"));
            EngineStatus::Failed {
                reason,
                detail,
                tail,
                safe_mode: state.safe_mode,
            }
        }
    }
}

/// RAII guard enforcing single-flight ownership of `AppState::restarting` via
/// atomic `compare_exchange` and guaranteeing release on drop, early return, or
/// task panic.
struct RestartGuard(Arc<AtomicBool>);

impl RestartGuard {
    fn try_acquire(flag: &Arc<AtomicBool>) -> Result<Self, String> {
        flag.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .map(|_| Self(Arc::clone(flag)))
            .map_err(|_| "Engine restart already in progress".to_string())
    }
}

impl Drop for RestartGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Stop the shell-held engine and any adopted lockfile process, then spawn fresh.
#[tauri::command]
async fn restart_engine(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
) -> Result<EngineStatus, String> {
    require_main_window(&window)?;
    let (restart_guard, request_epoch) = {
        let state = app
            .try_state::<AppState>()
            .ok_or_else(|| "app state unavailable".to_string())?;
        let guard = RestartGuard::try_acquire(&state.restarting)?;
        let epoch = issue_session_epoch(&state.session_gate);
        (guard, epoch)
    };
    let app_handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = restart_guard;
        let Some(state) = app_handle.try_state::<AppState>() else {
            return Err("app state unavailable".to_string());
        };
        let _ = run_for_epoch(
            &state.lifecycle_lock,
            &state.session_gate,
            request_epoch,
            || {
                clear_emergency_stop_for_epoch(
                    &state.session_gate,
                    &state.emergency_stopped,
                    request_epoch,
                )
            },
        );

        state
            .watchdog_budget
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
        if let Some(mut engine) = state
            .engine
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            engine.shutdown();
        }
        *state
            .adopted_port
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        if let Some(dir) = user_data_dir() {
            kill_and_clear_lockfile(&dir);
        }
        *state
            .engine_token
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = generate_token();

        Ok(start_or_adopt_engine(&app_handle, &state, false))
    })
    .await
    .map_err(|e| format!("restart_engine task failed: {e}"))?
}

#[tauri::command]
fn engine_status(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<EngineStatus, String> {
    // Reject non-main windows BEFORE triggering any spawn or reclaim.
    require_main_window(&window)?;

    let current_token = state
        .engine_token
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(engine) = state
        .engine
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        return Ok(EngineStatus::Ready {
            port: engine.port,
            python: "already running".into(),
            token: Some(current_token),
            safe_mode: state.safe_mode,
        });
    }
    if let Some(port) = *state
        .adopted_port
        .lock()
        .unwrap_or_else(|e| e.into_inner())
    {
        let shell_version = app.package_info().version.to_string();
        if supervisor::probe_health(port, &shell_version) {
            return Ok(EngineStatus::Ready {
                port,
                python: "already running".into(),
                token: Some(current_token),
                safe_mode: state.safe_mode,
            });
        }
        *state
            .adopted_port
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    Ok(start_or_adopt_engine(&app, &state, true))
}

/// Lightweight background watchdog polling the running engine every 2 s.
///
/// On unexpected exit (not during shutdown or user-triggered restart):
/// 1. Immediately closes all computer overlay windows.
/// 2. Emits `engine-status-changed` (`{"state": "reconnecting"}`).
/// 3. Auto-restarts up to 3 times within 5 minutes (1 s -> 3 s -> 5 s backoff).
/// 4. After 3 failures emits `{"state": "crashed"}`.
fn spawn_engine_watchdog(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let shell_version = app.package_info().version.to_string();
        loop {
            std::thread::sleep(Duration::from_secs(2));
            let Some(state) = app.try_state::<AppState>() else {
                break;
            };
            if state.shutting_down.load(Ordering::SeqCst) {
                break;
            }
            if state.restarting.load(Ordering::SeqCst) {
                continue;
            }

            let mut died_unexpectedly = false;
            {
                let mut guard = state.engine.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(engine) = guard.as_mut() {
                    if let Some(status) = engine.try_exited() {
                        eprintln!("[praisonai] engine exited unexpectedly: {status}");
                        *guard = None;
                        died_unexpectedly = true;
                    }
                }
            }
            if !died_unexpectedly {
                let adopted = *state
                    .adopted_port
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(port) = adopted {
                    if !supervisor::probe_health(port, &shell_version) {
                        eprintln!("[praisonai] adopted engine on :{port} became unreachable");
                        *state
                            .adopted_port
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = None;
                        died_unexpectedly = true;
                    }
                }
            }

            if !died_unexpectedly
                || state.shutting_down.load(Ordering::SeqCst)
                || state.restarting.load(Ordering::SeqCst)
            {
                continue;
            }

            // 1. Immediately tear down native overlays so the screen is never locked.
            {
                let (_lifecycle_guard, _epoch) =
                    begin_session_transition(&state.lifecycle_lock, &state.session_gate);
                let _ = overlay::close_overlay(&app, &state.overlay);
            }
            tray::set_computer_status(&app, ComputerTrayStatus::Idle);
            mark_launch_crash();

            // 2 & 3. Auto-restart up to 3 times within 5 minutes (1s -> 3s -> 5s).
            let mut recovered = false;
            loop {
                if state.shutting_down.load(Ordering::SeqCst)
                    || state.restarting.load(Ordering::SeqCst)
                {
                    recovered = true;
                    break;
                }
                let next_delay = state
                    .watchdog_budget
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .next_backoff(Instant::now());
                let Some(delay) = next_delay else {
                    break;
                };

                let _ = app.emit(
                    "engine-status-changed",
                    serde_json::json!({ "state": "reconnecting" }),
                );
                praisonai_desktop_core::tray::set_engine_label(
                    &app,
                    "Engine: reconnecting\u{2026}",
                );

                // Sleep in short slices so app shutdown wakes immediately.
                let deadline = Instant::now() + delay;
                while Instant::now() < deadline {
                    if state.shutting_down.load(Ordering::SeqCst)
                        || state.restarting.load(Ordering::SeqCst)
                    {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                if state.shutting_down.load(Ordering::SeqCst)
                    || state.restarting.load(Ordering::SeqCst)
                {
                    recovered = true;
                    break;
                }

                if let Some(dir) = user_data_dir() {
                    kill_and_clear_lockfile(&dir);
                }
                *state
                    .engine_token
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = generate_token();

                match start_or_adopt_engine(&app, &state, false) {
                    EngineStatus::Ready {
                        port,
                        token,
                        safe_mode,
                        ..
                    } => {
                        let _ = app.emit(
                            "engine-status-changed",
                            serde_json::json!({
                                "state": "ready",
                                "port": port,
                                "token": token,
                                "safe_mode": safe_mode,
                            }),
                        );
                        recovered = true;
                        break;
                    }
                    EngineStatus::Failed { reason, detail, .. } => {
                        eprintln!(
                            "[praisonai] watchdog restart attempt failed: {reason} ({detail})"
                        );
                    }
                }
            }

            // 4. Budget exhausted: notify UI that the engine has crashed.
            if !recovered && !state.shutting_down.load(Ordering::SeqCst) {
                praisonai_desktop_core::tray::set_engine_label(&app, "Engine: crashed");
                let _ = app.emit(
                    "engine-status-changed",
                    serde_json::json!({ "state": "crashed" }),
                );
            }
        }
    });
}

/// Debounce flag for geometry saves; see the window event handler.
static SAVE_PENDING: AtomicBool = AtomicBool::new(false);

/// Leave a line on disk saying this launch happened, before anything can exit.
fn breadcrumb(primary: bool) {
    use praisonai_desktop_core::startup_log::{line, log_path};
    use std::io::Write;
    let entry = line(now_unix_secs(), Platform::current(), primary, std::process::id());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path(&std::env::temp_dir()))
    {
        let _ = f.write_all(entry.as_bytes());
    }
}

/// Create the user data directory on the primary launch, before any window.
fn ensure_data_dir() {
    if let Some(dir) = user_data_dir() {
        if let Err(e) = std::fs::create_dir_all(&dir) {
            eprintln!("[praisonai] could not create {}: {e}", dir.display());
        }
    }
}

/// Returns `true` for the exact `praisonai-desktop --probe-permissions` fast-path invocation
/// (`argv.len() == 2 && argv[1] == "--probe-permissions"`).
fn is_probe_permissions_argv(args: &[String]) -> bool {
    args.len() == 2 && args[1] == "--probe-permissions"
}

/// Decide whether clicking the macOS Dock icon (`RunEvent::Reopen`) should show/focus `"main"`.
///
/// Always reopens `"main"` when it is hidden or minimized even if `has_visible_windows` is
/// `true` because an overlay window (`computer-hud` / `computer-canvas-*`) is on screen.
#[cfg(any(target_os = "macos", test))]
fn should_reopen_main_window(
    has_visible_windows: bool,
    main_is_visible: bool,
    main_is_minimized: bool,
) -> bool {
    !has_visible_windows || !main_is_visible || main_is_minimized
}

/// Window-state flags persisted and restored for `"main"`.
///
/// Excludes `DECORATIONS`, `VISIBLE`, and `FULLSCREEN` so saved window state
/// can never corrupt macOS `titleBarStyle: "Overlay"` or hide the main window.
fn persisted_window_state_flags() -> StateFlags {
    StateFlags::SIZE | StateFlags::POSITION | StateFlags::MAXIMIZED
}

/// Fast CLI dispatch before booting GTK/X11/WebKit/Tauri.
///
/// Handles `--probe-permissions`, `--version`, `open`, and (on Unix) `exec`s the bundled venv
/// Python with `engine/cli.py` so `praisonai-desktop <cmd>` works natively via
/// Homebrew Cask `binary` and Linux `/usr/bin/praisonai-desktop` with zero
/// binary-name collisions and intact macOS notarization.
fn maybe_dispatch_cli() {
    let raw_args: Vec<String> = std::env::args().collect();
    if is_probe_permissions_argv(&raw_args) {
        #[cfg(target_os = "macos")]
        {
            println!(
                "{}",
                praisonai_computer_core::macos::permissions::probe_permissions_fast_json()
            );
        }
        #[cfg(not(target_os = "macos"))]
        {
            println!(r#"{{"screen_recording":true,"accessibility":true}}"#);
        }
        std::process::exit(0);
    }

    use praisonai_desktop_core::engine_paths::{
        expand_tilde, parse_cli_dispatch, should_dispatch_cli, CliDispatchAction,
    };

    let args: Vec<String> = raw_args.into_iter().skip(1).collect();
    if !should_dispatch_cli(&args) {
        return;
    }

    match parse_cli_dispatch(&args) {
        // Instant Rust-side --version / -V (no Python startup, works pre-venv).
        CliDispatchAction::Version { json } => {
            let ver = env!("PRAISONAI_DESKTOP_VERSION");
            if json {
                println!("{{\"name\":\"praisonai-desktop\",\"version\":\"{ver}\"}}");
            } else {
                println!("praisonai-desktop {ver}");
            }
            std::process::exit(0);
        }
        // `praisonai-desktop open` launches or focuses the GUI cleanly.
        CliDispatchAction::Open { home, help } => {
            if help {
                println!(
                    "usage: praisonai-desktop open\n\nLaunch or focus the PraisonAI Desktop window."
                );
                std::process::exit(0);
            }
            let expanded_home = home.map(|h| expand_tilde(&h, home_dir().as_deref()));
            if let Some(ref h) = expanded_home {
                std::env::set_var("PRAISONAI_DESKTOP_HOME", h);
            }
            #[cfg(target_os = "macos")]
            {
                if let Ok(exe) = std::env::current_exe() {
                    let canon = std::fs::canonicalize(&exe).unwrap_or(exe);
                    if let Some(bundle) = praisonai_desktop_core::engine_paths::app_bundle(&canon) {
                        let mut cmd = std::process::Command::new("/usr/bin/open");
                        if let Some(ref h) = expanded_home {
                            cmd.arg("--env")
                                .arg(format!("PRAISONAI_DESKTOP_HOME={}", h.display()));
                        }
                        cmd.arg("-a").arg(&bundle);
                        praisonai_desktop_core::reclaim::no_console(&mut cmd);
                        let code = cmd.status().ok().and_then(|s| s.code()).unwrap_or(1);
                        std::process::exit(code);
                    }
                }
            }
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::process::CommandExt;
                use std::process::Stdio;

                let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
                    || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
                if !has_display {
                    eprintln!(
                        "error: cannot open PraisonAI Desktop GUI: neither DISPLAY nor WAYLAND_DISPLAY is set."
                    );
                    std::process::exit(1);
                }
                let exe = match std::env::current_exe() {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("error: could not locate executable path: {e}");
                        std::process::exit(1);
                    }
                };
                let mut cmd = std::process::Command::new(&exe);
                if let Some(ref h) = expanded_home {
                    cmd.env("PRAISONAI_DESKTOP_HOME", h);
                }
                cmd.stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                praisonai_desktop_core::reclaim::no_console(&mut cmd);
                // Detach into a new session so the CLI returns immediately.
                unsafe {
                    cmd.pre_exec(|| {
                        if libc::setsid() == -1 {
                            return Err(std::io::Error::last_os_error());
                        }
                        Ok(())
                    });
                }
                match cmd.spawn() {
                    Ok(_) => std::process::exit(0),
                    Err(e) => {
                        eprintln!("error: failed to launch {}: {e}", exe.display());
                        std::process::exit(1);
                    }
                }
            }
            // Bare macOS dev binaries or Windows fall through to Tauri (single-instance focuses GUI).
        }
        CliDispatchAction::Python { home } => {
            #[cfg(unix)]
            {
                use praisonai_desktop_core::engine_paths::{
                    resolve_cli, resolve_cli_python, resource_dir_candidates, RealFs as EngineFs,
                };
                use std::collections::BTreeMap;
                use std::os::unix::process::CommandExt;

                let exe = match std::env::current_exe() {
                    Ok(p) => std::fs::canonicalize(&p).unwrap_or(p),
                    Err(e) => {
                        eprintln!("error: could not locate executable path: {e}");
                        std::process::exit(1);
                    }
                };
                let appdir = env_path("APPDIR");
                let res_dirs =
                    resource_dir_candidates(&exe, appdir.as_deref(), Platform::current());
                let cli_layout = match resolve_cli(
                    env_path("PRAISONAI_CLI").as_deref(),
                    &res_dirs,
                    checkout_root().as_deref(),
                    &EngineFs,
                ) {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    }
                };

                let user_home = home_dir();
                let effective_home = home.or_else(|| env_path("PRAISONAI_DESKTOP_HOME"));
                let default_data = data_dir(
                    None,
                    user_home.as_deref(),
                    Platform::current(),
                    app_data_root().as_deref(),
                );
                let path_env = std::env::var("PATH").ok();
                let python = match resolve_cli_python(
                    effective_home.as_deref(),
                    default_data.as_deref(),
                    env_path("PRAISONAI_PYTHON").as_deref(),
                    checkout_root().as_deref(),
                    user_home.as_deref(),
                    path_env.as_deref(),
                    Platform::current(),
                    &EngineFs,
                ) {
                    Ok(py) => py,
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    }
                };

                let mut cmd = std::process::Command::new(&python);
                cmd.arg(&cli_layout.script).args(&args);
                if let Ok(layout) = venv_root_for_python(&python, &RealFs, Platform::current()) {
                    let inherited: BTreeMap<String, String> = std::env::vars().collect();
                    let clean = praisonai_desktop_core::venv_resolve::spawn_env(
                        &layout,
                        &inherited,
                        Platform::current(),
                    );
                    cmd.env_clear();
                    for (k, v) in clean {
                        cmd.env(k, v);
                    }
                } else {
                    cmd.env_remove("PYTHONPATH");
                    cmd.env_remove("PYTHONHOME");
                    cmd.env_remove("PYTHONSTARTUP");
                }
                cmd.env("PYTHONUTF8", "1");
                cmd.env("PYTHONIOENCODING", "utf-8");
                cmd.env("PRAISONAI_DESKTOP_VERSION", env!("PRAISONAI_DESKTOP_VERSION"));
                praisonai_desktop_core::reclaim::no_console(&mut cmd);
                let err = cmd.exec();
                eprintln!("error: failed to exec {}: {err}", python.display());
                std::process::exit(1);
            }
            #[cfg(not(unix))]
            {
                let _ = home;
            }
        }
    }
}

fn main() {
    maybe_dispatch_cli();
    breadcrumb(false);
    // Apply defensive Linux NVIDIA/Wayland WebKitGTK environment before GTK init.
    praisonai_desktop_core::computer::linux_webkit_env::configure_linux_webkit_env();
    // First, before anything can open an X connection. GTK will not do this
    // for us and the failure without it is a silent exit(1) with no message.
    praisonai_desktop_core::x11_threads::init();
    tauri::Builder::default()
        // Must be registered first: the guard has to run before anything else
        // touches the lockfile or the engine.
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.show();
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
        }))
        .plugin(
            tauri_plugin_window_state::Builder::default()
                .with_state_flags(persisted_window_state_flags())
                .with_filter(|label| !label.starts_with("computer-"))
                .build(),
        )
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            use praisonai_desktop_core::startup_log::{
                load_launch_health, record_launch_attempt, save_launch_health,
                should_enter_safe_mode,
            };

            breadcrumb(true);
            ensure_data_dir();

            // Startup Safe Mode crash-loop detection.
            let health_path = launch_health_file();
            let mut health = load_launch_health(&health_path);
            record_launch_attempt(&mut health, now_unix_secs());
            let _ = save_launch_health(&health_path, &health);
            let safe_mode = should_enter_safe_mode(&health);

            let audio = Arc::new(AudioDuplexEngine::new(AudioPipelineConfig::default()));
            let emergency_stopped = Arc::new(AtomicBool::new(false));
            #[cfg(target_os = "macos")]
            let preemption_monitor =
                Arc::new(praisonai_computer_core::macos::tap::MacPreemptionMonitor::new());

            // Start the live Tokio computer-use IPC bridge server unless Safe Mode is active.
            let (bridge_server, computer_socket, computer_token) = if safe_mode {
                eprintln!(
                    "[praisonai] Safe Mode active after consecutive crashes; computer bridge and overlays disabled"
                );
                (None, String::new(), String::new())
            } else {
                let endpoint = current_ipc_endpoint();
                let socket_str = endpoint_to_string(&endpoint);
                let token = generate_token();
                let handler = Arc::new(DesktopBridgeHandler::new(
                    app.handle().clone(),
                    Arc::clone(&audio),
                    #[cfg(target_os = "macos")]
                    Arc::clone(&preemption_monitor),
                    #[cfg(target_os = "macos")]
                    Arc::clone(&emergency_stopped),
                ));
                let cfg = BridgeServerConfig::new(endpoint, token.clone());
                let bridge_handler: Arc<dyn BridgeHandler> =
                    Arc::clone(&handler) as Arc<dyn BridgeHandler>;
                match tauri::async_runtime::block_on(async {
                    BridgeServer::start(cfg, bridge_handler)
                }) {
                    Ok(handle) => {
                        let shared_handle = Arc::new(handle);
                        handler.set_bridge_handle(Arc::downgrade(&shared_handle));
                        (Some(shared_handle), socket_str, token)
                    }
                    Err(e) => {
                        eprintln!("[praisonai] computer bridge server unavailable: {e}");
                        (None, String::new(), String::new())
                    }
                }
            };

            app.manage(AppState {
                engine: Mutex::new(None),
                adopted_port: Mutex::new(None),
                engine_token: Mutex::new(generate_token()),
                computer_token,
                computer_socket,
                bridge_server: Mutex::new(bridge_server),
                audio,
                voice_state: Mutex::new(VoiceHudSnapshot::default()),
                #[cfg(target_os = "macos")]
                preemption_monitor,
                motor_active_until_ms: AtomicU64::new(0),
                resume_grace_until_ms: AtomicU64::new(0),
                safe_mode,
                overlay: OverlayState::default(),
                provision_child_pid: Mutex::new(None),
                provision_cancelled: AtomicBool::new(false),
                shutting_down: AtomicBool::new(false),
                restarting: Arc::new(AtomicBool::new(false)),
                watchdog_budget: Mutex::new(RestartBudget::default()),
                emergency_stopped,
                layout_fence: Mutex::new((None, 1)),
                session_gate: Mutex::new(0),
                lifecycle_lock: Mutex::new(()),
            });

            spawn_engine_watchdog(app.handle().clone());

            if let Err(e) =
                tray::build_with_computer_handler(app.handle(), handle_computer_tray_action)
            {
                eprintln!("tray unavailable, continuing without it: {e}");
            }
            register_computer_hotkeys(app.handle());
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() == CONFIRM_LABEL
                && matches!(
                    event,
                    tauri::WindowEvent::Destroyed | tauri::WindowEvent::CloseRequested { .. }
                )
            {
                if let Some(win) = window.app_handle().get_webview_window(CONFIRM_LABEL) {
                    praisonai_desktop_core::computer::panel_macos::unregister_overlay_window(&win);
                }
                if let Some(state) = window.app_handle().try_state::<AppState>() {
                    overlay::cancel_pending_confirm(
                        window.app_handle(),
                        &state.overlay,
                        "window_closed",
                    );
                }
                return;
            }
            if window.label() == HUD_LABEL
                && matches!(
                    event,
                    tauri::WindowEvent::Destroyed | tauri::WindowEvent::CloseRequested { .. }
                )
            {
                if let Some(win) = window.app_handle().get_webview_window(HUD_LABEL) {
                    praisonai_desktop_core::computer::panel_macos::unregister_overlay_window(&win);
                }
                return;
            }
            if window.label() != "main" {
                return;
            }
            if matches!(
                event,
                tauri::WindowEvent::Moved(_) | tauri::WindowEvent::Resized(_)
            ) {
                let app = window.app_handle().clone();
                if !SAVE_PENDING.swap(true, Ordering::SeqCst) {
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(400));
                        SAVE_PENDING.store(false, Ordering::SeqCst);
                        let _ = app.save_window_state(persisted_window_state_flags());
                    });
                }
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let _ = window
                    .app_handle()
                    .save_window_state(persisted_window_state_flags());
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .invoke_handler(tauri::generate_handler![
            engine_status,
            engine_auth_token,
            restart_engine,
            provision_engine,
            provision_preflight,
            provision_cancel,
            export_diagnostic_bundle,
            computer_overlay_open,
            computer_overlay_close,
            computer_overlay_status,
            computer_emergency_stop,
            computer_resume,
            computer_hud_pause,
            computer_hud_resume,
            computer_hud_current_state,
            computer_canvas_current_state,
            computer_voice_toggle,
            computer_microphone_permission,
            computer_request_microphone_permission,
            open_permission_settings,
            open_workspace_terminal,
            request_permission,
            reset_permission,
            computer_confirm_show,
            computer_confirm_pending,
            computer_confirm_respond,
            relaunch_app,
            check_signed_update,
            install_signed_update,
        ])
        .build(tauri::generate_context!())
        .expect("error while building the PraisonAI desktop shell")
        .run(|app, event| {
            #[cfg(target_os = "macos")]
            if let tauri::RunEvent::Reopen {
                has_visible_windows,
                ..
            } = &event
            {
                if let Some(window) = app.get_webview_window("main") {
                    let main_is_visible = window.is_visible().unwrap_or(false);
                    let main_is_minimized = window.is_minimized().unwrap_or(false);
                    if should_reopen_main_window(
                        *has_visible_windows,
                        main_is_visible,
                        main_is_minimized,
                    ) {
                        if let Err(error) = window.show() {
                            eprintln!(
                                "[praisonai] failed to show main window on reopen: {error}"
                            );
                        }
                        if let Err(error) = window.unminimize() {
                            eprintln!(
                                "[praisonai] failed to unminimize main window on reopen: {error}"
                            );
                        }
                        if let Err(error) = window.set_focus() {
                            eprintln!(
                                "[praisonai] failed to focus main window on reopen: {error}"
                            );
                        }
                    }
                }
            }

            // Dropping managed state on exit is not guaranteed, so reap here
            // explicitly. Verified by `pgrep -f server.py` after quit.
            if matches!(
                event,
                tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
            ) {
                let _ = app.save_window_state(persisted_window_state_flags());
                mark_clean_exit();
                if let Some(gs) =
                    app.try_state::<tauri_plugin_global_shortcut::GlobalShortcut<tauri::Wry>>()
                {
                    let _ = gs.unregister_all();
                }
                if let Some(state) = app.try_state::<AppState>() {
                    state.shutting_down.store(true, Ordering::SeqCst);
                    let _ = state.audio.stop();
                    #[cfg(target_os = "macos")]
                    stop_macos_preemption_monitor(&state.preemption_monitor);
                    let _ = overlay::close_overlay(app, &state.overlay);
                    if let Some(handle) = state
                        .bridge_server
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    {
                        handle.shutdown();
                    }
                    if let Some(pid) = state
                        .provision_child_pid
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    {
                        kill_pid(pid);
                    }
                    if let Some(mut engine) = state
                        .engine
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    {
                        engine.shutdown();
                        if let Some(dir) = user_data_dir() {
                            remove_engine_token(&dir);
                        }
                    }
                }
            }
        });
}

#[cfg(test)]
mod hotkey_tests {
    use super::*;
    use tauri_plugin_global_shortcut::{Code, Modifiers};

    #[test]
    fn computer_hotkeys_parse_cleanly_and_avoid_cjk_ime_ctrl_space() {
        let stop = Shortcut::from_str(HOTKEY_EMERGENCY_STOP)
            .expect("CmdOrCtrl+Shift+. must parse as a valid global shortcut");
        let guide = Shortcut::from_str(HOTKEY_TOGGLE_GUIDE)
            .expect("CmdOrCtrl+Shift+G must parse as a valid global shortcut");
        let ctrl_space = Shortcut::from_str("Ctrl+Space").expect("Ctrl+Space parses");

        assert_ne!(stop.id(), guide.id(), "hotkeys must have distinct IDs");
        assert_ne!(
            guide.id(),
            ctrl_space.id(),
            "guide toggle hotkey must not hijack Ctrl+Space CJK IME switching"
        );

        #[cfg(target_os = "macos")]
        let expected_mods = Modifiers::SUPER | Modifiers::SHIFT;
        #[cfg(not(target_os = "macos"))]
        let expected_mods = Modifiers::CONTROL | Modifiers::SHIFT;

        assert_eq!(stop, Shortcut::new(Some(expected_mods), Code::Period));
        assert_eq!(guide, Shortcut::new(Some(expected_mods), Code::KeyG));
    }

    #[test]
    fn hotkey_event_dispatch_fires_only_on_press() {
        let stop = Shortcut::from_str(HOTKEY_EMERGENCY_STOP).unwrap();
        let guide = Shortcut::from_str(HOTKEY_TOGGLE_GUIDE).unwrap();
        let stop_id = Some(stop.id());
        let guide_id = Some(guide.id());

        assert_eq!(
            hotkey_action_for_event(stop.id(), ShortcutState::Pressed, stop_id, guide_id),
            Some(GlobalHotkeyAction::EmergencyStop)
        );
        assert_eq!(
            hotkey_action_for_event(guide.id(), ShortcutState::Pressed, stop_id, guide_id),
            Some(GlobalHotkeyAction::ToggleGuide)
        );
        assert_eq!(
            hotkey_action_for_event(stop.id(), ShortcutState::Released, stop_id, guide_id),
            None
        );
        assert_eq!(
            hotkey_action_for_event(guide.id(), ShortcutState::Released, stop_id, guide_id),
            None
        );
        assert_eq!(
            hotkey_action_for_event(999_999, ShortcutState::Pressed, stop_id, guide_id),
            None
        );
    }

    #[test]
    fn signed_updater_gate_refuses_adhoc_macos_and_missing_pubkey() {
        // Missing pubkey is always refused on every OS.
        assert!(resolve_signed_updater_pubkey(false, None, None).is_err());
        assert!(resolve_signed_updater_pubkey(false, Some("   "), None).is_err());
        assert!(resolve_signed_updater_pubkey(true, None, Some("1")).is_err());

        // Ad-hoc signed macOS build is refused even when pubkey is present.
        let mac_err = resolve_signed_updater_pubkey(true, Some("dW50cnVzdGVk"), None)
            .expect_err("ad-hoc macOS builds must refuse auto-update");
        assert!(
            mac_err.contains("ad-hoc") && mac_err.contains("TCC"),
            "unexpected error: {mac_err}"
        );
        assert!(resolve_signed_updater_pubkey(true, Some("dW50cnVzdGVk"), Some("0")).is_err());

        // Developer-ID signed macOS build with pubkey is allowed.
        assert_eq!(
            resolve_signed_updater_pubkey(true, Some("dW50cnVzdGVk"), Some("1")).unwrap(),
            "dW50cnVzdGVk"
        );
        assert_eq!(
            resolve_signed_updater_pubkey(true, Some("dW50cnVzdGVk"), Some("true")).unwrap(),
            "dW50cnVzdGVk"
        );

        // Non-macOS with pubkey is allowed without macOS signed flag.
        assert_eq!(
            resolve_signed_updater_pubkey(false, Some("dW50cnVzdGVk"), None).unwrap(),
            "dW50cnVzdGVk"
        );
    }

    #[test]
    fn tauri_conf_declares_updater_plugin_config_to_prevent_startup_panic() {
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json"))
            .expect("tauri.conf.json must parse as valid JSON");
        let updater = conf
            .get("plugins")
            .and_then(|p| p.get("updater"))
            .expect("tauri.conf.json must include plugins.updater object");
        assert!(
            updater.get("pubkey").is_some_and(|v| v.is_string()),
            "plugins.updater.pubkey must be a string, got: {updater}"
        );
        assert!(
            updater.get("endpoints").is_some_and(|v| v.is_array()),
            "plugins.updater.endpoints must be an array, got: {updater}"
        );
    }

    #[test]
    fn confirm_decision_to_json_emits_timeout_and_physical_verified_fields() {
        let allow_json = confirm_decision_to_json(&ConfirmDecision {
            action_id: "act-1".into(),
            approved: true,
            reason: "user_allow".into(),
        });
        assert_eq!(allow_json["approved"], true);
        assert_eq!(allow_json["decision"], "allow");
        assert_eq!(allow_json["timed_out"], false);
        assert_eq!(allow_json["physical_verified"], true);

        let deny_json = confirm_decision_to_json(&ConfirmDecision {
            action_id: "act-2".into(),
            approved: false,
            reason: "escape".into(),
        });
        assert_eq!(deny_json["approved"], false);
        assert_eq!(deny_json["decision"], "deny");
        assert_eq!(deny_json["timed_out"], false);
        assert_eq!(deny_json["physical_verified"], false);

        let timeout_json = confirm_decision_to_json(&ConfirmDecision {
            action_id: "act-3".into(),
            approved: false,
            reason: "timeout".into(),
        });
        assert_eq!(timeout_json["approved"], false);
        assert_eq!(timeout_json["decision"], "timeout");
        assert_eq!(timeout_json["timed_out"], true);
        assert_eq!(timeout_json["physical_verified"], false);
    }

    #[test]
    fn base64_encode_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[derive(Debug, PartialEq)]
    struct A11yCallRecord {
        pid: Option<u32>,
        max_nodes: usize,
        origin_x: f64,
        origin_y: f64,
        display_width: f64,
        display_height: f64,
    }

    struct MockBridgeBackend {
        displays: Mutex<Result<Vec<DisplayInfo>, CaptureError>>,
        frame: Mutex<Option<Result<CapturedFrame, CaptureError>>>,
        dispatched: Mutex<Vec<(InputAction, Option<u32>)>>,
        dispatch_err: Mutex<Option<DriverError>>,
        modifiers_released: AtomicBool,
        secure_input: AtomicBool,
        overlay: OverlayState,
        status_updates: Mutex<Vec<serde_json::Value>>,
        layout_fence: Mutex<(Option<String>, u64)>,
        launched_apps: Mutex<Vec<String>>,
        audio_start_aec: Mutex<Vec<Option<bool>>>,
        a11y_calls: Mutex<Vec<A11yCallRecord>>,
        a11y_snap: Mutex<Option<A11ySnapshot>>,
        secure_mask_result: Mutex<SecureMaskResult>,
        parked_targets: Mutex<Vec<(f64, f64)>>,
        parked_target_batches: Mutex<Vec<Vec<(f64, f64)>>>,
        permission_requests: Mutex<Vec<String>>,
        permission_resets: Mutex<Vec<String>>,
        window_at_calls: Mutex<Vec<(f64, f64)>>,
    }

    impl MockBridgeBackend {
        fn sample() -> Self {
            Self {
                displays: Mutex::new(Ok(vec![DisplayInfo {
                    id: "display-1".into(),
                    numeric_id: 1,
                    name: "Built-in Retina".into(),
                    origin_x: 0.0,
                    origin_y: 0.0,
                    width_pt: 1512.0,
                    height_pt: 982.0,
                    pixel_width: 3024,
                    pixel_height: 1964,
                    scale_factor: 2.0,
                    is_primary: true,
                }])),
                frame: Mutex::new(Some(Ok(CapturedFrame {
                    display_id: "display-1".into(),
                    width: 8,
                    height: 8,
                    stride: 32,
                    format: praisonai_computer_core::driver::PixelFormat::Rgba8,
                    pixels: vec![128u8; 8 * 8 * 4],
                    timestamp_ms: 1_700_000_000_000,
                    scale_factor: 2.0,
                }))),
                dispatched: Mutex::new(Vec::new()),
                dispatch_err: Mutex::new(None),
                modifiers_released: AtomicBool::new(false),
                secure_input: AtomicBool::new(false),
                overlay: OverlayState::default(),
                status_updates: Mutex::new(Vec::new()),
                layout_fence: Mutex::new((None, 1)),
                launched_apps: Mutex::new(Vec::new()),
                audio_start_aec: Mutex::new(Vec::new()),
                a11y_calls: Mutex::new(Vec::new()),
                a11y_snap: Mutex::new(None),
                secure_mask_result: Mutex::new(SecureMaskResult {
                    masked: true,
                    count: 0,
                    truncated: false,
                    masked_rects: Vec::new(),
                }),
                parked_targets: Mutex::new(Vec::new()),
                parked_target_batches: Mutex::new(Vec::new()),
                permission_requests: Mutex::new(Vec::new()),
                permission_resets: Mutex::new(Vec::new()),
                window_at_calls: Mutex::new(Vec::new()),
            }
        }

        fn mock_overlay_status(&self) -> OverlayStatus {
            OverlayStatus {
                active: true,
                canvas_open: true,
                hud_open: true,
                confirm_open: false,
                confirm_pill_active: false,
                canvas_count: 1,
                generation_id: 3,
            }
        }
    }

    impl BridgeRpcBackend for MockBridgeBackend {
        fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
            self.displays.lock().unwrap().clone()
        }

        fn capture_display(&self, _display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
            self.frame
                .lock()
                .unwrap()
                .clone()
                .unwrap_or(Err(CaptureError::PermissionDenied))
        }

        fn capture_app_scope(
            &self,
            scopes: &[String],
            display_id: Option<&str>,
        ) -> Result<ScopedCapturedFrame, CaptureError> {
            let frame = self.capture_display(display_id)?;
            let app = scopes.first().cloned().unwrap_or_default();
            Ok(ScopedCapturedFrame {
                frame,
                window: AppWindowInfo {
                    pid: Some(4242),
                    app_name: app.clone(),
                    bundle_id: format!("{}.exe", app.to_ascii_lowercase()),
                    window_title: format!("Untitled - {app}"),
                },
                window_handle: Some(0x1234),
            })
        }

        fn mask_capture_secure_rects(
            &self,
            _frame: &mut CapturedFrame,
            _displays: &[DisplayInfo],
            _scoped_window_handle: Option<isize>,
        ) -> SecureMaskResult {
            self.secure_mask_result.lock().unwrap().clone()
        }

        fn park_hud_for_target(&self, x: f64, y: f64) -> bool {
            self.park_hud_for_targets(&[(x, y)])
        }

        fn park_hud_for_targets(&self, targets: &[(f64, f64)]) -> bool {
            self.parked_target_batches
                .lock()
                .unwrap()
                .push(targets.to_vec());
            self.parked_targets.lock().unwrap().extend_from_slice(targets);
            true
        }

        fn request_permission(&self, kind: &str) -> serde_json::Value {
            self.permission_requests
                .lock()
                .unwrap()
                .push(kind.to_string());
            serde_json::json!({
                "ok": true,
                "kind": kind,
                "opened_settings": true,
            })
        }

        fn reset_permission(&self, kind: &str) -> serde_json::Value {
            self.permission_resets
                .lock()
                .unwrap()
                .push(kind.to_string());
            serde_json::json!({
                "ok": true,
                "kind": kind,
                "reset_service": "ScreenCapture",
                "opened_settings": true,
            })
        }

        fn dispatch_input(
            &self,
            action: &InputAction,
            _displays: &[DisplayInfo],
            target_pid: Option<u32>,
        ) -> Result<(), DriverError> {
            self.dispatched
                .lock()
                .unwrap()
                .push((action.clone(), target_pid));
            if let Some(err) = self.dispatch_err.lock().unwrap().clone() {
                return Err(err);
            }
            Ok(())
        }

        fn release_all_modifiers(&self) -> Result<(), DriverError> {
            self.modifiers_released.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn is_secure_input_active(&self) -> bool {
            self.secure_input.load(Ordering::SeqCst)
        }

        fn overlay_status_query(&self) -> Result<(OverlayStatus, HudTrustState), (i32, String)> {
            Ok((self.mock_overlay_status(), self.overlay.hud_state()))
        }

        fn overlay_status_update(
            &self,
            params: &serde_json::Value,
        ) -> Result<(OverlayStatus, HudTrustState), (i32, String)> {
            let (hud, event_payload) = self.overlay.apply_hud_state_update(params);
            self.status_updates.lock().unwrap().push(event_payload);
            Ok((self.mock_overlay_status(), hud))
        }

        fn current_generation_for_displays(&self, displays: &[DisplayInfo]) -> u64 {
            advance_layout_fence(&self.layout_fence, displays)
        }

        fn active_layout_generation(&self, displays: &[DisplayInfo]) -> Option<u64> {
            current_layout_fence_if_captured(&self.layout_fence, displays)
        }

        fn launch_application(&self, app_name: &str) -> Result<(), DriverError> {
            self.launched_apps.lock().unwrap().push(app_name.to_string());
            Ok(())
        }

        fn audio_start(&self, aec_enabled: Option<bool>) -> Result<AudioEngineStatus, String> {
            self.audio_start_aec.lock().unwrap().push(aec_enabled);
            Ok(AudioEngineStatus {
                running: true,
                input_device: Some("Mock Mic".into()),
                output_device: Some("Mock Speaker".into()),
                input_sample_rate: praisonai_computer_core::audio::AUDIO_IN_SAMPLE_RATE_HZ,
                output_sample_rate: praisonai_computer_core::audio::AUDIO_OUT_SAMPLE_RATE_HZ,
                rms_level: 0.0,
                aec_enabled: aec_enabled.unwrap_or(true),
                generation: 0,
                last_error: None,
            })
        }

        fn window_at(&self, x: f64, y: f64) -> AppWindowInfo {
            self.window_at_calls.lock().unwrap().push((x, y));
            AppWindowInfo::default()
        }

        fn snapshot_a11y(
            &self,
            pid: Option<u32>,
            max_nodes: usize,
            origin_x: f64,
            origin_y: f64,
            display_width: f64,
            display_height: f64,
        ) -> A11ySnapshot {
            self.a11y_calls.lock().unwrap().push(A11yCallRecord {
                pid,
                max_nodes,
                origin_x,
                origin_y,
                display_width,
                display_height,
            });
            self.a11y_snap
                .lock()
                .unwrap()
                .clone()
                .unwrap_or_default()
        }
    }

    #[test]
    fn dispatch_bridge_rpc_routes_native_drivers_hud_state_and_rejects_unknown() {
        let backend = MockBridgeBackend::sample();

        // 1. list_displays returns JSON array matching bridge.py schema.
        let disp_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(1)),
                "list_displays",
                serde_json::json!({}),
            ),
        );
        assert!(disp_resp.error.is_none());
        let arr = disp_resp.result.unwrap();
        let displays = arr.as_array().expect("list_displays must return array");
        assert_eq!(displays.len(), 1);
        assert_eq!(displays[0]["display_id"], "display-1");
        assert_eq!(displays[0]["width_pt"], 1512.0);
        assert_eq!(displays[0]["width_px"], 3024);
        assert_eq!(displays[0]["is_primary"], true);

        // 2. capture_frame encodes JPEG + base64, includes secure_rects_masked metadata,
        //    and fails cleanly on error.
        *backend.secure_mask_result.lock().unwrap() = SecureMaskResult {
            masked: true,
            count: 2,
            truncated: false,
            masked_rects: vec![
                serde_json::json!({"x": 100.0, "y": 200.0, "width": 300.0, "height": 40.0}),
                serde_json::json!({"x": 100.0, "y": 300.0, "width": 300.0, "height": 40.0}),
            ],
        };
        let cap_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(2)),
                "capture_frame",
                serde_json::json!({ "display_id": "display-1" }),
            ),
        );
        assert!(cap_resp.error.is_none());
        let cap_val = cap_resp.result.unwrap();
        assert_eq!(cap_val["mime_type"], "image/jpeg");
        assert_eq!(cap_val["width"], 8);
        assert_eq!(cap_val["height"], 8);
        assert_eq!(cap_val["display_id"], "display-1");
        assert_eq!(cap_val["geometry"]["width_pt"], 1512.0);
        assert_eq!(cap_val["secure_rects_masked"], true);
        assert_eq!(cap_val["secure_rects_count"], 2);
        assert_eq!(cap_val["secure_rects_truncated"], false);
        assert_eq!(cap_val["masked_secure_rects"].as_array().unwrap().len(), 2);
        assert!(
            cap_val["image_b64"].as_str().unwrap().starts_with("/9j/"),
            "JPEG base64 should start with /9j/"
        );

        *backend.secure_mask_result.lock().unwrap() = SecureMaskResult {
            masked: false,
            count: 0,
            truncated: true,
            masked_rects: Vec::new(),
        };
        let unmasked_val = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(201)),
                "capture_frame",
                serde_json::json!({ "display_id": "display-1" }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(unmasked_val["secure_rects_masked"], false);
        assert_eq!(unmasked_val["secure_rects_count"], 0);
        assert_eq!(unmasked_val["secure_rects_truncated"], true);

        *backend.frame.lock().unwrap() = Some(Err(CaptureError::PermissionDenied));
        let cap_err = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(3)),
                "capture_frame",
                serde_json::json!({}),
            ),
        );
        assert!(cap_err.result.is_none());
        assert_eq!(cap_err.error.as_ref().unwrap().code, -32010);

        // 3. is_secure_input_active returns JSON bool.
        let sec_false = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(4)),
                "is_secure_input_active",
                serde_json::json!({}),
            ),
        );
        assert_eq!(sec_false.result, Some(serde_json::Value::Bool(false)));
        backend.secure_input.store(true, Ordering::SeqCst);
        let sec_true = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(5)),
                "is_secure_input_active",
                serde_json::json!({}),
            ),
        );
        assert_eq!(sec_true.result, Some(serde_json::Value::Bool(true)));

        // 4. execute_action dispatches InputAction and reports DriverError as blocked_reason.
        let act_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(6)),
                "execute_action",
                serde_json::json!({
                    "verb": "double_click",
                    "point": { "x": 500.0, "y": 250.0 },
                    "target_pid": 4242,
                    "metadata": { "action_id": "act-9" },
                }),
            ),
        );
        assert!(act_resp.error.is_none());
        let act_val = act_resp.result.unwrap();
        assert_eq!(act_val["success"], true);
        assert_eq!(act_val["action_id"], "act-9");
        assert_eq!(act_val["delivered_via"], "native_driver");
        let dispatched = backend.dispatched.lock().unwrap();
        assert_eq!(dispatched.len(), 1);
        assert_eq!(dispatched[0].1, Some(4242));
        assert_eq!(
            dispatched[0].0,
            InputAction::MouseClick {
                x: 500.0,
                y: 250.0,
                button: MouseButton::Left,
                clicks: 2,
                display_id: None,
                normalized: true,
            }
        );
        drop(dispatched);

        // Hotkey / press / key_combo parsing with modifiers.
        let hk_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(7)),
                "execute_action",
                serde_json::json!({ "verb": "hotkey", "keys": ["cmd", "shift", "p"] }),
            ),
        );
        assert_eq!(hk_resp.result.unwrap()["success"], true);
        assert_eq!(
            backend.dispatched.lock().unwrap().last().unwrap().0,
            InputAction::KeyCombo {
                key: "p".into(),
                modifiers: vec![KeyModifier::CommandSuper, KeyModifier::Shift],
            }
        );

        let press_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(70)),
                "execute_action",
                serde_json::json!({ "verb": "press", "key": "cmd+k" }),
            ),
        );
        assert_eq!(press_resp.result.unwrap()["success"], true);
        assert_eq!(
            backend.dispatched.lock().unwrap().last().unwrap().0,
            InputAction::KeyCombo {
                key: "k".into(),
                modifiers: vec![KeyModifier::CommandSuper],
            }
        );

        let combo_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(71)),
                "execute_action",
                serde_json::json!({ "verb": "key_combo", "keys": ["ctrl", "c"] }),
            ),
        );
        assert_eq!(combo_resp.result.unwrap()["success"], true);
        assert_eq!(
            backend.dispatched.lock().unwrap().last().unwrap().0,
            InputAction::KeyCombo {
                key: "c".into(),
                modifiers: vec![KeyModifier::Control],
            }
        );

        // DriverError::SecureInputActive -> success=false, blocked_reason="secure_input_active".
        *backend.dispatch_err.lock().unwrap() = Some(DriverError::SecureInputActive);
        let blocked_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(8)),
                "execute_action",
                serde_json::json!({ "verb": "type", "text": "secret" }),
            ),
        );
        let blocked_val = blocked_resp.result.unwrap();
        assert_eq!(blocked_val["success"], false);
        assert_eq!(blocked_val["blocked_reason"], "secure_input_active");

        // 5. release_all_modifiers invokes backend release.
        let rel_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(9)),
                "release_all_modifiers",
                serde_json::json!({}),
            ),
        );
        assert_eq!(rel_resp.result.unwrap()["ok"], true);
        assert!(backend.modifiers_released.load(Ordering::SeqCst));

        // 6. snapshot_a11y / frontmost_app / window_at return real schemas (never accepted:true).
        let a11y = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(10)),
                "snapshot_a11y",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        assert_eq!(a11y["nodes"], serde_json::json!([]));
        assert!(a11y.get("accepted").is_none());

        let fm = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(11)),
                "frontmost_app",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        assert_eq!(fm["pid"], serde_json::Value::Null);
        assert_eq!(fm["app_name"], "");

        // 7. overlay_status: query does not emit update; state payload updates & emits.
        let query_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(12)),
                "overlay_status",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        assert_eq!(query_resp["ok"], true);
        assert_eq!(query_resp["state"], "guide");
        assert_eq!(query_resp["hud_visible"], true);
        assert_eq!(query_resp["canvas_count"], 1);
        assert_eq!(backend.status_updates.lock().unwrap().len(), 0);

        let update_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(13)),
                "overlay_status",
                serde_json::json!({
                    "state": "paused",
                    "message": "Paused for password entry",
                    "privacy_masked": true,
                }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(update_resp["state"], "paused");
        assert_eq!(update_resp["message"], "Paused for password entry");
        assert_eq!(update_resp["privacy_masked"], true);
        assert_eq!(backend.status_updates.lock().unwrap().len(), 1);
        assert_eq!(
            backend.status_updates.lock().unwrap()[0]["trust_state"],
            "paused"
        );

        let alias_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(14)),
                "overlay_set_state",
                serde_json::json!({ "state": "drive", "privacy_masked": false }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(alias_resp["state"], "drive");
        assert_eq!(alias_resp["privacy_masked"], false);
        assert_eq!(backend.status_updates.lock().unwrap().len(), 2);

        // 8. Unknown RPC method returns -32601 (never silently accepted).
        let unknown = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(15)),
                "does_not_exist",
                serde_json::json!({}),
            ),
        );
        assert!(unknown.result.is_none());
        let err = unknown.error.expect("unknown method must return RPC error");
        assert_eq!(err.code, -32601);
        assert!(err.message.contains("does_not_exist"));

        // 9. Non-empty app_scope uses window-scoped capture and returns scoped_window metadata.
        // Empty/omitted scope still captures the display. Unsupported scoped capture fails closed
        // with -32004, and malformed app_scope fails closed with -32602.
        let scoped_backend = MockBridgeBackend::sample();
        let scoped_arr = dispatch_bridge_rpc(
            &scoped_backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(16)),
                "capture_frame",
                serde_json::json!({ "app_scope": ["Safari"] }),
            ),
        );
        assert!(
            scoped_arr.error.is_none(),
            "window-scoped capture must succeed when the backend supports it: {:?}",
            scoped_arr.error
        );
        let scoped_arr_res = scoped_arr.result.unwrap();
        assert!(scoped_arr_res["generation_id"].as_u64().unwrap() >= 1);
        assert_eq!(scoped_arr_res["scoped_window"]["app_name"], "Safari");
        assert_eq!(scoped_arr_res["scoped_window"]["pid"], 4242);

        let scoped_str = dispatch_bridge_rpc(
            &scoped_backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(161)),
                "capture_frame",
                serde_json::json!({ "app_scope": "Safari" }),
            ),
        );
        assert!(
            scoped_str.error.is_none(),
            "string app_scope must use window-scoped capture: {:?}",
            scoped_str.error
        );
        assert_eq!(
            scoped_str.result.unwrap()["scoped_window"]["app_name"],
            "Safari"
        );

        struct UnsupportedScopeBackend;
        impl BridgeRpcBackend for UnsupportedScopeBackend {
            fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
                MockBridgeBackend::sample().list_displays()
            }
            fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
                MockBridgeBackend::sample().capture_display(display_id)
            }
            fn dispatch_input(
                &self,
                _: &InputAction,
                _: &[DisplayInfo],
                _: Option<u32>,
            ) -> Result<(), DriverError> {
                Ok(())
            }
            fn release_all_modifiers(&self) -> Result<(), DriverError> {
                Ok(())
            }
            fn is_secure_input_active(&self) -> bool {
                false
            }
            fn overlay_status_query(&self) -> Result<(OverlayStatus, HudTrustState), (i32, String)> {
                Err((-32000, "unused".into()))
            }
            fn overlay_status_update(
                &self,
                _: &serde_json::Value,
            ) -> Result<(OverlayStatus, HudTrustState), (i32, String)> {
                Err((-32000, "unused".into()))
            }
        }
        let refused = dispatch_bridge_rpc(
            &UnsupportedScopeBackend,
            JsonRpcRequest::new(
                Some(serde_json::json!(163)),
                "capture_frame",
                serde_json::json!({ "app_scope": ["Safari"] }),
            ),
        );
        assert_eq!(
            refused
                .error
                .expect("unsupported window-scoped capture must fail closed")
                .code,
            -32004
        );

        for invalid_scope in [
            serde_json::json!([42]),
            serde_json::json!([true]),
            serde_json::json!([null]),
            serde_json::json!(["Notepad", 42]),
            serde_json::json!({ "app": "Notepad" }),
            serde_json::json!(123),
            serde_json::json!(true),
        ] {
            let bad = dispatch_bridge_rpc(
                &scoped_backend,
                JsonRpcRequest::new(
                    Some(serde_json::json!(164)),
                    "capture_frame",
                    serde_json::json!({ "app_scope": invalid_scope }),
                ),
            );
            assert!(bad.result.is_none());
            let err = bad
                .error
                .expect("malformed app_scope must fail closed with -32602");
            assert_eq!(err.code, -32602);
            assert!(err.message.contains("Invalid app_scope"));
        }

        let empty_scope = dispatch_bridge_rpc(
            &scoped_backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(162)),
                "capture_frame",
                serde_json::json!({ "app_scope": [] }),
            ),
        );
        assert!(
            empty_scope.error.is_none(),
            "empty app_scope array must succeed: {:?}",
            empty_scope.error
        );
        assert!(empty_scope.result.unwrap()["generation_id"].as_u64().unwrap() >= 1);

        let fresh_backend = MockBridgeBackend::sample();
        let fresh = dispatch_bridge_rpc(
            &fresh_backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(17)),
                "capture_frame",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        assert!(fresh["generation_id"].as_u64().unwrap() >= 1);

        // 10. Layout fence starts at 1, stays stable on identical layout, and bumps on change.
        let tracker = Mutex::new((None, 1));
        let d1 = backend.list_displays().unwrap();
        assert_eq!(advance_layout_fence(&tracker, &d1), 1);
        assert_eq!(advance_layout_fence(&tracker, &d1), 1);
        let mut d2 = d1.clone();
        d2[0].pixel_width = 1920;
        assert_eq!(advance_layout_fence(&tracker, &d2), 2);

        // 11. Emergency Stop blocks execute_action fail-closed.
        struct StoppedBackend;
        impl BridgeRpcBackend for StoppedBackend {
            fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> { Ok(vec![]) }
            fn capture_display(&self, _: Option<&str>) -> Result<CapturedFrame, CaptureError> {
                Err(CaptureError::PermissionDenied)
            }
            fn dispatch_input(&self, _: &InputAction, _: &[DisplayInfo], _: Option<u32>) -> Result<(), DriverError> {
                panic!("dispatch_input must not run while emergency_stopped")
            }
            fn release_all_modifiers(&self) -> Result<(), DriverError> { Ok(()) }
            fn is_secure_input_active(&self) -> bool { false }
            fn overlay_status_query(&self) -> Result<(OverlayStatus, HudTrustState), (i32, String)> {
                Err((-32000, "unused".into()))
            }
            fn overlay_status_update(&self, _: &serde_json::Value) -> Result<(OverlayStatus, HudTrustState), (i32, String)> {
                Err((-32000, "unused".into()))
            }
            fn is_emergency_stopped(&self) -> bool { true }
        }
        let blocked = dispatch_bridge_rpc(
            &StoppedBackend,
            JsonRpcRequest::new(
                Some(serde_json::json!(18)),
                "execute_action",
                serde_json::json!({ "verb": "click", "point": { "x": 500.0, "y": 500.0 } }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(blocked["success"], false);
        assert_eq!(blocked["blocked_reason"], "emergency_stop");

        // 12. execute_action validates generation_id against captured layout fence.
        let fence_backend = MockBridgeBackend::sample();
        let cap1 = dispatch_bridge_rpc(
            &fence_backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(19)),
                "capture_frame",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        let gen1 = cap1["generation_id"].as_u64().unwrap();
        assert_eq!(gen1, 1);

        // Matching generation_id dispatches normally.
        let ok_fence = dispatch_bridge_rpc(
            &fence_backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(20)),
                "execute_action",
                serde_json::json!({
                    "verb": "click",
                    "point": { "x": 100.0, "y": 100.0 },
                    "generation_id": gen1,
                }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(ok_fence["success"], true);
        assert_eq!(ok_fence["stale_fence"], false);
        assert_eq!(fence_backend.dispatched.lock().unwrap().len(), 1);

        // Mismatched generation_id fails closed with stale_fence without dispatching.
        let stale_resp = dispatch_bridge_rpc(
            &fence_backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(21)),
                "execute_action",
                serde_json::json!({
                    "verb": "click",
                    "point": { "x": 100.0, "y": 100.0 },
                    "generation_id": gen1 + 99,
                }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(stale_resp["success"], false);
        assert_eq!(stale_resp["stale_fence"], true);
        assert_eq!(stale_resp["blocked_reason"], "stale_fence");
        assert_eq!(stale_resp["message"], "stale_generation_id");
        assert_eq!(
            fence_backend.dispatched.lock().unwrap().len(),
            1,
            "stale_fence must not dispatch input"
        );
    }

    #[test]
    fn open_permission_settings_allowlist_maps_valid_and_rejects_arbitrary_inputs() {
        assert_eq!(
            resolve_permission_settings_target("screen_recording", "macos").unwrap(),
            PermissionSettingsTarget::Uri(
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
            )
        );
        assert_eq!(
            resolve_permission_settings_target("accessibility", "macos").unwrap(),
            PermissionSettingsTarget::Uri(
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
            )
        );
        assert_eq!(
            resolve_permission_settings_target("microphone", "macos").unwrap(),
            PermissionSettingsTarget::Uri(
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            )
        );

        assert_eq!(
            resolve_permission_settings_target("screen_recording", "windows").unwrap(),
            PermissionSettingsTarget::Uri("ms-settings:privacy")
        );
        assert_eq!(
            resolve_permission_settings_target("accessibility", "windows").unwrap(),
            PermissionSettingsTarget::Uri("ms-settings:easeofaccess")
        );
        assert_eq!(
            resolve_permission_settings_target("microphone", "windows").unwrap(),
            PermissionSettingsTarget::Uri("ms-settings:privacy-microphone")
        );

        assert_eq!(
            resolve_permission_settings_target("screen_recording", "linux").unwrap(),
            PermissionSettingsTarget::LinuxPanel("privacy")
        );
        assert_eq!(
            resolve_permission_settings_target("accessibility", "linux").unwrap(),
            PermissionSettingsTarget::LinuxPanel("universal-access")
        );
        assert_eq!(
            resolve_permission_settings_target("microphone", "linux").unwrap(),
            PermissionSettingsTarget::LinuxPanel("sound")
        );

        for invalid in [
            "",
            "   ",
            "https://evil.example.com",
            "file:///etc/passwd",
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
            "screen_recording; rm -rf /",
            "camera",
            "SCREEN_RECORDING",
        ] {
            assert!(
                resolve_permission_settings_target(invalid, "macos").is_err(),
                "allowlist must reject '{invalid}'"
            );
        }
    }

    #[test]
    fn post_engine_json_sends_auth_headers_and_fails_closed_on_error() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().unwrap().port();

        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let n = conn.read(&mut buf).unwrap();
            let raw_req = String::from_utf8_lossy(&buf[..n]).to_string();
            let body = r#"{"ok":true,"state":"paused"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = conn.write_all(resp.as_bytes());
            raw_req
        });

        let res = post_engine_json(
            port,
            "/computer/session",
            "tok-secret-123",
            &serde_json::json!({ "action": "pause", "state": "paused" }),
            Duration::from_secs(2),
        )
        .expect("200 OK session pause succeeds");
        assert_eq!(res["state"], "paused");

        let raw_req = server.join().unwrap();
        assert!(raw_req.starts_with("POST /computer/session HTTP/1.1\r\n"));
        assert!(raw_req.contains("Authorization: Bearer tok-secret-123\r\n"));
        assert!(raw_req.contains("X-PraisonAI-Token: tok-secret-123\r\n"));

        // 500 error must return Err (never fake success).
        let err_listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let err_port = err_listener.local_addr().unwrap().port();
        let err_server = std::thread::spawn(move || {
            let (mut conn, _) = err_listener.accept().expect("accept");
            let mut buf = [0u8; 1024];
            let _ = conn.read(&mut buf);
            let _ = conn.write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 17\r\n\r\n{\"error\":\"boom\"}",
            );
        });
        assert!(post_engine_json(
            err_port,
            "/computer/session",
            "tok",
            &serde_json::json!({ "action": "pause", "state": "paused" }),
            Duration::from_secs(2),
        )
        .is_err());
        err_server.join().unwrap();
    }

    #[test]
    fn key_combo_preserves_trailing_plus_and_wait_verb_succeeds() {
        assert_eq!(split_key_combo_tokens("cmd++"), vec!["cmd", "+"]);
        assert_eq!(split_key_combo_tokens("ctrl++"), vec!["ctrl", "+"]);
        assert_eq!(
            split_key_combo_tokens("cmd+shift++"),
            vec!["cmd", "shift", "+"]
        );
        assert_eq!(split_key_combo_tokens("+"), vec!["+"]);

        let cmd_plus = parse_execute_action(&serde_json::json!({
            "verb": "key_combo",
            "key": "cmd++",
        }))
        .expect("cmd++ must parse");
        assert_eq!(
            cmd_plus,
            InputAction::KeyCombo {
                key: "+".into(),
                modifiers: vec![KeyModifier::CommandSuper],
            }
        );

        let ctrl_plus = parse_execute_action(&serde_json::json!({
            "verb": "press",
            "key": "ctrl++",
        }))
        .expect("ctrl++ must parse");
        assert_eq!(
            ctrl_plus,
            InputAction::KeyCombo {
                key: "+".into(),
                modifiers: vec![KeyModifier::Control],
            }
        );

        let backend = MockBridgeBackend::sample();
        let wait_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(50)),
                "execute_action",
                serde_json::json!({ "verb": "wait", "duration_ms": 10 }),
            ),
        );
        assert!(wait_resp.error.is_none());
        let val = wait_resp.result.unwrap();
        assert_eq!(val["ok"], true);
        assert_eq!(val["success"], true);
        assert_eq!(val["metadata"]["waited_ms"], 10);
        assert_eq!(parse_wait_duration_ms(&serde_json::json!({ "duration_ms": 99_999 })), 5_000);
    }

    #[test]
    fn safe_mode_scrubs_inherited_computer_bridge_env_vars() {
        let mut env = std::collections::BTreeMap::new();
        env.insert("PRAISONAI_COMPUTER_SOCKET".into(), "/tmp/stale.sock".into());
        env.insert("PRAISONAI_COMPUTER_TOKEN".into(), "stale-token".into());
        env.insert("PATH".into(), "/usr/bin".into());

        // Safe Mode scrubs inherited vars.
        apply_computer_bridge_env(&mut env, true, "/tmp/live.sock", "live-token");
        assert!(!env.contains_key("PRAISONAI_COMPUTER_SOCKET"));
        assert!(!env.contains_key("PRAISONAI_COMPUTER_TOKEN"));
        assert_eq!(env.get("PATH").map(String::as_str), Some("/usr/bin"));

        // Normal mode with active bridge sets live values.
        apply_computer_bridge_env(&mut env, false, "/tmp/live.sock", "live-token");
        assert_eq!(
            env.get("PRAISONAI_COMPUTER_SOCKET").map(String::as_str),
            Some("/tmp/live.sock")
        );
        assert_eq!(
            env.get("PRAISONAI_COMPUTER_TOKEN").map(String::as_str),
            Some("live-token")
        );

        // Bridge unavailable (empty socket/token) also scrubs stale values.
        apply_computer_bridge_env(&mut env, false, "", "");
        assert!(!env.contains_key("PRAISONAI_COMPUTER_SOCKET"));
        assert!(!env.contains_key("PRAISONAI_COMPUTER_TOKEN"));
    }

    #[test]
    fn voice_state_and_audio_permissions_rpcs_return_expected_schemas() {
        let tracker = Mutex::new(VoiceHudSnapshot::default());
        let (snap, state_ev, tr_ev) = apply_voice_state_update(
            &tracker,
            &serde_json::json!({
                "active": true,
                "voice_state": "listening",
                "caption": "Open Safari",
            }),
        );
        assert!(snap.active);
        assert_eq!(snap.voice_state, "listening");
        assert_eq!(snap.caption, "Open Safari");
        assert_eq!(state_ev["voice_state"], "listening");
        assert_eq!(tr_ev.as_ref().unwrap()["text"], "Open Safari");

        let (off_snap, _, no_tr) = apply_voice_state_update(
            &tracker,
            &serde_json::json!({ "active": false, "voice_state": "off" }),
        );
        assert!(!off_snap.active);
        assert_eq!(off_snap.voice_state, "off");
        assert!(off_snap.caption.is_empty());
        assert!(no_tr.is_none());

        assert_eq!(permission_state_to_str(PermissionState::Granted), "granted");
        assert_eq!(
            permission_state_to_str(PermissionState::GrantedNeedsRestart),
            "granted_needs_restart"
        );
        assert_eq!(
            permission_state_to_str(PermissionState::RevokedButCached),
            "revoked_but_cached"
        );
        assert_eq!(
            screen_recording_status_and_restart(PermissionState::Granted),
            ("granted", false)
        );
        assert_eq!(
            screen_recording_status_and_restart(PermissionState::GrantedNeedsRestart),
            ("granted_needs_restart", true)
        );
        assert_eq!(
            screen_recording_status_and_restart(PermissionState::RevokedButCached),
            ("revoked_but_cached", true)
        );
        assert_eq!(
            screen_recording_status_and_restart(PermissionState::Denied),
            ("denied", false)
        );
        assert_eq!(permission_state_to_str(PermissionState::Denied), "denied");
        assert_eq!(permission_state_to_str(PermissionState::Unknown), "prompt");

        assert_eq!(
            mic_permission_to_str(MicrophonePermissionState::Granted),
            "granted"
        );
        assert_eq!(
            mic_permission_to_str(MicrophonePermissionState::NotDetermined),
            "not_determined"
        );

        let backend = MockBridgeBackend::sample();
        let perms = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(60)),
                "permissions",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        assert!(perms.get("screen_recording").is_some());
        assert!(perms.get("accessibility").is_some());
        assert!(perms.get("microphone").is_some());
        assert!(perms.get("needs_restart").is_some());

        let barge = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(61)),
                "audio_barge_in",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        assert_eq!(barge["ok"], true);
        assert_eq!(barge["generation"], 0);

        let audio_st = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(62)),
                "audio_status",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        assert_eq!(audio_st["running"], false);

        let devices = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(63)),
                "audio_devices",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        assert!(devices.is_array());
    }

    #[test]
    fn launch_verb_validates_app_name_and_dispatches_safely() {
        for valid in [
            "Safari",
            "Visual Studio Code",
            "1Password 8",
            "Notes.app",
            "C++ Builder (Pro)",
            "App_Name-1.2+3",
        ] {
            assert_eq!(validate_launch_app_name(valid).unwrap(), valid);
        }

        for invalid in [
            "",
            "   ",
            "-a",
            "--args",
            "../Safari",
            "Safari/../../bin/sh",
            "C:\\Windows\\cmd.exe",
            "Safari; rm -rf /",
            "Safari$(whoami)",
            "Safari`id`",
            &"A".repeat(129),
        ] {
            assert!(
                validate_launch_app_name(invalid).is_err(),
                "launch validator must reject '{invalid}'"
            );
        }

        let backend = MockBridgeBackend::sample();
        let ok_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(70)),
                "execute_action",
                serde_json::json!({ "verb": "launch", "app_name": "Safari" }),
            ),
        );
        assert!(ok_resp.error.is_none());
        let val = ok_resp.result.unwrap();
        assert_eq!(val["ok"], true);
        assert_eq!(val["success"], true);
        assert_eq!(val["metadata"]["app_name"], "Safari");
        assert_eq!(backend.launched_apps.lock().unwrap().as_slice(), &["Safari"]);

        // Also accepts `target` and `text` aliases.
        let target_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(71)),
                "execute_action",
                serde_json::json!({ "verb": "launch", "target": "Notes" }),
            ),
        );
        assert_eq!(target_resp.result.unwrap()["success"], true);

        let text_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(72)),
                "execute_action",
                serde_json::json!({ "verb": "launch", "text": "Calculator" }),
            ),
        );
        assert_eq!(text_resp.result.unwrap()["success"], true);
        assert_eq!(
            backend.launched_apps.lock().unwrap().as_slice(),
            &["Safari", "Notes", "Calculator"]
        );

        // Injection attempt fails closed with JSON-RPC -32602 without calling launch_application.
        let bad_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(73)),
                "execute_action",
                serde_json::json!({ "verb": "launch", "app_name": "-a Safari" }),
            ),
        );
        assert!(bad_resp.result.is_none());
        assert_eq!(bad_resp.error.unwrap().code, -32602);
        assert_eq!(backend.launched_apps.lock().unwrap().len(), 3);

        // Empty or whitespace `app_name` falls through to `target` / `text`.
        let fallback_parsed = parse_execute_action_or_wait(&serde_json::json!({
            "verb": "launch",
            "app_name": "",
            "text": "Calculator",
        }))
        .expect("empty app_name must fall back to text");
        assert_eq!(
            fallback_parsed,
            ParsedExecuteAction::Launch("Calculator".to_string())
        );

        let ws_fallback = parse_execute_action_or_wait(&serde_json::json!({
            "verb": "launch",
            "app_name": "   ",
            "target": "Notes",
            "text": "Calculator",
        }))
        .expect("whitespace app_name must fall back to target");
        assert_eq!(
            ws_fallback,
            ParsedExecuteAction::Launch("Notes".to_string())
        );
    }

    #[test]
    fn audio_start_wires_aec_enabled_and_snapshot_a11y_wires_pid_and_secondary_display_origin() {
        let backend = MockBridgeBackend::sample();
        // Add a secondary display at offset (1512, -98).
        backend.displays.lock().unwrap().as_mut().unwrap().push(DisplayInfo {
            id: "display-2".into(),
            numeric_id: 2,
            name: "External 1080p".into(),
            origin_x: 1512.0,
            origin_y: -98.0,
            width_pt: 1920.0,
            height_pt: 1080.0,
            pixel_width: 1920,
            pixel_height: 1080,
            scale_factor: 1.0,
            is_primary: false,
        });

        // audio_start forwards `aec_enabled: false` and `aec_enabled: true`.
        let r1 = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(80)),
                "audio_start",
                serde_json::json!({ "aec_enabled": false }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(r1["running"], true);
        assert_eq!(r1["aec_enabled"], false);

        let r2 = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(81)),
                "audio_start",
                serde_json::json!({ "aec_enabled": true }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(r2["aec_enabled"], true);
        assert_eq!(
            backend.audio_start_aec.lock().unwrap().as_slice(),
            &[Some(false), Some(true)]
        );

        // snapshot_a11y forwards `pid` and secondary display `(origin_x, origin_y, width, height)`,
        // and adjusts node `bounds` by subtracting `(origin_x, origin_y)`.
        *backend.a11y_snap.lock().unwrap() = Some(A11ySnapshot {
            app_name: "Notes".into(),
            bundle_id: "com.apple.Notes".into(),
            pid: Some(4321),
            nodes: vec![praisonai_computer_core::A11yNodeInfo {
                node_id: "ax-0".into(),
                role: "AXButton".into(),
                title: "Save".into(),
                value: String::new(),
                x: 1512.0 + 480.0,
                y: -98.0 + 540.0,
                width: 192.0,
                height: 54.0,
                enabled: true,
                focused: false,
                secure: false,
            }],
            truncated: false,
            secure_rects: vec![],
        });
        let snap_json = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(82)),
                "snapshot_a11y",
                serde_json::json!({
                    "pid": 4321,
                    "max_nodes": 32,
                    "display_id": "display-2",
                }),
            ),
        )
        .result
        .unwrap();
        let calls = backend.a11y_calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0],
            A11yCallRecord {
                pid: Some(4321),
                max_nodes: 32,
                origin_x: 1512.0,
                origin_y: -98.0,
                display_width: 1920.0,
                display_height: 1080.0,
            }
        );
        let bounds = &snap_json["nodes"][0]["bounds"];
        assert!((bounds["x"].as_f64().unwrap() - 250.0).abs() < 1e-6);
        assert!((bounds["y"].as_f64().unwrap() - 500.0).abs() < 1e-6);
        assert!((bounds["width"].as_f64().unwrap() - 100.0).abs() < 1e-6);
        assert!((bounds["height"].as_f64().unwrap() - 50.0).abs() < 1e-6);
    }

    #[test]
    fn normal_user_stop_is_distinguished_from_emergency_stop_reasons() {
        assert!(is_normal_user_stop_reason("user"));
        assert!(is_normal_user_stop_reason("USER"));
        assert!(is_normal_user_stop_reason("normal"));
        assert!(is_normal_user_stop_reason("session_stop"));
        assert!(is_normal_user_stop_reason("completed"));

        for emergency in [
            "emergency_stop",
            "hotkey",
            "tray",
            "hud",
            "command",
            "rpc",
            "",
        ] {
            assert!(
                !is_normal_user_stop_reason(emergency),
                "'{emergency}' must be treated as an emergency stop"
            );
        }
    }

    #[test]
    fn finalize_secure_rect_mask_status_fails_closed_when_truncated() {
        assert_eq!(finalize_secure_rect_mask_status(false, 0), (true, 0));
        assert_eq!(finalize_secure_rect_mask_status(false, 3), (true, 3));
        assert_eq!(finalize_secure_rect_mask_status(true, 0), (false, 0));
        assert_eq!(finalize_secure_rect_mask_status(true, 3), (false, 3));
    }

    #[test]
    fn probe_permissions_cli_fast_path_matches_exact_flag_only() {
        assert!(is_probe_permissions_argv(&[
            "praisonai-desktop".into(),
            "--probe-permissions".into(),
        ]));
        assert!(!is_probe_permissions_argv(&["praisonai-desktop".into()]));
        assert!(!is_probe_permissions_argv(&[
            "praisonai-desktop".into(),
            "--probe-permissions".into(),
            "--extra".into(),
        ]));
        assert!(!is_probe_permissions_argv(&[
            "praisonai-desktop".into(),
            "doctor".into(),
        ]));
    }

    #[test]
    fn reopen_main_window_shows_hidden_main_even_when_overlay_windows_are_visible() {
        // Hidden main window with visible HUD/canvas overlay MUST still reopen main!
        assert!(should_reopen_main_window(true, false, false));
        // Hidden main window with no visible windows.
        assert!(should_reopen_main_window(false, false, false));
        // Minimized main window with visible overlay.
        assert!(should_reopen_main_window(true, true, true));
        // Already visible & unminimized main window needs no redundant show.
        assert!(!should_reopen_main_window(true, true, false));
    }

    #[test]
    fn persisted_window_state_flags_exclude_decorations_and_visible() {
        let flags = persisted_window_state_flags();
        assert!(flags.contains(StateFlags::SIZE));
        assert!(flags.contains(StateFlags::POSITION));
        assert!(flags.contains(StateFlags::MAXIMIZED));
        assert!(!flags.contains(StateFlags::DECORATIONS));
        assert!(!flags.contains(StateFlags::VISIBLE));
        assert!(!flags.contains(StateFlags::FULLSCREEN));
    }

    #[test]
    fn execute_action_parks_hud_before_pointer_dispatch_and_skips_keyboard_actions() {
        let backend = MockBridgeBackend::sample();
        // Normalized (500, 100) on 1512x982 display -> logical (756.0, 98.2).
        for verb in ["click", "double_click", "right_click", "move", "mouse_move", "scroll"] {
            let resp = dispatch_bridge_rpc(
                &backend,
                JsonRpcRequest::new(
                    Some(serde_json::json!(90)),
                    "execute_action",
                    serde_json::json!({
                        "verb": verb,
                        "point": { "x": 500.0, "y": 100.0 },
                    }),
                ),
            );
            assert!(resp.error.is_none());
            assert_eq!(resp.result.unwrap()["success"], true);
        }
        let drag_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(91)),
                "execute_action",
                serde_json::json!({
                    "verb": "drag",
                    "point": { "x": 250.0, "y": 500.0 },
                    "end_point": { "x": 750.0, "y": 500.0 },
                }),
            ),
        );
        assert_eq!(drag_resp.result.unwrap()["success"], true);

        let parked = backend.parked_targets.lock().unwrap().clone();
        let batches = backend.parked_target_batches.lock().unwrap().clone();
        // 6 single-point actions + 1 two-point drag batch (total 8 coordinates).
        assert_eq!(batches.len(), 7);
        assert_eq!(batches[6].len(), 2, "drag must pass BOTH start and end targets together");
        assert_eq!(parked.len(), 8);
        assert!((parked[0].0 - 756.0).abs() < 1e-6);
        assert!((parked[0].1 - 98.2).abs() < 1e-6);
        assert!((batches[6][0].0 - 378.0).abs() < 1e-6);
        assert!((batches[6][1].0 - 1134.0).abs() < 1e-6);

        // Keyboard actions must not trigger HUD parking.
        let type_resp = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(92)),
                "execute_action",
                serde_json::json!({ "verb": "type", "text": "hello" }),
            ),
        );
        assert_eq!(type_resp.result.unwrap()["success"], true);
        assert_eq!(backend.parked_targets.lock().unwrap().len(), 8);
        assert_eq!(backend.parked_target_batches.lock().unwrap().len(), 7);
    }

    #[test]
    fn stale_stop_token_does_not_teardown_new_session_after_epoch_advances() {
        let session_gate = Arc::new(Mutex::new(0u64));
        let lifecycle_lock = Arc::new(Mutex::new(()));
        let emergency_stopped = AtomicBool::new(false);

        // 1. Session 1 starts and then receives a stop whose token is issued inline.
        {
            let (_guard, epoch1) = begin_session_transition(&lifecycle_lock, &session_gate);
            assert_eq!(epoch1, 1);
        }
        let stale_stop_token =
            latch_emergency_stop_atomic(&session_gate, &emergency_stopped, true);
        assert_eq!(stale_stop_token, 2);

        // 2. Before Session 1's blocking stop worker runs, Session 2 opens overlays and
        //    advances `session_gate`.
        {
            let (_guard, epoch2) = begin_session_transition(&lifecycle_lock, &session_gate);
            assert_eq!(epoch2, 3);
        }

        // 3. Delayed Session 1 stop worker runs with `stale_stop_token`: it MUST NOT
        //    stop Session 2's audio, preemption monitor, or overlays.
        let mut stale_ran = false;
        let executed = run_for_epoch(&lifecycle_lock, &session_gate, stale_stop_token, || {
            stale_ran = true;
        })
        .is_some();
        assert!(!executed, "stale stop_token must be skipped");
        assert!(!stale_ran, "stale stop teardown closure must not execute");

        // 4. A fresh stop for Session 2 issues a matching token and runs teardown normally.
        let current_stop_token =
            latch_emergency_stop_atomic(&session_gate, &emergency_stopped, true);
        assert_eq!(current_stop_token, 4);
        let mut current_ran = false;
        let executed_current =
            run_for_epoch(&lifecycle_lock, &session_gate, current_stop_token, || {
                current_ran = true;
            })
            .is_some();
        assert!(executed_current, "matching stop_token must execute teardown");
        assert!(current_ran, "matching stop teardown closure must run");

        // 5. While an active stop teardown holds `lifecycle_lock`, a new session transition
        //    waits for teardown to finish before running its transition.
        let active_stop_token =
            latch_emergency_stop_atomic(&session_gate, &emergency_stopped, true);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let teardown_finished = Arc::new(AtomicBool::new(false));
        let open_saw_teardown_done = Arc::new(AtomicBool::new(false));

        let lock_stop = Arc::clone(&lifecycle_lock);
        let gate_stop = Arc::clone(&session_gate);
        let td_flag = Arc::clone(&teardown_finished);
        let stop_thread = std::thread::spawn(move || {
            run_for_epoch(&lock_stop, &gate_stop, active_stop_token, || {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
                td_flag.store(true, Ordering::SeqCst);
            })
            .is_some()
        });

        entered_rx.recv().expect("stop worker acquired lifecycle_lock");

        let lock_open = Arc::clone(&lifecycle_lock);
        let gate_open = Arc::clone(&session_gate);
        let td_check = Arc::clone(&teardown_finished);
        let open_flag = Arc::clone(&open_saw_teardown_done);
        let open_thread = std::thread::spawn(move || {
            let (_guard, _next_epoch) = begin_session_transition(&lock_open, &gate_open);
            open_flag.store(td_check.load(Ordering::SeqCst), Ordering::SeqCst);
        });

        std::thread::sleep(Duration::from_millis(25));
        let _ = release_tx.send(());

        assert!(stop_thread.join().unwrap());
        open_thread.join().unwrap();
        assert!(
            open_saw_teardown_done.load(Ordering::SeqCst),
            "new session open must wait until in-flight stop teardown completes"
        );
    }

    #[test]
    fn computer_resume_after_on_stop_immediate_cannot_be_undone_by_delayed_on_stop_with_token() {
        let session_gate = Mutex::new(0u64);
        let lifecycle_lock = Mutex::new(());
        let emergency_stopped = AtomicBool::new(false);

        // 1. Simulate `on_stop_immediate` for an emergency stop: atomically latches
        //    `emergency_stopped` and issues `stop_token` under `session_gate`.
        let stop_token = latch_emergency_stop_atomic(&session_gate, &emergency_stopped, true);
        assert_eq!(stop_token, 1);
        assert!(emergency_stopped.load(Ordering::SeqCst));

        // 2. User explicitly calls `computer_resume` BEFORE the delayed blocking worker runs
        //    `on_stop_with_token(..., stop_token)`.
        let resumed_epoch = issue_session_epoch(&session_gate);
        assert_eq!(resumed_epoch, 2);
        let cleared = run_for_epoch(&lifecycle_lock, &session_gate, resumed_epoch, || {
            clear_emergency_stop_for_epoch(&session_gate, &emergency_stopped, resumed_epoch)
        })
        .unwrap_or(false);
        assert!(cleared);
        assert!(!emergency_stopped.load(Ordering::SeqCst));

        // 3. Delayed `on_stop_with_token` arrives with the stale `stop_token`:
        //    `run_for_epoch` skips the closure because `session_gate != stop_token`,
        //    so the stale stop cannot undo `computer_resume`.
        let mut teardown_ran = false;
        let executed = run_for_epoch(&lifecycle_lock, &session_gate, stop_token, || {
            emergency_stopped.store(true, Ordering::SeqCst);
            teardown_ran = true;
        })
        .is_some();
        assert!(!executed, "stale stop_token must not run after computer_resume");
        assert!(!teardown_ran);
        assert!(
            !emergency_stopped.load(Ordering::SeqCst),
            "delayed on_stop_with_token must not re-latch emergency_stopped after computer_resume"
        );
    }

    #[test]
    fn queued_guide_before_emergency_stop_cannot_restart_after_stop() {
        let session_gate = Mutex::new(0u64);
        let lifecycle_lock = Mutex::new(());
        let emergency_stopped = AtomicBool::new(false);

        // 1. Live Guide hotkey/tray reserves `guide_epoch` inline BEFORE `spawn_blocking`.
        let guide_epoch = issue_session_epoch(&session_gate);
        assert_eq!(guide_epoch, 1);

        // 2. Emergency Stop fires BEFORE Guide's blocking worker acquires `lifecycle_lock`.
        let stop_epoch = latch_emergency_stop_atomic(&session_gate, &emergency_stopped, true);
        assert_eq!(stop_epoch, 2);
        assert!(emergency_stopped.load(Ordering::SeqCst));
        assert_eq!(current_session_epoch(&session_gate), stop_epoch);
        assert!(!is_current_session_epoch(&session_gate, guide_epoch));

        // 3. Queued Guide worker runs `run_for_epoch(..., guide_epoch, ...)` -> skipped!
        let mut guide_started = false;
        let ran = run_for_epoch(&lifecycle_lock, &session_gate, guide_epoch, || {
            guide_started = true;
        });
        assert!(
            ran.is_none(),
            "queued guide toggle from older epoch must not execute after Emergency Stop"
        );
        assert!(!guide_started);

        // 4. Even a direct `clear_emergency_stop_for_epoch(..., guide_epoch)` fails
        //    and leaves `emergency_stopped == true`.
        assert!(
            !clear_emergency_stop_for_epoch(&session_gate, &emergency_stopped, guide_epoch),
            "older guide_epoch must not clear newer Emergency Stop"
        );
        assert!(
            emergency_stopped.load(Ordering::SeqCst),
            "emergency_stopped must remain latched true"
        );

        // 5. Mid-open Emergency Stop: Guide enters `run_for_epoch`, clears latch for its
        //    fresh epoch, starts opening overlays, and an Emergency Stop arrives before
        //    open completes -> post-open `is_current_session_epoch` catches it immediately
        //    so Guide tears down the just-opened overlays and does NOT start the session.
        let guide_epoch_2 = issue_session_epoch(&session_gate);
        assert_eq!(guide_epoch_2, 3);
        let mut overlays_open = false;
        let mut emitted_start = false;
        let completed = run_for_epoch(&lifecycle_lock, &session_gate, guide_epoch_2, || {
            assert!(clear_emergency_stop_for_epoch(
                &session_gate,
                &emergency_stopped,
                guide_epoch_2
            ));
            // Simulate overlay windows being constructed.
            overlays_open = true;
            // Emergency Stop fires while overlays are opening:
            let mid_stop_epoch =
                latch_emergency_stop_atomic(&session_gate, &emergency_stopped, true);
            assert_eq!(mid_stop_epoch, 4);
            if !is_current_session_epoch(&session_gate, guide_epoch_2) {
                overlays_open = false;
                return false;
            }
            emitted_start = true;
            true
        });
        assert_eq!(completed, Some(false));
        assert!(
            !overlays_open,
            "just-opened overlays must be closed immediately if Emergency Stop arrived mid-open"
        );
        assert!(
            !emitted_start,
            "computer-toggle-guide start must not emit after mid-open Emergency Stop"
        );
        assert!(emergency_stopped.load(Ordering::SeqCst));
    }

    #[test]
    fn resume_cannot_wipe_newer_emergency_stop_zero_toctou() {
        // Direction A: Old emergency stop (`stop_token = 1`) -> `computer_resume` (`epoch = 2`)
        // -> delayed `on_stop_with_token(1)` MUST leave `emergency_stopped == false`.
        {
            let session_gate = Mutex::new(0u64);
            let lifecycle_lock = Mutex::new(());
            let emergency_stopped = AtomicBool::new(false);

            let old_stop_token =
                latch_emergency_stop_atomic(&session_gate, &emergency_stopped, true);
            assert_eq!(old_stop_token, 1);

            let resume_epoch = issue_session_epoch(&session_gate);
            assert_eq!(resume_epoch, 2);
            let cleared = run_for_epoch(&lifecycle_lock, &session_gate, resume_epoch, || {
                clear_emergency_stop_for_epoch(&session_gate, &emergency_stopped, resume_epoch)
            })
            .unwrap_or(false);
            assert!(cleared);
            assert!(!emergency_stopped.load(Ordering::SeqCst));

            let executed = run_for_epoch(&lifecycle_lock, &session_gate, old_stop_token, || {
                emergency_stopped.store(true, Ordering::SeqCst);
            })
            .is_some();
            assert!(
                !executed,
                "stale stop_token 1 must be skipped after resume epoch 2"
            );
            assert!(
                !emergency_stopped.load(Ordering::SeqCst),
                "stale stop worker must not re-latch emergency_stopped"
            );
        }

        // Direction B: Resume reserves `resume_epoch = 2`, then a newer Emergency Stop
        // atomically latches `emergency_stopped = true` and advances `session_gate` to `3`
        // under the leaf lock -> `clear_emergency_stop_for_epoch(..., 2)` MUST return `false`
        // and `emergency_stopped` NEVER becomes `false` (zero TOCTOU window).
        {
            let session_gate = Mutex::new(1u64);
            let lifecycle_lock = Mutex::new(());
            let emergency_stopped = AtomicBool::new(true);

            let resume_epoch = issue_session_epoch(&session_gate);
            assert_eq!(resume_epoch, 2);

            let newer_stop_token =
                latch_emergency_stop_atomic(&session_gate, &emergency_stopped, true);
            assert_eq!(newer_stop_token, 3);
            assert!(emergency_stopped.load(Ordering::SeqCst));

            assert!(
                !clear_emergency_stop_for_epoch(&session_gate, &emergency_stopped, resume_epoch),
                "older resume epoch 2 must not clear newer stop epoch 3"
            );
            assert!(
                emergency_stopped.load(Ordering::SeqCst),
                "emergency_stopped must NEVER become false after newer stop"
            );

            assert!(
                run_for_epoch(&lifecycle_lock, &session_gate, resume_epoch, || {
                    clear_emergency_stop_for_epoch(&session_gate, &emergency_stopped, resume_epoch)
                })
                .is_none(),
                "stale resume epoch 2 must be skipped by run_for_epoch"
            );

            let mut teardown_ran = false;
            let executed = run_for_epoch(&lifecycle_lock, &session_gate, newer_stop_token, || {
                teardown_ran = true;
            })
            .is_some();
            assert!(executed, "matching newer stop_token 3 must run teardown");
            assert!(teardown_ran);
            assert!(
                emergency_stopped.load(Ordering::SeqCst),
                "emergency_stopped must remain true after matching stop_token 3"
            );
        }

        // Direction C: Multi-threaded race between `clear_emergency_stop_for_epoch` and
        // `latch_emergency_stop_atomic` serialized by `session_gate`. Whichever thread
        // acquires `session_gate` first, once both complete, `emergency_stopped` MUST be
        // `true` and NEVER transiently cleared after the stop latched.
        for _ in 0..200 {
            let session_gate = Arc::new(Mutex::new(0u64));
            let emergency_stopped = Arc::new(AtomicBool::new(true));
            let resume_epoch = issue_session_epoch(&session_gate);
            let barrier = Arc::new(std::sync::Barrier::new(2));

            let g1 = Arc::clone(&session_gate);
            let e1 = Arc::clone(&emergency_stopped);
            let b1 = Arc::clone(&barrier);
            let t_stop = std::thread::spawn(move || {
                b1.wait();
                latch_emergency_stop_atomic(&g1, &e1, true)
            });

            let g2 = Arc::clone(&session_gate);
            let e2 = Arc::clone(&emergency_stopped);
            let b2 = Arc::clone(&barrier);
            let t_resume = std::thread::spawn(move || {
                b2.wait();
                clear_emergency_stop_for_epoch(&g2, &e2, resume_epoch)
            });

            let stop_epoch = t_stop.join().unwrap();
            let _resume_cleared = t_resume.join().unwrap();
            assert_eq!(stop_epoch, resume_epoch + 1);
            assert!(
                emergency_stopped.load(Ordering::SeqCst),
                "leaf session_gate must guarantee emergency_stopped stays true after racing stop"
            );
        }
    }

    #[test]
    fn restart_engine_guard_enforces_single_flight_and_resets_on_drop() {
        let restarting = Arc::new(AtomicBool::new(false));

        // 1. First caller claims single-flight ownership.
        let guard1 = RestartGuard::try_acquire(&restarting)
            .expect("first restart_engine caller must acquire RestartGuard");
        assert!(restarting.load(Ordering::SeqCst));

        // 2. Second concurrent caller fails immediately while guard1 is held.
        let second_err = RestartGuard::try_acquire(&restarting)
            .err()
            .expect("second concurrent restart_engine must be rejected");
        assert_eq!(second_err, "Engine restart already in progress");
        assert!(
            restarting.load(Ordering::SeqCst),
            "rejected caller must not clear restarting flag"
        );

        // Concurrent thread attempt also fails immediately.
        let flag_for_thread = Arc::clone(&restarting);
        let thread_result = std::thread::spawn(move || {
            RestartGuard::try_acquire(&flag_for_thread).err()
        })
        .join()
        .unwrap();
        assert_eq!(
            thread_result.as_deref(),
            Some("Engine restart already in progress")
        );

        // 3. Dropping guard1 (normal completion or early error return) releases the flag.
        drop(guard1);
        assert!(
            !restarting.load(Ordering::SeqCst),
            "dropping RestartGuard must reset restarting flag to false"
        );

        // 4. Subsequent caller succeeds, and even a panic while holding the guard
        //    still releases `restarting` via Drop unwinding.
        let flag_for_panic = Arc::clone(&restarting);
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard2 = RestartGuard::try_acquire(&flag_for_panic)
                .expect("next caller must succeed after guard1 dropped");
            assert!(flag_for_panic.load(Ordering::SeqCst));
            panic!("simulated restart_engine panic");
        }));
        assert!(panic_res.is_err());
        assert!(
            !restarting.load(Ordering::SeqCst),
            "RestartGuard must reset restarting flag even on panic unwind"
        );

        // 5. After unwind, a new caller can acquire cleanly.
        let guard3 = RestartGuard::try_acquire(&restarting)
            .expect("caller must succeed after panicked restart released guard");
        assert!(restarting.load(Ordering::SeqCst));
        drop(guard3);
        assert!(!restarting.load(Ordering::SeqCst));
    }

    #[test]
    fn request_and_reset_permission_bridge_rpcs_route_kind_and_permission_aliases() {
        let backend = MockBridgeBackend::sample();
        let req1 = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(100)),
                "request_permission",
                serde_json::json!({ "kind": "screen_recording" }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(req1["ok"], true);
        assert_eq!(req1["kind"], "screen_recording");

        let req2 = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(101)),
                "request_permission",
                serde_json::json!({ "permission": "accessibility" }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(req2["kind"], "accessibility");

        let rst1 = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(102)),
                "reset_permission",
                serde_json::json!({ "kind": "screen_recording" }),
            ),
        )
        .result
        .unwrap();
        assert_eq!(rst1["ok"], true);
        assert_eq!(rst1["reset_service"], "ScreenCapture");

        assert_eq!(
            backend.permission_requests.lock().unwrap().as_slice(),
            &["screen_recording", "accessibility"]
        );
        assert_eq!(
            backend.permission_resets.lock().unwrap().as_slice(),
            &["screen_recording"]
        );

        // Unsupported permission kind fails cleanly without launching settings on all OSes.
        let bad = request_os_permission("bogus_perm");
        assert_eq!(bad["ok"], false);
        assert_eq!(bad["opened_settings"], false);
        assert_eq!(bad["error"], "Unsupported permission kind");
    }

    #[test]
    fn resolve_display_bounds_and_input_targets_handle_aliases_and_empty_displays() {
        let displays = vec![
            DisplayInfo {
                id: "display-69733248".into(),
                numeric_id: 69_733_248,
                name: "Primary".into(),
                origin_x: 0.0,
                origin_y: 0.0,
                width_pt: 1920.0,
                height_pt: 1080.0,
                pixel_width: 1920,
                pixel_height: 1080,
                scale_factor: 1.0,
                is_primary: true,
            },
            DisplayInfo {
                id: "display-459012".into(),
                numeric_id: 459_012,
                name: "Secondary".into(),
                origin_x: 1920.0,
                origin_y: 0.0,
                width_pt: 3440.0,
                height_pt: 1440.0,
                pixel_width: 3440,
                pixel_height: 1440,
                scale_factor: 1.0,
                is_primary: false,
            },
        ];

        // Aliases ("display-main", "primary", "1", "display-1", case-insensitive ID) resolve consistently.
        assert_eq!(
            resolve_display_bounds(&displays, Some("primary")),
            (0.0, 0.0, 1920.0, 1080.0)
        );
        assert_eq!(
            resolve_display_bounds(&displays, Some("display-main")),
            (0.0, 0.0, 1920.0, 1080.0)
        );
        assert_eq!(
            resolve_display_bounds(&displays, Some("1")),
            (1920.0, 0.0, 3440.0, 1440.0)
        );
        assert_eq!(
            resolve_display_bounds(&displays, Some("DISPLAY-459012")),
            (1920.0, 0.0, 3440.0, 1440.0)
        );

        // Normalized action targeting secondary via 0-based index alias resolves to secondary logical coords.
        let secondary_click = InputAction::MouseClick {
            x: 500.0,
            y: 500.0,
            button: MouseButton::Left,
            clicks: 1,
            display_id: Some("display-1".into()),
            normalized: true,
        };
        let (pt, _) = resolve_input_action_logical_targets(&secondary_click, &displays);
        assert_eq!(pt, Some((1920.0 + 1720.0, 720.0)));

        // Normalized action with empty displays MUST return None instead of raw NORM1000 values.
        let (empty_pt, _) = resolve_input_action_logical_targets(&secondary_click, &[]);
        assert_eq!(empty_pt, None);

        // Non-normalized action with empty displays still passes through raw coordinates.
        let raw_click = InputAction::MouseClick {
            x: 120.0,
            y: 240.0,
            button: MouseButton::Left,
            clicks: 1,
            display_id: None,
            normalized: false,
        };
        assert_eq!(
            resolve_input_action_logical_targets(&raw_click, &[]),
            (Some((120.0, 240.0)), None)
        );
    }

    #[test]
    fn should_dispatch_preemption_trigger_gates_mouse_takeover_while_keeping_double_esc_armed() {
        use praisonai_computer_core::driver::PreemptionEvent;

        let double_esc = PreemptionEvent::DoubleEscape { elapsed_ms: 180 };
        let mouse_takeover = PreemptionEvent::PhysicalMouseTakeover { distance_pt: 120.0 };
        let tap_reenabled = PreemptionEvent::TapReenabledAfterTimeout;

        // TapReenabledAfterTimeout never dispatches preemption.
        assert!(!should_dispatch_preemption_trigger(
            &tap_reenabled,
            "drive",
            false,
            10_000,
            0,
            20_000,
            None,
        ));

        // DoubleEscape is ALWAYS armed in "drive" without confirm — even during resume grace,
        // when no motor action has run, and while voice is listening/speaking.
        assert!(should_dispatch_preemption_trigger(
            &double_esc,
            "drive",
            false,
            10_000,
            11_500,
            0,
            Some("listening"),
        ));
        assert!(should_dispatch_preemption_trigger(
            &double_esc,
            "drive",
            false,
            10_000,
            11_500,
            5_000,
            Some("speaking"),
        ));

        // DoubleEscape does NOT fire outside "drive" or while ConfirmPill is open.
        assert!(!should_dispatch_preemption_trigger(
            &double_esc,
            "guide",
            false,
            10_000,
            0,
            20_000,
            None,
        ));
        assert!(!should_dispatch_preemption_trigger(
            &double_esc,
            "paused",
            false,
            10_000,
            0,
            20_000,
            None,
        ));
        assert!(!should_dispatch_preemption_trigger(
            &double_esc,
            "drive",
            true,
            10_000,
            0,
            20_000,
            None,
        ));

        // PhysicalMouseTakeover fires when actively driving, past grace, inside motor window,
        // and not actively listening/speaking.
        assert!(should_dispatch_preemption_trigger(
            &mouse_takeover,
            "drive",
            false,
            10_000,
            9_500,
            12_000,
            None,
        ));
        assert!(should_dispatch_preemption_trigger(
            &mouse_takeover,
            "drive",
            false,
            10_000,
            10_000, // exact grace boundary allowed
            10_000, // exact motor boundary allowed
            Some("thinking"),
        ));

        // PhysicalMouseTakeover suppressed during resume grace window.
        assert!(!should_dispatch_preemption_trigger(
            &mouse_takeover,
            "drive",
            false,
            10_000,
            10_001,
            12_000,
            None,
        ));

        // PhysicalMouseTakeover suppressed while idle / waiting for VLM (no active motor window).
        assert!(!should_dispatch_preemption_trigger(
            &mouse_takeover,
            "drive",
            false,
            10_000,
            0,
            0,
            None,
        ));
        assert!(!should_dispatch_preemption_trigger(
            &mouse_takeover,
            "drive",
            false,
            10_000,
            0,
            9_999,
            None,
        ));

        // PhysicalMouseTakeover suppressed while voice is actively "listening" or "speaking".
        assert!(!should_dispatch_preemption_trigger(
            &mouse_takeover,
            "drive",
            false,
            10_000,
            0,
            12_000,
            Some("listening"),
        ));
        assert!(!should_dispatch_preemption_trigger(
            &mouse_takeover,
            "drive",
            false,
            10_000,
            0,
            12_000,
            Some("SPEAKING"),
        ));

        // PhysicalMouseTakeover suppressed outside "drive" or with ConfirmPill open.
        assert!(!should_dispatch_preemption_trigger(
            &mouse_takeover,
            "guide",
            false,
            10_000,
            0,
            12_000,
            None,
        ));
        assert!(!should_dispatch_preemption_trigger(
            &mouse_takeover,
            "drive",
            true,
            10_000,
            0,
            12_000,
            None,
        ));
    }

    #[test]
    fn bridge_capture_resolution_window_at_aliases_and_launch_matching() {
        // Higher bridge capture resolution & JPEG quality for ultrawide / 4K VLM legibility.
        assert_eq!(BRIDGE_CAPTURE_MAX_EDGE, 1920);
        assert_eq!(BRIDGE_CAPTURE_JPEG_QUALITY, 80);

        // Post-launch activation name matching handles case-insensitivity, .app suffix, and aliases.
        let safari = AppWindowInfo {
            pid: Some(100),
            app_name: "Safari".into(),
            bundle_id: "com.apple.Safari".into(),
            window_title: "Start Page".into(),
        };
        assert!(launch_target_matches_frontmost("safari", &safari));
        assert!(launch_target_matches_frontmost("Safari.app", &safari));
        assert!(!launch_target_matches_frontmost("Notes", &safari));

        let vscode = AppWindowInfo {
            pid: Some(200),
            app_name: "Code".into(),
            bundle_id: "com.microsoft.VSCode".into(),
            window_title: "main.rs".into(),
        };
        assert!(launch_target_matches_frontmost("Visual Studio Code", &vscode));

        // window_at RPC supports unified display aliases ("display-1", "display-0", "primary").
        let backend = MockBridgeBackend::sample();
        {
            let mut guard = backend.displays.lock().unwrap();
            let list = guard.as_mut().unwrap();
            list[0].id = "display-69733248".into();
            list[0].numeric_id = 69_733_248;
            list.push(DisplayInfo {
                id: "display-459012".into(),
                numeric_id: 459_012,
                name: "Ultrawide".into(),
                origin_x: 1512.0,
                origin_y: 0.0,
                width_pt: 3440.0,
                height_pt: 1440.0,
                pixel_width: 3440,
                pixel_height: 1440,
                scale_factor: 1.0,
                is_primary: false,
            });
        }

        let _ = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(90)),
                "window_at",
                serde_json::json!({
                    "x": 500.0,
                    "y": 500.0,
                    "normalized": true,
                    "display_id": "display-1",
                }),
            ),
        );
        let _ = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(91)),
                "window_at",
                serde_json::json!({
                    "x": 500.0,
                    "y": 500.0,
                    "normalized": true,
                    "display_id": "primary",
                }),
            ),
        );
        let calls = backend.window_at_calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!((calls[0].0 - (1512.0 + 1720.0)).abs() < 1e-6);
        assert!((calls[0].1 - 720.0).abs() < 1e-6);
        assert!((calls[1].0 - 756.0).abs() < 1e-6);
        assert!((calls[1].1 - 491.0).abs() < 1e-6);

        // snapshot_a11y with display_id=None and Monitor 2 nodes preserves non-null bounds.
        *backend.a11y_snap.lock().unwrap() = Some(A11ySnapshot {
            app_name: "Chrome".into(),
            bundle_id: "com.google.Chrome".into(),
            pid: Some(555),
            nodes: vec![praisonai_computer_core::A11yNodeInfo {
                node_id: "ax-0".into(),
                role: "AXButton".into(),
                title: "Submit".into(),
                value: String::new(),
                x: 1512.0 + 1720.0,
                y: 720.0,
                width: 172.0,
                height: 72.0,
                enabled: true,
                focused: false,
                secure: false,
            }],
            truncated: false,
            secure_rects: vec![],
        });
        let a11y_mon2 = dispatch_bridge_rpc(
            &backend,
            JsonRpcRequest::new(
                Some(serde_json::json!(92)),
                "snapshot_a11y",
                serde_json::json!({}),
            ),
        )
        .result
        .unwrap();
        let b = &a11y_mon2["nodes"][0]["bounds"];
        assert!(!b.is_null(), "Monitor 2 node bounds must not be wiped to null");
        assert!((b["x"].as_f64().unwrap() - 500.0).abs() < 1e-6);
        assert!((b["y"].as_f64().unwrap() - 500.0).abs() < 1e-6);
    }

    #[test]
    fn os_permissions_snapshot_reports_live_microphone_state() {
        for (state, expected) in [
            (MicrophonePermissionState::Granted, "granted"),
            (MicrophonePermissionState::Denied, "denied"),
            (MicrophonePermissionState::NotDetermined, "not_determined"),
            (MicrophonePermissionState::Restricted, "restricted"),
            (MicrophonePermissionState::Unavailable, "unavailable"),
        ] {
            let snap = os_permissions_snapshot_non_macos_json(state);
            assert_eq!(snap["microphone"].as_str(), Some(expected));
            assert_eq!(snap["platform"].as_str(), Some(std::env::consts::OS));
            assert_eq!(snap["screen_recording"].as_str(), Some("granted"));
            assert_eq!(snap["accessibility"].as_str(), Some("granted"));
            assert_eq!(snap["needs_restart"].as_bool(), Some(false));
        }

        let live = os_permissions_snapshot_json();
        let mic = live["microphone"]
            .as_str()
            .expect("os_permissions_snapshot_json must include microphone string");
        assert!(
            matches!(
                mic,
                "granted" | "denied" | "not_determined" | "restricted" | "unavailable"
            ),
            "unexpected microphone permission state: {mic}"
        );
    }

    #[test]
    fn parse_app_scope_validates_all_json_shapes_fail_closed() {
        assert_eq!(parse_app_scope(None), Ok(Vec::new()));
        assert_eq!(parse_app_scope(Some(&serde_json::Value::Null)), Ok(Vec::new()));
        assert_eq!(parse_app_scope(Some(&serde_json::json!(""))), Ok(Vec::new()));
        assert_eq!(parse_app_scope(Some(&serde_json::json!("   "))), Ok(Vec::new()));
        assert_eq!(parse_app_scope(Some(&serde_json::json!([]))), Ok(Vec::new()));
        assert_eq!(
            parse_app_scope(Some(&serde_json::json!("Notepad"))),
            Ok(vec!["Notepad".to_string()])
        );
        assert_eq!(
            parse_app_scope(Some(&serde_json::json!(["Notepad"]))),
            Ok(vec!["Notepad".to_string()])
        );
        assert_eq!(
            parse_app_scope(Some(&serde_json::json!([" Notepad ", "Code"]))),
            Ok(vec!["Notepad".to_string(), "Code".to_string()])
        );

        for invalid in [
            serde_json::json!([42]),
            serde_json::json!([true]),
            serde_json::json!([null]),
            serde_json::json!(["Notepad", 42]),
            serde_json::json!({ "app": "Notepad" }),
            serde_json::json!(123),
            serde_json::json!(true),
        ] {
            let err = parse_app_scope(Some(&invalid))
                .expect_err("malformed app_scope must return Err");
            assert!(
                err.contains("Invalid app_scope"),
                "unexpected error for {invalid}: {err}"
            );
        }
    }

    #[test]
    fn windows_secure_mask_status_covers_scoped_hwnd_and_never_overclaims_full_display() {
        // Scoped single-window capture: non-truncated scan covers the whole captured window.
        assert_eq!(
            finalize_windows_secure_mask_status(true, false, 0),
            (true, 0, false)
        );
        assert_eq!(
            finalize_windows_secure_mask_status(true, false, 2),
            (true, 2, false)
        );
        // Truncated scoped scan fails closed (`masked = false`).
        assert_eq!(
            finalize_windows_secure_mask_status(true, true, 1),
            (false, 1, true)
        );
        // Full-display capture: background windows are not scanned, so never claim `masked = true`
        // even when foreground scan finished cleanly.
        assert_eq!(
            finalize_windows_secure_mask_status(false, false, 0),
            (false, 0, false)
        );
        assert_eq!(
            finalize_windows_secure_mask_status(false, false, 2),
            (false, 2, false)
        );
        assert_eq!(
            finalize_windows_secure_mask_status(false, true, 1),
            (false, 1, true)
        );
    }
}

#[cfg(test)]
mod uv_trust_tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn is_trusted_executable_rejects_non_executable_and_world_writable_paths() {
        use std::os::unix::fs::PermissionsExt;

        let base = std::env::temp_dir().join(format!("praison-trust-exec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let safe_dir = base.join("safe");
        let world_dir = base.join("world");
        std::fs::create_dir_all(&safe_dir).unwrap();
        std::fs::create_dir_all(&world_dir).unwrap();
        std::fs::set_permissions(&safe_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&world_dir, std::fs::Permissions::from_mode(0o777)).unwrap();

        let good_bin = safe_dir.join("uv");
        std::fs::write(&good_bin, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&good_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let non_exec = safe_dir.join("uv-nonexec");
        std::fs::write(&non_exec, b"not executable").unwrap();
        std::fs::set_permissions(&non_exec, std::fs::Permissions::from_mode(0o644)).unwrap();

        let world_writable_file = safe_dir.join("uv-world-writable");
        std::fs::write(&world_writable_file, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(
            &world_writable_file,
            std::fs::Permissions::from_mode(0o777),
        )
        .unwrap();

        let untrusted_bin = world_dir.join("uv");
        std::fs::write(&untrusted_bin, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&untrusted_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        assert!(
            is_trusted_executable(&good_bin),
            "executable in 0755 dir must be trusted"
        );
        assert!(
            !is_trusted_executable(&non_exec),
            "non-executable file must be rejected"
        );
        assert!(
            !is_trusted_executable(&world_writable_file),
            "world-writable executable file must be rejected"
        );
        assert!(
            !is_trusted_executable(&untrusted_bin),
            "executable in world-writable dir must be rejected"
        );
        assert!(
            !is_trusted_executable(&safe_dir),
            "directory itself must be rejected"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn probe_engine_package_versions_returns_none_when_subprocess_fails() {
        let missing = std::env::temp_dir().join(format!(
            "praison-nonexistent-python-{}",
            std::process::id()
        ));
        assert!(
            probe_engine_package_versions(&missing).is_none(),
            "spawn failure must return None rather than Some((None, None))"
        );
    }
}

#[cfg(test)]
mod workspace_terminal_tests {
    use super::*;

    const NONE_OPEN: &str = "No workspace folder is open.";
    const NOT_FOUND: &str = "The workspace folder was not found.";

    /// An empty folder of this test's own.
    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "praison-workspace-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn save_root(data_dir: &Path, root: &str) {
        let state = serde_json::json!({ "root": root }).to_string();
        std::fs::write(data_dir.join("workspace.json"), state).unwrap();
    }

    #[test]
    fn the_open_folder_is_read_back_unchanged() {
        let data = tmp("open");
        let folder = data.join("my 'odd' & project");
        std::fs::create_dir(&folder).unwrap();
        let folder = folder.to_str().unwrap();
        save_root(&data, folder);
        assert_eq!(workspace_folder(&data).as_deref(), Ok(folder));
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_missing_or_unusable_file_means_no_folder_is_open() {
        let data = tmp("unusable");
        assert_eq!(workspace_folder(&data).unwrap_err(), NONE_OPEN);
        for text in ["", "{\"root\": ", "[]", "{}", r#"{"root": 1}"#, r#"{"root": ""}"#] {
            std::fs::write(data.join("workspace.json"), text).unwrap();
            assert_eq!(workspace_folder(&data).unwrap_err(), NONE_OPEN, "{text}");
        }
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_relative_path_is_refused_even_when_it_exists() {
        let data = tmp("relative");
        assert!(Path::new(".").is_dir());
        save_root(&data, ".");
        assert_eq!(workspace_folder(&data).unwrap_err(), NOT_FOUND);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_deleted_folder_or_a_file_is_refused() {
        let data = tmp("deleted");
        let folder = data.join("project");
        std::fs::create_dir(&folder).unwrap();
        save_root(&data, folder.to_str().unwrap());
        assert!(workspace_folder(&data).is_ok());
        std::fs::remove_dir(&folder).unwrap();
        assert_eq!(workspace_folder(&data).unwrap_err(), NOT_FOUND);
        std::fs::write(&folder, "a file now").unwrap();
        assert_eq!(workspace_folder(&data).unwrap_err(), NOT_FOUND);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn the_terminal_starts_in_the_folder_without_the_apps_own_variables() {
        // Built, never started. Most terminals get the folder only this way.
        let names = ["PATH", "PRAISONAI_APP_BUNDLE", "MY_PRAISONAI_NOTE"];
        let cmd = terminal_command(
            PathBuf::from("konsole"),
            vec!["--workdir".into(), "/work/a & b".into()],
            "/work/a & b",
            names.into_iter().map(std::ffi::OsString::from),
        );
        assert_eq!(cmd.get_program(), "konsole");
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["--workdir", "/work/a & b"]);
        assert_eq!(cmd.get_current_dir(), Some(Path::new("/work/a & b")));
        // A variable without a value is one the child does not inherit.
        let changed: Vec<_> = cmd.get_envs().map(|(name, value)| (name, value.is_none())).collect();
        assert_eq!(changed, [(std::ffi::OsStr::new("PRAISONAI_APP_BUNDLE"), true)]);
    }

    #[test]
    fn a_terminal_is_only_looked_up_in_absolute_path_entries() {
        let dir = tmp("path");
        std::fs::write(dir.join("xterm"), "").unwrap();
        // `Cargo.toml` is in the folder tests run in, so these would find it.
        let relative = std::env::join_paths(["", "."]).unwrap();
        assert!(Path::new("Cargo.toml").is_file());
        assert_eq!(program_on_path("Cargo.toml", &relative), None);
        let mixed = std::env::join_paths([Path::new("."), dir.as_path()]).unwrap();
        assert_eq!(program_on_path("xterm", &mixed), Some(dir.join("xterm")));
        assert_eq!(program_on_path("konsole", &mixed), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
