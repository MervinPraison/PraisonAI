//! The PraisonAI desktop shell.
//!
//! Deliberately thin. Every decision worth testing lives in the pure modules of
//! `praisonai_desktop_core`, which have no I/O and no Tauri dependency; this file
//! only supplies the real filesystem and the window.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use praisonai_computer_core::schema::ConfirmPillPayload;
use praisonai_desktop_core::adopt::{Decision, Observed};
use praisonai_desktop_core::computer::bridge_server::{
    BridgeHandler, BridgeServer, BridgeServerConfig, BridgeServerHandle,
};
use praisonai_desktop_core::computer::ipc::{
    current_ipc_endpoint, generate_token, IpcEndpoint, JsonRpcRequest, JsonRpcResponse, MediaFrame,
};
use praisonai_desktop_core::computer::overlay::{
    self, ConfirmDecision, ConfirmPillRequest, OverlayState, OverlayStatus, CONFIRM_LABEL,
    HUD_LABEL,
};
use praisonai_desktop_core::engine_paths::{
    app_bundle, data_dir, python_candidates, resolve_engine, RealFs as PathFs,
};
use praisonai_desktop_core::lockfile::{parse, LockState};
use praisonai_desktop_core::platform::Platform;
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
    std::env::var(runtime_key)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| compile_val.map(str::to_string).filter(|s| !s.trim().is_empty()))
}

/// Non-blocking check for signed updates. Always refuses ad-hoc signed macOS builds.
async fn check_signed_update_inner(app: &tauri::AppHandle) -> Result<SignedUpdateStatus, String> {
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
        Err(reason) => return Ok(SignedUpdateStatus::Disabled { reason }),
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
    bridge_server: Mutex<Option<BridgeServerHandle>>,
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
    /// Suppresses watchdog auto-restart during user-initiated `restart_engine`.
    restarting: AtomicBool,
    /// Sliding-window restart budget (3 attempts / 5 min, 1s -> 3s -> 5s).
    watchdog_budget: Mutex<RestartBudget>,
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

/// Immediately tear down all `computer-*` overlays, broadcast an async `stop`
/// notification over `BridgeServerHandle`, reset tray status to `Idle`, and
/// notify the `main` window with `computer-emergency-stop`.
fn trigger_computer_emergency_stop(app: &tauri::AppHandle, source: &str) -> OverlayStatus {
    let overlay_status = if let Some(state) = app.try_state::<AppState>() {
        let st = overlay::close_overlay(app, &state.overlay)
            .unwrap_or_else(|_| overlay::status(app, &state.overlay));
        send_bridge_notification(&state, JsonRpcRequest::stop("global", source));
        st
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

/// Toggle Live Guide overlay + IPC bridge notification + `main` window event.
fn trigger_computer_toggle_guide(app: &tauri::AppHandle, source: &str) {
    let next = tray::current_computer_status().toggle_guide();
    let starting = next != ComputerTrayStatus::Idle;

    if let Some(state) = app.try_state::<AppState>() {
        if starting {
            if state.safe_mode {
                eprintln!("[praisonai] live guide disabled in Safe Mode");
                return;
            }
            if let Err(e) = overlay::open_overlay(app, &state.overlay) {
                eprintln!("[praisonai] could not open overlay for live guide: {e}");
            }
        } else {
            let _ = overlay::close_overlay(app, &state.overlay);
        }

        send_bridge_notification(
            &state,
            JsonRpcRequest::new(
                None,
                "computer.toggle_guide",
                serde_json::json!({
                    "action": if starting { "start" } else { "stop" },
                    "active": starting,
                    "source": source,
                }),
            ),
        );
    }

    tray::set_computer_status(app, next);
    let _ = app.emit_to(
        "main",
        "computer-toggle-guide",
        serde_json::json!({
            "action": if starting { "start" } else { "stop" },
            "active": starting,
            "source": source,
            "status": next.as_str(),
        }),
    );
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
        TrayAction::ComputerEmergencyStop => {
            let _ = trigger_computer_emergency_stop(app, "tray");
        }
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
                    let _ = trigger_computer_emergency_stop(app, "hotkey");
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

/// Default bridge handler wired to the live Tokio `BridgeServer`.
struct DesktopBridgeHandler {
    app: tauri::AppHandle,
}

impl BridgeHandler for DesktopBridgeHandler {
    fn on_rpc(&self, req: JsonRpcRequest) -> JsonRpcResponse {
        match req.method.as_str() {
            "ping" => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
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
                self.on_stop(session_id, reason);
                JsonRpcResponse::ok(req.id, serde_json::json!({ "stopped": true }))
            }
            "overlay_open" | "overlay.open" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                if state.safe_mode {
                    return JsonRpcResponse::err(req.id, -32003, "overlay disabled in safe mode");
                }
                match overlay::open_overlay(&self.app, &state.overlay) {
                    Ok(st) => {
                        if tray::current_computer_status() == ComputerTrayStatus::Idle {
                            tray::set_computer_status(&self.app, ComputerTrayStatus::Observing);
                        }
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
            "overlay_status" | "overlay.status" => {
                let Some(state) = self.app.try_state::<AppState>() else {
                    return JsonRpcResponse::err(req.id, -32000, "app state unavailable");
                };
                let st = overlay::status(&self.app, &state.overlay);
                JsonRpcResponse::ok(
                    req.id,
                    serde_json::to_value(st).unwrap_or_else(|_| serde_json::json!({ "ok": true })),
                )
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

                let rx = match overlay::show_confirm_pill(
                    &self.app,
                    &state.overlay,
                    payload,
                    on_escape,
                ) {
                    Ok((_st, rx)) => rx,
                    Err(e) => return JsonRpcResponse::err(req.id, -32000, e),
                };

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
                        overlay::cancel_pending_confirm(&self.app, &state.overlay, "timeout");
                        ConfirmDecision {
                            action_id,
                            approved: false,
                            reason: "timeout".into(),
                        }
                    }
                };
                JsonRpcResponse::ok(
                    req.id,
                    serde_json::json!({
                        "action_id": decision.action_id,
                        "request_id": decision.action_id,
                        "approved": decision.approved,
                        "decision": if decision.approved { "allow" } else { "deny" },
                        "reason": decision.reason,
                    }),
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
            other => {
                let _ = self.app.emit_to(
                    "main",
                    "computer-bridge-rpc",
                    serde_json::json!({
                        "method": other,
                        "params": req.params,
                    }),
                );
                JsonRpcResponse::ok(
                    req.id,
                    serde_json::json!({ "ok": true, "forwarded": true, "method": other }),
                )
            }
        }
    }

    fn on_stop(&self, session_id: &str, reason: &str) {
        if let Some(state) = self.app.try_state::<AppState>() {
            let _ = overlay::close_overlay(&self.app, &state.overlay);
        }
        tray::set_computer_status(&self.app, ComputerTrayStatus::Idle);
        let _ = self.app.emit_to(
            "main",
            "computer-stop",
            serde_json::json!({
                "session_id": session_id,
                "reason": reason,
            }),
        );
    }

    fn on_media(&self, _frame: MediaFrame) {
        // Binary media frames are accepted without blocking control RPCs.
    }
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

/// Bring an existing venv up to the current `ENGINE_PACKAGES` if it drifted.
///
/// Emits non-blocking `reconcile-status` events while running so the UI can
/// surface package updates without stalling startup.
fn reconcile_engine_packages(data: &Path, python: &Path, app: &tauri::AppHandle) -> bool {
    use praisonai_desktop_core::provision::{
        deps_step, locate_uv, needs_reprovision, stamp_contents, stamp_path, uv_candidates, uv_env,
        venv_python, Uv, ENGINE_PACKAGES,
    };
    // Only reconcile the venv we own and provisioned. If startup picked some
    // other interpreter, its packages are not ours to rewrite.
    if python != venv_python(data, Platform::current()) {
        return false;
    }
    let stamp = std::fs::read_to_string(stamp_path(data)).ok();
    if !needs_reprovision(stamp.as_deref(), ENGINE_PACKAGES) {
        return false;
    }
    let Some(home) = home_dir() else { return false };
    let platform = Platform::current();
    let uv = match locate_uv(&uv_candidates(&home, data, platform), |p| p.is_file()) {
        Uv::Found(p) => p,
        // No uv means no first-run provision has completed; there is nothing to
        // reconcile, and fetching one here would turn a normal launch into a
        // download.
        Uv::Fetch => return false,
    };
    let step = deps_step(&uv, data, ENGINE_PACKAGES, platform);
    let mut command = std::process::Command::new(&step.program);
    no_console(&mut command);
    for (k, v) in uv_env(data) {
        command.env(k, v);
    }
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
    let installed = match command.args(&step.args).output() {
        Ok(out) if out.status.success() => {
            // Only stamp on success: a failed install must be retried next
            // launch, not silently recorded as done.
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
        Ok(out) => {
            let err_line = String::from_utf8_lossy(&out.stderr)
                .lines()
                .last()
                .unwrap_or("")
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
            free_disk_mb, locate_uv, probe_network_status, uv_candidates, Uv, MIN_FREE_DISK_MB,
        };

        let platform = Platform::current();
        let home = home_dir().unwrap_or_else(std::env::temp_dir);
        let data = user_data_dir().unwrap_or_else(|| home.clone());

        let free_mb = free_disk_mb(&data).unwrap_or(0);
        let disk_ok = free_mb >= MIN_FREE_DISK_MB;
        let has_uv = matches!(
            locate_uv(&uv_candidates(&home, &data, platform), |p| p.is_file()),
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
        stamp_contents, stamp_path, step_pct_band, uv_candidates, uv_env, uv_installer,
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

    let uv = match locate_uv(&uv_candidates(&home, &data, platform), |p| p.is_file()) {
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
    let _ = app.save_window_state(StateFlags::all());
    mark_clean_exit();
    if let Some(state) = app.try_state::<AppState>() {
        state.shutting_down.store(true, Ordering::SeqCst);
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
fn computer_overlay_open(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<OverlayStatus, String> {
    require_main_window(&window)?;
    if state.safe_mode {
        return Err("Computer overlay is disabled in Safe Mode".into());
    }
    let st = overlay::open_overlay(&app, &state.overlay)?;
    if tray::current_computer_status() == ComputerTrayStatus::Idle {
        tray::set_computer_status(&app, ComputerTrayStatus::Observing);
    }
    Ok(st)
}

/// Close all computer-use overlay windows and clear atomic state flags.
#[tauri::command]
fn computer_overlay_close(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<OverlayStatus, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer_overlay_close is not permitted from this window".into());
    }
    let st = overlay::close_overlay(&app, &state.overlay)?;
    tray::set_computer_status(&app, ComputerTrayStatus::Idle);
    Ok(st)
}

/// Main-window-guarded emergency stop that tears down overlays, broadcasts `stop`
/// over the IPC bridge, resets tray status, and emits `computer-emergency-stop`.
#[tauri::command]
fn computer_emergency_stop(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    reason: Option<String>,
) -> Result<OverlayStatus, String> {
    require_main_window(&window)?;
    let src = reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("command");
    Ok(trigger_computer_emergency_stop(&app, src))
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
fn computer_confirm_show(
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
    overlay::show_confirm(&app, &state.overlay, request, on_escape)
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
    if !state.safe_mode && !state.computer_socket.is_empty() && !state.computer_token.is_empty() {
        spawn.insert(
            "PRAISONAI_COMPUTER_SOCKET".into(),
            state.computer_socket.clone(),
        );
        spawn.insert(
            "PRAISONAI_COMPUTER_TOKEN".into(),
            state.computer_token.clone(),
        );
    }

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

/// RAII guard ensuring `AppState::restarting` is always cleared even on early return.
struct RestartGuard<'a>(&'a AtomicBool);
impl Drop for RestartGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Stop the shell-held engine and any adopted lockfile process, then spawn fresh.
#[tauri::command]
fn restart_engine(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<EngineStatus, String> {
    require_main_window(&window)?;
    state.restarting.store(true, Ordering::SeqCst);
    let _guard = RestartGuard(&state.restarting);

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

    Ok(start_or_adopt_engine(&app, &state, false))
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
            let _ = overlay::close_overlay(&app, &state.overlay);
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

fn main() {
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
                let handler = Arc::new(DesktopBridgeHandler {
                    app: app.handle().clone(),
                });
                let cfg = BridgeServerConfig::new(endpoint, token.clone());
                match tauri::async_runtime::block_on(async { BridgeServer::start(cfg, handler) }) {
                    Ok(handle) => (Some(handle), socket_str, token),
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
                safe_mode,
                overlay: OverlayState::default(),
                provision_child_pid: Mutex::new(None),
                provision_cancelled: AtomicBool::new(false),
                shutting_down: AtomicBool::new(false),
                restarting: AtomicBool::new(false),
                watchdog_budget: Mutex::new(RestartBudget::default()),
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
                if let Some(state) = window.app_handle().try_state::<AppState>() {
                    overlay::cancel_pending_confirm(
                        window.app_handle(),
                        &state.overlay,
                        "window_closed",
                    );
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
                        let _ = app.save_window_state(StateFlags::all());
                    });
                }
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let _ = window.app_handle().save_window_state(StateFlags::all());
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
            computer_confirm_show,
            computer_confirm_pending,
            computer_confirm_respond,
            relaunch_app,
            check_signed_update,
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
                if !*has_visible_windows {
                    if let Some(window) = app.get_webview_window("main") {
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
                let _ = app.save_window_state(StateFlags::all());
                mark_clean_exit();
                if let Some(gs) =
                    app.try_state::<tauri_plugin_global_shortcut::GlobalShortcut<tauri::Wry>>()
                {
                    let _ = gs.unregister_all();
                }
                if let Some(state) = app.try_state::<AppState>() {
                    state.shutting_down.store(true, Ordering::SeqCst);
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
}
