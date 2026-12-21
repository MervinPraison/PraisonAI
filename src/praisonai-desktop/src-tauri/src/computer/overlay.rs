//! Dynamically spawned Multi-Monitor Overlay Split, Native Panels, and ConfirmPill Waiter
//! for PraisonAI Computer Use.
//!
//! Windows are created dynamically in Rust (never declared as static entries in
//! `tauri.conf.json`) so the macOS RFC 7386 overlay merge stays untouched and
//! overlay windows remain excluded from `tauri_plugin_window_state`:
//!
//! 1. `computer-canvas-{idx}`: Per-display full-screen, transparent, undecorated,
//!    always-on-top, skip-taskbar, unfocused, **permanently** click-through
//!    (`set_ignore_cursor_events(true)`), capture-excluded (`set_content_protected(true)`
//!    + native `NSWindowSharingNone` / `WDA_EXCLUDEFROMCAPTURE`).
//! 2. `computer-hud`: Compact floating capsule (440px default, clamped to display
//!    `work_area()`), placed cleanly below macOS menu bar + notch, auto-parked away
//!    from synthetic target coordinates within 48px (`Visibility.park`).
//! 3. `computer-confirm`: Target-anchored `ConfirmPill` rendered at window level
//!    above canvas/HUD with `acceptsFirstMouse: YES`, anti-self-click synthetic event
//!    filtering, pull-on-mount pending payload, oneshot waiter resolution, and a
//!    ConfirmPill-scoped passive `Escape` monitor.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use praisonai_computer_core::schema::{ConfirmPillPayload, NormAnchor};
use serde::{Deserialize, Serialize};
#[cfg(not(target_os = "macos"))]
use tauri::{PhysicalPosition, PhysicalSize};
use tauri::{
    AppHandle, Emitter, LogicalPosition, LogicalSize, Manager, Runtime, WebviewUrl,
    WebviewWindowBuilder,
};
use tokio::sync::oneshot;

use crate::computer::panel_macos::{
    capture_previous_non_self_frontmost_pid, configure_macos_overlay_window,
    macos_notch_top_inset_for_app, request_restore_previous_app_if_self_active,
    show_overlay_without_activating, start_macos_escape_monitor_for_app,
    unregister_overlay_window, MacosEscapeMonitorGuard,
};
use crate::computer::panel_win32::{
    configure_win32_overlay_window, start_win32_escape_poller, Win32EscapePollerGuard,
};

pub const CANVAS_LABEL: &str = "computer-canvas";
pub const CANVAS_LABEL_PREFIX: &str = "computer-canvas-";
pub const COMPUTER_WINDOW_PREFIX: &str = "computer-";
pub const HUD_LABEL: &str = "computer-hud";
pub const CONFIRM_LABEL: &str = "computer-confirm";

pub const HUD_WIDTH: f64 = 440.0;
pub const HUD_HEIGHT: f64 = 56.0;
pub const HUD_TOP_MARGIN: f64 = 12.0;
pub const HUD_PARK_MARGIN_PX: f64 = 48.0;
pub const CONFIRM_WIDTH: f64 = 340.0;
pub const CONFIRM_HEIGHT: f64 = 168.0;
pub const CONFIRM_ANCHOR_GAP_PX: f64 = 16.0;
pub const MIN_CONFIRM_GRACE_MS: u64 = 300;

/// Format the window label for a per-display overlay canvas (`computer-canvas-{idx}`).
pub fn canvas_label_for_index(idx: usize) -> String {
    format!("{CANVAS_LABEL_PREFIX}{idx}")
}

/// Percent-encode a query parameter value according to RFC 3986 unreserved characters.
fn url_encode_query_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Build the URL-safe `overlay-canvas.html?display_id=...` path for a monitor.
pub fn canvas_url_for_display_id(display_id: &str) -> String {
    format!(
        "overlay-canvas.html?display_id={}",
        url_encode_query_component(display_id)
    )
}

/// Build the URL-safe `overlay-canvas.html?display_id=...&trust_state=...` path for a monitor.
pub fn canvas_url_for_display_id_and_trust_state(display_id: &str, trust_state: &str) -> String {
    let norm = normalize_hud_trust_state(trust_state);
    format!(
        "overlay-canvas.html?display_id={}&trust_state={}",
        url_encode_query_component(display_id),
        url_encode_query_component(&norm)
    )
}

/// Logical-coordinate rectangle in virtual desktop space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogicalRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl LogicalRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn contains_with_margin(&self, px: f64, py: f64, margin: f64) -> bool {
        if !px.is_finite() || !py.is_finite() {
            return false;
        }
        let m = if margin.is_finite() {
            margin.max(0.0)
        } else {
            0.0
        };
        px >= self.x - m
            && px <= self.x + self.width + m
            && py >= self.y - m
            && py <= self.y + self.height + m
    }
}

/// Pure monitor descriptor used for multi-monitor layout & ConfirmPill placement tests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonitorRect {
    pub display_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_name: Option<String>,
    pub index: usize,
    pub bounds: LogicalRect,
    pub work_area: LogicalRect,
    pub scale_factor: f64,
    pub is_primary: bool,
}

/// Result of resolving a `ConfirmPillPayload` onto target monitor logical coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedConfirmPosition {
    pub x: f64,
    pub y: f64,
    pub monitor_index: usize,
    pub display_id: String,
    /// `Some(display_number_1_based)` when the ConfirmPill lands on a secondary
    /// monitor so the primary HUD can display `"Confirm on Display N"`.
    pub off_primary_display: Option<usize>,
}

/// Decision resolving a pending `ConfirmPill` waiter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfirmDecision {
    pub action_id: String,
    pub approved: bool,
    pub reason: String,
}

/// Active platform-specific passive Escape monitor drop guard.
struct ActiveEscapeMonitor {
    _macos: MacosEscapeMonitorGuard,
    _win32: Win32EscapePollerGuard,
}

/// Atomically bundled active confirmation payload, oneshot waiter, and passive Escape monitor.
struct ActiveConfirm {
    payload: ConfirmPillPayload,
    waiter: oneshot::Sender<ConfirmDecision>,
    restored_pid_tx: Option<oneshot::Sender<Option<u32>>>,
    escape_monitor: Option<ActiveEscapeMonitor>,
    previous_frontmost_pid: Option<u32>,
}

/// Snapshot of the HUD/overlay visual trust state and status message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudTrustState {
    pub state: String,
    pub message: String,
    pub privacy_masked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_sigil: Option<String>,
}

impl Default for HudTrustState {
    fn default() -> Self {
        Self {
            state: "guide".into(),
            message: String::new(),
            privacy_masked: false,
            session_sigil: None,
        }
    }
}

/// Returns `true` when `params` carries any HUD/overlay trust-state update field.
pub fn has_hud_state_update(params: &serde_json::Value) -> bool {
    let Some(obj) = params.as_object() else {
        return false;
    };
    [
        "state",
        "trust_state",
        "mode",
        "message",
        "status",
        "status_message",
        "privacy_masked",
        "privacy_label",
        "paused",
        "session_sigil",
        "confirm_elsewhere_display",
        "confirm_elsewhere",
    ]
    .iter()
    .any(|key| obj.contains_key(*key))
}

/// Normalize incoming trust state aliases to canonical HUD/canvas trust-state names.
pub fn normalize_hud_trust_state(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "guide" | "observing" => "guide".into(),
        "review" => "review".into(),
        "dry-run" | "dry_run" | "dryrun" => "dry-run".into(),
        "confirm" | "waiting" => "confirm".into(),
        "drive" | "acting" | "active" | "running" => "drive".into(),
        "paused" => "paused".into(),
        "stopped" | "idle" => "stopped".into(),
        other if !other.is_empty() => other.to_string(),
        _ => "guide".into(),
    }
}

/// Decide whether physical user preemption (`PhysicalMouseTakeover`, `DoubleEscape`, etc.)
/// should fire for the given HUD `trust_state` and `has_confirm` flag.
///
/// Preemption fires ONLY when the session is actively in `"drive"` mode AND no `ConfirmPill`
/// is currently open — never in `guide`, `review`, `dry-run`, `paused`, `stopped`, `idle`,
/// `confirm`, or while the user is moving the mouse to click Allow on a `ConfirmPill`.
pub fn should_preempt_for_state(trust_state: &str, has_confirm: bool) -> bool {
    !has_confirm && trust_state.trim().eq_ignore_ascii_case("drive")
}

/// Shared atomic and synchronized overlay tracking state managed by Tauri.
pub struct OverlayState {
    pub active: AtomicBool,
    pub confirm_pill_active: Arc<AtomicBool>,
    pub generation_id: AtomicU64,
    pub display_canvases: Mutex<HashMap<String, String>>,
    /// Maps each canvas window label (`computer-canvas-{idx}`) to its canonical `display_id`.
    pub canvas_display_ids: Mutex<HashMap<String, String>>,
    pub primary_canvas_label: Mutex<Option<String>>,
    pub hud_rect: Mutex<Option<LogicalRect>>,
    pub primary_work_area: Mutex<Option<LogicalRect>>,
    pub primary_bounds: Mutex<Option<LogicalRect>>,
    pub primary_scale_factor: Mutex<f64>,
    pub primary_notch_inset: Mutex<f64>,
    active_confirm: Mutex<Option<ActiveConfirm>>,
    pub capture_excluded: AtomicBool,
    pub hud_state: Mutex<HudTrustState>,
    pub last_active_hud_state: Mutex<String>,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(false),
            confirm_pill_active: Arc::new(AtomicBool::new(false)),
            generation_id: AtomicU64::new(0),
            display_canvases: Mutex::new(HashMap::new()),
            canvas_display_ids: Mutex::new(HashMap::new()),
            primary_canvas_label: Mutex::new(None),
            hud_rect: Mutex::new(None),
            primary_work_area: Mutex::new(None),
            primary_bounds: Mutex::new(None),
            primary_scale_factor: Mutex::new(1.0),
            primary_notch_inset: Mutex::new(0.0),
            active_confirm: Mutex::new(None),
            capture_excluded: AtomicBool::new(false),
            hud_state: Mutex::new(HudTrustState::default()),
            last_active_hud_state: Mutex::new("guide".into()),
        }
    }
}

impl OverlayState {
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    pub fn is_confirm_pill_active(&self) -> bool {
        self.confirm_pill_active.load(Ordering::SeqCst)
    }

    /// Returns `true` when a `ConfirmPill` confirmation prompt is currently active.
    pub fn has_active_confirm(&self) -> bool {
        self.is_confirm_pill_active()
            || self
                .active_confirm
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
    }

    /// Returns `true` only when the HUD trust state is actively `"drive"` (not paused,
    /// stopped, guide, review, dry-run, or confirm).
    pub fn is_drive_mode_active(&self) -> bool {
        self.hud_state().state == "drive"
    }

    pub fn set_active(&self, value: bool) {
        self.active.store(value, Ordering::SeqCst);
    }

    pub fn set_confirm_pill_active(&self, value: bool) {
        self.confirm_pill_active.store(value, Ordering::SeqCst);
    }

    pub fn current_generation_id(&self) -> u64 {
        self.generation_id.load(Ordering::SeqCst)
    }

    pub fn primary_scale_factor(&self) -> f64 {
        let scale = *self
            .primary_scale_factor
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        }
    }

    pub fn bump_generation_id(&self) -> u64 {
        self.generation_id.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Snapshot the current HUD trust state.
    pub fn hud_state(&self) -> HudTrustState {
        self.hud_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Snapshot the most recent non-paused, non-stopped HUD trust state.
    pub fn last_active_hud_state(&self) -> String {
        self.last_active_hud_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Merge a JSON state update payload into `hud_state` and return both the updated
    /// snapshot and the canonical event payload for HUD + canvas windows.
    pub fn apply_hud_state_update(
        &self,
        params: &serde_json::Value,
    ) -> (HudTrustState, serde_json::Value) {
        let mut cur = self
            .hud_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut last_active = self
            .last_active_hud_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let explicit_paused = params.get("paused").and_then(|v| v.as_bool());
        let trust_state_param = params
            .get("trust_state")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let state_param = params
            .get("state")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let mode_param = params
            .get("mode")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let is_generic_running = |s: &str| {
            let lower = s.to_ascii_lowercase();
            matches!(lower.as_str(), "running" | "active")
        };
        let is_explicit_override_state = |s: &str| {
            let lower = s.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "paused" | "stopped" | "confirm" | "waiting" | "idle"
            )
        };

        let raw_state = if let Some(ts) = trust_state_param {
            if is_generic_running(ts) {
                mode_param.or(Some(ts))
            } else {
                Some(ts)
            }
        } else if let Some(st) = state_param {
            if is_explicit_override_state(st) {
                Some(st)
            } else if is_generic_running(st) {
                mode_param.or(Some(st))
            } else {
                Some(st)
            }
        } else {
            mode_param
        };

        if explicit_paused == Some(true) {
            cur.state = "paused".into();
        } else if let Some(raw) = raw_state {
            let norm = normalize_hud_trust_state(raw);
            if norm != "paused" && norm != "stopped" {
                *last_active = norm.clone();
            }
            cur.state = norm;
        } else if explicit_paused == Some(false) {
            cur.state = if last_active.is_empty() {
                "guide".into()
            } else {
                last_active.clone()
            };
        }

        if let Some(msg) = params
            .get("message")
            .or_else(|| params.get("status_message"))
            .or_else(|| params.get("status"))
            .and_then(|v| v.as_str())
        {
            cur.message = msg.to_string();
        }

        if let Some(masked) = params.get("privacy_masked").and_then(|v| v.as_bool()) {
            cur.privacy_masked = masked;
        }

        if let Some(sigil) = params
            .get("session_sigil")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cur.session_sigil = Some(sigil.to_string());
        }

        let snapshot = cur.clone();
        drop(last_active);
        drop(cur);

        let mut payload = serde_json::Map::new();
        payload.insert("state".into(), serde_json::Value::String(snapshot.state.clone()));
        payload.insert(
            "trust_state".into(),
            serde_json::Value::String(snapshot.state.clone()),
        );
        payload.insert("mode".into(), serde_json::Value::String(snapshot.state.clone()));
        payload.insert(
            "message".into(),
            serde_json::Value::String(snapshot.message.clone()),
        );
        payload.insert(
            "status".into(),
            serde_json::Value::String(snapshot.message.clone()),
        );
        payload.insert(
            "paused".into(),
            serde_json::Value::Bool(snapshot.state == "paused"),
        );
        payload.insert(
            "privacy_masked".into(),
            serde_json::Value::Bool(snapshot.privacy_masked),
        );
        if let Some(ref sigil) = snapshot.session_sigil {
            payload.insert(
                "session_sigil".into(),
                serde_json::Value::String(sigil.clone()),
            );
        }
        for passthrough in [
            "privacy_label",
            "confirm_elsewhere_display",
            "confirm_elsewhere",
            "confirm_display",
            "confirm_on_other_display",
        ] {
            if let Some(v) = params.get(passthrough) {
                payload.insert(passthrough.into(), v.clone());
            }
        }

        (snapshot, serde_json::Value::Object(payload))
    }

    /// Return the canvas window label mapped to `display_id`, falling back to
    /// the primary display canvas label.
    pub fn canvas_label_for(&self, display_id: Option<&str>) -> String {
        if let Some(raw_id) = display_id.map(str::trim).filter(|s| !s.is_empty()) {
            let guard = self
                .display_canvases
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(label) = guard.get(raw_id) {
                return label.clone();
            }
            let lower = raw_id.to_ascii_lowercase();
            if let Some(label) = guard.get(&lower) {
                return label.clone();
            }
        }
        if let Some(primary) = self
            .primary_canvas_label
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return primary;
        }
        canvas_label_for_index(0)
    }

    /// Return the canonical `display_id` registered for a canvas window label.
    pub fn canonical_display_id_for_label(&self, label: &str) -> Option<String> {
        self.canvas_display_ids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(label)
            .cloned()
    }

    /// Snapshot the currently pending `ConfirmPillPayload` for pull-on-mount hydration.
    pub fn pending_confirm(&self) -> Option<ConfirmPillPayload> {
        self.active_confirm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.payload.clone())
    }

    /// Stop and drop any active ConfirmPill-scoped Escape monitor immediately.
    pub fn stop_escape_monitor(&self) {
        let old = {
            let mut guard = self
                .active_confirm
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.as_mut().and_then(|c| c.escape_monitor.take())
        };
        drop(old);
    }

    /// Attach a freshly started passive Escape monitor only if `expected_action_id` is still active.
    /// Any superseded or unattached monitor is dropped strictly outside the mutex.
    fn attach_escape_monitor(&self, expected_action_id: &str, monitor: ActiveEscapeMonitor) {
        let to_drop = {
            let mut guard = self
                .active_confirm
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match guard.as_mut() {
                Some(active) if active.payload.effective_id() == expected_action_id => {
                    active.escape_monitor.replace(monitor)
                }
                _ => Some(monitor),
            }
        };
        drop(to_drop);
    }

    /// Install a new pending confirm payload + oneshot waiter atomically under one lock,
    /// superseding any prior waiter and dropping/sending outside the lock.
    pub fn begin_confirm_waiter(
        &self,
        payload: ConfirmPillPayload,
    ) -> oneshot::Receiver<ConfirmDecision> {
        let (rx, _restored_rx) = self.begin_confirm_waiter_with_previous_pid(payload, None);
        rx
    }

    /// Install a new pending confirm payload + oneshot waiter while recording the external
    /// frontmost app PID that was active before `ConfirmPill` appeared. Returns paired
    /// `(decision_rx, restored_pid_rx)` channels bound strictly to this confirmation.
    pub fn begin_confirm_waiter_with_previous_pid(
        &self,
        payload: ConfirmPillPayload,
        previous_frontmost_pid: Option<u32>,
    ) -> (
        oneshot::Receiver<ConfirmDecision>,
        oneshot::Receiver<Option<u32>>,
    ) {
        let normalized = payload.normalized();
        let (tx, rx) = oneshot::channel();
        let (restored_tx, restored_rx) = oneshot::channel();
        let prev = {
            let mut guard = self
                .active_confirm
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = guard.replace(ActiveConfirm {
                payload: normalized,
                waiter: tx,
                restored_pid_tx: Some(restored_tx),
                escape_monitor: None,
                previous_frontmost_pid,
            });
            self.set_confirm_pill_active(true);
            prev
        };

        if let Some(ActiveConfirm {
            payload: old_payload,
            waiter: old_tx,
            restored_pid_tx: old_restored_tx,
            escape_monitor: old_monitor,
            previous_frontmost_pid: _,
        }) = prev
        {
            drop(old_monitor);
            if let Some(rtx) = old_restored_tx {
                let _ = rtx.send(None);
            }
            let _ = old_tx.send(ConfirmDecision {
                action_id: old_payload.effective_id().to_string(),
                approved: false,
                reason: "superseded".into(),
            });
        }

        (rx, restored_rx)
    }

    /// Take the active `ConfirmPill` waiter without sending yet so callers can hide the
    /// overlay and initiate focus restoration BEFORE waking the bridge RPC thread.
    #[allow(clippy::type_complexity)]
    fn take_confirm_waiter_for_response(
        &self,
        action_id: &str,
        approved: bool,
        reason: Option<String>,
    ) -> Result<
        (
            ConfirmDecision,
            oneshot::Sender<ConfirmDecision>,
            Option<oneshot::Sender<Option<u32>>>,
            Option<u32>,
        ),
        String,
    > {
        let trimmed = action_id.trim();
        if trimmed.is_empty() {
            return Err("action_id must not be empty".into());
        }

        let taken = {
            let mut guard = self
                .active_confirm
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let Some(current) = guard.as_ref() else {
                return Err("no pending confirmation".into());
            };
            if current.payload.effective_id() != trimmed {
                return Err(format!(
                    "action_id mismatch: expected '{}', got '{trimmed}'",
                    current.payload.effective_id()
                ));
            }
            self.set_confirm_pill_active(false);
            guard.take().expect("verified Some above")
        };

        let ActiveConfirm {
            payload,
            waiter,
            restored_pid_tx,
            escape_monitor,
            previous_frontmost_pid,
        } = taken;
        drop(escape_monitor);

        let decision = ConfirmDecision {
            action_id: payload.effective_id().to_string(),
            approved,
            reason: reason
                .filter(|r| !r.trim().is_empty())
                .unwrap_or_else(|| if approved { "approved" } else { "denied" }.into()),
        };

        Ok((decision, waiter, restored_pid_tx, previous_frontmost_pid))
    }

    /// Validate `action_id` against the pending confirmation, clear state atomically,
    /// stop Escape monitoring, and resolve the oneshot waiter strictly outside the lock.
    pub fn resolve_confirm_waiter(
        &self,
        action_id: &str,
        approved: bool,
        reason: Option<String>,
    ) -> Result<ConfirmDecision, String> {
        let (decision, waiter, restored_pid_tx, _) =
            self.take_confirm_waiter_for_response(action_id, approved, reason)?;
        if let Some(rtx) = restored_pid_tx {
            let _ = rtx.send(None);
        }
        let _ = waiter.send(decision.clone());
        Ok(decision)
    }

    /// Cancel the active `ConfirmPill` waiter ONLY if its `action_id` matches `expected_action_id`.
    /// Atomic under a single lock so a timed-out request can never cancel or hide a newer confirmation.
    pub fn cancel_confirm_waiter_if_matches(
        &self,
        expected_action_id: &str,
        reason: &str,
    ) -> Option<ConfirmDecision> {
        let taken = {
            let mut guard = self
                .active_confirm
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard
                .as_ref()
                .is_none_or(|c| c.payload.effective_id() != expected_action_id)
            {
                return None;
            }
            self.set_confirm_pill_active(false);
            guard.take()?
        };

        let ActiveConfirm {
            payload,
            waiter,
            restored_pid_tx,
            escape_monitor,
            previous_frontmost_pid: _,
        } = taken;
        drop(escape_monitor);
        if let Some(rtx) = restored_pid_tx {
            let _ = rtx.send(None);
        }

        let decision = ConfirmDecision {
            action_id: payload.effective_id().to_string(),
            approved: false,
            reason: reason.to_string(),
        };
        let _ = waiter.send(decision.clone());
        Some(decision)
    }

    /// Unconditionally cancel any active confirmation (e.g. timeout, close, stop).
    pub fn cancel_confirm_waiter(&self, reason: &str) -> Option<ConfirmDecision> {
        let taken = {
            let mut guard = self
                .active_confirm
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.set_confirm_pill_active(false);
            guard.take()
        };

        let ActiveConfirm {
            payload,
            waiter,
            restored_pid_tx,
            escape_monitor,
            previous_frontmost_pid: _,
        } = taken?;
        drop(escape_monitor);
        if let Some(rtx) = restored_pid_tx {
            let _ = rtx.send(None);
        }

        let decision = ConfirmDecision {
            action_id: payload.effective_id().to_string(),
            approved: false,
            reason: reason.to_string(),
        };
        let _ = waiter.send(decision.clone());
        Some(decision)
    }
}

/// Snapshot of overlay window presence and ConfirmPill status.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OverlayStatus {
    pub active: bool,
    pub canvas_open: bool,
    pub hud_open: bool,
    pub confirm_open: bool,
    pub confirm_pill_active: bool,
    #[serde(default)]
    pub canvas_count: usize,
    #[serde(default)]
    pub generation_id: u64,
}

fn default_grace_ms() -> u64 {
    MIN_CONFIRM_GRACE_MS
}

/// Legacy payload passed to `computer_confirm_show` to anchor a `ConfirmPill`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfirmPillRequest {
    pub action_id: String,
    pub summary: String,
    pub target_app: String,
    pub session_sigil: String,
    pub x: f64,
    pub y: f64,
    #[serde(default = "default_grace_ms")]
    pub grace_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_norm: Option<NormAnchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
}

impl From<ConfirmPillRequest> for ConfirmPillPayload {
    fn from(req: ConfirmPillRequest) -> Self {
        Self {
            request_id: req.action_id.clone(),
            reason: req.summary.clone(),
            app_name: req.target_app.clone(),
            anchor_norm: req.anchor_norm,
            timeout_s: praisonai_computer_core::schema::DEFAULT_CONFIRM_TIMEOUT_S,
            display_id: req.display_id,
            action_id: req.action_id,
            summary: req.summary,
            target_app: req.target_app,
            x: req.x,
            y: req.y,
            grace_ms: req.grace_ms.max(MIN_CONFIRM_GRACE_MS),
            locale: req.locale,
            session_sigil: req.session_sigil,
        }
        .normalized()
    }
}

/// Clamp a target anchor `(x, y)` so the `ConfirmPill` stays fully within the display bounds.
pub fn clamp_confirm_position(
    x: f64,
    y: f64,
    origin_x: f64,
    origin_y: f64,
    screen_w: f64,
    screen_h: f64,
) -> (f64, f64) {
    let margin = 12.0;
    let min_x = origin_x + margin;
    let min_y = origin_y + margin;
    let max_x = (origin_x + screen_w - CONFIRM_WIDTH - margin).max(min_x);
    let max_y = (origin_y + screen_h - CONFIRM_HEIGHT - margin).max(min_y);
    let cx = if x.is_finite() { x } else { min_x };
    let cy = if y.is_finite() { y } else { min_y };
    (cx.clamp(min_x, max_x), cy.clamp(min_y, max_y))
}

/// Compute HUD rectangle centered within `work_area`, clamped to `work_area.width`,
/// and placed cleanly below the menu bar + MacBook Pro notch (`notch_inset_pt`).
pub fn hud_position_for_work_area(
    work_area: LogicalRect,
    notch_inset_pt: f64,
    hud_w: f64,
    hud_h: f64,
) -> LogicalRect {
    let margin = HUD_TOP_MARGIN;
    let wa_w = if work_area.width.is_finite() {
        work_area.width.max(1.0)
    } else {
        1440.0
    };
    let wa_h = if work_area.height.is_finite() {
        work_area.height.max(1.0)
    } else {
        900.0
    };
    let wa_x = if work_area.x.is_finite() {
        work_area.x
    } else {
        0.0
    };
    let wa_y = if work_area.y.is_finite() {
        work_area.y
    } else {
        0.0
    };

    let available_w = (wa_w - 2.0 * margin).max(1.0);
    let effective_w = if hud_w.is_finite() && hud_w > 0.0 {
        hud_w.min(available_w)
    } else {
        HUD_WIDTH.min(available_w)
    };
    let available_h = (wa_h - 2.0 * margin).max(1.0);
    let effective_h = if hud_h.is_finite() && hud_h > 0.0 {
        hud_h.min(available_h)
    } else {
        HUD_HEIGHT.min(available_h)
    };

    let notch = if notch_inset_pt.is_finite() {
        notch_inset_pt.max(0.0)
    } else {
        0.0
    };

    let x = wa_x + ((wa_w - effective_w) / 2.0).max(0.0);
    let max_y = (wa_y + wa_h - effective_h - margin).max(wa_y);
    let y = (wa_y + notch + margin).clamp(wa_y, max_y);

    LogicalRect::new(x, y, effective_w, effective_h)
}

/// Compute any remaining notch clearance beyond what `work_area` already excludes from
/// `bounds`, preventing double-counting macOS `visibleFrame` + `safeAreaInsets.top`.
pub fn effective_extra_notch_inset(
    bounds: LogicalRect,
    work_area: LogicalRect,
    raw_notch_inset: f64,
) -> f64 {
    let raw = if raw_notch_inset.is_finite() {
        raw_notch_inset.max(0.0)
    } else {
        0.0
    };
    let already_excluded = if bounds.y.is_finite() && work_area.y.is_finite() {
        (work_area.y - bounds.y).max(0.0)
    } else {
        0.0
    };
    (raw - already_excluded).max(0.0)
}

/// Choose a parked logical `(x, y)` position for `current_hud` inside `work_area`
/// (respecting `notch_inset_pt` on the top row) when ANY point in `targets` falls
/// within `margin_px` (default `48.0`) of `current_hud` (`Visibility.park`).
///
/// Returns `None` when `targets` contains no finite points or none occlude `current_hud`.
/// Otherwise selects the first candidate position whose padded rect avoids **all** targets
/// (or, on tiny displays where every candidate overlaps at least one target, the candidate
/// maximizing the minimum distance to `targets`).
pub fn choose_hud_parking_position(
    work_area: LogicalRect,
    notch_inset_pt: f64,
    current_hud: LogicalRect,
    targets: &[(f64, f64)],
    margin_px: f64,
) -> Option<(f64, f64)> {
    let finite_targets: Vec<(f64, f64)> = targets
        .iter()
        .copied()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    if finite_targets.is_empty() {
        return None;
    }

    let margin = if margin_px.is_finite() {
        margin_px.max(0.0)
    } else {
        HUD_PARK_MARGIN_PX
    };
    if !finite_targets
        .iter()
        .any(|&(tx, ty)| current_hud.contains_with_margin(tx, ty, margin))
    {
        return None;
    }

    let notch = if notch_inset_pt.is_finite() {
        notch_inset_pt.max(0.0)
    } else {
        0.0
    };
    let edge = HUD_TOP_MARGIN;
    let min_x = work_area.x + edge;
    let max_x = (work_area.x + work_area.width - current_hud.width - edge).max(min_x);
    let max_y = (work_area.y + work_area.height - current_hud.height - edge).max(work_area.y);
    let min_y = (work_area.y + notch + edge).clamp(work_area.y, max_y);
    let center_x =
        (work_area.x + (work_area.width - current_hud.width) / 2.0).clamp(min_x, max_x);

    let candidates = [
        (center_x, max_y), // bottom-center
        (center_x, min_y), // top-center
        (max_x, max_y),    // bottom-right
        (min_x, max_y),    // bottom-left
        (max_x, min_y),    // top-right
        (min_x, min_y),    // top-left
    ];

    for (cx, cy) in candidates {
        let candidate_rect = LogicalRect::new(cx, cy, current_hud.width, current_hud.height);
        if finite_targets
            .iter()
            .all(|&(tx, ty)| !candidate_rect.contains_with_margin(tx, ty, margin))
        {
            return Some((cx, cy));
        }
    }

    // Tiny display fallback: choose the candidate maximizing the minimum distance to all targets.
    candidates.into_iter().max_by(|(ax, ay), (bx, by)| {
        let min_dist_sq = |cx: f64, cy: f64| {
            let mid_x = cx + current_hud.width / 2.0;
            let mid_y = cy + current_hud.height / 2.0;
            finite_targets
                .iter()
                .map(|&(tx, ty)| (mid_x - tx).powi(2) + (mid_y - ty).powi(2))
                .fold(f64::INFINITY, f64::min)
        };
        min_dist_sq(*ax, *ay).total_cmp(&min_dist_sq(*bx, *by))
    })
}

/// Park the HUD away from a synthetic target coordinate `(target_x, target_y)` if the
/// target falls within `margin_px` (default `48.0`) of `hud_rect` (`Visibility.park`).
///
/// Returns `None` when the target does not occlude the HUD; otherwise returns
/// `Some((park_x, park_y))` inside `work_area` that avoids the target.
pub fn park_hud_if_occluding(
    hud_rect: LogicalRect,
    target_x: f64,
    target_y: f64,
    work_area: LogicalRect,
    margin_px: f64,
) -> Option<(f64, f64)> {
    choose_hud_parking_position(work_area, 0.0, hud_rect, &[(target_x, target_y)], margin_px)
}

/// Convert physical-pixel coordinates (e.g. from Windows DXGI `DisplayInfo`) into logical
/// overlay coordinates using the primary monitor's DPI `scale_factor`.
pub fn scale_physical_target_to_logical(x: f64, y: f64, scale_factor: f64) -> (f64, f64) {
    if scale_factor.is_finite() && scale_factor > 1.0 {
        (x / scale_factor, y / scale_factor)
    } else {
        (x, y)
    }
}

/// Resolve a `ConfirmPillPayload` onto target monitor logical coordinates.
///
/// - Maps `display_id` onto the matching monitor (falling back to `primary_idx`).
/// - Converts `NORM1000` `anchor_norm` onto that monitor's logical bounds, preferring
///   placement below the target anchor and flipping above when near the bottom edge
///   of `work_area` (and vice-versa at the top edge), always clamped inside `work_area`.
/// - Sets `off_primary_display = Some(monitor_index + 1)` when targeting a secondary
///   monitor so the primary HUD can show `"Confirm on Display N"`.
pub fn resolve_confirm_pill_position(
    payload: &ConfirmPillPayload,
    monitors: &[MonitorRect],
    primary_idx: usize,
) -> ResolvedConfirmPosition {
    let fallback_monitor = MonitorRect {
        display_id: "display-0".into(),
        native_name: None,
        index: 0,
        bounds: LogicalRect::new(0.0, 0.0, 1440.0, 900.0),
        work_area: LogicalRect::new(0.0, 0.0, 1440.0, 900.0),
        scale_factor: 1.0,
        is_primary: true,
    };

    let safe_primary = if monitors.is_empty() {
        0
    } else {
        primary_idx.min(monitors.len() - 1)
    };

    let target_idx = if monitors.is_empty() {
        0
    } else if let Some(raw_id) = payload
        .display_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if raw_id.eq_ignore_ascii_case("primary") || raw_id.eq_ignore_ascii_case("display-main") {
            safe_primary
        } else {
            // Pass 1: exact / case-insensitive `display_id`, preserved `native_name`, or
            // stripped `"display-"` CG ID across ALL monitors so small CG IDs (e.g. `1`, `2`)
            // never collide with 0-based monitor indices on an earlier monitor.
            monitors
                .iter()
                .position(|m| {
                    m.display_id == raw_id
                        || m.display_id.eq_ignore_ascii_case(raw_id)
                        || m.native_name.as_deref().is_some_and(|name| {
                            name == raw_id || name.eq_ignore_ascii_case(raw_id)
                        })
                        || m.display_id
                            .to_ascii_lowercase()
                            .strip_prefix("display-")
                            .is_some_and(|num| num.eq_ignore_ascii_case(raw_id))
                })
                // Pass 2: only fall back to 0-based `m.index` aliases if Pass 1 found nothing.
                .or_else(|| {
                    monitors.iter().position(|m| {
                        format!("display-{}", m.index).eq_ignore_ascii_case(raw_id)
                            || m.index.to_string() == raw_id
                    })
                })
                .unwrap_or(safe_primary)
        }
    } else {
        safe_primary
    };

    let mon = monitors.get(target_idx).unwrap_or(&fallback_monitor);
    let wa = mon.work_area;
    let margin = 12.0;
    let min_x = wa.x + margin;
    let max_x = (wa.x + wa.width - CONFIRM_WIDTH - margin).max(min_x);
    let min_y = wa.y + margin;
    let max_y = (wa.y + wa.height - CONFIRM_HEIGHT - margin).max(min_y);

    let (x, y) = if let Some(anchor) = payload.anchor_norm {
        let nx = if anchor.x.is_finite() {
            anchor.x.clamp(0.0, 1000.0)
        } else {
            500.0
        };
        let ny = if anchor.y.is_finite() {
            anchor.y.clamp(0.0, 1000.0)
        } else {
            500.0
        };
        let anchor_x = mon.bounds.x + (nx / 1000.0) * mon.bounds.width;
        let anchor_y = mon.bounds.y + (ny / 1000.0) * mon.bounds.height;

        let centered_x = (anchor_x - CONFIRM_WIDTH / 2.0).clamp(min_x, max_x);
        let below_y = anchor_y + CONFIRM_ANCHOR_GAP_PX;
        let above_y = anchor_y - CONFIRM_HEIGHT - CONFIRM_ANCHOR_GAP_PX;

        let chosen_y = if below_y >= min_y && below_y + CONFIRM_HEIGHT <= wa.y + wa.height - margin
        {
            below_y
        } else if above_y >= min_y && above_y + CONFIRM_HEIGHT <= wa.y + wa.height - margin {
            above_y
        } else {
            below_y.clamp(min_y, max_y)
        };
        (centered_x, chosen_y)
    } else {
        clamp_confirm_position(payload.x, payload.y, wa.x, wa.y, wa.width, wa.height)
    };

    let off_primary_display = if !monitors.is_empty() && target_idx != safe_primary {
        Some(target_idx + 1)
    } else {
        None
    };

    ResolvedConfirmPosition {
        x,
        y,
        monitor_index: target_idx,
        display_id: mon.display_id.clone(),
        off_primary_display,
    }
}

/// Map each Tauri [`MonitorRect`] onto its canonical CoreGraphics `"display-{cg_id}"`
/// identifier (matching `MacCaptureDriver::list_displays()`) by matching logical display
/// geometry, falling back to primary/index alignment when needed.
pub fn canonicalize_macos_monitor_ids(
    monitors: &mut [MonitorRect],
    primary_idx: usize,
    cg_displays: &[praisonai_computer_core::driver::DisplayInfo],
) {
    let mut assigned = vec![false; monitors.len()];
    for (cg_idx, disp) in cg_displays.iter().enumerate() {
        let matched_idx = monitors
            .iter()
            .enumerate()
            .position(|(idx, m)| {
                !assigned[idx]
                    && (m.bounds.x - disp.origin_x).abs() <= 4.0
                    && (m.bounds.y - disp.origin_y).abs() <= 4.0
                    && (m.bounds.width - disp.width_pt).abs() <= 4.0
                    && (m.bounds.height - disp.height_pt).abs() <= 4.0
            })
            .or_else(|| {
                (disp.is_primary && primary_idx < monitors.len() && !assigned[primary_idx])
                    .then_some(primary_idx)
            })
            .or_else(|| {
                (cg_idx < monitors.len() && !assigned[cg_idx]).then_some(cg_idx)
            });

        if let Some(idx) = matched_idx {
            assigned[idx] = true;
            if monitors[idx].native_name.is_none()
                && !monitors[idx].display_id.trim().is_empty()
                && !monitors[idx]
                    .display_id
                    .to_ascii_lowercase()
                    .starts_with("display-")
            {
                monitors[idx].native_name = Some(monitors[idx].display_id.clone());
            }
            monitors[idx].display_id = disp.id.clone();
        }
    }
}

/// Enumerate all connected Tauri monitors as logical [`MonitorRect`]s, primary index,
/// and the raw `Vec<tauri::Monitor>` from a single `available_monitors()` query.
fn collect_monitors_with_raw<R: Runtime>(
    app: &AppHandle<R>,
) -> (Vec<MonitorRect>, usize, Vec<tauri::Monitor>) {
    let primary = app.primary_monitor().ok().flatten();
    let available = app.available_monitors().unwrap_or_default();

    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let (mut out, primary_idx) = if available.is_empty() {
        if let Some(mon) = primary {
            (vec![monitor_to_rect(&mon, 0, true)], 0)
        } else {
            (
                vec![MonitorRect {
                    display_id: "display-0".into(),
                    native_name: None,
                    index: 0,
                    bounds: LogicalRect::new(0.0, 0.0, 1440.0, 900.0),
                    work_area: LogicalRect::new(0.0, 0.0, 1440.0, 900.0),
                    scale_factor: 1.0,
                    is_primary: true,
                }],
                0,
            )
        }
    } else {
        let mut p_idx = 0usize;
        let mut rects = Vec::with_capacity(available.len());
        for (idx, mon) in available.iter().enumerate() {
            let is_primary = primary.as_ref().is_some_and(|p| {
                p.position() == mon.position() && p.size() == mon.size() && p.name() == mon.name()
            });
            if is_primary {
                p_idx = idx;
            }
            rects.push(monitor_to_rect(mon, idx, is_primary));
        }
        if let Some(m) = rects.get_mut(p_idx) {
            m.is_primary = true;
        }
        (rects, p_idx)
    };

    #[cfg(target_os = "macos")]
    {
        use praisonai_computer_core::driver::NativeCaptureDriver;
        use praisonai_computer_core::macos::capture::MacCaptureDriver;

        if let Ok(cg_displays) = MacCaptureDriver::default().list_displays() {
            canonicalize_macos_monitor_ids(&mut out, primary_idx, &cg_displays);
        }
    }

    (out, primary_idx, available)
}

/// Enumerate all connected Tauri monitors as logical [`MonitorRect`]s plus the primary index.
fn collect_monitors<R: Runtime>(app: &AppHandle<R>) -> (Vec<MonitorRect>, usize) {
    let (monitors, primary_idx, _) = collect_monitors_with_raw(app);
    (monitors, primary_idx)
}

fn monitor_to_rect(mon: &tauri::Monitor, idx: usize, is_primary: bool) -> MonitorRect {
    let scale = mon.scale_factor().max(1.0);
    let pos = mon.position();
    let size = mon.size();
    let wa = mon.work_area();

    let native_name = mon
        .name()
        .cloned()
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty());
    let display_id = native_name
        .clone()
        .unwrap_or_else(|| format!("display-{idx}"));

    MonitorRect {
        display_id,
        native_name,
        index: idx,
        bounds: LogicalRect::new(
            f64::from(pos.x) / scale,
            f64::from(pos.y) / scale,
            f64::from(size.width) / scale,
            f64::from(size.height) / scale,
        ),
        work_area: LogicalRect::new(
            f64::from(wa.position.x) / scale,
            f64::from(wa.position.y) / scale,
            f64::from(wa.size.width) / scale,
            f64::from(wa.size.height) / scale,
        ),
        scale_factor: scale,
        is_primary,
    }
}

/// Apply platform-native floating overlay and capture-exclusion settings to an overlay window.
fn apply_native_panel_config<R: Runtime>(
    window: &tauri::WebviewWindow<R>,
    state: &OverlayState,
    is_confirm: bool,
    interactive: bool,
) {
    let _ = configure_macos_overlay_window(window, is_confirm, interactive);
    let win32_excluded = configure_win32_overlay_window(window, is_confirm);
    #[cfg(windows)]
    {
        state.capture_excluded.store(win32_excluded, Ordering::SeqCst);
    }
    #[cfg(not(windows))]
    {
        let _ = win32_excluded;
        state.capture_excluded.store(true, Ordering::SeqCst);
    }
}

/// Query current overlay status across all monitors.
pub fn status<R: Runtime>(app: &AppHandle<R>, state: &OverlayState) -> OverlayStatus {
    let windows = app.webview_windows();
    let canvas_count = windows
        .keys()
        .filter(|label| *label == CANVAS_LABEL || label.starts_with(CANVAS_LABEL_PREFIX))
        .count();
    let canvas_open = canvas_count > 0;
    let hud_open = windows.contains_key(HUD_LABEL);
    let confirm_open = windows.contains_key(CONFIRM_LABEL);
    OverlayStatus {
        active: state.is_active() && (canvas_open || hud_open),
        canvas_open,
        hud_open,
        confirm_open,
        confirm_pill_active: state.is_confirm_pill_active() && confirm_open,
        canvas_count,
        generation_id: state.current_generation_id(),
    }
}

/// Whether fullscreen per-display overlay canvases should be spawned on this session.
///
/// On Linux GNOME Wayland (`WaylandTier2Gnome`), we strictly honor the Tier-2 degraded
/// HUD-only policy and never spawn fullscreen monitor WebViews.
pub fn should_spawn_fullscreen_canvases() -> bool {
    #[cfg(target_os = "linux")]
    {
        use praisonai_computer_core::linux::{detect_linux_session_from_env, LinuxOverlayTier};
        !matches!(
            detect_linux_session_from_env().1,
            LinuxOverlayTier::Tier2GnomeDegradedHud
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

/// Register macOS `CGDirectDisplayID` aliases (`"display-{cg_id}"` and `"{cg_id}"`) onto
/// `display_map` by matching CoreGraphics display geometries against `monitors`.
#[cfg(target_os = "macos")]
fn register_macos_display_aliases(
    monitors: &[MonitorRect],
    primary_idx: usize,
    display_map: &mut HashMap<String, String>,
) {
    use praisonai_computer_core::driver::NativeCaptureDriver;
    use praisonai_computer_core::macos::capture::MacCaptureDriver;

    let Ok(cg_displays) = MacCaptureDriver::default().list_displays() else {
        return;
    };

    for (cg_idx, disp) in cg_displays.iter().enumerate() {
        let matched_idx = monitors
            .iter()
            .position(|m| {
                (m.bounds.x - disp.origin_x).abs() <= 4.0
                    && (m.bounds.y - disp.origin_y).abs() <= 4.0
                    && (m.bounds.width - disp.width_pt).abs() <= 4.0
                    && (m.bounds.height - disp.height_pt).abs() <= 4.0
            })
            .or(disp.is_primary.then_some(primary_idx))
            .or((cg_idx < monitors.len()).then_some(cg_idx));

        if let Some(idx) = matched_idx {
            let label = canvas_label_for_index(idx);
            display_map.insert(disp.id.clone(), label.clone());
            display_map.insert(format!("display-{}", disp.numeric_id), label.clone());
            display_map.insert(disp.numeric_id.to_string(), label);
        }
    }
}

/// Rewrite `payload["display_id"]` to the target canvas window's canonical `display_id`
/// so `overlay-canvas.js:matchesDisplay` always accepts annotations routed to that canvas.
pub fn rewrite_payload_display_id(
    payload: &mut serde_json::Value,
    canonical_display_id: Option<&str>,
) {
    if let (Some(obj), Some(cid)) = (payload.as_object_mut(), canonical_display_id) {
        if !cid.is_empty() {
            obj.insert(
                "display_id".to_string(),
                serde_json::Value::String(cid.to_string()),
            );
        }
    }
}

/// Apply monitor bounds to a canvas window using logical points on macOS (to avoid
/// mixed-DPI double-scaling) and physical bounds on other platforms when available.
fn apply_canvas_geometry<R: Runtime>(
    canvas: &tauri::WebviewWindow<R>,
    mon_rect: &MonitorRect,
    raw_mon: Option<&tauri::Monitor>,
) {
    #[cfg(target_os = "macos")]
    {
        let _ = raw_mon;
        let _ = canvas.set_size(LogicalSize::new(
            mon_rect.bounds.width,
            mon_rect.bounds.height,
        ));
        let _ = canvas.set_position(LogicalPosition::new(
            mon_rect.bounds.x,
            mon_rect.bounds.y,
        ));
    }
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(raw) = raw_mon {
            let p = raw.position();
            let s = raw.size();
            let _ = canvas.set_size(PhysicalSize::new(s.width, s.height));
            let _ = canvas.set_position(PhysicalPosition::new(p.x, p.y));
        } else {
            let _ = canvas.set_size(LogicalSize::new(
                mon_rect.bounds.width,
                mon_rect.bounds.height,
            ));
            let _ = canvas.set_position(LogicalPosition::new(
                mon_rect.bounds.x,
                mon_rect.bounds.y,
            ));
        }
    }
}

/// Dynamically spawn the Multi-Monitor Overlay Split (`computer-canvas-{idx}` per display
/// plus `computer-hud` on the primary display).
pub fn open_overlay<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
) -> Result<OverlayStatus, String> {
    let _gen = state.bump_generation_id();
    let (monitors, primary_idx, available) = collect_monitors_with_raw(app);
    let current_trust = state.hud_state().state;

    let mut display_map: HashMap<String, String> = HashMap::new();
    let mut canvas_id_map: HashMap<String, String> = HashMap::new();
    let mut primary_canvas = canvas_label_for_index(primary_idx);

    if should_spawn_fullscreen_canvases() {
        for (idx, mon_rect) in monitors.iter().enumerate() {
            let label = canvas_label_for_index(idx);
            display_map.insert(mon_rect.display_id.clone(), label.clone());
            display_map.insert(mon_rect.display_id.to_ascii_lowercase(), label.clone());
            if let Some(cg_num) = mon_rect.display_id.strip_prefix("display-") {
                display_map.insert(cg_num.to_string(), label.clone());
            }
            if let Some(raw_name) = available
                .get(idx)
                .and_then(|m| m.name())
                .map(|n| n.trim())
                .filter(|n| !n.is_empty())
            {
                display_map.insert(raw_name.to_string(), label.clone());
                display_map.insert(raw_name.to_ascii_lowercase(), label.clone());
            }
            display_map
                .entry(format!("display-{idx}"))
                .or_insert_with(|| label.clone());
            display_map
                .entry(idx.to_string())
                .or_insert_with(|| label.clone());
            canvas_id_map.insert(label.clone(), mon_rect.display_id.clone());
            if idx == primary_idx {
                primary_canvas = label.clone();
                display_map.insert("primary".into(), label.clone());
                display_map.insert("display-main".into(), label.clone());
            }

            if let Some(existing_canvas) = app.get_webview_window(&label) {
                let _ = existing_canvas.set_ignore_cursor_events(true);
                let _ = existing_canvas.set_content_protected(true);
                apply_native_panel_config(&existing_canvas, state, false, false);
                apply_canvas_geometry(&existing_canvas, mon_rect, available.get(idx));
                show_overlay_without_activating(&existing_canvas)?;
            } else {
                let canvas_url =
                    canvas_url_for_display_id_and_trust_state(&mon_rect.display_id, &current_trust);
                let canvas = WebviewWindowBuilder::new(
                    app,
                    &label,
                    WebviewUrl::App(canvas_url.into()),
                )
                .title("PraisonAI Computer Canvas")
                .visible(false)
                .transparent(true)
                .decorations(false)
                .always_on_top(true)
                .skip_taskbar(true)
                .focused(false)
                .focusable(false)
                .shadow(false)
                .resizable(false)
                .content_protected(true)
                .position(mon_rect.bounds.x, mon_rect.bounds.y)
                .inner_size(mon_rect.bounds.width, mon_rect.bounds.height)
                .build()
                .map_err(|e| format!("failed to spawn {label}: {e}"))?;

                // Permanently click-through and capture-excluded.
                canvas
                    .set_ignore_cursor_events(true)
                    .map_err(|e| format!("failed to set click-through on {label}: {e}"))?;
                let _ = canvas.set_content_protected(true);

                // Configure native floating level (1000) & sharingType while hidden BEFORE
                // positioning and revealing via orderFrontRegardless.
                apply_native_panel_config(&canvas, state, false, false);
                apply_canvas_geometry(&canvas, mon_rect, available.get(idx));
                show_overlay_without_activating(&canvas)?;
            }
            let _ = app.emit_to(
                &label,
                "computer-canvas-init",
                serde_json::json!({
                    "display_id": mon_rect.display_id,
                    "trust_state": current_trust,
                    "state": current_trust,
                }),
            );
        }

        #[cfg(target_os = "macos")]
        register_macos_display_aliases(&monitors, primary_idx, &mut display_map);
    }

    {
        let mut map_guard = state
            .display_canvases
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *map_guard = display_map;
    }
    {
        let mut id_guard = state
            .canvas_display_ids
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *id_guard = canvas_id_map;
    }
    *state
        .primary_canvas_label
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(primary_canvas);

    let primary_mon = monitors.get(primary_idx).cloned().unwrap_or(MonitorRect {
        display_id: "display-0".into(),
        native_name: None,
        index: 0,
        bounds: LogicalRect::new(0.0, 0.0, 1440.0, 900.0),
        work_area: LogicalRect::new(0.0, 0.0, 1440.0, 900.0),
        scale_factor: 1.0,
        is_primary: true,
    });
    *state
        .primary_work_area
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(primary_mon.work_area);
    *state
        .primary_bounds
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(primary_mon.bounds);
    *state
        .primary_scale_factor
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = primary_mon.scale_factor.max(1.0);

    let raw_notch_inset = macos_notch_top_inset_for_app(app);
    let extra_notch_inset = effective_extra_notch_inset(
        primary_mon.bounds,
        primary_mon.work_area,
        raw_notch_inset,
    );
    *state
        .primary_notch_inset
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = extra_notch_inset;
    let hud_rect =
        hud_position_for_work_area(primary_mon.work_area, extra_notch_inset, HUD_WIDTH, HUD_HEIGHT);
    *state.hud_rect.lock().unwrap_or_else(|e| e.into_inner()) = Some(hud_rect);

    if let Some(existing_hud) = app.get_webview_window(HUD_LABEL) {
        let _ = existing_hud.set_content_protected(true);
        apply_native_panel_config(&existing_hud, state, false, true);
        let _ = existing_hud.set_size(LogicalSize::new(hud_rect.width, hud_rect.height));
        let _ = existing_hud.set_position(LogicalPosition::new(hud_rect.x, hud_rect.y));
        show_overlay_without_activating(&existing_hud)?;
    } else {
        let hud = WebviewWindowBuilder::new(
            app,
            HUD_LABEL,
            WebviewUrl::App("overlay-hud.html".into()),
        )
        .title("PraisonAI Computer HUD")
        .visible(false)
        .transparent(true)
        .decorations(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focused(false)
        .focusable(false)
        .accept_first_mouse(true)
        .shadow(false)
        .resizable(false)
        .content_protected(true)
        .position(hud_rect.x, hud_rect.y)
        .inner_size(hud_rect.width, hud_rect.height)
        .build()
        .map_err(|e| format!("failed to spawn {HUD_LABEL}: {e}"))?;

        let _ = hud.set_content_protected(true);
        apply_native_panel_config(&hud, state, false, true);
        let _ = hud.set_size(LogicalSize::new(hud_rect.width, hud_rect.height));
        let _ = hud.set_position(LogicalPosition::new(hud_rect.x, hud_rect.y));
        show_overlay_without_activating(&hud)?;
    }

    state.set_active(true);
    Ok(status(app, state))
}

/// Park `computer-hud` away if ANY synthetic target coordinate in `targets` (logical desktop
/// coordinates) falls within `HUD_PARK_MARGIN_PX` (48px) of the HUD (`Visibility.park`),
/// choosing a safe position that avoids ALL provided targets simultaneously.
pub fn park_hud_for_targets<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    targets: &[(f64, f64)],
) -> Option<(f64, f64)> {
    let hud_rect = (*state.hud_rect.lock().unwrap_or_else(|e| e.into_inner()))?;
    let work_area = (*state
        .primary_work_area
        .lock()
        .unwrap_or_else(|e| e.into_inner()))?;
    let notch_inset = *state
        .primary_notch_inset
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let (park_x, park_y) = choose_hud_parking_position(
        work_area,
        notch_inset,
        hud_rect,
        targets,
        HUD_PARK_MARGIN_PX,
    )?;

    if let Some(hud) = app.get_webview_window(HUD_LABEL) {
        let _ = hud.set_position(LogicalPosition::new(park_x, park_y));
    }
    *state.hud_rect.lock().unwrap_or_else(|e| e.into_inner()) = Some(LogicalRect::new(
        park_x,
        park_y,
        hud_rect.width,
        hud_rect.height,
    ));
    Some((park_x, park_y))
}

/// Park `computer-hud` away if a synthetic target `(target_x, target_y)` in logical desktop
/// coordinates falls within `HUD_PARK_MARGIN_PX` (48px) of the HUD (`Visibility.park`).
pub fn park_hud_for_target<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    target_x: f64,
    target_y: f64,
) -> Option<(f64, f64)> {
    park_hud_for_targets(app, state, &[(target_x, target_y)])
}

/// Extract a `NORM1000` `(x, y)` coordinate pair from an annotation/cursor JSON payload, if any.
fn extract_norm_point(payload: &serde_json::Value) -> Option<(f64, f64)> {
    let pt = payload
        .get("point")
        .filter(|v| v.is_object())
        .unwrap_or(payload);
    let x = pt.get("x").and_then(|v| v.as_f64())?;
    let y = pt.get("y").and_then(|v| v.as_f64())?;
    if x.is_finite() && y.is_finite() {
        Some((x.clamp(0.0, 1000.0), y.clamp(0.0, 1000.0)))
    } else {
        None
    }
}

/// Route an annotation frame to the matching display canvas (`computer-canvas-{idx}`).
pub fn emit_annotation<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    mut payload: serde_json::Value,
) -> Result<(), String> {
    if let Some(batch) = payload.get("annotations").and_then(|v| v.as_array()) {
        let top_display = payload
            .get("display_id")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        for item in batch {
            let mut single = item.clone();
            if let Some(ref did) = top_display {
                if let Some(obj) = single.as_object_mut() {
                    obj.entry("display_id".to_string())
                        .or_insert_with(|| serde_json::Value::String(did.clone()));
                }
            }
            emit_annotation(app, state, single)?;
        }
        return Ok(());
    }
    let display_id = payload
        .get("display_id")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let target_label = state.canvas_label_for(display_id.as_deref());
    let canonical_id = state.canonical_display_id_for_label(&target_label);
    rewrite_payload_display_id(&mut payload, canonical_id.as_deref());

    if let Some((nx, ny)) = extract_norm_point(&payload) {
        if let Some(bounds) = *state
            .primary_bounds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
        {
            let is_primary_target = state
                .primary_canvas_label
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_deref()
                == Some(target_label.as_str());
            if is_primary_target {
                let lx = bounds.x + (nx / 1000.0) * bounds.width;
                let ly = bounds.y + (ny / 1000.0) * bounds.height;
                let _ = park_hud_for_target(app, state, lx, ly);
            }
        }
    }

    app.emit_to(&target_label, "computer-canvas-frame", &payload)
        .map_err(|e| format!("failed to emit annotation to {target_label}: {e}"))
}

/// Route an AI cursor update to the target display canvas and park HUD if occluding.
pub fn emit_cursor<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    mut payload: serde_json::Value,
) -> Result<(), String> {
    if let Some(obj) = payload.as_object_mut() {
        obj.entry("type".to_string())
            .or_insert_with(|| serde_json::Value::String("cursor".into()));
    }
    emit_annotation(app, state, payload)
}

/// Update stored HUD trust state and broadcast state events to the HUD and all open
/// overlay canvas windows so the visible HUD capsule and perimeter border update immediately.
pub fn emit_hud_state<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    params: &serde_json::Value,
) -> HudTrustState {
    let (snapshot, event_payload) = state.apply_hud_state_update(params);

    let _ = app.emit_to(HUD_LABEL, "computer-hud-status", &event_payload);
    let _ = app.emit_to(HUD_LABEL, "computer-hud-state", &event_payload);
    let _ = app.emit_to(HUD_LABEL, "computer-overlay-state", &event_payload);

    let canvas_labels: Vec<String> = app
        .webview_windows()
        .keys()
        .filter(|label| *label == CANVAS_LABEL || label.starts_with(CANVAS_LABEL_PREFIX))
        .cloned()
        .collect();
    for label in canvas_labels {
        let _ = app.emit_to(&label, "computer-hud-status", &event_payload);
        let _ = app.emit_to(&label, "computer-canvas-state", &event_payload);
    }

    snapshot
}

/// Clear all annotations (or a specific `annotation_id`) on one display or every open canvas.
pub fn emit_clear<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    display_id: Option<&str>,
    annotation_id: Option<&str>,
) -> Result<(), String> {
    let mut body = serde_json::Map::new();
    body.insert("type".into(), serde_json::Value::String("clear".into()));
    if let Some(ann_id) = annotation_id.map(str::trim).filter(|s| !s.is_empty()) {
        body.insert(
            "annotation_id".into(),
            serde_json::Value::String(ann_id.to_string()),
        );
    }
    let frame = serde_json::Value::Object(body);

    if let Some(did) = display_id.map(str::trim).filter(|s| !s.is_empty()) {
        let target_label = state.canvas_label_for(Some(did));
        return app
            .emit_to(&target_label, "computer-canvas-frame", &frame)
            .map_err(|e| format!("failed to emit clear to {target_label}: {e}"));
    }

    let canvas_labels: Vec<String> = app
        .webview_windows()
        .keys()
        .filter(|label| *label == CANVAS_LABEL || label.starts_with(CANVAS_LABEL_PREFIX))
        .cloned()
        .collect();

    for label in canvas_labels {
        let _ = app.emit_to(&label, "computer-canvas-frame", &frame);
    }
    Ok(())
}

/// Show or reposition the compact target-anchored `ConfirmPill` (`computer-confirm`),
/// storing `pending_confirm` for pull-on-mount, wiring a oneshot waiter, and starting
/// the ConfirmPill-scoped passive `Escape` monitor.
#[allow(clippy::type_complexity)]
pub fn show_confirm_pill<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    payload: ConfirmPillPayload,
    on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
) -> Result<
    (
        OverlayStatus,
        oneshot::Receiver<ConfirmDecision>,
        oneshot::Receiver<Option<u32>>,
    ),
    String,
> {
    let mut normalized = payload.normalized();
    let (monitors, primary_idx) = collect_monitors(app);
    let resolved = resolve_confirm_pill_position(&normalized, &monitors, primary_idx);

    normalized.x = resolved.x;
    normalized.y = resolved.y;
    normalized.display_id = Some(resolved.display_id.clone());

    if let Some(display_num) = resolved.off_primary_display {
        let _ = app.emit_to(
            HUD_LABEL,
            "computer-hud-status",
            serde_json::json!({
                "trust_state": "confirm",
                "state": "confirm",
                "confirm_elsewhere_display": display_num,
                "status": format!("Confirm on Display {display_num}"),
            }),
        );
    }

    let previous_frontmost_pid = capture_previous_non_self_frontmost_pid();
    let expected_action_id = normalized.effective_id().to_string();
    let (rx, restored_pid_rx) =
        state.begin_confirm_waiter_with_previous_pid(normalized.clone(), previous_frontmost_pid);

    if let Some(existing) = app.get_webview_window(CONFIRM_LABEL) {
        let _ = existing.set_content_protected(true);
        apply_native_panel_config(&existing, state, true, true);
        let _ = existing.set_size(LogicalSize::new(CONFIRM_WIDTH, CONFIRM_HEIGHT));
        let _ = existing.set_position(LogicalPosition::new(resolved.x, resolved.y));
        if let Err(e) = show_overlay_without_activating(&existing) {
            let _ = state.cancel_confirm_waiter_if_matches(&expected_action_id, "reveal_failed");
            return Err(e);
        }
    } else {
        let confirm = match WebviewWindowBuilder::new(
            app,
            CONFIRM_LABEL,
            WebviewUrl::App("overlay-hud.html?mode=confirm".into()),
        )
        .title("PraisonAI Action Confirmation")
        .visible(false)
        .transparent(true)
        .decorations(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focused(false)
        .focusable(false)
        .accept_first_mouse(true)
        .shadow(false)
        .resizable(false)
        .content_protected(true)
        .position(resolved.x, resolved.y)
        .inner_size(CONFIRM_WIDTH, CONFIRM_HEIGHT)
        .build()
        {
            Ok(win) => win,
            Err(e) => {
                let _ = state.cancel_confirm_waiter_if_matches(&expected_action_id, "spawn_failed");
                return Err(format!("failed to spawn {CONFIRM_LABEL}: {e}"));
            }
        };

        let _ = confirm.set_content_protected(true);
        apply_native_panel_config(&confirm, state, true, true);
        let _ = confirm.set_size(LogicalSize::new(CONFIRM_WIDTH, CONFIRM_HEIGHT));
        let _ = confirm.set_position(LogicalPosition::new(resolved.x, resolved.y));
        if let Err(e) = show_overlay_without_activating(&confirm) {
            let _ = state.cancel_confirm_waiter_if_matches(&expected_action_id, "reveal_failed");
            return Err(e);
        }
    }

    // Start ConfirmPill-scoped passive Escape monitor (active ONLY while confirm_pill_active).
    let macos_guard = start_macos_escape_monitor_for_app(
        app,
        Arc::clone(&state.confirm_pill_active),
        Arc::clone(&on_escape),
    );
    let win32_guard =
        start_win32_escape_poller(Arc::clone(&state.confirm_pill_active), on_escape);
    state.attach_escape_monitor(
        &expected_action_id,
        ActiveEscapeMonitor {
            _macos: macos_guard,
            _win32: win32_guard,
        },
    );

    // Push event for warm-mounted windows; cold-mounted windows pull via `computer_confirm_pending`.
    let _ = app.emit_to(CONFIRM_LABEL, "computer-confirm-show", &normalized);
    Ok((status(app, state), rx, restored_pid_rx))
}

/// Backward-compatible helper wrapping [`ConfirmPillRequest`] into [`show_confirm_pill`].
pub fn show_confirm<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    req: ConfirmPillRequest,
    on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
) -> Result<OverlayStatus, String> {
    let (st, _rx, _restored_rx) = show_confirm_pill(app, state, req.into(), on_escape)?;
    Ok(st)
}

/// Pull the current pending `ConfirmPillPayload` (used by `computer_confirm_pending`).
pub fn pending_confirm(state: &OverlayState) -> Option<ConfirmPillPayload> {
    state.pending_confirm()
}

/// Notify `CONFIRM_LABEL` to clear its countdown interval immediately before hiding,
/// and clear any `"Confirm on Display N"` chip on `HUD_LABEL`.
fn emit_confirm_reset_and_clear_hud_chip<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    reason: &str,
) {
    let _ = app.emit_to(
        CONFIRM_LABEL,
        "computer-confirm-reset",
        serde_json::json!({ "reason": reason }),
    );
    let hud = state.hud_state();
    let mut hud_payload = serde_json::Map::new();
    hud_payload.insert("state".into(), serde_json::Value::String(hud.state.clone()));
    hud_payload.insert(
        "trust_state".into(),
        serde_json::Value::String(hud.state.clone()),
    );
    hud_payload.insert("mode".into(), serde_json::Value::String(hud.state.clone()));
    hud_payload.insert(
        "message".into(),
        serde_json::Value::String(hud.message.clone()),
    );
    hud_payload.insert(
        "status".into(),
        serde_json::Value::String(hud.message.clone()),
    );
    hud_payload.insert("paused".into(), serde_json::Value::Bool(hud.state == "paused"));
    hud_payload.insert(
        "privacy_masked".into(),
        serde_json::Value::Bool(hud.privacy_masked),
    );
    if let Some(ref sigil) = hud.session_sigil {
        hud_payload.insert(
            "session_sigil".into(),
            serde_json::Value::String(sigil.clone()),
        );
    }
    hud_payload.insert(
        "confirm_elsewhere_display".into(),
        serde_json::Value::Null,
    );
    let _ = app.emit_to(
        HUD_LABEL,
        "computer-hud-status",
        serde_json::Value::Object(hud_payload),
    );
}

/// Resolve the active `ConfirmPill` waiter, stop passive Escape monitoring, hide
/// `CONFIRM_LABEL`, restore focus to the previous external app if clicking the pill
/// activated PraisonAI, and emit `computer-confirm-decision` to `main`.
pub fn respond_confirm<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    action_id: &str,
    approved: bool,
    reason: Option<String>,
) -> Result<ConfirmDecision, String> {
    let (decision, waiter, restored_pid_tx, previous_frontmost_pid) =
        state.take_confirm_waiter_for_response(action_id, approved, reason)?;
    emit_confirm_reset_and_clear_hud_chip(app, state, &decision.reason);
    if let Some(win) = app.get_webview_window(CONFIRM_LABEL) {
        unregister_overlay_window(&win);
        let _ = win.hide();
    }
    let restored_pid = request_restore_previous_app_if_self_active(previous_frontmost_pid);
    if let Some(rtx) = restored_pid_tx {
        let _ = rtx.send(restored_pid);
    }
    let _ = waiter.send(decision.clone());
    let _ = app.emit_to("main", "computer-confirm-decision", &decision);
    Ok(decision)
}

/// Cancel the active `ConfirmPill` waiter only if its `action_id` matches `expected_action_id`.
pub fn cancel_pending_confirm_if_matches<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    expected_action_id: &str,
    reason: &str,
) -> Option<ConfirmDecision> {
    let decision = state.cancel_confirm_waiter_if_matches(expected_action_id, reason)?;
    emit_confirm_reset_and_clear_hud_chip(app, state, &decision.reason);
    if let Some(win) = app.get_webview_window(CONFIRM_LABEL) {
        unregister_overlay_window(&win);
        let _ = win.hide();
    }
    let _ = app.emit_to("main", "computer-confirm-decision", &decision);
    Some(decision)
}

/// Cancel any active `ConfirmPill` waiter (e.g. on timeout, window close, or stop) and hide the pill.
pub fn cancel_pending_confirm<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    reason: &str,
) -> Option<ConfirmDecision> {
    let decision = state.cancel_confirm_waiter(reason);
    let reset_reason = decision
        .as_ref()
        .map(|d| d.reason.as_str())
        .unwrap_or(reason);
    emit_confirm_reset_and_clear_hud_chip(app, state, reset_reason);
    if let Some(win) = app.get_webview_window(CONFIRM_LABEL) {
        unregister_overlay_window(&win);
        let _ = win.hide();
    }
    if let Some(ref dec) = decision {
        let _ = app.emit_to("main", "computer-confirm-decision", dec);
    }
    decision
}

fn close_overlay_with_final_state<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    final_hud_state: &str,
) -> Result<OverlayStatus, String> {
    let _ = state.cancel_confirm_waiter("overlay_closed");

    let to_close: Vec<(String, tauri::WebviewWindow<R>)> = app
        .webview_windows()
        .into_iter()
        .filter(|(label, _)| label.starts_with(COMPUTER_WINDOW_PREFIX))
        .collect();
    for (_label, win) in to_close {
        unregister_overlay_window(&win);
        let _ = win.close();
    }

    state
        .display_canvases
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    state
        .canvas_display_ids
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    *state
        .primary_canvas_label
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
    *state.hud_rect.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *state
        .primary_work_area
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
    *state
        .primary_bounds
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
    *state
        .primary_notch_inset
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = 0.0;

    state.set_confirm_pill_active(false);
    state.set_active(false);
    *state.hud_state.lock().unwrap_or_else(|e| e.into_inner()) = HudTrustState {
        state: normalize_hud_trust_state(final_hud_state),
        ..HudTrustState::default()
    };
    *state
        .last_active_hud_state
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = "guide".into();
    Ok(OverlayStatus {
        active: false,
        canvas_open: false,
        hud_open: false,
        confirm_open: false,
        confirm_pill_active: false,
        canvas_count: 0,
        generation_id: state.current_generation_id(),
    })
}

/// Close ALL dynamically spawned computer overlay windows (`computer-*`) and clear state.
pub fn close_overlay<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
) -> Result<OverlayStatus, String> {
    let current = state.hud_state().state;
    let final_state = if current == "stopped" {
        "stopped"
    } else {
        "guide"
    };
    close_overlay_with_final_state(app, state, final_state)
}

/// Close ALL dynamically spawned computer overlay windows due to an emergency stop,
/// keeping `hud_state.state = "stopped"` (never resetting back to `"guide"`).
pub fn close_overlay_stopped<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
) -> Result<OverlayStatus, String> {
    close_overlay_with_final_state(app, state, "stopped")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_monitors() -> Vec<MonitorRect> {
        vec![
            MonitorRect {
                display_id: "Built-in Retina Display".into(),
                native_name: Some("Built-in Retina Display".into()),
                index: 0,
                bounds: LogicalRect::new(0.0, 0.0, 1512.0, 982.0),
                work_area: LogicalRect::new(0.0, 38.0, 1512.0, 900.0),
                scale_factor: 2.0,
                is_primary: true,
            },
            MonitorRect {
                display_id: "Studio Display".into(),
                native_name: Some("Studio Display".into()),
                index: 1,
                bounds: LogicalRect::new(1512.0, 0.0, 2560.0, 1440.0),
                work_area: LogicalRect::new(1512.0, 25.0, 2560.0, 1375.0),
                scale_factor: 2.0,
                is_primary: false,
            },
        ]
    }

    #[test]
    fn overlay_state_tracks_active_confirm_and_generation_flags() {
        let st = OverlayState::default();
        assert!(!st.is_active());
        assert!(!st.is_confirm_pill_active());
        assert_eq!(st.current_generation_id(), 0);

        st.set_active(true);
        st.set_confirm_pill_active(true);
        assert_eq!(st.bump_generation_id(), 1);
        assert_eq!(st.bump_generation_id(), 2);
        assert!(st.is_active());
        assert!(st.is_confirm_pill_active());

        st.set_confirm_pill_active(false);
        assert!(st.is_active());
        assert!(!st.is_confirm_pill_active());
    }

    #[test]
    fn hud_width_bumped_to_440_and_clamped_below_notch() {
        assert_eq!(HUD_WIDTH, 440.0);

        // Standard MacBook Pro with notch (work_area starts below menu bar + 32pt notch).
        let mbp_wa = LogicalRect::new(0.0, 38.0, 1512.0, 900.0);
        let rect = hud_position_for_work_area(mbp_wa, 32.0, HUD_WIDTH, HUD_HEIGHT);
        assert_eq!(rect.width, 440.0);
        assert_eq!(rect.height, HUD_HEIGHT);
        assert_eq!(rect.x, (1512.0 - 440.0) / 2.0);
        assert_eq!(rect.y, 38.0 + 32.0 + HUD_TOP_MARGIN);

        // Narrow display auto-clamps HUD width to fit work_area cleanly.
        let narrow_wa = LogicalRect::new(0.0, 0.0, 360.0, 640.0);
        let narrow_rect = hud_position_for_work_area(narrow_wa, 0.0, HUD_WIDTH, HUD_HEIGHT);
        assert_eq!(narrow_rect.width, 360.0 - 2.0 * HUD_TOP_MARGIN);
        assert!(narrow_rect.x >= narrow_wa.x);
        assert!(narrow_rect.x + narrow_rect.width <= narrow_wa.x + narrow_wa.width);
    }

    #[test]
    fn park_hud_moves_away_when_target_within_48px_margin() {
        let wa = LogicalRect::new(0.0, 38.0, 1512.0, 900.0);
        let hud = hud_position_for_work_area(wa, 0.0, HUD_WIDTH, HUD_HEIGHT);

        // Distant click -> no park needed.
        assert_eq!(
            park_hud_if_occluding(hud, 200.0, 600.0, wa, HUD_PARK_MARGIN_PX),
            None
        );

        // Click 30px below HUD (within 48px margin) -> parks to bottom-center.
        let parked = park_hud_if_occluding(
            hud,
            hud.x + hud.width / 2.0,
            hud.y + hud.height + 30.0,
            wa,
            HUD_PARK_MARGIN_PX,
        )
        .expect("HUD should park away from nearby target");

        let parked_rect = LogicalRect::new(parked.0, parked.1, hud.width, hud.height);
        assert!(!parked_rect.contains_with_margin(
            hud.x + hud.width / 2.0,
            hud.y + hud.height + 30.0,
            HUD_PARK_MARGIN_PX
        ));
        assert!(parked.1 > hud.y + 400.0);
    }

    #[test]
    fn choose_hud_parking_position_for_drag_avoids_both_start_and_end_targets() {
        let wa = LogicalRect::new(0.0, 38.0, 1512.0, 900.0);
        let hud = hud_position_for_work_area(wa, 0.0, HUD_WIDTH, HUD_HEIGHT);

        let top_center = (wa.x + wa.width / 2.0, hud.y + hud.height / 2.0);
        let bottom_center = (
            wa.x + wa.width / 2.0,
            wa.y + wa.height - HUD_TOP_MARGIN - HUD_HEIGHT / 2.0,
        );

        // Drag from top-center (under HUD) to bottom-center MUST NOT park at bottom-center;
        // it must move to a safe corner avoiding BOTH start and end points.
        let parked = choose_hud_parking_position(
            wa,
            0.0,
            hud,
            &[top_center, bottom_center],
            HUD_PARK_MARGIN_PX,
        )
        .expect("HUD must park away from top-center to bottom-center drag");

        let parked_rect = LogicalRect::new(parked.0, parked.1, hud.width, hud.height);
        assert!(
            !parked_rect.contains_with_margin(top_center.0, top_center.1, HUD_PARK_MARGIN_PX),
            "parked HUD {parked_rect:?} must avoid drag start {top_center:?}"
        );
        assert!(
            !parked_rect.contains_with_margin(
                bottom_center.0,
                bottom_center.1,
                HUD_PARK_MARGIN_PX
            ),
            "parked HUD {parked_rect:?} must avoid drag destination {bottom_center:?}"
        );
        // Must have moved off center into a safe corner inside work_area.
        assert!((parked.0 - hud.x).abs() > 100.0);
        assert!(parked.0 >= wa.x + HUD_TOP_MARGIN);
        assert!(parked.0 + hud.width <= wa.x + wa.width - HUD_TOP_MARGIN + 1e-6);

        // Drag where neither endpoint hits HUD -> returns None (no move).
        assert_eq!(
            choose_hud_parking_position(
                wa,
                0.0,
                hud,
                &[(200.0, 400.0), (1200.0, 500.0)],
                HUD_PARK_MARGIN_PX,
            ),
            None
        );

        // Fullscreen notch inset is respected when parking from bottom-center back to top row.
        let full_wa = LogicalRect::new(0.0, 0.0, 1512.0, 982.0);
        let bottom_hud = LogicalRect::new(
            (1512.0 - HUD_WIDTH) / 2.0,
            982.0 - HUD_HEIGHT - HUD_TOP_MARGIN,
            HUD_WIDTH,
            HUD_HEIGHT,
        );
        let bottom_target = (756.0, bottom_hud.y + HUD_HEIGHT / 2.0);
        let reparked = choose_hud_parking_position(
            full_wa,
            32.0,
            bottom_hud,
            &[bottom_target],
            HUD_PARK_MARGIN_PX,
        )
        .expect("HUD should park to top-center below notch");
        assert!((reparked.1 - (32.0 + HUD_TOP_MARGIN)).abs() < 1e-6);
    }

    #[test]
    fn confirm_position_clamps_to_screen_bounds() {
        let (x, y) = clamp_confirm_position(-50.0, -20.0, 0.0, 0.0, 1440.0, 900.0);
        assert_eq!((x, y), (12.0, 12.0));

        let (x2, y2) = clamp_confirm_position(2000.0, 1200.0, 0.0, 0.0, 1440.0, 900.0);
        assert_eq!(
            (x2, y2),
            (1440.0 - CONFIRM_WIDTH - 12.0, 900.0 - CONFIRM_HEIGHT - 12.0)
        );

        let (x3, y3) = clamp_confirm_position(f64::NAN, f64::INFINITY, 100.0, 50.0, 1440.0, 900.0);
        assert_eq!((x3, y3), (112.0, 62.0));
    }

    #[test]
    fn resolve_confirm_pill_converts_norm1000_flips_above_near_bottom_and_flags_secondary() {
        let monitors = sample_monitors();

        // 1. Primary display near bottom edge -> flips ABOVE the anchor point.
        let near_bottom = ConfirmPillPayload {
            request_id: "req-bottom".into(),
            reason: "Submit form".into(),
            app_name: "Safari".into(),
            anchor_norm: Some(NormAnchor { x: 500.0, y: 920.0 }),
            timeout_s: 60.0,
            display_id: Some("Built-in Retina Display".into()),
            action_id: String::new(),
            summary: String::new(),
            target_app: String::new(),
            x: 0.0,
            y: 0.0,
            grace_ms: 300,
            locale: None,
            session_sigil: "A7F2".into(),
        }
        .normalized();
        let res_bottom = resolve_confirm_pill_position(&near_bottom, &monitors, 0);
        assert_eq!(res_bottom.monitor_index, 0);
        assert_eq!(res_bottom.off_primary_display, None);
        let anchor_y = 0.92 * 982.0;
        assert!(
            res_bottom.y + CONFIRM_HEIGHT <= anchor_y,
            "pill should flip above bottom anchor: y={}, anchor_y={}",
            res_bottom.y,
            anchor_y
        );
        assert!(res_bottom.y >= monitors[0].work_area.y + 12.0);

        // 2. Secondary display ("Studio Display") -> positions on monitor 1 and reports Display 2.
        let secondary = ConfirmPillPayload {
            request_id: "req-sec".into(),
            reason: "Delete branch".into(),
            app_name: "Terminal".into(),
            anchor_norm: Some(NormAnchor { x: 500.0, y: 200.0 }),
            timeout_s: 60.0,
            display_id: Some("Studio Display".into()),
            action_id: String::new(),
            summary: String::new(),
            target_app: String::new(),
            x: 0.0,
            y: 0.0,
            grace_ms: 300,
            locale: None,
            session_sigil: "B1C2".into(),
        }
        .normalized();
        let res_sec = resolve_confirm_pill_position(&secondary, &monitors, 0);
        assert_eq!(res_sec.monitor_index, 1);
        assert_eq!(res_sec.display_id, "Studio Display");
        assert_eq!(res_sec.off_primary_display, Some(2));
        // Centered around 1512 + 2560*0.5 = 2792
        assert!((res_sec.x - (2792.0 - CONFIRM_WIDTH / 2.0)).abs() < 1e-6);
        // Below 0.2 * 1440 = 288 -> 288 + 16 = 304
        assert!((res_sec.y - (288.0 + CONFIRM_ANCHOR_GAP_PX)).abs() < 1e-6);
    }

    #[test]
    fn confirm_request_defaults_grace_to_at_least_300ms() {
        let json = r#"{
            "action_id": "act-1",
            "summary": "Click Submit",
            "target_app": "Safari",
            "session_sigil": "A7F2",
            "x": 400.0,
            "y": 300.0
        }"#;
        let req: ConfirmPillRequest = serde_json::from_str(json).expect("deserialize");
        assert_eq!(req.grace_ms, MIN_CONFIRM_GRACE_MS);
    }

    #[tokio::test]
    async fn confirm_waiter_pull_on_mount_validates_id_and_resolves_oneshot() {
        let st = OverlayState::default();
        assert!(st.pending_confirm().is_none());

        let payload = ConfirmPillPayload {
            request_id: "req-77".into(),
            reason: "Send wire".into(),
            app_name: "Chrome".into(),
            anchor_norm: Some(NormAnchor { x: 400.0, y: 300.0 }),
            timeout_s: 30.0,
            display_id: Some("display-0".into()),
            action_id: String::new(),
            summary: String::new(),
            target_app: String::new(),
            x: 0.0,
            y: 0.0,
            grace_ms: 100, // floor enforced to 300
            locale: Some("en-US".into()),
            session_sigil: "F00D".into(),
        };

        let rx = st.begin_confirm_waiter(payload);
        assert!(st.is_confirm_pill_active());

        // Cold-mounted window pulls pending payload cleanly.
        let pulled = st.pending_confirm().expect("pending confirm present");
        assert_eq!(pulled.effective_id(), "req-77");
        assert_eq!(pulled.grace_ms, MIN_CONFIRM_GRACE_MS);

        // Wrong action_id is rejected and keeps waiter alive.
        assert!(st.resolve_confirm_waiter("wrong-id", true, None).is_err());
        assert!(st.is_confirm_pill_active());

        // Matching action_id resolves oneshot and clears state.
        let decision = st
            .resolve_confirm_waiter("req-77", true, Some("user_clicked_allow".into()))
            .expect("resolve matching action_id");
        assert_eq!(
            decision,
            ConfirmDecision {
                action_id: "req-77".into(),
                approved: true,
                reason: "user_clicked_allow".into(),
            }
        );
        assert!(!st.is_confirm_pill_active());
        assert!(st.pending_confirm().is_none());

        let received = rx.await.expect("oneshot delivers decision");
        assert_eq!(received, decision);
    }

    #[tokio::test]
    async fn confirm_waiter_supersede_and_cancel_deliver_denied_decisions() {
        let st = OverlayState::default();

        let p1 = ConfirmPillPayload {
            request_id: "req-1".into(),
            reason: "First".into(),
            app_name: "App".into(),
            anchor_norm: None,
            timeout_s: 30.0,
            display_id: None,
            action_id: String::new(),
            summary: String::new(),
            target_app: String::new(),
            x: 100.0,
            y: 100.0,
            grace_ms: 300,
            locale: None,
            session_sigil: "1111".into(),
        };
        let p2 = ConfirmPillPayload {
            request_id: "req-2".into(),
            reason: "Second".into(),
            ..p1.clone()
        };

        let rx1 = st.begin_confirm_waiter(p1);
        let rx2 = st.begin_confirm_waiter(p2);

        let d1 = rx1.await.expect("superseded waiter resolves");
        assert!(!d1.approved);
        assert_eq!(d1.reason, "superseded");
        assert_eq!(st.pending_confirm().unwrap().effective_id(), "req-2");

        let cancelled = st.cancel_confirm_waiter("escape").expect("cancelled");
        assert!(!cancelled.approved);
        assert_eq!(cancelled.reason, "escape");
        assert!(!st.is_confirm_pill_active());

        let d2 = rx2.await.expect("cancelled waiter resolves");
        assert_eq!(d2, cancelled);
    }

    #[tokio::test]
    async fn confirm_waiter_stale_id_cannot_cancel_or_hijack_newer_confirmation() {
        let st = OverlayState::default();

        let old_payload = ConfirmPillPayload {
            request_id: "old-id".into(),
            reason: "Old action".into(),
            app_name: "Safari".into(),
            anchor_norm: None,
            timeout_s: 30.0,
            display_id: None,
            action_id: String::new(),
            summary: String::new(),
            target_app: String::new(),
            x: 100.0,
            y: 100.0,
            grace_ms: 300,
            locale: None,
            session_sigil: "AAAA".into(),
        };
        let new_payload = ConfirmPillPayload {
            request_id: "new-id".into(),
            reason: "New action".into(),
            ..old_payload.clone()
        };

        let rx_old = st.begin_confirm_waiter(old_payload);
        let mut rx_new = st.begin_confirm_waiter(new_payload);

        // Old waiter was atomically superseded.
        let old_dec = rx_old.await.expect("old waiter superseded");
        assert_eq!(old_dec.action_id, "old-id");
        assert!(!old_dec.approved);
        assert_eq!(old_dec.reason, "superseded");

        // A stale timeout for `old-id` MUST NOT cancel or clear `new-id`.
        assert!(st
            .cancel_confirm_waiter_if_matches("old-id", "timeout")
            .is_none());
        assert!(st.is_confirm_pill_active());
        assert_eq!(
            st.pending_confirm().expect("new-id still pending").effective_id(),
            "new-id"
        );
        assert!(rx_new.try_recv().is_err(), "new-id waiter must still be pending");

        // A stale resolve for `old-id` MUST NOT hijack `new-id`'s waiter.
        assert!(st
            .resolve_confirm_waiter("old-id", true, Some("stale_click".into()))
            .is_err());
        assert!(st.is_confirm_pill_active());
        assert!(rx_new.try_recv().is_err(), "new-id waiter must not be hijacked");

        // Resolving `new-id` itself succeeds cleanly.
        let new_dec = st
            .resolve_confirm_waiter("new-id", true, Some("user_allow".into()))
            .expect("new-id resolves cleanly");
        assert!(new_dec.approved);
        assert_eq!(new_dec.action_id, "new-id");
        assert!(!st.is_confirm_pill_active());
        assert!(st.pending_confirm().is_none());
        assert_eq!(rx_new.await.expect("new waiter delivers decision"), new_dec);
    }

    #[test]
    fn canvas_url_for_display_id_percent_encodes_spaces_and_special_chars() {
        assert_eq!(
            canvas_url_for_display_id("display-0"),
            "overlay-canvas.html?display_id=display-0"
        );
        assert_eq!(
            canvas_url_for_display_id("Built-in Retina Display"),
            "overlay-canvas.html?display_id=Built-in%20Retina%20Display"
        );
        assert_eq!(
            canvas_url_for_display_id("LG 5K #1&2"),
            "overlay-canvas.html?display_id=LG%205K%20%231%262"
        );
        assert_eq!(
            canvas_url_for_display_id_and_trust_state("Built-in Retina Display", "dry_run"),
            "overlay-canvas.html?display_id=Built-in%20Retina%20Display&trust_state=dry-run"
        );
    }

    #[test]
    fn hud_trust_state_prefers_mode_over_generic_running_and_preserves_review_dry_run() {
        assert_eq!(normalize_hud_trust_state("review"), "review");
        assert_eq!(normalize_hud_trust_state("dry-run"), "dry-run");
        assert_eq!(normalize_hud_trust_state("dry_run"), "dry-run");

        let st = OverlayState::default();

        // Generic `state: "running"` with `mode: "guide"` MUST remain guide (not green drive).
        let (snap, payload) = st.apply_hud_state_update(&serde_json::json!({
            "state": "running",
            "mode": "guide",
        }));
        assert_eq!(snap.state, "guide");
        assert_eq!(payload["trust_state"], "guide");
        assert_eq!(st.last_active_hud_state(), "guide");

        // `review` and `dry-run` stay distinct even when paired with `state: "running"`.
        let (snap_rev, _) = st.apply_hud_state_update(&serde_json::json!({
            "state": "running",
            "mode": "review",
        }));
        assert_eq!(snap_rev.state, "review");

        let (snap_dry, _) = st.apply_hud_state_update(&serde_json::json!({
            "state": "running",
            "mode": "dry_run",
        }));
        assert_eq!(snap_dry.state, "dry-run");

        // Explicit paused / confirm / stopped / idle MUST override `mode`.
        let (snap_paused, _) = st.apply_hud_state_update(&serde_json::json!({
            "state": "paused",
            "mode": "guide",
        }));
        assert_eq!(snap_paused.state, "paused");

        let (snap_confirm, _) = st.apply_hud_state_update(&serde_json::json!({
            "state": "confirm",
            "mode": "review",
        }));
        assert_eq!(snap_confirm.state, "confirm");

        let (snap_stopped, _) = st.apply_hud_state_update(&serde_json::json!({
            "state": "stopped",
            "mode": "drive",
        }));
        assert_eq!(snap_stopped.state, "stopped");

        let (snap_idle, _) = st.apply_hud_state_update(&serde_json::json!({
            "state": "idle",
            "mode": "guide",
        }));
        assert_eq!(snap_idle.state, "stopped");

        // Bare `state: "running"` with no mode still normalizes to `"drive"`.
        let (snap_drive, _) = st.apply_hud_state_update(&serde_json::json!({
            "state": "running",
        }));
        assert_eq!(snap_drive.state, "drive");
    }

    #[test]
    fn rewrite_payload_display_id_canonicalizes_aliases_for_canvas_matching() {
        let mut payload = serde_json::json!({
            "type": "box",
            "display_id": "display-69733248",
            "x": 100,
            "y": 100,
            "width": 200,
            "height": 80,
        });
        rewrite_payload_display_id(&mut payload, Some("Built-in Retina Display"));
        assert_eq!(payload["display_id"], "Built-in Retina Display");
    }

    #[test]
    fn should_preempt_only_in_drive_mode_without_active_confirm() {
        assert!(should_preempt_for_state("drive", false));
        assert!(should_preempt_for_state("DRIVE", false));
        assert!(!should_preempt_for_state("drive", true));

        for non_drive in [
            "guide",
            "review",
            "dry-run",
            "paused",
            "stopped",
            "idle",
            "confirm",
            "",
        ] {
            assert!(
                !should_preempt_for_state(non_drive, false),
                "must not preempt in '{non_drive}' without confirm"
            );
            assert!(
                !should_preempt_for_state(non_drive, true),
                "must not preempt in '{non_drive}' with confirm"
            );
        }

        let st = OverlayState::default();
        assert!(!st.is_drive_mode_active());
        assert!(!st.has_active_confirm());

        st.apply_hud_state_update(&serde_json::json!({ "state": "drive" }));
        assert!(st.is_drive_mode_active());
        assert!(should_preempt_for_state(
            &st.hud_state().state,
            st.has_active_confirm()
        ));

        // Opening a ConfirmPill suppresses preemption even while HUD state is still "drive".
        let payload = ConfirmPillPayload {
            request_id: "confirm-1".into(),
            reason: "Delete file".into(),
            app_name: "Finder".into(),
            anchor_norm: None,
            timeout_s: 30.0,
            display_id: None,
            action_id: "confirm-1".into(),
            summary: "Delete file".into(),
            target_app: "Finder".into(),
            x: 100.0,
            y: 100.0,
            grace_ms: MIN_CONFIRM_GRACE_MS,
            locale: None,
            session_sigil: "sig".into(),
        };
        let _rx = st.begin_confirm_waiter(payload);
        assert!(st.has_active_confirm());
        assert!(!should_preempt_for_state(
            &st.hud_state().state,
            st.has_active_confirm()
        ));

        let _ = st.cancel_confirm_waiter("done");
        assert!(!st.has_active_confirm());

        // Pausing or switching to Guide disables drive mode immediately.
        st.apply_hud_state_update(&serde_json::json!({ "paused": true }));
        assert!(!st.is_drive_mode_active());
        st.apply_hud_state_update(&serde_json::json!({ "state": "guide" }));
        assert!(!st.is_drive_mode_active());
    }

    #[test]
    fn effective_extra_notch_inset_avoids_double_counting_work_area() {
        // MacBook Pro where work_area.y (38pt) already excludes the 32pt notch + menu bar.
        let bounds = LogicalRect::new(0.0, 0.0, 1512.0, 982.0);
        let work_area = LogicalRect::new(0.0, 38.0, 1512.0, 900.0);
        assert_eq!(effective_extra_notch_inset(bounds, work_area, 32.0), 0.0);

        // Work area only excludes 25pt menu bar while notch is 38pt -> adds only 13pt.
        let partial_wa = LogicalRect::new(0.0, 25.0, 1512.0, 920.0);
        assert_eq!(effective_extra_notch_inset(bounds, partial_wa, 38.0), 13.0);

        // Fullscreen / zero top work_area inset -> preserves full 32pt notch clearance.
        let full_wa = LogicalRect::new(0.0, 0.0, 1512.0, 982.0);
        assert_eq!(effective_extra_notch_inset(bounds, full_wa, 32.0), 32.0);

        // Non-finite inputs clamp cleanly to 0.
        assert_eq!(
            effective_extra_notch_inset(bounds, work_area, f64::NAN),
            0.0
        );
    }

    #[test]
    fn canonicalize_macos_monitors_and_resolve_confirm_pill_across_mixed_dpi_displays() {
        use praisonai_computer_core::driver::DisplayInfo;

        let mut monitors = vec![
            MonitorRect {
                display_id: "VG2233".into(),
                native_name: Some("VG2233".into()),
                index: 0,
                bounds: LogicalRect::new(0.0, 0.0, 1920.0, 1080.0),
                work_area: LogicalRect::new(0.0, 25.0, 1920.0, 1015.0),
                scale_factor: 1.0,
                is_primary: true,
            },
            MonitorRect {
                display_id: "Studio Display".into(),
                native_name: Some("Studio Display".into()),
                index: 1,
                bounds: LogicalRect::new(1920.0, 0.0, 3440.0, 1440.0),
                work_area: LogicalRect::new(1920.0, 25.0, 3440.0, 1375.0),
                scale_factor: 1.0,
                is_primary: false,
            },
            MonitorRect {
                display_id: "DeskPad".into(),
                native_name: None,
                index: 2,
                bounds: LogicalRect::new(5360.0, 0.0, 1920.0, 1080.0),
                work_area: LogicalRect::new(5360.0, 25.0, 1920.0, 1015.0),
                scale_factor: 2.0,
                is_primary: false,
            },
        ];

        let cg_displays = vec![
            DisplayInfo {
                id: "display-69733248".into(),
                numeric_id: 69_733_248,
                name: "Primary Display".into(),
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
                name: "Display 2".into(),
                origin_x: 1920.0,
                origin_y: 0.0,
                width_pt: 3440.0,
                height_pt: 1440.0,
                pixel_width: 3440,
                pixel_height: 1440,
                scale_factor: 1.0,
                is_primary: false,
            },
            DisplayInfo {
                id: "display-778899".into(),
                numeric_id: 778_899,
                name: "Display 3".into(),
                origin_x: 5360.0,
                origin_y: 0.0,
                width_pt: 1920.0,
                height_pt: 1080.0,
                pixel_width: 3840,
                pixel_height: 2160,
                scale_factor: 2.0,
                is_primary: false,
            },
        ];

        canonicalize_macos_monitor_ids(&mut monitors, 0, &cg_displays);
        assert_eq!(monitors[0].display_id, "display-69733248");
        assert_eq!(monitors[1].display_id, "display-459012");
        assert_eq!(monitors[2].display_id, "display-778899");

        // ConfirmPill targeting tertiary 2x display via canonical CG ID lands on Display 3
        // in logical Cocoa points (NOT doubled by scale_factor).
        let payload = ConfirmPillPayload {
            request_id: "req-4k".into(),
            reason: "Click Deploy".into(),
            app_name: "Chrome".into(),
            anchor_norm: Some(NormAnchor { x: 500.0, y: 200.0 }),
            timeout_s: 30.0,
            display_id: Some("display-778899".into()),
            action_id: String::new(),
            summary: String::new(),
            target_app: String::new(),
            x: 0.0,
            y: 0.0,
            grace_ms: 300,
            locale: None,
            session_sigil: "4K2X".into(),
        }
        .normalized();
        let resolved = resolve_confirm_pill_position(&payload, &monitors, 0);
        assert_eq!(resolved.monitor_index, 2);
        assert_eq!(resolved.display_id, "display-778899");
        assert_eq!(resolved.off_primary_display, Some(3));
        assert!((resolved.x - (5360.0 + 960.0 - CONFIRM_WIDTH / 2.0)).abs() < 1e-6);

        // Bare numeric CG ID ("459012") also matches Display 2.
        let mut payload2 = payload.clone();
        payload2.display_id = Some("459012".into());
        let resolved2 = resolve_confirm_pill_position(&payload2, &monitors, 0);
        assert_eq!(resolved2.monitor_index, 1);
        assert_eq!(resolved2.display_id, "display-459012");
        assert_eq!(resolved2.off_primary_display, Some(2));

        // Preserved Tauri native monitor names ("Studio Display" and backfilled "DeskPad")
        // STILL match in Pass 1 even after canonicalize_macos_monitor_ids replaced `display_id`.
        let mut payload_native = payload.clone();
        payload_native.display_id = Some("Studio Display".into());
        let resolved_native = resolve_confirm_pill_position(&payload_native, &monitors, 0);
        assert_eq!(resolved_native.monitor_index, 1);
        assert_eq!(resolved_native.display_id, "display-459012");
        assert_eq!(resolved_native.off_primary_display, Some(2));

        let mut payload_backfilled = payload;
        payload_backfilled.display_id = Some("deskpad".into());
        let resolved_backfilled = resolve_confirm_pill_position(&payload_backfilled, &monitors, 0);
        assert_eq!(resolved_backfilled.monitor_index, 2);
        assert_eq!(resolved_backfilled.display_id, "display-778899");
        assert_eq!(resolved_backfilled.off_primary_display, Some(3));
    }

    #[test]
    fn resolve_confirm_pill_position_prefers_exact_small_cg_id_over_earlier_monitor_index() {
        let monitors = vec![
            MonitorRect {
                display_id: "display-2".into(),
                native_name: None,
                index: 0,
                bounds: LogicalRect::new(0.0, 0.0, 1920.0, 1080.0),
                work_area: LogicalRect::new(0.0, 25.0, 1920.0, 1015.0),
                scale_factor: 1.0,
                is_primary: true,
            },
            MonitorRect {
                display_id: "display-3".into(),
                native_name: None,
                index: 1,
                bounds: LogicalRect::new(1920.0, 0.0, 1920.0, 1080.0),
                work_area: LogicalRect::new(1920.0, 25.0, 1920.0, 1015.0),
                scale_factor: 1.0,
                is_primary: false,
            },
            MonitorRect {
                display_id: "display-1".into(),
                native_name: None,
                index: 2,
                bounds: LogicalRect::new(3840.0, 0.0, 1920.0, 1080.0),
                work_area: LogicalRect::new(3840.0, 25.0, 1920.0, 1015.0),
                scale_factor: 2.0,
                is_primary: false,
            },
        ];

        let base = ConfirmPillPayload {
            request_id: "req-cg".into(),
            reason: "Confirm".into(),
            app_name: "Safari".into(),
            anchor_norm: Some(NormAnchor { x: 500.0, y: 200.0 }),
            timeout_s: 30.0,
            display_id: None,
            action_id: String::new(),
            summary: String::new(),
            target_app: String::new(),
            x: 0.0,
            y: 0.0,
            grace_ms: 300,
            locale: None,
            session_sigil: "CG".into(),
        };

        // Both "display-1" and "1" MUST resolve to monitor 2 (`display-1`), NOT monitor 1 (index 1).
        for wanted in ["display-1", "1", "DISPLAY-1"] {
            let mut p = base.clone();
            p.display_id = Some(wanted.into());
            let resolved = resolve_confirm_pill_position(&p.normalized(), &monitors, 0);
            assert_eq!(resolved.monitor_index, 2, "wanted={wanted}");
            assert_eq!(resolved.display_id, "display-1", "wanted={wanted}");
        }

        // "0" / "display-0" do not match any CG ID in Pass 1 -> fall back to monitor 0 in Pass 2.
        for wanted in ["0", "display-0"] {
            let mut p = base.clone();
            p.display_id = Some(wanted.into());
            let resolved = resolve_confirm_pill_position(&p.normalized(), &monitors, 0);
            assert_eq!(resolved.monitor_index, 0, "wanted={wanted}");
            assert_eq!(resolved.display_id, "display-2", "wanted={wanted}");
        }

        // Physical-to-logical HiDPI scaling helper for Windows HUD parking parity.
        let (lx, ly) = scale_physical_target_to_logical(1920.0, 216.0, 1.5);
        assert!((lx - 1280.0).abs() < 1e-6);
        assert!((ly - 144.0).abs() < 1e-6);
        assert_eq!(scale_physical_target_to_logical(756.0, 98.2, 1.0), (756.0, 98.2));
        assert_eq!(scale_physical_target_to_logical(756.0, 98.2, f64::NAN), (756.0, 98.2));
    }
}
