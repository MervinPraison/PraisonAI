//! Dynamically spawned Two-Window Overlay Split for Computer Use.
//!
//! Windows are created dynamically in Rust (never declared as static entries in
//! `tauri.conf.json`) so the macOS RFC 7386 overlay merge stays untouched and
//! overlay windows remain excluded from `tauri_plugin_window_state`:
//!
//! 1. `computer-canvas`: Full-screen, transparent, undecorated, always-on-top,
//!    skip-taskbar, unfocused, **permanently** click-through
//!    (`set_ignore_cursor_events(true)`), and capture-excluded
//!    (`set_content_protected(true)`).
//! 2. `computer-hud` / `computer-confirm`: Compact, tightly bounded floating
//!    panel, transparent, undecorated, always-on-top, skip-taskbar, unfocused,
//!    capture-excluded (`set_content_protected(true)`), anchored at target
//!    `(x, y)` for `ConfirmPill`.

use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, LogicalPosition, Manager, Runtime, WebviewUrl, WebviewWindowBuilder};

pub const CANVAS_LABEL: &str = "computer-canvas";
pub const HUD_LABEL: &str = "computer-hud";
pub const CONFIRM_LABEL: &str = "computer-confirm";

pub const HUD_WIDTH: f64 = 340.0;
pub const HUD_HEIGHT: f64 = 56.0;
pub const CONFIRM_WIDTH: f64 = 340.0;
pub const CONFIRM_HEIGHT: f64 = 168.0;
pub const MIN_CONFIRM_GRACE_MS: u64 = 300;

/// Shared atomic overlay tracking state managed by Tauri.
#[derive(Default)]
pub struct OverlayState {
    pub active: AtomicBool,
    pub confirm_pill_active: AtomicBool,
}

impl OverlayState {
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    pub fn is_confirm_pill_active(&self) -> bool {
        self.confirm_pill_active.load(Ordering::SeqCst)
    }

    pub fn set_active(&self, value: bool) {
        self.active.store(value, Ordering::SeqCst);
    }

    pub fn set_confirm_pill_active(&self, value: bool) {
        self.confirm_pill_active.store(value, Ordering::SeqCst);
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
}

fn default_grace_ms() -> u64 {
    MIN_CONFIRM_GRACE_MS
}

/// Payload passed to `computer_confirm_show` to anchor a `ConfirmPill`.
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

/// Logical primary display geometry `(x, y, width, height)`, with safe fallback.
fn primary_monitor_bounds<R: Runtime>(app: &AppHandle<R>) -> (f64, f64, f64, f64) {
    if let Ok(Some(mon)) = app.primary_monitor() {
        let scale = mon.scale_factor().max(1.0);
        let pos = mon.position();
        let size = mon.size();
        return (
            f64::from(pos.x) / scale,
            f64::from(pos.y) / scale,
            f64::from(size.width) / scale,
            f64::from(size.height) / scale,
        );
    }
    (0.0, 0.0, 1440.0, 900.0)
}

/// Query current overlay status.
pub fn status<R: Runtime>(app: &AppHandle<R>, state: &OverlayState) -> OverlayStatus {
    let canvas_open = app.get_webview_window(CANVAS_LABEL).is_some();
    let hud_open = app.get_webview_window(HUD_LABEL).is_some();
    let confirm_open = app.get_webview_window(CONFIRM_LABEL).is_some();
    OverlayStatus {
        active: state.is_active() && (canvas_open || hud_open),
        canvas_open,
        hud_open,
        confirm_open,
        confirm_pill_active: state.is_confirm_pill_active() && confirm_open,
    }
}

/// Dynamically spawn the Two-Window Overlay Split (`computer-canvas` + `computer-hud`).
pub fn open_overlay<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
) -> Result<OverlayStatus, String> {
    let (mon_x, mon_y, mon_w, mon_h) = primary_monitor_bounds(app);

    if app.get_webview_window(CANVAS_LABEL).is_none() {
        let canvas = WebviewWindowBuilder::new(
            app,
            CANVAS_LABEL,
            WebviewUrl::App("overlay-canvas.html".into()),
        )
        .title("PraisonAI Computer Canvas")
        .transparent(true)
        .decorations(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focused(false)
        .shadow(false)
        .resizable(false)
        .content_protected(true)
        .position(mon_x, mon_y)
        .inner_size(mon_w, mon_h)
        .build()
        .map_err(|e| format!("failed to spawn {CANVAS_LABEL}: {e}"))?;

        // Permanently click-through and capture-excluded.
        canvas
            .set_ignore_cursor_events(true)
            .map_err(|e| format!("failed to set click-through on {CANVAS_LABEL}: {e}"))?;
        let _ = canvas.set_content_protected(true);
    }

    if app.get_webview_window(HUD_LABEL).is_none() {
        let hud_x = mon_x + ((mon_w - HUD_WIDTH) / 2.0).max(12.0);
        let hud_y = mon_y + 20.0;
        let hud = WebviewWindowBuilder::new(
            app,
            HUD_LABEL,
            WebviewUrl::App("overlay-hud.html".into()),
        )
        .title("PraisonAI Computer HUD")
        .transparent(true)
        .decorations(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focused(false)
        .shadow(false)
        .resizable(false)
        .content_protected(true)
        .position(hud_x, hud_y)
        .inner_size(HUD_WIDTH, HUD_HEIGHT)
        .build()
        .map_err(|e| format!("failed to spawn {HUD_LABEL}: {e}"))?;

        let _ = hud.set_content_protected(true);
    }

    state.set_active(true);
    Ok(status(app, state))
}

/// Show or reposition the compact target-anchored `ConfirmPill` (`computer-confirm`).
pub fn show_confirm<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
    mut req: ConfirmPillRequest,
) -> Result<OverlayStatus, String> {
    // Anti-clickjacking invariant: never allow a grace window shorter than 300 ms.
    req.grace_ms = req.grace_ms.max(MIN_CONFIRM_GRACE_MS);

    let (mon_x, mon_y, mon_w, mon_h) = primary_monitor_bounds(app);
    let (cx, cy) = clamp_confirm_position(req.x, req.y, mon_x, mon_y, mon_w, mon_h);
    req.x = cx;
    req.y = cy;

    if let Some(existing) = app.get_webview_window(CONFIRM_LABEL) {
        let _ = existing.set_position(LogicalPosition::new(cx, cy));
        let _ = existing.set_content_protected(true);
        let _ = existing.show();
    } else {
        let confirm = WebviewWindowBuilder::new(
            app,
            CONFIRM_LABEL,
            WebviewUrl::App("overlay-hud.html?mode=confirm".into()),
        )
        .title("PraisonAI Action Confirmation")
        .transparent(true)
        .decorations(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focused(false)
        .shadow(false)
        .resizable(false)
        .content_protected(true)
        .position(cx, cy)
        .inner_size(CONFIRM_WIDTH, CONFIRM_HEIGHT)
        .build()
        .map_err(|e| format!("failed to spawn {CONFIRM_LABEL}: {e}"))?;

        let _ = confirm.set_content_protected(true);
    }

    state.set_confirm_pill_active(true);
    let _ = app.emit_to(CONFIRM_LABEL, "computer-confirm-show", &req);
    Ok(status(app, state))
}

/// Close all dynamically spawned computer overlay windows and clear atomic flags.
pub fn close_overlay<R: Runtime>(
    app: &AppHandle<R>,
    state: &OverlayState,
) -> Result<OverlayStatus, String> {
    for label in [CONFIRM_LABEL, HUD_LABEL, CANVAS_LABEL] {
        if let Some(win) = app.get_webview_window(label) {
            let _ = win.close();
        }
    }
    state.set_confirm_pill_active(false);
    state.set_active(false);
    Ok(OverlayStatus {
        active: false,
        canvas_open: false,
        hud_open: false,
        confirm_open: false,
        confirm_pill_active: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_state_tracks_active_and_confirm_pill_flags() {
        let st = OverlayState::default();
        assert!(!st.is_active());
        assert!(!st.is_confirm_pill_active());

        st.set_active(true);
        st.set_confirm_pill_active(true);
        assert!(st.is_active());
        assert!(st.is_confirm_pill_active());

        st.set_confirm_pill_active(false);
        assert!(st.is_active());
        assert!(!st.is_confirm_pill_active());
    }

    #[test]
    fn confirm_position_clamps_to_screen_bounds() {
        let (x, y) = clamp_confirm_position(-50.0, -20.0, 0.0, 0.0, 1440.0, 900.0);
        assert_eq!((x, y), (12.0, 12.0));

        let (x2, y2) = clamp_confirm_position(2000.0, 1200.0, 0.0, 0.0, 1440.0, 900.0);
        assert_eq!((x2, y2), (1440.0 - CONFIRM_WIDTH - 12.0, 900.0 - CONFIRM_HEIGHT - 12.0));

        let (x3, y3) = clamp_confirm_position(f64::NAN, f64::INFINITY, 100.0, 50.0, 1440.0, 900.0);
        assert_eq!((x3, y3), (112.0, 62.0));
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
}
