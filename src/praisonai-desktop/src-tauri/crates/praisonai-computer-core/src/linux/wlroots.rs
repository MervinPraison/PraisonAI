//! Sway / Hyprland (`wlroots`) direct protocol helpers for Linux Wayland Tier-1.
//!
//! Provides:
//! - XKB virtual keyboard keymap hardening ([`ensure_no_srvr_keys_xkb`]) guaranteeing
//!   `+srvr_ctrl(no_srvr_keys)` is always included so synthetic key injection can never
//!   accidentally trigger `Ctrl+Alt+Fn` VT switches.
//! - Compositor window-origin coordinate translation ([`translate_window_relative_to_global`])
//!   and Sway/Hyprland IPC JSON parsers to convert AT-SPI2 window-relative coordinates into
//!   global compositor desktop coordinates.

use serde::{Deserialize, Serialize};

use crate::driver::DriverError;

/// Required XKB symbols modifier fragment blocking `XF86Switch_VT_*` (`Ctrl+Alt+Fn`)
/// server action keys on virtual keyboards.
pub const XKB_NO_SRVR_KEYS_FRAGMENT: &str = "+srvr_ctrl(no_srvr_keys)";

/// Base XKB token name checked for idempotency.
const XKB_NO_SRVR_KEYS_TOKEN: &str = "srvr_ctrl(no_srvr_keys)";

/// Supported `wlroots`-family compositors exposing `zwlr_layer_shell_v1` and window-origin IPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WlrootsCompositorKind {
    Sway,
    Hyprland,
    GenericWlroots,
}

impl WlrootsCompositorKind {
    /// Identify the specific wlroots compositor from environment markers.
    pub fn from_env_markers(
        xdg_current_desktop: Option<&str>,
        hyprland_sig: Option<&str>,
        sway_sock: Option<&str>,
    ) -> Self {
        if hyprland_sig.is_some_and(|s| !s.trim().is_empty()) {
            return Self::Hyprland;
        }
        if sway_sock.is_some_and(|s| !s.trim().is_empty()) {
            return Self::Sway;
        }
        if let Some(desktop) = xdg_current_desktop {
            for token in desktop.split(':').map(|s| s.trim().to_ascii_lowercase()) {
                if token == "hyprland" {
                    return Self::Hyprland;
                }
                if token == "sway" {
                    return Self::Sway;
                }
            }
        }
        Self::GenericWlroots
    }
}

/// Focused/target window geometry in global compositor coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WlrootsWindowGeometry {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub scale: f64,
    pub app_id: String,
    pub title: String,
    pub focused: bool,
}

/// Axis-aligned rectangle in global compositor coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GlobalCompositorRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Returns `true` if `keymap_symbols` already includes `srvr_ctrl(no_srvr_keys)`.
pub fn has_no_srvr_keys_xkb(keymap_symbols: &str) -> bool {
    keymap_symbols.contains(XKB_NO_SRVR_KEYS_TOKEN)
}

/// Guarantee that an XKB symbols specification or full XKB keymap document contains
/// `+srvr_ctrl(no_srvr_keys)`, blocking accidental `Ctrl+Alt+Fn` VT switches when
/// injecting keys through `zwp_virtual_keyboard_v1` / `libei`.
///
/// Supports:
/// - Full `xkb_keymap { ... xkb_symbols "..." { include "pc+us+inet(evdev)" }; ... }` blocks
/// - Standalone `include "pc+us"` lines
/// - Bare symbol expression strings like `"pc+us+inet(evdev)"`
/// - Empty strings (returns `"pc+us+srvr_ctrl(no_srvr_keys)"`)
///
/// Idempotent: calling twice produces the exact same string.
pub fn ensure_no_srvr_keys_xkb(keymap_symbols: &str) -> String {
    let trimmed = keymap_symbols.trim();
    if trimmed.is_empty() {
        return format!("pc+us{XKB_NO_SRVR_KEYS_FRAGMENT}");
    }
    if has_no_srvr_keys_xkb(keymap_symbols) {
        return keymap_symbols.to_string();
    }

    // Case 1: Full XKB keymap document containing an `xkb_symbols` section.
    if let Some(symbols_idx) = keymap_symbols.find("xkb_symbols") {
        let after_symbols = &keymap_symbols[symbols_idx..];
        if let Some(rel_insert) = find_include_closing_quote(after_symbols) {
            let insert_at = symbols_idx + rel_insert;
            let mut hardened =
                String::with_capacity(keymap_symbols.len() + XKB_NO_SRVR_KEYS_FRAGMENT.len());
            hardened.push_str(&keymap_symbols[..insert_at]);
            hardened.push_str(XKB_NO_SRVR_KEYS_FRAGMENT);
            hardened.push_str(&keymap_symbols[insert_at..]);
            return hardened;
        }
        // `xkb_symbols` block exists without an `include "..."` line: inject one right after `{`.
        if let Some(brace_rel) = after_symbols.find('{') {
            let insert_at = symbols_idx + brace_rel + 1;
            let injection = format!("\n    include \"pc+us{XKB_NO_SRVR_KEYS_FRAGMENT}\";");
            let mut hardened = String::with_capacity(keymap_symbols.len() + injection.len());
            hardened.push_str(&keymap_symbols[..insert_at]);
            hardened.push_str(&injection);
            hardened.push_str(&keymap_symbols[insert_at..]);
            return hardened;
        }
    }

    // Case 2: Standalone `include "..."` snippet.
    if let Some(insert_at) = find_include_closing_quote(keymap_symbols) {
        let mut hardened =
            String::with_capacity(keymap_symbols.len() + XKB_NO_SRVR_KEYS_FRAGMENT.len());
        hardened.push_str(&keymap_symbols[..insert_at]);
        hardened.push_str(XKB_NO_SRVR_KEYS_FRAGMENT);
        hardened.push_str(&keymap_symbols[insert_at..]);
        return hardened;
    }

    // Case 3: Bare XKB symbols expression (e.g. `pc+us+inet(evdev)`).
    format!("{trimmed}{XKB_NO_SRVR_KEYS_FRAGMENT}")
}

/// Locate the byte offset of the closing `"` of the first `include "..."` statement in `text`.
fn find_include_closing_quote(text: &str) -> Option<usize> {
    let mut search_start = 0usize;
    while let Some(rel_inc) = text[search_start..].find("include") {
        let inc_idx = search_start + rel_inc;
        let after_inc = &text[inc_idx + "include".len()..];
        let trimmed_ws = after_inc.trim_start_matches([' ', '\t']);
        if trimmed_ws.starts_with('"') {
            let ws_len = after_inc.len() - trimmed_ws.len();
            let open_quote_idx = inc_idx + "include".len() + ws_len;
            let inside = &text[open_quote_idx + 1..];
            if let Some(close_rel) = inside.find('"') {
                return Some(open_quote_idx + 1 + close_rel);
            }
        }
        search_start = inc_idx + "include".len();
    }
    None
}

/// Translate AT-SPI2 window-relative coordinates `(local_x, local_y)` into global compositor
/// coordinates by adding the owning window's global origin `(window_origin_x, window_origin_y)`.
///
/// On Sway and Hyprland, AT-SPI2 frequently reports coordinates relative to the focused
/// Wayland surface `(0, 0)` because Wayland clients do not know their global screen position.
pub fn translate_window_relative_to_global(
    local_x: f64,
    local_y: f64,
    window_origin_x: f64,
    window_origin_y: f64,
) -> Result<(f64, f64), DriverError> {
    if !local_x.is_finite()
        || !local_y.is_finite()
        || !window_origin_x.is_finite()
        || !window_origin_y.is_finite()
    {
        return Err(DriverError::InvalidInput(
            "window-relative and origin coordinates must be finite".to_string(),
        ));
    }
    Ok((window_origin_x + local_x, window_origin_y + local_y))
}

/// Translate an AT-SPI2 window-relative rectangle into global compositor coordinates,
/// applying optional HiDPI/fractional scale conversion (`local_scale` defaults to `1.0`).
pub fn translate_window_rect_to_global(
    local_x: f64,
    local_y: f64,
    local_width: f64,
    local_height: f64,
    window: &WlrootsWindowGeometry,
) -> Result<GlobalCompositorRect, DriverError> {
    if !local_width.is_finite()
        || !local_height.is_finite()
        || local_width < 0.0
        || local_height < 0.0
    {
        return Err(DriverError::InvalidInput(
            "window-relative rectangle dimensions must be finite and non-negative".to_string(),
        ));
    }
    let scale = if window.scale.is_finite() && window.scale > 0.0 {
        window.scale
    } else {
        1.0
    };
    let (gx, gy) =
        translate_window_relative_to_global(local_x / scale, local_y / scale, window.x, window.y)?;
    Ok(GlobalCompositorRect {
        x: gx,
        y: gy,
        width: local_width / scale,
        height: local_height / scale,
    })
}

/// Parse Sway IPC `get_tree` JSON (`swaymsg -t get_tree`) and return the currently focused
/// window's global geometry.
pub fn parse_sway_focused_window_from_tree(
    tree_json: &str,
) -> Result<Option<WlrootsWindowGeometry>, DriverError> {
    let root: serde_json::Value = serde_json::from_str(tree_json)
        .map_err(|e| DriverError::InvalidInput(format!("invalid Sway tree JSON: {e}")))?;
    Ok(find_sway_focused_node(&root))
}

fn find_sway_focused_node(node: &serde_json::Value) -> Option<WlrootsWindowGeometry> {
    let is_focused = node
        .get("focused")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let node_type = node
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");

    if is_focused && matches!(node_type, "con" | "floating_con") {
        let rect = node.get("rect")?;
        let x = rect.get("x").and_then(serde_json::Value::as_f64)?;
        let y = rect.get("y").and_then(serde_json::Value::as_f64)?;
        let width = rect.get("width").and_then(serde_json::Value::as_f64)?;
        let height = rect.get("height").and_then(serde_json::Value::as_f64)?;
        let app_id = node
            .get("app_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        let title = node
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        return Some(WlrootsWindowGeometry {
            x,
            y,
            width,
            height,
            scale: 1.0,
            app_id,
            title,
            focused: true,
        });
    }

    for key in ["nodes", "floating_nodes"] {
        if let Some(children) = node.get(key).and_then(serde_json::Value::as_array) {
            for child in children {
                if let Some(found) = find_sway_focused_node(child) {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Parse Hyprland IPC `activewindow` JSON (`hyprctl -j activewindow`) into a
/// [`WlrootsWindowGeometry`].
pub fn parse_hyprland_active_window(
    active_window_json: &str,
) -> Result<Option<WlrootsWindowGeometry>, DriverError> {
    let val: serde_json::Value = serde_json::from_str(active_window_json).map_err(|e| {
        DriverError::InvalidInput(format!("invalid Hyprland activewindow JSON: {e}"))
    })?;
    let Some(at) = val.get("at").and_then(serde_json::Value::as_array) else {
        return Ok(None);
    };
    let Some(size) = val.get("size").and_then(serde_json::Value::as_array) else {
        return Ok(None);
    };
    if at.len() < 2 || size.len() < 2 {
        return Ok(None);
    }
    let (Some(x), Some(y), Some(width), Some(height)) = (
        at[0].as_f64(),
        at[1].as_f64(),
        size[0].as_f64(),
        size[1].as_f64(),
    ) else {
        return Ok(None);
    };
    let app_id = val
        .get("class")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();
    let title = val
        .get("title")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok(Some(WlrootsWindowGeometry {
        x,
        y,
        width,
        height,
        scale: 1.0,
        app_id,
        title,
        focused: true,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_no_srvr_keys_xkb_hardens_bare_include_and_full_keymap_idempotently() {
        // Bare symbol expression
        let bare = ensure_no_srvr_keys_xkb("pc+us+inet(evdev)");
        assert_eq!(bare, "pc+us+inet(evdev)+srvr_ctrl(no_srvr_keys)");
        assert!(has_no_srvr_keys_xkb(&bare));
        // Idempotent
        assert_eq!(ensure_no_srvr_keys_xkb(&bare), bare);

        // Standalone include line
        let inc = ensure_no_srvr_keys_xkb(r#"include "pc+us+inet(evdev)""#);
        assert_eq!(
            inc,
            r#"include "pc+us+inet(evdev)+srvr_ctrl(no_srvr_keys)""#
        );
        assert_eq!(ensure_no_srvr_keys_xkb(&inc), inc);

        // Full XKB keymap document
        let full = r#"xkb_keymap {
    xkb_keycodes "(unnamed)" { include "evdev+aliases(qwerty)" };
    xkb_types "(unnamed)" { include "complete" };
    xkb_compat "(unnamed)" { include "complete" };
    xkb_symbols "(unnamed)" { include "pc+us+inet(evdev)" };
};"#;
        let hardened = ensure_no_srvr_keys_xkb(full);
        assert!(hardened.contains(r#"include "pc+us+inet(evdev)+srvr_ctrl(no_srvr_keys)""#));
        assert!(has_no_srvr_keys_xkb(&hardened));
        assert_eq!(ensure_no_srvr_keys_xkb(&hardened), hardened);

        // Empty input still produces valid hardened symbols
        let empty = ensure_no_srvr_keys_xkb("   ");
        assert!(empty.contains(XKB_NO_SRVR_KEYS_FRAGMENT));
    }

    #[test]
    fn translate_window_relative_to_global_fixes_sway_and_hyprland_atspi_offsets() {
        // Sway tiled window on secondary monitor at (1920, 40)
        let sway_tree = r#"{
            "type": "root",
            "focused": false,
            "nodes": [{
                "type": "output",
                "name": "DP-1",
                "nodes": [{
                    "type": "workspace",
                    "nodes": [{
                        "type": "con",
                        "focused": true,
                        "app_id": "firefox",
                        "name": "Docs",
                        "rect": { "x": 1920, "y": 40, "width": 1280, "height": 1040 }
                    }]
                }]
            }]
        }"#;
        let sway_win = parse_sway_focused_window_from_tree(sway_tree)
            .expect("valid sway tree")
            .expect("focused window found");
        assert_eq!(sway_win.app_id, "firefox");
        let (gx, gy) = translate_window_relative_to_global(125.0, 60.0, sway_win.x, sway_win.y)
            .expect("finite coords");
        assert!((gx - 2045.0).abs() < 1e-6);
        assert!((gy - 100.0).abs() < 1e-6);

        // Hyprland activewindow JSON
        let hypr_json = r#"{
            "at": [640, 120],
            "size": [1000, 800],
            "class": "Alacritty",
            "title": "Terminal"
        }"#;
        let mut hypr_win = parse_hyprland_active_window(hypr_json)
            .expect("valid hyprland json")
            .expect("active window found");
        hypr_win.scale = 2.0;
        let rect = translate_window_rect_to_global(200.0, 100.0, 400.0, 80.0, &hypr_win)
            .expect("valid rect");
        assert!((rect.x - 740.0).abs() < 1e-6);
        assert!((rect.y - 170.0).abs() < 1e-6);
        assert!((rect.width - 200.0).abs() < 1e-6);
        assert!((rect.height - 40.0).abs() < 1e-6);

        // Rejects non-finite coordinates
        assert!(translate_window_relative_to_global(f64::NAN, 0.0, 0.0, 0.0).is_err());
    }
}
