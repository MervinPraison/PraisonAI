//! macOS foreground app inspection, hit-testing (`CGWindowListCopyWindowInfo`), and
//! bounded Accessibility tree snapshots (`ApplicationServices` `AXUIElement`).
//!
//! Security guarantees:
//! - Any node classified as sensitive (`AXSecureTextField` or password subrole/role) has
//!   `secure = true`, its `value` forcibly redacted to `""`, and its bounds emitted into
//!   `A11ySnapshot::secure_rects` (`NORM1000`) so capture pipelines can black out password
//!   fields before JPEG encoding.
//! - When Accessibility permission is absent, `snapshot_a11y_macos` degrades gracefully
//!   and returns frontmost app metadata with an empty `nodes` vector.

use crate::driver::{A11yNodeInfo, A11ySnapshot, AppWindowInfo, NormalizedRect};
use crate::macos::security::should_redact_accessibility_role;

/// Default maximum number of accessibility nodes returned when `max_nodes == 0`.
pub const DEFAULT_A11Y_MAX_NODES: usize = 128;

/// Maximum Accessibility elements visited by [`scan_secure_rects_macos_for_display`].
pub const MAX_SECURE_RECT_SCAN_NODES: usize = 16384;

/// Wall-clock safety deadline (ms) for [`scan_secure_rects_macos_for_display`]. Combined
/// with [`SECURE_RECT_SCAN_AX_TIMEOUT_SECS`], this bounds the worst-case stall on a hung
/// remote Accessibility server to ~1.0-1.25 s while letting real WebKit/Electron windows
/// (e.g. PraisonAI Desktop at ~347 ms, Claude at ~270 ms, Terminal) finish cleanly.
pub const SECURE_RECT_SCAN_DEADLINE_MS: u64 = 1000;

/// Per-call Mach IPC messaging timeout (seconds) applied to `AXUIElement`s during
/// [`scan_secure_rects_macos_for_display`]. Must be > 50 ms because healthy macOS apps
/// (Terminal scrollback, WKWebView, activating Electron windows) routinely take 60-180 ms
/// on an initial `AXWindows`/`AXChildren` IPC call; 50 ms triggered false `-25204` timeouts.
pub const SECURE_RECT_SCAN_AX_TIMEOUT_SECS: f32 = 0.25;

/// Result of a fast leaf-pruned Accessibility scan for sensitive credential fields.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SecureRectScanResult {
    pub secure_rects: Vec<NormalizedRect>,
    pub truncated: bool,
}

/// Returns `true` when an Accessibility node is a pure unnamed structural container
/// that should NOT consume a `max_nodes` output slot while still recursing into its children
/// so real interactive and labeled elements are surfaced first.
pub fn should_skip_emitted_structural_node(
    role: &str,
    title: &str,
    value: &str,
    focused: bool,
    secure: bool,
) -> bool {
    if focused || secure || !title.trim().is_empty() || !value.trim().is_empty() {
        return false;
    }
    matches!(
        role.trim(),
        "AXGroup"
            | "AXSplitGroup"
            | "AXScrollArea"
            | "AXLayoutArea"
            | "AXUnknown"
            | "AXToolbar"
    )
}

/// Returns `true` when an Accessibility role is a true non-container leaf, menu, or chrome
/// element that can never enclose a password/credential input and therefore should not have
/// its children queried during fast secure-rect scanning.
///
/// Container-capable web/UI roles (`AXLink`, `AXButton`, `AXHeading`, `AXImage`, etc.) are
/// intentionally NOT pruned because web/Electron/ARIA trees can nest inputs inside them.
pub fn should_prune_secure_scan_role(role: &str) -> bool {
    matches!(
        role.trim(),
        "AXStaticText"
            | "AXMenuBar"
            | "AXMenu"
            | "AXMenuItem"
            | "AXMenuBarItem"
            | "AXScrollBar"
            | "AXSplitter"
            | "AXListMarker"
            | "AXProgressIndicator"
            | "AXValueIndicator"
            | "AXIncrementor"
            | "AXRuler"
            | "AXRulerMarker"
            | "AXColorWell"
            | "AXBusyIndicator"
            | "AXRelevanceIndicator"
            | "AXLevelIndicator"
            | "AXValueDescription"
            | "AXColumn"
            | "AXRowHeader"
    )
}

/// Returns `true` when an Accessibility node (`role` + optional `subrole`) is a true
/// non-container leaf, menu, or native window-chrome control that can never enclose a
/// password/credential input and therefore should not have its children queried during
/// fast secure-rect scanning.
///
/// In addition to [`should_prune_secure_scan_role`], this prunes macOS window title-bar
/// traffic-light buttons (`AXButton` with `AXCloseButton`, `AXMinimizeButton`,
/// `AXZoomButton`, `AXFullScreenButton`, `AXToolbarButton`). On macOS 27, querying
/// `AXChildren` on a process's own `NSWindow` zoom/fullscreen button returns
/// `kAXErrorFailure (-25200)`, which otherwise causes false fail-closed scan truncation.
pub fn should_prune_secure_scan_node(role: &str, subrole: Option<&str>) -> bool {
    if should_prune_secure_scan_role(role) {
        return true;
    }
    if role.trim() == "AXButton" {
        if let Some(sr) = subrole.map(str::trim) {
            return matches!(
                sr,
                "AXCloseButton"
                    | "AXMinimizeButton"
                    | "AXZoomButton"
                    | "AXFullScreenButton"
                    | "AXToolbarButton"
            );
        }
    }
    false
}

/// Returns `true` when a macOS window title belongs to PraisonAI's own capture-excluded
/// overlay windows (`NSWindowSharingType::None`), which are never present in screenshots
/// and contain no password fields. The main `"PraisonAI"` window is never skipped.
pub fn is_praisonai_overlay_window_title(title: &str) -> bool {
    matches!(
        title.trim(),
        "PraisonAI Computer Canvas" | "PraisonAI Computer HUD" | "PraisonAI Action Confirmation"
    )
}

/// Classify whether an accessibility node represents a sensitive password/credential input.
pub fn is_secure_a11y_node(role: &str, subrole: Option<&str>) -> bool {
    let lower_role = role.trim().to_ascii_lowercase();
    let password_hint = lower_role.contains("password") || lower_role.contains("securetext");
    should_redact_accessibility_role(role, subrole, password_hint)
}

/// Apply fail-closed redaction to a node and optionally emit its normalized `NORM1000`
/// bounding rectangle when `node.secure` is true, adjusting for the target display origin.
pub fn redact_node_and_extract_secure_rect_with_origin(
    node: &mut A11yNodeInfo,
    subrole: Option<&str>,
    origin_x: f64,
    origin_y: f64,
    display_width: f64,
    display_height: f64,
) -> Option<NormalizedRect> {
    if node.secure || is_secure_a11y_node(&node.role, subrole) {
        node.secure = true;
        node.value.clear();
        let ox = if origin_x.is_finite() { origin_x } else { 0.0 };
        let oy = if origin_y.is_finite() { origin_y } else { 0.0 };
        NormalizedRect::from_logical_bounds(
            node.x - ox,
            node.y - oy,
            node.width,
            node.height,
            display_width,
            display_height,
        )
    } else {
        None
    }
}

/// Apply fail-closed redaction to a node and optionally emit its normalized `NORM1000`
/// bounding rectangle when `node.secure` is true (primary display origin `(0, 0)`).
pub fn redact_node_and_extract_secure_rect(
    node: &mut A11yNodeInfo,
    subrole: Option<&str>,
    display_width: f64,
    display_height: f64,
) -> Option<NormalizedRect> {
    redact_node_and_extract_secure_rect_with_origin(
        node,
        subrole,
        0.0,
        0.0,
        display_width,
        display_height,
    )
}

/// Inspect the currently active (frontmost) macOS application via `NSWorkspace`.
#[cfg(target_os = "macos")]
pub fn frontmost_app_macos() -> AppWindowInfo {
    use objc2::rc::Retained;
    use objc2::runtime::{AnyClass, AnyObject};
    use objc2_foundation::NSString;

    if !ensure_appkit_loaded() {
        return AppWindowInfo::default();
    }

    let Some(ws_cls) = AnyClass::get(c"NSWorkspace") else {
        return AppWindowInfo::default();
    };
    let ws: Option<Retained<AnyObject>> = unsafe { objc2::msg_send![ws_cls, sharedWorkspace] };
    let Some(ws) = ws else {
        return AppWindowInfo::default();
    };
    let app: Option<Retained<AnyObject>> = unsafe { objc2::msg_send![&*ws, frontmostApplication] };
    let Some(app) = app else {
        return AppWindowInfo::default();
    };

    let raw_pid: libc::pid_t = unsafe { objc2::msg_send![&*app, processIdentifier] };
    let pid = u32::try_from(raw_pid).ok().filter(|&p| p > 0);

    let app_name = unsafe {
        let name: Option<Retained<NSString>> = objc2::msg_send![&*app, localizedName];
        name.map(|s| s.to_string()).unwrap_or_default()
    };
    let bundle_id = unsafe {
        let bid: Option<Retained<NSString>> = objc2::msg_send![&*app, bundleIdentifier];
        bid.map(|s| s.to_string()).unwrap_or_default()
    };
    let window_title = pid
        .and_then(topmost_window_title_for_pid_macos)
        .unwrap_or_default();

    AppWindowInfo {
        pid,
        app_name,
        bundle_id,
        window_title,
    }
}

#[cfg(not(target_os = "macos"))]
pub fn frontmost_app_macos() -> AppWindowInfo {
    AppWindowInfo::default()
}

/// Find the topmost normal-layer (`kCGWindowLayer == 0`) on-screen macOS window containing
/// logical point `(x, y)`.
#[cfg(target_os = "macos")]
pub fn window_at_macos(x: f64, y: f64) -> AppWindowInfo {
    use objc2_core_graphics::{
        kCGNullWindowID, kCGWindowBounds, kCGWindowLayer, kCGWindowName, kCGWindowOwnerName,
        kCGWindowOwnerPID, CGWindowListCopyWindowInfo, CGWindowListOption,
    };
    use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};

    if !x.is_finite() || !y.is_finite() {
        return AppWindowInfo::default();
    }

    let Some(cf_list) = CGWindowListCopyWindowInfo(
        CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    ) else {
        return AppWindowInfo::default();
    };

    // Safety: `CFArray` is toll-free bridged to `NSArray`, and `CFString` keys to `NSString`.
    let ns_list: &NSArray = unsafe { &*(std::ptr::from_ref(&*cf_list).cast::<NSArray>()) };
    let layer_key: &NSString = unsafe { &*(kCGWindowLayer as *const _ as *const NSString) };
    let bounds_key: &NSString = unsafe { &*(kCGWindowBounds as *const _ as *const NSString) };
    let pid_key: &NSString = unsafe { &*(kCGWindowOwnerPID as *const _ as *const NSString) };
    let owner_key: &NSString = unsafe { &*(kCGWindowOwnerName as *const _ as *const NSString) };
    let name_key: &NSString = unsafe { &*(kCGWindowName as *const _ as *const NSString) };

    let key_x = NSString::from_str("X");
    let key_y = NSString::from_str("Y");
    let key_w = NSString::from_str("Width");
    let key_h = NSString::from_str("Height");

    let count = ns_list.count();
    for idx in 0..count {
        let obj = ns_list.objectAtIndex(idx);
        let Some(dict) = obj.downcast_ref::<NSDictionary>() else {
            continue;
        };

        let layer = dict
            .objectForKey(layer_key)
            .and_then(|v| v.downcast::<NSNumber>().ok())
            .map(|n| n.longLongValue())
            .unwrap_or(-1);
        if layer != 0 {
            continue;
        }

        let Some(bounds_obj) = dict.objectForKey(bounds_key) else {
            continue;
        };
        let Ok(bounds) = bounds_obj.downcast::<NSDictionary>() else {
            continue;
        };

        let Some(bx) = dict_number_f64(&bounds, &key_x) else {
            continue;
        };
        let Some(by) = dict_number_f64(&bounds, &key_y) else {
            continue;
        };
        let Some(bw) = dict_number_f64(&bounds, &key_w) else {
            continue;
        };
        let Some(bh) = dict_number_f64(&bounds, &key_h) else {
            continue;
        };

        if bw <= 0.0 || bh <= 0.0 {
            continue;
        }
        if x >= bx && x <= bx + bw && y >= by && y <= by + bh {
            let pid = dict
                .objectForKey(pid_key)
                .and_then(|v| v.downcast::<NSNumber>().ok())
                .and_then(|n| u32::try_from(n.longLongValue()).ok())
                .filter(|&p| p > 0);
            let app_name = dict
                .objectForKey(owner_key)
                .and_then(|v| v.downcast::<NSString>().ok())
                .map(|s| s.to_string())
                .unwrap_or_default();
            let window_title = dict
                .objectForKey(name_key)
                .and_then(|v| v.downcast::<NSString>().ok())
                .map(|s| s.to_string())
                .unwrap_or_default();
            let bundle_id = pid
                .and_then(bundle_id_for_pid_macos)
                .unwrap_or_default();

            return AppWindowInfo {
                pid,
                app_name,
                bundle_id,
                window_title,
            };
        }
    }

    AppWindowInfo::default()
}

#[cfg(not(target_os = "macos"))]
pub fn window_at_macos(_x: f64, _y: f64) -> AppWindowInfo {
    AppWindowInfo::default()
}

/// Capture a bounded BFS snapshot of a macOS application's Accessibility tree (targeting
/// `pid` when supplied, otherwise the frontmost app), normalizing `secure_rects` against
/// the target display's `(origin_x, origin_y, display_width, display_height)`.
///
/// Security guarantees:
/// - Skips reading `AXValue` altogether on any node classified as sensitive
///   (`AXSecureTextField` / password subrole) as defense-in-depth.
/// - Sets `secure = true`, clears `value`, and emits display-relative `NORM1000` `secure_rects`.
/// - Degrades gracefully when Accessibility permission is absent.
#[cfg(target_os = "macos")]
pub fn snapshot_a11y_macos_for_display(
    pid: Option<u32>,
    max_nodes: usize,
    origin_x: f64,
    origin_y: f64,
    display_width: f64,
    display_height: f64,
) -> A11ySnapshot {
    use std::collections::VecDeque;

    use crate::driver::PermissionState;
    use crate::macos::permissions::check_accessibility_permission;

    let frontmost = frontmost_app_macos();
    let target_pid = pid.filter(|&p| p > 0).or(frontmost.pid);
    let (app_name, bundle_id) = match target_pid {
        Some(tp) if frontmost.pid == Some(tp) => (frontmost.app_name, frontmost.bundle_id),
        Some(tp) => app_info_for_pid_macos(tp).unwrap_or_default(),
        None => (frontmost.app_name, frontmost.bundle_id),
    };

    let limit = if max_nodes == 0 {
        DEFAULT_A11Y_MAX_NODES
    } else {
        max_nodes
    };

    if check_accessibility_permission() != PermissionState::Granted {
        return A11ySnapshot {
            app_name,
            bundle_id,
            pid: target_pid,
            nodes: Vec::new(),
            truncated: false,
            secure_rects: Vec::new(),
        };
    }

    let Some(resolved_pid) = target_pid else {
        return A11ySnapshot {
            app_name,
            bundle_id,
            pid: None,
            nodes: Vec::new(),
            truncated: false,
            secure_rects: Vec::new(),
        };
    };

    let Some(app_elem) = ax_create_application(resolved_pid as libc::pid_t) else {
        return A11ySnapshot {
            app_name,
            bundle_id,
            pid: Some(resolved_pid),
            nodes: Vec::new(),
            truncated: false,
            secure_rects: Vec::new(),
        };
    };

    // Best-effort enable manual accessibility for Chromium/Electron/WebKit apps so DOM
    // accessibility trees are exposed (harmless kAXErrorAttributeUnsupported no-op on AppKit).
    ax_enable_manual_accessibility(&app_elem);

    let root = ax_copy_attribute(&app_elem, "AXFocusedWindow")
        .or_else(|| ax_copy_attribute(&app_elem, "AXMainWindow"))
        .unwrap_or(app_elem);

    let mut queue: VecDeque<OwnedCf> = VecDeque::new();
    queue.push_back(root);

    let mut nodes = Vec::with_capacity(limit.min(DEFAULT_A11Y_MAX_NODES));
    let mut secure_rects = Vec::new();
    let mut truncated = false;
    let max_queue_size = limit.saturating_mul(8).max(512);
    let max_visited = limit.saturating_mul(16).max(1024);
    let mut visited: usize = 0;

    while let Some(elem) = queue.pop_front() {
        if nodes.len() >= limit || visited >= max_visited {
            truncated = true;
            break;
        }
        visited += 1;

        let role = ax_copy_string(&elem, "AXRole").unwrap_or_default();
        let subrole = ax_copy_string(&elem, "AXSubrole");
        let title_raw = ax_copy_string(&elem, "AXTitle").unwrap_or_default();
        let desc = ax_copy_string(&elem, "AXDescription").unwrap_or_default();
        let title = if !title_raw.is_empty() {
            title_raw
        } else {
            desc
        };
        let secure_node = is_secure_a11y_node(&role, subrole.as_deref());
        // Defense-in-depth: never even invoke AXValue read on password/secure nodes.
        let value = if secure_node {
            String::new()
        } else {
            ax_copy_value_as_string(&elem, "AXValue").unwrap_or_default()
        };
        let (x, y) = ax_copy_cgpoint(&elem, "AXPosition").unwrap_or((0.0, 0.0));
        let (width, height) = ax_copy_cgsize(&elem, "AXSize").unwrap_or((0.0, 0.0));
        let enabled = ax_copy_bool(&elem, "AXEnabled").unwrap_or(true);
        let focused = ax_copy_bool(&elem, "AXFocused").unwrap_or(false);

        let node_id = format!("ax-{}", nodes.len());
        let mut node = A11yNodeInfo {
            node_id,
            role,
            title,
            value,
            x,
            y,
            width,
            height,
            enabled,
            focused,
            secure: secure_node,
        };

        if let Some(rect) = redact_node_and_extract_secure_rect_with_origin(
            &mut node,
            subrole.as_deref(),
            origin_x,
            origin_y,
            display_width,
            display_height,
        ) {
            secure_rects.push(rect);
        }

        if !should_skip_emitted_structural_node(
            &node.role,
            &node.title,
            &node.value,
            node.focused,
            node.secure,
        ) {
            nodes.push(node);
        }

        if let Some(children) = ax_copy_children(&elem) {
            for child in children {
                if queue.len() >= max_queue_size {
                    truncated = true;
                    break;
                }
                queue.push_back(child);
            }
        }
    }

    if !queue.is_empty() && (nodes.len() >= limit || visited >= max_visited) {
        truncated = true;
    }

    A11ySnapshot {
        app_name,
        bundle_id,
        pid: Some(resolved_pid),
        nodes,
        truncated,
        secure_rects,
    }
}

#[cfg(not(target_os = "macos"))]
pub fn snapshot_a11y_macos_for_display(
    _pid: Option<u32>,
    _max_nodes: usize,
    _origin_x: f64,
    _origin_y: f64,
    _display_width: f64,
    _display_height: f64,
) -> A11ySnapshot {
    A11ySnapshot::default()
}

/// Abstract Accessibility tree interface used by [`scan_secure_rects_bfs`] so the core
/// secure-rect traversal can be unit-tested deterministically against fake trees.
#[cfg(any(target_os = "macos", test))]
trait SecureScanSource {
    type Node;

    fn nodes_equal(&self, a: &Self::Node, b: &Self::Node) -> bool;
    fn focused_element(&self) -> Option<Self::Node>;
    fn focused_window(&self) -> Option<Self::Node>;
    fn main_window(&self) -> Option<Self::Node>;
    fn all_windows(&self) -> Option<Vec<Self::Node>>;
    fn role(&self, node: &Self::Node) -> String;
    fn subrole(&self, node: &Self::Node) -> Option<String>;
    fn logical_bounds(&self, node: &Self::Node) -> Option<(f64, f64, f64, f64)>;
    fn visible_children(&self, node: &Self::Node) -> Option<Vec<Self::Node>>;
    fn children(&self, node: &Self::Node) -> Option<Vec<Self::Node>>;
    /// Batched per-node read `(role, subrole, preferred_children)` used by [`scan_secure_rects_bfs`].
    /// Implementations backed by macOS Accessibility override this with
    /// `AXUIElementCopyMultipleAttributeValues` to fetch all 4 attributes in a single Mach IPC.
    fn read_node_scan_attrs(
        &self,
        node: &Self::Node,
    ) -> (String, Option<String>, Option<Vec<Self::Node>>) {
        let role = self.role(node);
        let subrole = self.subrole(node);
        if self.had_read_failure()
            || is_secure_a11y_node(&role, subrole.as_deref())
            || should_prune_secure_scan_node(&role, subrole.as_deref())
        {
            return (role, subrole, None);
        }
        let children = self
            .visible_children(node)
            .filter(|v| !v.is_empty())
            .or_else(|| self.children(node).filter(|v| !v.is_empty()));
        (role, subrole, children)
    }
    /// Returns `true` if any AX IPC call timed out or failed (`kAXErrorCannotComplete` /
    /// `kAXErrorFailure`) during the scan, requiring fail-closed `truncated = true`.
    fn had_read_failure(&self) -> bool {
        false
    }
}

#[cfg(any(target_os = "macos", test))]
fn normalize_secure_bounds(
    bounds: (f64, f64, f64, f64),
    display_bounds: (f64, f64, f64, f64),
) -> Option<NormalizedRect> {
    let (x, y, width, height) = bounds;
    let (origin_x, origin_y, display_width, display_height) = display_bounds;
    let ox = if origin_x.is_finite() { origin_x } else { 0.0 };
    let oy = if origin_y.is_finite() { origin_y } else { 0.0 };
    NormalizedRect::from_logical_bounds(
        x - ox,
        y - oy,
        width,
        height,
        display_width,
        display_height,
    )
}

#[cfg(any(target_os = "macos", test))]
fn push_unique_node<S: SecureScanSource>(
    source: &S,
    roots: &mut Vec<S::Node>,
    candidate: S::Node,
) {
    if !roots
        .iter()
        .any(|existing| source.nodes_equal(existing, &candidate))
    {
        roots.push(candidate);
    }
}

/// Pure, bounded, leaf-pruned BFS secure-rect scanner backed by [`SecureScanSource`].
///
/// Guarantees:
/// - Checks `deadline_expired()` BEFORE the very first AX read (`AXFocusedUIElement`),
///   before each window-root read (`AXFocusedWindow`, `AXMainWindow`, `AXWindows`), after
///   root collection, and on every BFS step, returning `truncated = true` (fail-closed).
/// - Scans ALL windows of the frontmost app (`AXFocusedWindow`, `AXMainWindow`, and every
///   entry of `AXWindows`, deduplicated via `nodes_equal`) so floating login panels or
///   secondary credential sheets are never missed when another window has focus.
/// - Prefers non-empty `AXVisibleChildren` and falls back to `AXChildren`.
#[cfg(any(target_os = "macos", test))]
fn scan_secure_rects_bfs<S, F>(
    source: &S,
    display_bounds: (f64, f64, f64, f64),
    max_nodes: usize,
    mut deadline_expired: F,
) -> SecureRectScanResult
where
    S: SecureScanSource,
    F: FnMut() -> bool,
{
    use std::collections::VecDeque;

    let mut secure_rects: Vec<NormalizedRect> = Vec::new();

    // Check deadline BEFORE the very first AX call (`AXFocusedUIElement`).
    if deadline_expired() {
        return SecureRectScanResult {
            secure_rects,
            truncated: true,
        };
    }

    // Step A: check AXFocusedUIElement first (1 IPC call).
    if let Some(focused) = source.focused_element() {
        let role = source.role(&focused);
        let subrole = source.subrole(&focused);
        if is_secure_a11y_node(&role, subrole.as_deref()) {
            if let Some(bounds) = source.logical_bounds(&focused) {
                if let Some(rect) = normalize_secure_bounds(bounds, display_bounds) {
                    if !secure_rects.contains(&rect) {
                        secure_rects.push(rect);
                    }
                }
            } else {
                return SecureRectScanResult {
                    secure_rects,
                    truncated: true,
                };
            }
        }
    }
    if source.had_read_failure() {
        return SecureRectScanResult {
            secure_rects,
            truncated: true,
        };
    }

    // Step B: collect ALL windows of the frontmost app (focused, main, and full AXWindows list),
    // deduplicating so no window is walked twice — NEVER fall back to raw `app_elem`.
    let mut roots: Vec<S::Node> = Vec::new();

    if deadline_expired() {
        return SecureRectScanResult {
            secure_rects,
            truncated: true,
        };
    }
    if let Some(win) = source.focused_window() {
        push_unique_node(source, &mut roots, win);
    }

    if deadline_expired() {
        return SecureRectScanResult {
            secure_rects,
            truncated: true,
        };
    }
    if let Some(win) = source.main_window() {
        push_unique_node(source, &mut roots, win);
    }

    if deadline_expired() {
        return SecureRectScanResult {
            secure_rects,
            truncated: true,
        };
    }
    if let Some(windows) = source.all_windows() {
        for win in windows {
            push_unique_node(source, &mut roots, win);
        }
    }

    // Fail-closed if `all_windows` stalled past the deadline or any AX read timed out/failed.
    if deadline_expired() || source.had_read_failure() {
        return SecureRectScanResult {
            secure_rects,
            truncated: true,
        };
    }

    // Step C: bounded, leaf-pruned BFS over all collected windows.
    let mut queue: VecDeque<S::Node> = VecDeque::from(roots);
    let mut visited: usize = 0;
    let mut truncated = false;

    while let Some(elem) = queue.pop_front() {
        if visited >= max_nodes || deadline_expired() || source.had_read_failure() {
            truncated = true;
            break;
        }
        visited += 1;

        let (role, subrole, children) = source.read_node_scan_attrs(&elem);
        if deadline_expired() || source.had_read_failure() {
            truncated = true;
            break;
        }
        if is_secure_a11y_node(&role, subrole.as_deref()) {
            if let Some(bounds) = source.logical_bounds(&elem) {
                if let Some(rect) = normalize_secure_bounds(bounds, display_bounds) {
                    if !secure_rects.contains(&rect) {
                        secure_rects.push(rect);
                    }
                }
            } else {
                // Detected a secure field whose bounds could not be read: fail closed.
                truncated = true;
                break;
            }
            if source.had_read_failure() {
                truncated = true;
                break;
            }
            continue;
        }

        if should_prune_secure_scan_node(&role, subrole.as_deref()) {
            continue;
        }

        if let Some(children) = children {
            let remaining_budget = max_nodes.saturating_sub(visited);
            for child in children {
                if queue.len() >= remaining_budget {
                    truncated = true;
                    break;
                }
                queue.push_back(child);
            }
        }
    }

    SecureRectScanResult {
        secure_rects,
        truncated: truncated || source.had_read_failure(),
    }
}

#[cfg(target_os = "macos")]
struct MacAxSecureScanSource {
    app_elem: OwnedCf,
    scan_attrs_array: Option<OwnedCf>,
    read_failed: std::cell::Cell<bool>,
    is_self_pid: bool,
}

#[cfg(target_os = "macos")]
impl MacAxSecureScanSource {
    fn new(app_elem: OwnedCf, is_self_pid: bool) -> Self {
        let s_role = objc2_foundation::NSString::from_str("AXRole");
        let s_subrole = objc2_foundation::NSString::from_str("AXSubrole");
        let s_vis = objc2_foundation::NSString::from_str("AXVisibleChildren");
        let s_ch = objc2_foundation::NSString::from_str("AXChildren");
        let ptrs: [*const std::ffi::c_void; 4] = [
            std::ptr::from_ref(&*s_role).cast::<std::ffi::c_void>(),
            std::ptr::from_ref(&*s_subrole).cast::<std::ffi::c_void>(),
            std::ptr::from_ref(&*s_vis).cast::<std::ffi::c_void>(),
            std::ptr::from_ref(&*s_ch).cast::<std::ffi::c_void>(),
        ];
        let scan_attrs_array = unsafe {
            let arr = ax_ffi::CFArrayCreate(
                std::ptr::null(),
                ptrs.as_ptr(),
                ptrs.len() as isize,
                &ax_ffi::kCFTypeArrayCallBacks,
            );
            OwnedCf::from_owned(arr)
        };
        Self {
            app_elem,
            scan_attrs_array,
            read_failed: std::cell::Cell::new(false),
            is_self_pid,
        }
    }

    fn is_skipped_self_overlay_window(&self, win: &OwnedCf) -> bool {
        if !self.is_self_pid {
            return false;
        }
        ax_copy_string(win, "AXTitle")
            .as_deref()
            .is_some_and(is_praisonai_overlay_window_title)
    }

    fn read_node_scan_attrs_fallback(
        &self,
        node: &OwnedCf,
    ) -> (String, Option<String>, Option<Vec<OwnedCf>>) {
        let role = self.role(node);
        let subrole = self.subrole(node);
        if self.had_read_failure()
            || is_secure_a11y_node(&role, subrole.as_deref())
            || should_prune_secure_scan_node(&role, subrole.as_deref())
        {
            return (role, subrole, None);
        }
        let children = self
            .visible_children(node)
            .filter(|v| !v.is_empty())
            .or_else(|| self.children(node).filter(|v| !v.is_empty()));
        (role, subrole, children)
    }

    fn inspect_multi_slot_error(&self, val_ptr: *const std::ffi::c_void) -> bool {
        if val_ptr.is_null() {
            return false;
        }
        unsafe {
            if ax_ffi::CFGetTypeID(val_ptr) != ax_ffi::AXValueGetTypeID() {
                return false;
            }
            let mut ax_err: i32 = ax_ffi::AX_ERROR_SUCCESS;
            if ax_ffi::AXValueGetValue(
                val_ptr,
                ax_ffi::AX_VALUE_TYPE_AX_ERROR,
                (&mut ax_err as *mut i32).cast::<std::ffi::c_void>(),
            ) && is_incomplete_ax_error(ax_err)
            {
                self.read_failed.set(true);
                return true;
            }
        }
        false
    }

    fn copy_attr(&self, elem: &OwnedCf, attr_name: &str) -> Option<OwnedCf> {
        match ax_copy_attribute_checked(elem, attr_name) {
            Ok(v) => v,
            Err(_) => {
                self.read_failed.set(true);
                None
            }
        }
    }

    fn copy_string(&self, elem: &OwnedCf, attr_name: &str) -> Option<String> {
        let val = self.copy_attr(elem, attr_name)?;
        unsafe {
            if ax_ffi::CFGetTypeID(val.as_ptr()) != ax_ffi::CFStringGetTypeID() {
                return None;
            }
            let ns_str: &objc2_foundation::NSString =
                &*(val.as_ptr().cast::<objc2_foundation::NSString>());
            Some(ns_str.to_string())
        }
    }

    fn copy_element_array(&self, elem: &OwnedCf, attr_name: &str) -> Option<Vec<OwnedCf>> {
        let val = self.copy_attr(elem, attr_name)?;
        unsafe {
            if ax_ffi::CFGetTypeID(val.as_ptr()) != ax_ffi::CFArrayGetTypeID() {
                return None;
            }
            let count = ax_ffi::CFArrayGetCount(val.as_ptr());
            if count <= 0 {
                return Some(Vec::new());
            }
            let mut out = Vec::with_capacity(count as usize);
            for idx in 0..count {
                let child_ptr = ax_ffi::CFArrayGetValueAtIndex(val.as_ptr(), idx);
                if let Some(child) = OwnedCf::from_borrowed(child_ptr) {
                    out.push(child);
                }
            }
            Some(out)
        }
    }
}

#[cfg(target_os = "macos")]
impl SecureScanSource for MacAxSecureScanSource {
    type Node = OwnedCf;

    fn nodes_equal(&self, a: &Self::Node, b: &Self::Node) -> bool {
        cf_equal(a, b)
    }

    fn had_read_failure(&self) -> bool {
        self.read_failed.get()
    }

    fn focused_element(&self) -> Option<Self::Node> {
        let elem = self.copy_attr(&self.app_elem, "AXFocusedUIElement")?;
        ax_set_messaging_timeout(&elem, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);
        Some(elem)
    }

    fn focused_window(&self) -> Option<Self::Node> {
        let win = self.copy_attr(&self.app_elem, "AXFocusedWindow")?;
        ax_set_messaging_timeout(&win, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);
        if self.is_skipped_self_overlay_window(&win) {
            return None;
        }
        Some(win)
    }

    fn main_window(&self) -> Option<Self::Node> {
        let win = self.copy_attr(&self.app_elem, "AXMainWindow")?;
        ax_set_messaging_timeout(&win, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);
        if self.is_skipped_self_overlay_window(&win) {
            return None;
        }
        Some(win)
    }

    fn all_windows(&self) -> Option<Vec<Self::Node>> {
        let windows = self.copy_element_array(&self.app_elem, "AXWindows")?;
        let mut out = Vec::with_capacity(windows.len());
        for win in windows {
            ax_set_messaging_timeout(&win, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);
            if !self.is_skipped_self_overlay_window(&win) {
                out.push(win);
            }
        }
        Some(out)
    }

    fn role(&self, node: &Self::Node) -> String {
        self.copy_string(node, "AXRole").unwrap_or_default()
    }

    fn subrole(&self, node: &Self::Node) -> Option<String> {
        self.copy_string(node, "AXSubrole")
    }

    fn logical_bounds(&self, node: &Self::Node) -> Option<(f64, f64, f64, f64)> {
        #[repr(C)]
        struct RawPoint {
            x: f64,
            y: f64,
        }
        #[repr(C)]
        struct RawSize {
            width: f64,
            height: f64,
        }
        let pos_val = self.copy_attr(node, "AXPosition")?;
        let size_val = self.copy_attr(node, "AXSize")?;
        unsafe {
            if ax_ffi::CFGetTypeID(pos_val.as_ptr()) != ax_ffi::AXValueGetTypeID()
                || ax_ffi::CFGetTypeID(size_val.as_ptr()) != ax_ffi::AXValueGetTypeID()
            {
                return None;
            }
            let mut pt = RawPoint { x: 0.0, y: 0.0 };
            let mut sz = RawSize {
                width: 0.0,
                height: 0.0,
            };
            if ax_ffi::AXValueGetValue(
                pos_val.as_ptr(),
                ax_ffi::AX_VALUE_TYPE_CGPOINT,
                (&mut pt as *mut RawPoint).cast::<std::ffi::c_void>(),
            ) && ax_ffi::AXValueGetValue(
                size_val.as_ptr(),
                ax_ffi::AX_VALUE_TYPE_CGSIZE,
                (&mut sz as *mut RawSize).cast::<std::ffi::c_void>(),
            ) {
                Some((pt.x, pt.y, sz.width, sz.height))
            } else {
                None
            }
        }
    }

    fn visible_children(&self, node: &Self::Node) -> Option<Vec<Self::Node>> {
        let children = self.copy_element_array(node, "AXVisibleChildren")?;
        for child in &children {
            ax_set_messaging_timeout(child, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);
        }
        Some(children)
    }

    fn children(&self, node: &Self::Node) -> Option<Vec<Self::Node>> {
        let children = self.copy_element_array(node, "AXChildren")?;
        for child in &children {
            ax_set_messaging_timeout(child, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);
        }
        Some(children)
    }

    fn read_node_scan_attrs(
        &self,
        node: &Self::Node,
    ) -> (String, Option<String>, Option<Vec<Self::Node>>) {
        let Some(attrs_arr) = self.scan_attrs_array.as_ref() else {
            return self.read_node_scan_attrs_fallback(node);
        };

        // Batch [AXRole, AXSubrole, AXVisibleChildren, AXChildren] in a single Mach IPC.
        // We check role/subrole pruning BEFORE inspecting children slots so macOS 27
        // window-chrome buttons (whose AXChildren returns kAXErrorFailure) never false-fail.
        let mut out_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let err = unsafe {
            ax_ffi::AXUIElementCopyMultipleAttributeValues(
                node.as_ptr(),
                attrs_arr.as_ptr(),
                0,
                &mut out_ptr,
            )
        };
        if err != ax_ffi::AX_ERROR_SUCCESS {
            if is_incomplete_ax_error(err) {
                self.read_failed.set(true);
                return (String::new(), None, None);
            }
            // Non-timeout error (e.g. kAXErrorNotImplemented / kAXErrorAttributeUnsupported):
            // fall back to individual attribute reads so subtrees are never silently skipped.
            return self.read_node_scan_attrs_fallback(node);
        }
        let Some(vals) = (unsafe { OwnedCf::from_owned(out_ptr) }) else {
            return self.read_node_scan_attrs_fallback(node);
        };
        unsafe {
            if ax_ffi::CFGetTypeID(vals.as_ptr()) != ax_ffi::CFArrayGetTypeID()
                || ax_ffi::CFArrayGetCount(vals.as_ptr()) < 4
            {
                return self.read_node_scan_attrs_fallback(node);
            }
            let p_role = ax_ffi::CFArrayGetValueAtIndex(vals.as_ptr(), 0);
            let p_subrole = ax_ffi::CFArrayGetValueAtIndex(vals.as_ptr(), 1);
            let p_vis = ax_ffi::CFArrayGetValueAtIndex(vals.as_ptr(), 2);
            let p_ch = ax_ffi::CFArrayGetValueAtIndex(vals.as_ptr(), 3);

            let _ = self.inspect_multi_slot_error(p_role);
            let _ = self.inspect_multi_slot_error(p_subrole);

            let role = if !p_role.is_null()
                && ax_ffi::CFGetTypeID(p_role) == ax_ffi::CFStringGetTypeID()
            {
                let ns_str: &objc2_foundation::NSString =
                    &*(p_role.cast::<objc2_foundation::NSString>());
                ns_str.to_string()
            } else {
                String::new()
            };
            let subrole = if !p_subrole.is_null()
                && ax_ffi::CFGetTypeID(p_subrole) == ax_ffi::CFStringGetTypeID()
            {
                let ns_str: &objc2_foundation::NSString =
                    &*(p_subrole.cast::<objc2_foundation::NSString>());
                Some(ns_str.to_string())
            } else {
                None
            };

            if self.had_read_failure()
                || is_secure_a11y_node(&role, subrole.as_deref())
                || should_prune_secure_scan_node(&role, subrole.as_deref())
            {
                return (role, subrole, None);
            }

            let extract_children = |arr_ptr: *const std::ffi::c_void| -> Option<Vec<OwnedCf>> {
                if arr_ptr.is_null()
                    || ax_ffi::CFGetTypeID(arr_ptr) != ax_ffi::CFArrayGetTypeID()
                {
                    return None;
                }
                let count = ax_ffi::CFArrayGetCount(arr_ptr);
                if count <= 0 {
                    return Some(Vec::new());
                }
                let mut out = Vec::with_capacity(count as usize);
                for idx in 0..count {
                    let child_ptr = ax_ffi::CFArrayGetValueAtIndex(arr_ptr, idx);
                    if let Some(child) = OwnedCf::from_borrowed(child_ptr) {
                        ax_set_messaging_timeout(&child, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);
                        out.push(child);
                    }
                }
                Some(out)
            };

            // Prefer non-empty AXVisibleChildren; when visible children succeed, do not
            // fail-closed on an AXChildren slot error (e.g. huge AXTable off-screen rows).
            if let Some(vis) = extract_children(p_vis) {
                if !vis.is_empty() {
                    return (role, subrole, Some(vis));
                }
            }
            if let Some(ch) = extract_children(p_ch) {
                return (role, subrole, if ch.is_empty() { None } else { Some(ch) });
            }

            // Neither array returned children — check both slots for incomplete IPC errors.
            let _ = self.inspect_multi_slot_error(p_ch);
            let _ = self.inspect_multi_slot_error(p_vis);
            (role, subrole, None)
        }
    }
}

/// Fast, leaf-pruned Accessibility scan that locates sensitive credential/password field
/// rectangles (`NORM1000`) for `display_bounds = (origin_x, origin_y, width, height)`.
///
/// Unlike [`snapshot_a11y_macos_for_display`], this scanner:
/// 1. Starts the `150ms` wall-clock deadline and applies a `50ms` per-call AX Mach IPC timeout
///    via `AXUIElementSetMessagingTimeout` BEFORE the very first AX read.
/// 2. Checks `AXFocusedUIElement` first (1 IPC call) for instant coverage of the active field.
/// 3. Collects ALL windows of the frontmost app (`AXFocusedWindow`, `AXMainWindow`, and every
///    entry of `AXWindows`, deduplicated via pointer / `CFEqual`) so floating login panels or
///    separate credential sheets are never missed, while never falling back to raw `app_elem`
///    (avoiding `AXMenuBar` explosion).
/// 4. Reads ONLY `AXRole` and `AXSubrole` per visited node (never `AXTitle`/`AXValue`/etc.),
///    prunes non-container leaf/menu/chrome roles via [`should_prune_secure_scan_role`],
///    prefers non-empty `AXVisibleChildren` (falling back to `AXChildren`), and bounds
///    traversal to `8192` visited nodes and the `150ms` safety deadline.
#[cfg(target_os = "macos")]
pub fn scan_secure_rects_macos_for_display(
    pid: Option<i32>,
    display_bounds: (f64, f64, f64, f64),
) -> SecureRectScanResult {
    use std::time::{Duration, Instant};

    use crate::driver::PermissionState;
    use crate::macos::permissions::check_accessibility_permission;

    if check_accessibility_permission() != PermissionState::Granted {
        return SecureRectScanResult::default();
    }

    let resolved_pid = pid
        .and_then(|p| (p > 0).then_some(p as u32))
        .or_else(|| frontmost_app_macos().pid);
    let Some(resolved_pid) = resolved_pid else {
        return SecureRectScanResult::default();
    };

    let Some(app_elem) = ax_create_application(resolved_pid as libc::pid_t) else {
        return SecureRectScanResult::default();
    };
    ax_set_messaging_timeout(&app_elem, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);

    let is_self_pid = resolved_pid == std::process::id();
    let deadline = Instant::now() + Duration::from_millis(SECURE_RECT_SCAN_DEADLINE_MS);
    let source = MacAxSecureScanSource::new(app_elem, is_self_pid);
    let first = scan_secure_rects_bfs(
        &source,
        display_bounds,
        MAX_SECURE_RECT_SCAN_NODES,
        || Instant::now() >= deadline,
    );
    // If a live DOM mutation / transient AX IPC error caused a fast read failure while
    // plenty of deadline budget remains, retry once cleanly on a fresh scan before
    // failing closed.
    if first.truncated
        && source.had_read_failure()
        && deadline.saturating_duration_since(Instant::now()) >= Duration::from_millis(250)
    {
        std::thread::sleep(Duration::from_millis(15));
        if let Some(retry_app) = ax_create_application(resolved_pid as libc::pid_t) {
            ax_set_messaging_timeout(&retry_app, SECURE_RECT_SCAN_AX_TIMEOUT_SECS);
            let retry_source = MacAxSecureScanSource::new(retry_app, is_self_pid);
            let retry = scan_secure_rects_bfs(
                &retry_source,
                display_bounds,
                MAX_SECURE_RECT_SCAN_NODES,
                || Instant::now() >= deadline,
            );
            if !retry.truncated {
                return retry;
            }
        }
    }
    first
}

#[cfg(not(target_os = "macos"))]
pub fn scan_secure_rects_macos_for_display(
    _pid: Option<i32>,
    _display_bounds: (f64, f64, f64, f64),
) -> SecureRectScanResult {
    SecureRectScanResult::default()
}

/// Capture a bounded BFS snapshot of the frontmost macOS application's Accessibility tree
/// relative to primary display origin `(0, 0)`.
pub fn snapshot_a11y_macos(
    max_nodes: usize,
    display_width: f64,
    display_height: f64,
) -> A11ySnapshot {
    snapshot_a11y_macos_for_display(None, max_nodes, 0.0, 0.0, display_width, display_height)
}

// ---------------------------------------------------------------------------
// macOS-only AppKit / CoreGraphics / ApplicationServices FFI helpers
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
fn ensure_appkit_loaded() -> bool {
    use std::sync::OnceLock;
    static LOADED: OnceLock<bool> = OnceLock::new();
    *LOADED.get_or_init(|| {
        let path = c"/System/Library/Frameworks/AppKit.framework/AppKit";
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_GLOBAL) };
        !handle.is_null()
    })
}

#[cfg(target_os = "macos")]
fn app_info_for_pid_macos(pid: u32) -> Option<(String, String)> {
    use objc2::rc::Retained;
    use objc2::runtime::{AnyClass, AnyObject};
    use objc2_foundation::NSString;

    if !ensure_appkit_loaded() {
        return None;
    }
    let cls = AnyClass::get(c"NSRunningApplication")?;
    let app: Option<Retained<AnyObject>> = unsafe {
        objc2::msg_send![cls, runningApplicationWithProcessIdentifier: pid as libc::pid_t]
    };
    let app = app?;
    let name: Option<Retained<NSString>> = unsafe { objc2::msg_send![&*app, localizedName] };
    let bid: Option<Retained<NSString>> = unsafe { objc2::msg_send![&*app, bundleIdentifier] };
    Some((
        name.map(|s| s.to_string()).unwrap_or_default(),
        bid.map(|s| s.to_string()).unwrap_or_default(),
    ))
}

#[cfg(target_os = "macos")]
fn bundle_id_for_pid_macos(pid: u32) -> Option<String> {
    let (_, bid) = app_info_for_pid_macos(pid)?;
    (!bid.is_empty()).then_some(bid)
}

/// Locate the logical center `(cx, cy)` of the topmost normal-layer on-screen macOS window
/// owned by `target_pid` (fast `< 1 ms` `CGWindowListCopyWindowInfo` query, fail-open to `None`).
#[cfg(target_os = "macos")]
pub fn window_center_for_pid_macos(target_pid: u32) -> Option<(f64, f64)> {
    use objc2_core_graphics::{
        kCGNullWindowID, kCGWindowBounds, kCGWindowLayer, kCGWindowOwnerPID,
        CGWindowListCopyWindowInfo, CGWindowListOption,
    };
    use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};

    if target_pid == 0 {
        return None;
    }

    let cf_list = CGWindowListCopyWindowInfo(
        CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    )?;
    let ns_list: &NSArray = unsafe { &*(std::ptr::from_ref(&*cf_list).cast::<NSArray>()) };
    let layer_key: &NSString = unsafe { &*(kCGWindowLayer as *const _ as *const NSString) };
    let bounds_key: &NSString = unsafe { &*(kCGWindowBounds as *const _ as *const NSString) };
    let pid_key: &NSString = unsafe { &*(kCGWindowOwnerPID as *const _ as *const NSString) };

    let key_x = NSString::from_str("X");
    let key_y = NSString::from_str("Y");
    let key_w = NSString::from_str("Width");
    let key_h = NSString::from_str("Height");

    let count = ns_list.count();
    for idx in 0..count {
        let obj = ns_list.objectAtIndex(idx);
        let Some(dict) = obj.downcast_ref::<NSDictionary>() else {
            continue;
        };
        let layer = dict
            .objectForKey(layer_key)
            .and_then(|v| v.downcast::<NSNumber>().ok())
            .map(|n| n.longLongValue())
            .unwrap_or(-1);
        if layer != 0 {
            continue;
        }
        let owner_pid = dict
            .objectForKey(pid_key)
            .and_then(|v| v.downcast::<NSNumber>().ok())
            .and_then(|n| u32::try_from(n.longLongValue()).ok());
        if owner_pid != Some(target_pid) {
            continue;
        }
        let Some(bounds_obj) = dict.objectForKey(bounds_key) else {
            continue;
        };
        let Ok(bounds) = bounds_obj.downcast::<NSDictionary>() else {
            continue;
        };
        let (Some(bx), Some(by), Some(bw), Some(bh)) = (
            dict_number_f64(&bounds, &key_x),
            dict_number_f64(&bounds, &key_y),
            dict_number_f64(&bounds, &key_w),
            dict_number_f64(&bounds, &key_h),
        ) else {
            continue;
        };
        if bw >= 32.0 && bh >= 32.0 && bx.is_finite() && by.is_finite() {
            return Some((bx + bw * 0.5, by + bh * 0.5));
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
pub fn window_center_for_pid_macos(_target_pid: u32) -> Option<(f64, f64)> {
    None
}

/// Return the logical center `(cx, cy)` of the frontmost non-PraisonAI application's topmost
/// normal-layer window on macOS (fail-open to `None` if PraisonAI itself is frontmost or no
/// normal window is found).
#[cfg(target_os = "macos")]
pub fn focused_window_center_macos() -> Option<(f64, f64)> {
    let frontmost = frontmost_app_macos();
    let pid = frontmost.pid?;
    if pid == std::process::id() {
        return None;
    }
    window_center_for_pid_macos(pid)
}

#[cfg(not(target_os = "macos"))]
pub fn focused_window_center_macos() -> Option<(f64, f64)> {
    None
}

#[cfg(target_os = "macos")]
fn topmost_window_title_for_pid_macos(target_pid: u32) -> Option<String> {
    use objc2_core_graphics::{
        kCGNullWindowID, kCGWindowLayer, kCGWindowName, kCGWindowOwnerPID,
        CGWindowListCopyWindowInfo, CGWindowListOption,
    };
    use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};

    let cf_list = CGWindowListCopyWindowInfo(
        CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    )?;
    let ns_list: &NSArray = unsafe { &*(std::ptr::from_ref(&*cf_list).cast::<NSArray>()) };
    let layer_key: &NSString = unsafe { &*(kCGWindowLayer as *const _ as *const NSString) };
    let pid_key: &NSString = unsafe { &*(kCGWindowOwnerPID as *const _ as *const NSString) };
    let name_key: &NSString = unsafe { &*(kCGWindowName as *const _ as *const NSString) };

    let count = ns_list.count();
    for idx in 0..count {
        let obj = ns_list.objectAtIndex(idx);
        let Some(dict) = obj.downcast_ref::<NSDictionary>() else {
            continue;
        };
        let layer = dict
            .objectForKey(layer_key)
            .and_then(|v| v.downcast::<NSNumber>().ok())
            .map(|n| n.longLongValue())
            .unwrap_or(-1);
        if layer != 0 {
            continue;
        }
        let owner_pid = dict
            .objectForKey(pid_key)
            .and_then(|v| v.downcast::<NSNumber>().ok())
            .and_then(|n| u32::try_from(n.longLongValue()).ok());
        if owner_pid != Some(target_pid) {
            continue;
        }
        if let Some(title) = dict
            .objectForKey(name_key)
            .and_then(|v| v.downcast::<NSString>().ok())
            .map(|s| s.to_string())
        {
            if !title.is_empty() {
                return Some(title);
            }
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn dict_number_f64(
    dict: &objc2_foundation::NSDictionary,
    key: &objc2_foundation::NSString,
) -> Option<f64> {
    dict.objectForKey(key)
        .and_then(|v| v.downcast::<objc2_foundation::NSNumber>().ok())
        .map(|n| n.doubleValue())
}

#[cfg(target_os = "macos")]
mod ax_ffi {
    use std::ffi::c_void;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        pub fn AXUIElementCreateApplication(pid: libc::pid_t) -> *mut c_void;
        pub fn AXUIElementGetTypeID() -> usize;
        pub fn AXUIElementSetMessagingTimeout(
            element: *const c_void,
            timeout_in_seconds: f32,
        ) -> i32;
        pub fn AXUIElementCopyAttributeValue(
            element: *const c_void,
            attribute: *const c_void,
            value: *mut *mut c_void,
        ) -> i32;
        pub fn AXUIElementCopyMultipleAttributeValues(
            element: *const c_void,
            attributes: *const c_void,
            options: u32,
            values: *mut *mut c_void,
        ) -> i32;
        pub fn AXUIElementSetAttributeValue(
            element: *const c_void,
            attribute: *const c_void,
            value: *const c_void,
        ) -> i32;
        pub fn AXValueGetTypeID() -> usize;
        pub fn AXValueGetValue(
            value: *const c_void,
            value_type: u32,
            value_ptr: *mut c_void,
        ) -> bool;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        pub static kCFBooleanTrue: *const c_void;
        pub static kCFTypeArrayCallBacks: c_void;
        pub fn CFRetain(cf: *const c_void) -> *const c_void;
        pub fn CFRelease(cf: *const c_void);
        pub fn CFEqual(cf1: *const c_void, cf2: *const c_void) -> u8;
        pub fn CFGetTypeID(cf: *const c_void) -> usize;
        pub fn CFStringGetTypeID() -> usize;
        pub fn CFArrayGetTypeID() -> usize;
        pub fn CFBooleanGetTypeID() -> usize;
        pub fn CFNumberGetTypeID() -> usize;
        pub fn CFArrayCreate(
            allocator: *const c_void,
            values: *const *const c_void,
            num_values: isize,
            callbacks: *const c_void,
        ) -> *mut c_void;
        pub fn CFArrayGetCount(array: *const c_void) -> isize;
        pub fn CFArrayGetValueAtIndex(array: *const c_void, idx: isize) -> *const c_void;
        pub fn CFBooleanGetValue(boolean: *const c_void) -> bool;
        pub fn CFNumberGetValue(
            number: *const c_void,
            the_type: isize,
            value_ptr: *mut c_void,
        ) -> bool;
    }

    pub const AX_ERROR_SUCCESS: i32 = 0;
    pub const AX_ERROR_FAILURE: i32 = -25200;
    pub const AX_ERROR_CANNOT_COMPLETE: i32 = -25204;
    pub const AX_VALUE_TYPE_CGPOINT: u32 = 1;
    pub const AX_VALUE_TYPE_CGSIZE: u32 = 2;
    pub const AX_VALUE_TYPE_AX_ERROR: u32 = 5;
    pub const CF_NUMBER_FLOAT64_TYPE: isize = 6;
}

#[cfg(target_os = "macos")]
struct OwnedCf(std::ptr::NonNull<std::ffi::c_void>);

#[cfg(target_os = "macos")]
impl OwnedCf {
    unsafe fn from_owned(ptr: *mut std::ffi::c_void) -> Option<Self> {
        std::ptr::NonNull::new(ptr).map(Self)
    }

    unsafe fn from_borrowed(ptr: *const std::ffi::c_void) -> Option<Self> {
        if ptr.is_null() {
            return None;
        }
        let retained = ax_ffi::CFRetain(ptr) as *mut std::ffi::c_void;
        std::ptr::NonNull::new(retained).map(Self)
    }

    fn as_ptr(&self) -> *const std::ffi::c_void {
        self.0.as_ptr() as *const std::ffi::c_void
    }
}

#[cfg(target_os = "macos")]
impl Drop for OwnedCf {
    fn drop(&mut self) {
        unsafe {
            ax_ffi::CFRelease(self.0.as_ptr() as *const std::ffi::c_void);
        }
    }
}

#[cfg(target_os = "macos")]
fn ax_create_application(pid: libc::pid_t) -> Option<OwnedCf> {
    unsafe { OwnedCf::from_owned(ax_ffi::AXUIElementCreateApplication(pid)) }
}

#[cfg(target_os = "macos")]
fn ax_set_messaging_timeout(element: &OwnedCf, timeout_secs: f32) {
    unsafe {
        if ax_ffi::CFGetTypeID(element.as_ptr()) == ax_ffi::AXUIElementGetTypeID() {
            let _ = ax_ffi::AXUIElementSetMessagingTimeout(element.as_ptr(), timeout_secs);
        }
    }
}

#[cfg(target_os = "macos")]
fn ax_enable_manual_accessibility(app_elem: &OwnedCf) {
    let attr = objc2_foundation::NSString::from_str("AXManualAccessibility");
    let attr_ptr = std::ptr::from_ref(&*attr).cast::<std::ffi::c_void>();
    unsafe {
        let _ = ax_ffi::AXUIElementSetAttributeValue(
            app_elem.as_ptr(),
            attr_ptr,
            ax_ffi::kCFBooleanTrue,
        );
    }
}

#[cfg(target_os = "macos")]
fn cf_equal(a: &OwnedCf, b: &OwnedCf) -> bool {
    a.as_ptr() == b.as_ptr() || unsafe { ax_ffi::CFEqual(a.as_ptr(), b.as_ptr()) != 0 }
}

#[cfg(target_os = "macos")]
fn is_incomplete_ax_error(err: i32) -> bool {
    // kAXErrorCannotComplete (-25204, returned on AXUIElementSetMessagingTimeout expiry
    // or IPC disconnect) and kAXErrorFailure (-25200) indicate an incomplete read,
    // unlike normal absent-attribute errors (kAXErrorAttributeUnsupported -25205,
    // kAXErrorNoValue -25212, kAXErrorInvalidUIElement -25202).
    err == ax_ffi::AX_ERROR_CANNOT_COMPLETE || err == ax_ffi::AX_ERROR_FAILURE
}

#[cfg(target_os = "macos")]
fn ax_copy_attribute_checked(element: &OwnedCf, attr_name: &str) -> Result<Option<OwnedCf>, i32> {
    let attr = objc2_foundation::NSString::from_str(attr_name);
    let attr_ptr = std::ptr::from_ref(&*attr).cast::<std::ffi::c_void>();
    let mut out: *mut std::ffi::c_void = std::ptr::null_mut();
    let err = unsafe { ax_ffi::AXUIElementCopyAttributeValue(element.as_ptr(), attr_ptr, &mut out) };
    if err == ax_ffi::AX_ERROR_SUCCESS {
        return Ok(unsafe { OwnedCf::from_owned(out) });
    }
    if is_incomplete_ax_error(err) {
        return Err(err);
    }
    Ok(None)
}

#[cfg(target_os = "macos")]
fn ax_copy_attribute(element: &OwnedCf, attr_name: &str) -> Option<OwnedCf> {
    ax_copy_attribute_checked(element, attr_name).ok().flatten()
}

#[cfg(target_os = "macos")]
fn ax_copy_string(element: &OwnedCf, attr_name: &str) -> Option<String> {
    let val = ax_copy_attribute(element, attr_name)?;
    unsafe {
        if ax_ffi::CFGetTypeID(val.as_ptr()) != ax_ffi::CFStringGetTypeID() {
            return None;
        }
        // Safety: CFString is toll-free bridged to NSString.
        let ns_str: &objc2_foundation::NSString =
            &*(val.as_ptr().cast::<objc2_foundation::NSString>());
        Some(ns_str.to_string())
    }
}

#[cfg(target_os = "macos")]
fn ax_copy_value_as_string(element: &OwnedCf, attr_name: &str) -> Option<String> {
    let val = ax_copy_attribute(element, attr_name)?;
    unsafe {
        let type_id = ax_ffi::CFGetTypeID(val.as_ptr());
        if type_id == ax_ffi::CFStringGetTypeID() {
            let ns_str: &objc2_foundation::NSString =
                &*(val.as_ptr().cast::<objc2_foundation::NSString>());
            return Some(ns_str.to_string());
        }
        if type_id == ax_ffi::CFBooleanGetTypeID() {
            let b = ax_ffi::CFBooleanGetValue(val.as_ptr());
            return Some(if b { "true" } else { "false" }.to_string());
        }
        if type_id == ax_ffi::CFNumberGetTypeID() {
            let mut num: f64 = 0.0;
            if ax_ffi::CFNumberGetValue(
                val.as_ptr(),
                ax_ffi::CF_NUMBER_FLOAT64_TYPE,
                (&mut num as *mut f64).cast::<std::ffi::c_void>(),
            ) {
                return Some(format!("{num}"));
            }
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn ax_copy_bool(element: &OwnedCf, attr_name: &str) -> Option<bool> {
    let val = ax_copy_attribute(element, attr_name)?;
    unsafe {
        if ax_ffi::CFGetTypeID(val.as_ptr()) != ax_ffi::CFBooleanGetTypeID() {
            return None;
        }
        Some(ax_ffi::CFBooleanGetValue(val.as_ptr()))
    }
}

#[cfg(target_os = "macos")]
fn ax_copy_cgpoint(element: &OwnedCf, attr_name: &str) -> Option<(f64, f64)> {
    #[repr(C)]
    struct RawPoint {
        x: f64,
        y: f64,
    }
    let val = ax_copy_attribute(element, attr_name)?;
    unsafe {
        if ax_ffi::CFGetTypeID(val.as_ptr()) != ax_ffi::AXValueGetTypeID() {
            return None;
        }
        let mut pt = RawPoint { x: 0.0, y: 0.0 };
        if ax_ffi::AXValueGetValue(
            val.as_ptr(),
            ax_ffi::AX_VALUE_TYPE_CGPOINT,
            (&mut pt as *mut RawPoint).cast::<std::ffi::c_void>(),
        ) {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }
}

#[cfg(target_os = "macos")]
fn ax_copy_cgsize(element: &OwnedCf, attr_name: &str) -> Option<(f64, f64)> {
    #[repr(C)]
    struct RawSize {
        width: f64,
        height: f64,
    }
    let val = ax_copy_attribute(element, attr_name)?;
    unsafe {
        if ax_ffi::CFGetTypeID(val.as_ptr()) != ax_ffi::AXValueGetTypeID() {
            return None;
        }
        let mut sz = RawSize {
            width: 0.0,
            height: 0.0,
        };
        if ax_ffi::AXValueGetValue(
            val.as_ptr(),
            ax_ffi::AX_VALUE_TYPE_CGSIZE,
            (&mut sz as *mut RawSize).cast::<std::ffi::c_void>(),
        ) {
            Some((sz.width, sz.height))
        } else {
            None
        }
    }
}

#[cfg(target_os = "macos")]
fn ax_copy_element_array(element: &OwnedCf, attr_name: &str) -> Option<Vec<OwnedCf>> {
    let val = ax_copy_attribute(element, attr_name)?;
    unsafe {
        if ax_ffi::CFGetTypeID(val.as_ptr()) != ax_ffi::CFArrayGetTypeID() {
            return None;
        }
        let count = ax_ffi::CFArrayGetCount(val.as_ptr());
        if count <= 0 {
            return Some(Vec::new());
        }
        let mut out = Vec::with_capacity(count as usize);
        for idx in 0..count {
            let child_ptr = ax_ffi::CFArrayGetValueAtIndex(val.as_ptr(), idx);
            if let Some(child) = OwnedCf::from_borrowed(child_ptr) {
                out.push(child);
            }
        }
        Some(out)
    }
}

#[cfg(target_os = "macos")]
fn ax_copy_children(element: &OwnedCf) -> Option<Vec<OwnedCf>> {
    ax_copy_element_array(element, "AXChildren")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_secure_text_field_and_emits_normalized_rect() {
        let mut node = A11yNodeInfo {
            node_id: "ax-1".to_string(),
            role: "AXSecureTextField".to_string(),
            title: "Password".to_string(),
            value: "hunter2".to_string(),
            x: 150.0,
            y: 200.0,
            width: 300.0,
            height: 40.0,
            enabled: true,
            focused: true,
            secure: false,
        };

        let rect = redact_node_and_extract_secure_rect(&mut node, None, 1500.0, 1000.0)
            .expect("secure text field emits NormalizedRect");
        assert!(node.secure);
        assert!(node.value.is_empty());
        assert!((rect.x - 100.0).abs() < 1e-6);
        assert!((rect.y - 200.0).abs() < 1e-6);
        assert!((rect.width - 200.0).abs() < 1e-6);
        assert!((rect.height - 40.0).abs() < 1e-6);

        let (px, py, pw, ph) = rect.to_pixel_bounds(3000, 2000);
        assert_eq!((px, py, pw, ph), (300, 400, 600, 80));
    }

    #[test]
    fn leaves_normal_text_field_unredacted() {
        let mut node = A11yNodeInfo {
            node_id: "ax-2".to_string(),
            role: "AXTextField".to_string(),
            title: "Search".to_string(),
            value: "hello".to_string(),
            x: 10.0,
            y: 10.0,
            width: 100.0,
            height: 24.0,
            enabled: true,
            focused: false,
            secure: false,
        };
        let rect = redact_node_and_extract_secure_rect(&mut node, Some("AXSearchField"), 1000.0, 1000.0);
        assert!(rect.is_none());
        assert!(!node.secure);
        assert_eq!(node.value, "hello");
    }

    #[test]
    fn redacts_secure_text_field_on_secondary_display_with_origin_offset() {
        let mut node = A11yNodeInfo {
            node_id: "ax-3".to_string(),
            role: "AXSecureTextField".to_string(),
            title: "Vault Password".to_string(),
            value: "top-secret".to_string(),
            // Secondary monitor starts at (1512, -98) with size 1920x1080; local pos = (480, 540).
            x: 1512.0 + 480.0,
            y: -98.0 + 540.0,
            width: 384.0,
            height: 54.0,
            enabled: true,
            focused: true,
            secure: false,
        };

        let rect = redact_node_and_extract_secure_rect_with_origin(
            &mut node,
            None,
            1512.0,
            -98.0,
            1920.0,
            1080.0,
        )
        .expect("secondary display secure field must emit offset-adjusted NormalizedRect");
        assert!(node.secure);
        assert!(node.value.is_empty());
        assert!((rect.x - 250.0).abs() < 1e-6);
        assert!((rect.y - 500.0).abs() < 1e-6);
        assert!((rect.width - 200.0).abs() < 1e-6);
        assert!((rect.height - 50.0).abs() < 1e-6);
    }

    #[test]
    fn should_prune_secure_scan_role_prunes_leaves_and_menus_never_containers_or_inputs() {
        let pruned_roles = [
            "AXStaticText",
            "AXMenuBar",
            "AXMenu",
            "AXMenuItem",
            "AXMenuBarItem",
            "AXScrollBar",
            "AXSplitter",
            "AXListMarker",
            "AXProgressIndicator",
            "AXValueIndicator",
            "AXIncrementor",
            "AXRuler",
            "AXRulerMarker",
            "AXColorWell",
            "AXBusyIndicator",
            "AXRelevanceIndicator",
            "AXLevelIndicator",
            "AXValueDescription",
            "AXColumn",
            "AXRowHeader",
        ];
        for role in pruned_roles {
            assert!(
                should_prune_secure_scan_role(role),
                "expected leaf/menu role `{role}` to be pruned"
            );
        }

        let never_pruned_roles = [
            "AXSecureTextField",
            "AXTextField",
            "AXWebArea",
            "AXGroup",
            "AXLink",
            "AXButton",
            "AXHeading",
            "AXImage",
            "AXCheckBox",
            "AXRadioButton",
            "AXSlider",
            "AXScrollArea",
            "AXWindow",
            "AXSheet",
            "AXPopover",
            "AXDialog",
            "AXSplitGroup",
            "AXTabGroup",
            "AXToolbar",
            "AXOutline",
            "AXTable",
            "AXRow",
            "AXCell",
            "",
        ];
        for role in never_pruned_roles {
            assert!(
                !should_prune_secure_scan_role(role),
                "expected container/input role `{role}` to NEVER be pruned"
            );
        }
    }

    #[derive(Clone)]
    struct FakeAxNode {
        role: &'static str,
        subrole: Option<&'static str>,
        bounds: Option<(f64, f64, f64, f64)>,
        visible_children: Option<Vec<usize>>,
        children: Option<Vec<usize>>,
    }

    impl FakeAxNode {
        fn container(role: &'static str, children: Vec<usize>) -> Self {
            Self {
                role,
                subrole: None,
                bounds: None,
                visible_children: None,
                children: Some(children),
            }
        }

        fn secure(bounds: (f64, f64, f64, f64)) -> Self {
            Self {
                role: "AXSecureTextField",
                subrole: None,
                bounds: Some(bounds),
                visible_children: None,
                children: None,
            }
        }
    }

    struct FakeAxTree {
        nodes: Vec<FakeAxNode>,
        focused_element: Option<usize>,
        focused_window: Option<usize>,
        main_window: Option<usize>,
        all_windows: Option<Vec<usize>>,
        role_reads: std::cell::RefCell<Vec<usize>>,
        ax_calls: std::cell::Cell<usize>,
        read_failed: std::cell::Cell<bool>,
    }

    impl FakeAxTree {
        fn new(nodes: Vec<FakeAxNode>) -> Self {
            Self {
                nodes,
                focused_element: None,
                focused_window: None,
                main_window: None,
                all_windows: None,
                role_reads: std::cell::RefCell::new(Vec::new()),
                ax_calls: std::cell::Cell::new(0),
                read_failed: std::cell::Cell::new(false),
            }
        }

        fn bump_call(&self) {
            self.ax_calls.set(self.ax_calls.get() + 1);
        }
    }

    impl SecureScanSource for FakeAxTree {
        type Node = usize;

        fn nodes_equal(&self, a: &Self::Node, b: &Self::Node) -> bool {
            a == b
        }

        fn focused_element(&self) -> Option<Self::Node> {
            self.bump_call();
            self.focused_element
        }

        fn focused_window(&self) -> Option<Self::Node> {
            self.bump_call();
            self.focused_window
        }

        fn main_window(&self) -> Option<Self::Node> {
            self.bump_call();
            self.main_window
        }

        fn all_windows(&self) -> Option<Vec<Self::Node>> {
            self.bump_call();
            self.all_windows.clone()
        }

        fn role(&self, node: &Self::Node) -> String {
            self.bump_call();
            self.role_reads.borrow_mut().push(*node);
            self.nodes[*node].role.to_string()
        }

        fn subrole(&self, node: &Self::Node) -> Option<String> {
            self.bump_call();
            self.nodes[*node].subrole.map(str::to_string)
        }

        fn logical_bounds(&self, node: &Self::Node) -> Option<(f64, f64, f64, f64)> {
            self.bump_call();
            self.nodes[*node].bounds
        }

        fn visible_children(&self, node: &Self::Node) -> Option<Vec<Self::Node>> {
            self.bump_call();
            self.nodes[*node].visible_children.clone()
        }

        fn children(&self, node: &Self::Node) -> Option<Vec<Self::Node>> {
            self.bump_call();
            self.nodes[*node].children.clone()
        }

        fn had_read_failure(&self) -> bool {
            self.read_failed.get()
        }
    }

    #[test]
    fn scan_secure_rects_bfs_detects_nested_fields_inside_web_and_container_roles() {
        // 0: AXWindow -> [1: AXWebArea]
        // 1: AXWebArea (empty AXVisibleChildren -> must fall back to AXChildren!) -> [2: AXGroup, 6: AXHeading]
        // 2: AXGroup -> [3: AXLink]
        // 3: AXLink -> [4: AXButton]
        // 4: AXButton -> [5: AXSecureTextField]
        // 6: AXHeading -> [7: AXImage]
        // 7: AXImage -> [8: AXTextField(subrole=AXSecureTextField)]
        let mut web_area = FakeAxNode::container("AXWebArea", vec![2, 6]);
        web_area.visible_children = Some(Vec::new());

        let mut subrole_secure = FakeAxNode::secure((600.0, 200.0, 200.0, 50.0));
        subrole_secure.role = "AXTextField";
        subrole_secure.subrole = Some("AXSecureTextField");

        let mut tree = FakeAxTree::new(vec![
            FakeAxNode::container("AXWindow", vec![1]),
            web_area,
            FakeAxNode::container("AXGroup", vec![3]),
            FakeAxNode::container("AXLink", vec![4]),
            FakeAxNode::container("AXButton", vec![5]),
            FakeAxNode::secure((200.0, 150.0, 400.0, 50.0)),
            FakeAxNode::container("AXHeading", vec![7]),
            FakeAxNode::container("AXImage", vec![8]),
            subrole_secure,
        ]);
        tree.focused_window = Some(0);
        tree.all_windows = Some(vec![0]);

        // Display origin (100, 50), size (1000, 500).
        let res = scan_secure_rects_bfs(&tree, (100.0, 50.0, 1000.0, 500.0), 64, || false);
        assert!(!res.truncated);
        assert_eq!(res.secure_rects.len(), 2);

        // BFS visits depth-4 Node 8 (AXHeading -> AXImage -> AXTextField/AXSecureTextField) first:
        // local (500, 150, 200, 50) on (1000, 500) -> NORM1000 (500, 300, 200, 100).
        assert!((res.secure_rects[0].x - 500.0).abs() < 1e-6);
        assert!((res.secure_rects[0].y - 300.0).abs() < 1e-6);
        assert!((res.secure_rects[0].width - 200.0).abs() < 1e-6);
        assert!((res.secure_rects[0].height - 100.0).abs() < 1e-6);

        // Then depth-5 Node 5 (AXGroup -> AXLink -> AXButton -> AXSecureTextField):
        // local (100, 100, 400, 50) on (1000, 500) -> NORM1000 (100, 200, 400, 100).
        assert!((res.secure_rects[1].x - 100.0).abs() < 1e-6);
        assert!((res.secure_rects[1].y - 200.0).abs() < 1e-6);
        assert!((res.secure_rects[1].width - 400.0).abs() < 1e-6);
        assert!((res.secure_rects[1].height - 100.0).abs() < 1e-6);
    }

    #[test]
    fn scan_secure_rects_bfs_detects_secure_field_in_non_focused_second_window() {
        // Window 0 is focused + main + also in AXWindows (must be deduplicated and walked once).
        // Window 2 is a separate floating login panel / sheet only present in AXWindows.
        let mut tree = FakeAxTree::new(vec![
            FakeAxNode::container("AXWindow", vec![1]),
            FakeAxNode::container("AXStaticText", vec![]),
            FakeAxNode::container("AXWindow", vec![3]),
            FakeAxNode::container("AXGroup", vec![4]),
            FakeAxNode::secure((150.0, 200.0, 300.0, 40.0)),
        ]);
        tree.focused_window = Some(0);
        tree.main_window = Some(0);
        tree.all_windows = Some(vec![0, 2]);

        let res = scan_secure_rects_bfs(&tree, (0.0, 0.0, 1500.0, 1000.0), 64, || false);
        assert!(!res.truncated);
        assert_eq!(res.secure_rects.len(), 1);
        assert!((res.secure_rects[0].x - 100.0).abs() < 1e-6);
        assert!((res.secure_rects[0].y - 200.0).abs() < 1e-6);
        assert!((res.secure_rects[0].width - 200.0).abs() < 1e-6);
        assert!((res.secure_rects[0].height - 40.0).abs() < 1e-6);

        // Verify Window 0 was only visited once despite appearing in focused, main, and AXWindows.
        let win0_visits = tree.role_reads.borrow().iter().filter(|&&id| id == 0).count();
        assert_eq!(win0_visits, 1, "focused/main window must be deduplicated");
    }

    #[test]
    fn scan_secure_rects_bfs_returns_truncated_when_node_cap_exceeded() {
        // Chain of 8 containers: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 (secure at the end).
        let mut nodes = Vec::new();
        for i in 0..7 {
            nodes.push(FakeAxNode::container("AXGroup", vec![i + 1]));
        }
        nodes.push(FakeAxNode::secure((10.0, 10.0, 100.0, 20.0)));

        let mut tree = FakeAxTree::new(nodes);
        tree.focused_window = Some(0);

        let res = scan_secure_rects_bfs(&tree, (0.0, 0.0, 1000.0, 1000.0), 4, || false);
        assert!(
            res.truncated,
            "exceeding max_nodes must fail closed with truncated = true"
        );
        assert!(res.secure_rects.is_empty());
    }

    #[test]
    fn scan_secure_rects_bfs_returns_truncated_when_deadline_exceeded() {
        let mut tree = FakeAxTree::new(vec![
            FakeAxNode::container("AXWindow", vec![1]),
            FakeAxNode::container("AXGroup", vec![2]),
            FakeAxNode::container("AXGroup", vec![3]),
            FakeAxNode::secure((10.0, 10.0, 100.0, 20.0)),
        ]);
        tree.focused_window = Some(0);
        tree.all_windows = Some(vec![0]);

        // Case 1: deadline already expired BEFORE the very first AX read -> 0 AX calls, fail-closed.
        let res_pre = scan_secure_rects_bfs(&tree, (0.0, 0.0, 1000.0, 1000.0), 64, || true);
        assert!(res_pre.truncated);
        assert_eq!(
            tree.ax_calls.get(),
            0,
            "deadline check must run before the very first AX IPC call"
        );

        // Case 2: deadline expires mid-BFS after root collection and first node.
        let mut checks = 0usize;
        let res_mid = scan_secure_rects_bfs(&tree, (0.0, 0.0, 1000.0, 1000.0), 64, || {
            checks += 1;
            // 5 pre-BFS checks (before focused_elem, focused_win, main_win, all_wins, after all_wins)
            // + 2 checks during first node -> expire on next BFS iteration.
            checks >= 8
        });
        assert!(
            res_mid.truncated,
            "expiring deadline mid-BFS must fail closed with truncated = true"
        );
        assert!(res_mid.secure_rects.is_empty());
    }

    #[test]
    fn scan_secure_rects_bfs_fails_closed_on_ax_timeout_or_missing_secure_bounds() {
        // Case 1: an AX IPC timeout (kAXErrorCannotComplete) occurred before the 150ms deadline.
        let mut timeout_tree = FakeAxTree::new(vec![
            FakeAxNode::container("AXWindow", vec![1]),
            FakeAxNode::container("AXGroup", vec![]),
        ]);
        timeout_tree.focused_window = Some(0);
        timeout_tree.all_windows = Some(vec![0]);
        timeout_tree.read_failed.set(true);

        let res_timeout =
            scan_secure_rects_bfs(&timeout_tree, (0.0, 0.0, 1000.0, 1000.0), 64, || false);
        assert!(
            res_timeout.truncated,
            "an AX timeout/failure must fail closed with truncated = true even before deadline"
        );

        // Case 2: a detected secure field whose logical bounds could not be read must fail closed.
        let mut missing_bounds = FakeAxNode::secure((0.0, 0.0, 0.0, 0.0));
        missing_bounds.bounds = None;
        let mut bounds_tree = FakeAxTree::new(vec![
            FakeAxNode::container("AXWindow", vec![1]),
            missing_bounds,
        ]);
        bounds_tree.focused_window = Some(0);
        bounds_tree.all_windows = Some(vec![0]);

        let res_bounds =
            scan_secure_rects_bfs(&bounds_tree, (0.0, 0.0, 1000.0, 1000.0), 64, || false);
        assert!(
            res_bounds.truncated,
            "a detected secure field with missing bounds must fail closed with truncated = true"
        );
    }

    #[test]
    fn macos_queries_never_panic_on_host_or_headless_ci() {
        let _front = frontmost_app_macos();
        let _win = window_at_macos(100.0, 100.0);
        let snap = snapshot_a11y_macos(16, 1440.0, 900.0);
        assert!(snap.nodes.len() <= 16);
        let snap_pid = snapshot_a11y_macos_for_display(
            Some(std::process::id()),
            8,
            1512.0,
            -98.0,
            1920.0,
            1080.0,
        );
        assert!(snap_pid.nodes.len() <= 8);
        let _scan = scan_secure_rects_macos_for_display(
            Some(std::process::id() as i32),
            (0.0, 0.0, 1440.0, 900.0),
        );
    }

    #[test]
    fn should_skip_emitted_structural_node_prunes_unnamed_containers_only() {
        for role in [
            "AXGroup",
            "AXSplitGroup",
            "AXScrollArea",
            "AXLayoutArea",
            "AXUnknown",
            "AXToolbar",
        ] {
            assert!(
                should_skip_emitted_structural_node(role, "", "", false, false),
                "unnamed unfocused structural role `{role}` should be skipped"
            );
            assert!(
                should_skip_emitted_structural_node(role, "   ", "\t", false, false),
                "whitespace-only structural role `{role}` should be skipped"
            );
            assert!(
                !should_skip_emitted_structural_node(role, "Sidebar", "", false, false),
                "labeled structural role `{role}` should be kept"
            );
            assert!(
                !should_skip_emitted_structural_node(role, "", "val", false, false),
                "valued structural role `{role}` should be kept"
            );
            assert!(
                !should_skip_emitted_structural_node(role, "", "", true, false),
                "focused structural role `{role}` should be kept"
            );
            assert!(
                !should_skip_emitted_structural_node(role, "", "", false, true),
                "secure structural role `{role}` should never be skipped"
            );
        }

        for interactive in [
            "AXButton",
            "AXTextField",
            "AXSecureTextField",
            "AXLink",
            "AXCheckBox",
            "AXMenuItem",
            "AXStaticText",
            "AXWindow",
        ] {
            assert!(
                !should_skip_emitted_structural_node(interactive, "", "", false, false),
                "interactive/content role `{interactive}` should always be emitted"
            );
        }
    }

    #[test]
    fn should_prune_secure_scan_node_prunes_macos_window_chrome_buttons_only() {
        for subrole in [
            "AXCloseButton",
            "AXMinimizeButton",
            "AXZoomButton",
            "AXFullScreenButton",
            "AXToolbarButton",
        ] {
            assert!(
                should_prune_secure_scan_node("AXButton", Some(subrole)),
                "window chrome button `{subrole}` should be pruned"
            );
        }
        assert!(
            !should_prune_secure_scan_node("AXButton", None),
            "ordinary AXButton must never be pruned"
        );
        assert!(
            !should_prune_secure_scan_node("AXButton", Some("AXSwitch")),
            "non-chrome AXButton subrole must never be pruned"
        );
        assert!(
            !should_prune_secure_scan_node("AXGroup", Some("AXZoomButton")),
            "only AXButton chrome subroles are pruned"
        );
    }

    #[test]
    fn is_praisonai_overlay_window_title_matches_only_capture_excluded_overlays() {
        assert!(is_praisonai_overlay_window_title("PraisonAI Computer Canvas"));
        assert!(is_praisonai_overlay_window_title("PraisonAI Computer HUD"));
        assert!(is_praisonai_overlay_window_title("PraisonAI Action Confirmation"));
        assert!(!is_praisonai_overlay_window_title("PraisonAI"));
        assert!(!is_praisonai_overlay_window_title("Terminal"));
        assert!(!is_praisonai_overlay_window_title(""));
    }

    #[test]
    fn scan_secure_rects_bfs_prunes_window_chrome_buttons_before_reading_children() {
        // Simulates macOS 27's NSWindow traffic-light zoom button whose AXChildren fails
        // with kAXErrorFailure (-25200) if queried, alongside a real password field nested
        // inside a regular AXButton that MUST still be scanned and discovered.
        struct ChromeFailTree {
            nodes: Vec<FakeAxNode>,
            read_failed: std::cell::Cell<bool>,
        }
        impl SecureScanSource for ChromeFailTree {
            type Node = usize;
            fn nodes_equal(&self, a: &usize, b: &usize) -> bool {
                a == b
            }
            fn focused_element(&self) -> Option<usize> {
                None
            }
            fn focused_window(&self) -> Option<usize> {
                Some(0)
            }
            fn main_window(&self) -> Option<usize> {
                None
            }
            fn all_windows(&self) -> Option<Vec<usize>> {
                Some(vec![0])
            }
            fn role(&self, node: &usize) -> String {
                self.nodes[*node].role.to_string()
            }
            fn subrole(&self, node: &usize) -> Option<String> {
                self.nodes[*node].subrole.map(str::to_string)
            }
            fn logical_bounds(&self, node: &usize) -> Option<(f64, f64, f64, f64)> {
                self.nodes[*node].bounds
            }
            fn visible_children(&self, node: &usize) -> Option<Vec<usize>> {
                if *node == 1 {
                    self.read_failed.set(true);
                    return None;
                }
                self.nodes[*node].visible_children.clone()
            }
            fn children(&self, node: &usize) -> Option<Vec<usize>> {
                if *node == 1 {
                    self.read_failed.set(true);
                    return None;
                }
                self.nodes[*node].children.clone()
            }
            fn had_read_failure(&self) -> bool {
                self.read_failed.get()
            }
        }

        let mut zoom_btn = FakeAxNode::container("AXButton", vec![]);
        zoom_btn.subrole = Some("AXZoomButton");
        let tree = ChromeFailTree {
            nodes: vec![
                FakeAxNode::container("AXWindow", vec![1, 2]),
                zoom_btn,
                FakeAxNode::container("AXButton", vec![3]),
                FakeAxNode::secure((100.0, 200.0, 300.0, 40.0)),
            ],
            read_failed: std::cell::Cell::new(false),
        };
        let res = scan_secure_rects_bfs(&tree, (0.0, 0.0, 1000.0, 1000.0), 64, || false);
        assert!(
            !res.truncated,
            "AXZoomButton must be pruned before reading AXChildren so macOS 27 -25200 does not truncate"
        );
        assert_eq!(res.secure_rects.len(), 1);
    }

    #[test]
    fn batched_read_node_scan_attrs_propagates_read_failure_fail_closed() {
        struct BatchedFailSource {
            failed: std::cell::Cell<bool>,
        }
        impl SecureScanSource for BatchedFailSource {
            type Node = usize;
            fn nodes_equal(&self, a: &usize, b: &usize) -> bool {
                a == b
            }
            fn focused_element(&self) -> Option<usize> {
                None
            }
            fn focused_window(&self) -> Option<usize> {
                Some(1)
            }
            fn main_window(&self) -> Option<usize> {
                None
            }
            fn all_windows(&self) -> Option<Vec<usize>> {
                Some(vec![1])
            }
            fn role(&self, _node: &usize) -> String {
                "AXWindow".to_string()
            }
            fn subrole(&self, _node: &usize) -> Option<String> {
                None
            }
            fn logical_bounds(&self, _node: &usize) -> Option<(f64, f64, f64, f64)> {
                Some((0.0, 0.0, 100.0, 30.0))
            }
            fn visible_children(&self, _node: &usize) -> Option<Vec<usize>> {
                None
            }
            fn children(&self, _node: &usize) -> Option<Vec<usize>> {
                None
            }
            fn had_read_failure(&self) -> bool {
                self.failed.get()
            }
            fn read_node_scan_attrs(
                &self,
                node: &usize,
            ) -> (String, Option<String>, Option<Vec<usize>>) {
                if *node == 1 {
                    return ("AXWindow".to_string(), None, Some(vec![2]));
                }
                self.failed.set(true);
                (String::new(), None, None)
            }
        }
        let src = BatchedFailSource {
            failed: std::cell::Cell::new(false),
        };
        let res = scan_secure_rects_bfs(&src, (0.0, 0.0, 1440.0, 900.0), 100, || false);
        assert!(res.truncated, "batched scan read failure must fail closed");
    }
}
