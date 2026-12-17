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
pub const MAX_SECURE_RECT_SCAN_NODES: usize = 8192;

/// Wall-clock safety deadline (ms) for [`scan_secure_rects_macos_for_display`] so a hung
/// remote Accessibility server can never stall screen capture.
pub const SECURE_RECT_SCAN_DEADLINE_MS: u64 = 150;

/// Result of a fast leaf-pruned Accessibility scan for sensitive credential fields.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SecureRectScanResult {
    pub secure_rects: Vec<NormalizedRect>,
    pub truncated: bool,
}

/// Returns `true` when an Accessibility role is a leaf or menu container that can never
/// enclose a password/credential input and therefore should not have its children queried
/// during fast secure-rect scanning.
pub fn should_prune_secure_scan_role(role: &str) -> bool {
    matches!(
        role.trim(),
        "AXStaticText"
            | "AXImage"
            | "AXButton"
            | "AXLink"
            | "AXCheckBox"
            | "AXRadioButton"
            | "AXSlider"
            | "AXMenuBar"
            | "AXMenu"
            | "AXMenuItem"
            | "AXMenuBarItem"
            | "AXScrollBar"
            | "AXSplitter"
            | "AXHeading"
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

    let root = ax_copy_attribute(&app_elem, "AXFocusedWindow")
        .or_else(|| ax_copy_attribute(&app_elem, "AXMainWindow"))
        .unwrap_or(app_elem);

    let mut queue: VecDeque<OwnedCf> = VecDeque::new();
    queue.push_back(root);

    let mut nodes = Vec::with_capacity(limit.min(DEFAULT_A11Y_MAX_NODES));
    let mut secure_rects = Vec::new();
    let mut truncated = false;
    let max_queue_size = limit.saturating_mul(4).max(256);

    while let Some(elem) = queue.pop_front() {
        if nodes.len() >= limit {
            truncated = true;
            break;
        }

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

        nodes.push(node);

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

    if !queue.is_empty() && nodes.len() >= limit {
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

/// Fast, leaf-pruned Accessibility scan that locates sensitive credential/password field
/// rectangles (`NORM1000`) for `display_bounds = (origin_x, origin_y, width, height)`.
///
/// Unlike [`snapshot_a11y_macos_for_display`], this scanner:
/// 1. Checks `AXFocusedUIElement` first (1 IPC call) for instant coverage of the active field.
/// 2. Scans `AXFocusedWindow`, else `AXMainWindow`, else `AXWindows` (never raw `app_elem`,
///    avoiding `AXMenuBar` explosion).
/// 3. Reads ONLY `AXRole` and `AXSubrole` per visited node (never `AXTitle`/`AXValue`/etc.),
///    prunes leaf and menu roles via [`should_prune_secure_scan_role`], prefers
///    `AXVisibleChildren` (falling back to `AXChildren` when absent/empty), and bounds
///    traversal to `8192` visited nodes and a `150ms` safety deadline.
#[cfg(target_os = "macos")]
pub fn scan_secure_rects_macos_for_display(
    pid: Option<i32>,
    display_bounds: (f64, f64, f64, f64),
) -> SecureRectScanResult {
    use std::collections::VecDeque;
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

    let (origin_x, origin_y, display_width, display_height) = display_bounds;
    let mut secure_rects: Vec<NormalizedRect> = Vec::new();

    // Step A: check AXFocusedUIElement first (1 IPC call).
    if let Some(focused) = ax_copy_attribute(&app_elem, "AXFocusedUIElement") {
        let role = ax_copy_string(&focused, "AXRole").unwrap_or_default();
        let subrole = ax_copy_string(&focused, "AXSubrole");
        if is_secure_a11y_node(&role, subrole.as_deref()) {
            if let Some(rect) = extract_secure_rect_from_ax(
                &focused,
                origin_x,
                origin_y,
                display_width,
                display_height,
            ) {
                secure_rects.push(rect);
            }
        }
    }

    // Step B: choose scan roots cleanly — NEVER fall back to raw `app_elem`.
    let mut queue: VecDeque<OwnedCf> = VecDeque::new();
    if let Some(win) = ax_copy_attribute(&app_elem, "AXFocusedWindow")
        .or_else(|| ax_copy_attribute(&app_elem, "AXMainWindow"))
    {
        queue.push_back(win);
    } else if let Some(windows) = ax_copy_element_array(&app_elem, "AXWindows") {
        queue.extend(windows);
    }

    // Step C: bounded, leaf-pruned BFS over visible containers.
    let deadline = Instant::now() + Duration::from_millis(SECURE_RECT_SCAN_DEADLINE_MS);
    let mut visited: usize = 0;
    let mut truncated = false;

    while let Some(elem) = queue.pop_front() {
        if visited >= MAX_SECURE_RECT_SCAN_NODES || Instant::now() >= deadline {
            truncated = true;
            break;
        }
        visited += 1;

        let role = ax_copy_string(&elem, "AXRole").unwrap_or_default();
        let subrole = ax_copy_string(&elem, "AXSubrole");
        if is_secure_a11y_node(&role, subrole.as_deref()) {
            if let Some(rect) = extract_secure_rect_from_ax(
                &elem,
                origin_x,
                origin_y,
                display_width,
                display_height,
            ) {
                if !secure_rects.contains(&rect) {
                    secure_rects.push(rect);
                }
            }
            continue;
        }

        if should_prune_secure_scan_role(&role) {
            continue;
        }

        let children = ax_copy_element_array(&elem, "AXVisibleChildren")
            .or_else(|| ax_copy_element_array(&elem, "AXChildren"));
        if let Some(children) = children {
            let remaining_budget = MAX_SECURE_RECT_SCAN_NODES.saturating_sub(visited);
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
        truncated,
    }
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
        pub fn AXUIElementCopyAttributeValue(
            element: *const c_void,
            attribute: *const c_void,
            value: *mut *mut c_void,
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
        pub fn CFRetain(cf: *const c_void) -> *const c_void;
        pub fn CFRelease(cf: *const c_void);
        pub fn CFGetTypeID(cf: *const c_void) -> usize;
        pub fn CFStringGetTypeID() -> usize;
        pub fn CFArrayGetTypeID() -> usize;
        pub fn CFBooleanGetTypeID() -> usize;
        pub fn CFNumberGetTypeID() -> usize;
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
    pub const AX_VALUE_TYPE_CGPOINT: u32 = 1;
    pub const AX_VALUE_TYPE_CGSIZE: u32 = 2;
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
fn ax_copy_attribute(element: &OwnedCf, attr_name: &str) -> Option<OwnedCf> {
    let attr = objc2_foundation::NSString::from_str(attr_name);
    let attr_ptr = std::ptr::from_ref(&*attr).cast::<std::ffi::c_void>();
    let mut out: *mut std::ffi::c_void = std::ptr::null_mut();
    let err = unsafe { ax_ffi::AXUIElementCopyAttributeValue(element.as_ptr(), attr_ptr, &mut out) };
    if err != ax_ffi::AX_ERROR_SUCCESS {
        return None;
    }
    unsafe { OwnedCf::from_owned(out) }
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
fn extract_secure_rect_from_ax(
    elem: &OwnedCf,
    origin_x: f64,
    origin_y: f64,
    display_width: f64,
    display_height: f64,
) -> Option<NormalizedRect> {
    let (x, y) = ax_copy_cgpoint(elem, "AXPosition")?;
    let (width, height) = ax_copy_cgsize(elem, "AXSize")?;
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

#[cfg(target_os = "macos")]
fn ax_copy_element_array(element: &OwnedCf, attr_name: &str) -> Option<Vec<OwnedCf>> {
    let val = ax_copy_attribute(element, attr_name)?;
    unsafe {
        if ax_ffi::CFGetTypeID(val.as_ptr()) != ax_ffi::CFArrayGetTypeID() {
            return None;
        }
        let count = ax_ffi::CFArrayGetCount(val.as_ptr());
        if count <= 0 {
            return None;
        }
        let mut out = Vec::with_capacity(count as usize);
        for idx in 0..count {
            let child_ptr = ax_ffi::CFArrayGetValueAtIndex(val.as_ptr(), idx);
            if let Some(child) = OwnedCf::from_borrowed(child_ptr) {
                out.push(child);
            }
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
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
            "AXImage",
            "AXButton",
            "AXLink",
            "AXCheckBox",
            "AXRadioButton",
            "AXSlider",
            "AXMenuBar",
            "AXMenu",
            "AXMenuItem",
            "AXMenuBarItem",
            "AXScrollBar",
            "AXSplitter",
            "AXHeading",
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
}
