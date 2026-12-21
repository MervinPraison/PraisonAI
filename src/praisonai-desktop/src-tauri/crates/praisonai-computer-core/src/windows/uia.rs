//! Windows UI Automation (`CUIAutomation`) MTA COM descriptor and fail-closed
//! password field masking before JPEG encoding.
//!
//! Safety invariants:
//! - UIA COM calls always execute in a dedicated Multi-Threaded Apartment
//!   (`COINIT_MULTITHREADED`), never on Tokio worker threads or an STA UI thread.
//! - Password classification fails closed: if `CachedIsPassword` is `true`, if
//!   property retrieval fails (`None`), or if Win32 `ES_PASSWORD` / known password
//!   control metadata matches, the bounding rectangle is redacted to opaque black
//!   before JPEG compression.

use serde::{Deserialize, Serialize};

use crate::driver::CapturedFrame;

/// UIA `UIA_BoundingRectanglePropertyId` (`30001`).
pub const UIA_BOUNDING_RECTANGLE_PROPERTY_ID: i32 = 30_001;
/// UIA `UIA_ControlTypePropertyId` (`30003`).
pub const UIA_CONTROL_TYPE_PROPERTY_ID: i32 = 30_003;
/// UIA `UIA_NamePropertyId` (`30005`).
pub const UIA_NAME_PROPERTY_ID: i32 = 30_005;
/// UIA `UIA_AutomationIdPropertyId` (`30011`).
pub const UIA_AUTOMATION_ID_PROPERTY_ID: i32 = 30_011;
/// UIA `UIA_ClassNamePropertyId` (`30012`).
pub const UIA_CLASS_NAME_PROPERTY_ID: i32 = 30_012;
/// UIA `UIA_IsPasswordPropertyId` (`UIA_ClassNamePropertyId + 7`).
pub const UIA_IS_PASSWORD_PROPERTY_ID: i32 = UIA_CLASS_NAME_PROPERTY_ID + 7;

/// UIA `UIA_EditControlTypeId` (`50004`).
pub const UIA_EDIT_CONTROL_TYPE_ID: i32 = 50_004;
/// UIA `UIA_CustomControlTypeId` (`50025`).
pub const UIA_CUSTOM_CONTROL_TYPE_ID: i32 = 50_025;
/// UIA `UIA_DocumentControlTypeId` (`50030`).
pub const UIA_DOCUMENT_CONTROL_TYPE_ID: i32 = 50_030;
/// UIA `UIA_WindowControlTypeId` (`50032`).
pub const UIA_WINDOW_CONTROL_TYPE_ID: i32 = 50_032;

/// Win32 `ES_PASSWORD` edit control window style bit (`0x0020`).
pub const ES_PASSWORD_STYLE_BIT: u32 = 0x0020;

/// Maximum UIA nodes inspected during a foreground window password scan.
pub const MAX_UIA_SECURE_SCAN_NODES: usize = 4096;

/// Wall-clock deadline (ms) for a Windows UIA password scan before failing closed (`truncated = true`).
pub const UIA_SECURE_SCAN_DEADLINE_MS: u64 = 250;

/// Result of scanning the active Windows window via UI Automation for password/credential controls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UiaPasswordScanResult {
    pub nodes: Vec<UiaNodeSnapshot>,
    pub truncated: bool,
}

/// COM apartment threading model for UI Automation workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComApartmentModel {
    /// Dedicated Multi-Threaded Apartment (`COINIT_MULTITHREADED`).
    MultiThreaded,
    /// Single-Threaded Apartment (`COINIT_APARTMENTTHREADED`) — forbidden for UIA worker.
    SingleThreaded,
}

/// Configuration descriptor for the dedicated MTA COM `CUIAutomation` worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiaAutomationDescriptor {
    pub apartment_model: ComApartmentModel,
    pub cached_property_ids: Vec<i32>,
    pub fail_closed_on_property_error: bool,
    pub query_timeout_ms: u64,
}

impl Default for UiaAutomationDescriptor {
    fn default() -> Self {
        Self {
            apartment_model: ComApartmentModel::MultiThreaded,
            cached_property_ids: vec![
                UIA_IS_PASSWORD_PROPERTY_ID,
                UIA_BOUNDING_RECTANGLE_PROPERTY_ID,
                UIA_CONTROL_TYPE_PROPERTY_ID,
                UIA_NAME_PROPERTY_ID,
                UIA_AUTOMATION_ID_PROPERTY_ID,
                UIA_CLASS_NAME_PROPERTY_ID,
            ],
            fail_closed_on_property_error: true,
            query_timeout_ms: 250,
        }
    }
}

impl UiaAutomationDescriptor {
    /// Verify the descriptor enforces MTA COM isolation, `CachedIsPassword` caching,
    /// and fail-closed redaction behavior.
    pub fn is_safe_mta_config(&self) -> bool {
        self.apartment_model == ComApartmentModel::MultiThreaded
            && self.fail_closed_on_property_error
            && self
                .cached_property_ids
                .contains(&UIA_IS_PASSWORD_PROPERTY_ID)
            && self
                .cached_property_ids
                .contains(&UIA_BOUNDING_RECTANGLE_PROPERTY_ID)
    }
}

/// Virtual-desktop pixel bounding rectangle returned by UIA (`CachedBoundingRectangle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiaRect {
    /// Virtual-desktop left coordinate in physical pixels (may be negative on multi-monitor setups).
    pub x: i32,
    /// Virtual-desktop top coordinate in physical pixels (may be negative on multi-monitor setups).
    pub y: i32,
    /// Rectangle width in physical pixels.
    pub width: u32,
    /// Rectangle height in physical pixels.
    pub height: u32,
}

impl UiaRect {
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Construct a [`UiaRect`] from Win32 `RECT` `(left, top, right, bottom)`.
    pub fn from_ltrb(left: i32, top: i32, right: i32, bottom: i32) -> Option<Self> {
        let w = i64::from(right) - i64::from(left);
        let h = i64::from(bottom) - i64::from(top);
        if w <= 0 || h <= 0 {
            return None;
        }
        Some(Self {
            x: left,
            y: top,
            width: w.min(i64::from(u32::MAX)) as u32,
            height: h.min(i64::from(u32::MAX)) as u32,
        })
    }
}

/// Cached UIA element snapshot evaluated by [`is_password_uia_node`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiaNodeSnapshot {
    /// Result of `IUIAutomationElement::CachedIsPassword`.
    /// `None` means reading the cached property failed (triggers fail-closed redaction).
    pub cached_is_password: Option<bool>,
    /// `IUIAutomationElement::CachedControlType`.
    pub control_type_id: i32,
    /// `IUIAutomationElement::CachedName`.
    #[serde(default)]
    pub name: String,
    /// `IUIAutomationElement::CachedAutomationId`.
    #[serde(default)]
    pub automation_id: String,
    /// `IUIAutomationElement::CachedClassName`.
    #[serde(default)]
    pub class_name: String,
    /// Optional ARIA role string exposed by Chromium/Edge/WebView2 elements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aria_role: Option<String>,
    /// Optional Win32 `GWL_STYLE` bits (checked for `ES_PASSWORD`).
    #[serde(default)]
    pub win32_style_bits: u32,
    /// Optional virtual-desktop bounding rectangle for frame masking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounding_rect: Option<UiaRect>,
}

/// Fail-closed classifier determining whether a UIA node represents a password/secret input.
///
/// Returns `true` when:
/// - `CachedIsPassword` is `Some(true)`
/// - `CachedIsPassword` is `None` (property read failed → fail-closed!)
/// - Win32 `ES_PASSWORD` style bit is set on an Edit control
/// - Control class name or ARIA role explicitly identifies a password box
/// - An Edit or Custom input control carries password/passcode identifiers
pub fn is_password_uia_node(node: &UiaNodeSnapshot) -> bool {
    match node.cached_is_password {
        Some(true) => return true,
        None => return true, // Fail-closed when CachedIsPassword cannot be verified.
        Some(false) => {}
    }

    if node.control_type_id == UIA_EDIT_CONTROL_TYPE_ID
        && (node.win32_style_bits & ES_PASSWORD_STYLE_BIT) != 0
    {
        return true;
    }

    let class_lower = node.class_name.trim().to_ascii_lowercase();
    if class_lower.contains("passwordbox")
        || class_lower.contains("passwordedit")
        || class_lower.contains("credentialedit")
        || class_lower.contains("secureedit")
    {
        return true;
    }

    if let Some(role) = node.aria_role.as_deref() {
        let role_lower = role.trim().to_ascii_lowercase();
        if role_lower.contains("password") {
            return true;
        }
    }

    if matches!(
        node.control_type_id,
        UIA_EDIT_CONTROL_TYPE_ID | UIA_CUSTOM_CONTROL_TYPE_ID
    ) {
        let aid = node.automation_id.trim().to_ascii_lowercase();
        let name = node.name.trim().to_ascii_lowercase();
        if aid.contains("password")
            || aid.contains("passcode")
            || name.contains("password")
            || name.contains("passcode")
        {
            return true;
        }
    }

    false
}

/// Black out raw virtual-desktop [`UiaRect`] regions inside a framebuffer whose top-left
/// sits at `(display_origin_x, display_origin_y)` in virtual-desktop coordinates.
///
/// Writes opaque black `[0, 0, 0, 255]` (valid for both `Rgba8` and `Bgra8`), safely clips
/// negative/out-of-bounds rectangles, and returns total pixel writes performed.
pub fn mask_uia_rects_in_buffer(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    stride: usize,
    display_origin_x: i32,
    display_origin_y: i32,
    rects: &[UiaRect],
) -> usize {
    if width == 0 || height == 0 || rects.is_empty() {
        return 0;
    }
    let min_stride = (width as usize).saturating_mul(4);
    if stride < min_stride {
        return 0;
    }
    let required = stride.saturating_mul(height as usize);
    if pixels.len() < required {
        return 0;
    }

    let frame_w = i64::from(width);
    let frame_h = i64::from(height);
    let ox = i64::from(display_origin_x);
    let oy = i64::from(display_origin_y);
    let mut masked_pixels = 0usize;

    for rect in rects {
        if rect.width == 0 || rect.height == 0 {
            continue;
        }
        let rel_x0 = i64::from(rect.x) - ox;
        let rel_y0 = i64::from(rect.y) - oy;
        let rel_x1 = rel_x0.saturating_add(i64::from(rect.width));
        let rel_y1 = rel_y0.saturating_add(i64::from(rect.height));

        let x0 = rel_x0.clamp(0, frame_w) as usize;
        let y0 = rel_y0.clamp(0, frame_h) as usize;
        let x1 = rel_x1.clamp(0, frame_w) as usize;
        let y1 = rel_y1.clamp(0, frame_h) as usize;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }

        for y in y0..y1 {
            let row_offset = y * stride;
            for x in x0..x1 {
                let idx = row_offset + x * 4;
                pixels[idx] = 0;
                pixels[idx + 1] = 0;
                pixels[idx + 2] = 0;
                pixels[idx + 3] = 255;
                masked_pixels += 1;
            }
        }
    }

    masked_pixels
}

/// Filter `nodes` through [`is_password_uia_node`] and black out every password node's
/// bounding rectangle in `frame` before JPEG encoding.
pub fn mask_uia_password_rects(
    frame: &mut CapturedFrame,
    display_origin_x: i32,
    display_origin_y: i32,
    nodes: &[UiaNodeSnapshot],
) -> usize {
    let rects: Vec<UiaRect> = nodes
        .iter()
        .filter(|node| is_password_uia_node(node))
        .filter_map(|node| node.bounding_rect)
        .collect();
    mask_uia_rects_in_buffer(
        &mut frame.pixels,
        frame.width,
        frame.height,
        frame.stride,
        display_origin_x,
        display_origin_y,
        &rects,
    )
}

/// Query whether the currently focused Windows UI Automation element is a password control.
///
/// Runs inside a dedicated `COINIT_MULTITHREADED` COM apartment on a short-lived worker thread
/// so Tokio worker threads and STA GUI threads are never touched.
#[cfg(windows)]
pub fn is_focused_element_password() -> bool {
    let handle = std::thread::Builder::new()
        .name("praisonai-uia-mta".to_string())
        .spawn(query_focused_password_in_mta);
    match handle {
        Ok(join) => join.join().unwrap_or(true), // Fail-closed if worker panicked.
        Err(_) => true,
    }
}

#[cfg(not(windows))]
pub fn is_focused_element_password() -> bool {
    false
}

#[cfg(windows)]
fn query_focused_password_in_mta() -> bool {
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_MULTITHREADED,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, UIA_AutomationIdPropertyId, UIA_ClassNamePropertyId,
        UIA_ControlTypePropertyId, UIA_IsPasswordPropertyId, UIA_NamePropertyId,
    };

    struct ComMtaGuard(bool);
    impl Drop for ComMtaGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let should_uninit = hr.is_ok();
    let _com_guard = ComMtaGuard(should_uninit);

    let automation: IUIAutomation =
        match unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) } {
            Ok(a) => a,
            Err(_) => return true, // Fail-closed on COM instantiation error.
        };

    let cache_req = match unsafe { automation.CreateCacheRequest() } {
        Ok(r) => r,
        Err(_) => return true,
    };
    let _ = unsafe { cache_req.AddProperty(UIA_IsPasswordPropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_ControlTypePropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_NamePropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_AutomationIdPropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_ClassNamePropertyId) };

    let focused = match unsafe { automation.GetFocusedElementBuildCache(&cache_req) } {
        Ok(el) => el,
        Err(_) => return false, // No focused UIA element (e.g. desktop wallpaper).
    };

    let cached_is_password = unsafe { focused.CachedIsPassword() }.ok().map(|b| b.as_bool());
    let control_type_id = unsafe { focused.CachedControlType() }
        .map(|ct| ct.0)
        .unwrap_or(0);
    let name = unsafe { focused.CachedName() }
        .map(|s| s.to_string())
        .unwrap_or_default();
    let automation_id = unsafe { focused.CachedAutomationId() }
        .map(|s| s.to_string())
        .unwrap_or_default();
    let class_name = unsafe { focused.CachedClassName() }
        .map(|s| s.to_string())
        .unwrap_or_default();

    let snapshot = UiaNodeSnapshot {
        cached_is_password,
        control_type_id,
        name,
        automation_id,
        class_name,
        aria_role: None,
        win32_style_bits: 0,
        bounding_rect: None,
    };
    is_password_uia_node(&snapshot)
}

/// Scan the foreground Windows window via a dedicated MTA COM `CUIAutomation` worker thread
/// for password/credential controls whose bounding rectangles must be redacted before JPEG encoding.
///
/// Enforces an `IsHungAppWindow` pre-check and a hard [`UIA_SECURE_SCAN_DEADLINE_MS`] timeout
/// so a sluggish UIA provider can never block capture; on timeout or COM failure, returns
/// `truncated: true` fail-closed.
#[cfg(windows)]
pub fn scan_foreground_password_nodes_windows() -> UiaPasswordScanResult {
    use std::sync::mpsc;
    use std::time::Duration;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, IsHungAppWindow};

    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.is_null() {
        return UiaPasswordScanResult {
            nodes: Vec::new(),
            truncated: false,
        };
    }
    if unsafe { IsHungAppWindow(hwnd) } != 0 {
        return UiaPasswordScanResult {
            nodes: Vec::new(),
            truncated: true,
        };
    }

    let hwnd_raw = hwnd as usize;
    let (tx, rx) = mpsc::sync_channel(1);
    let spawned = std::thread::Builder::new()
        .name("praisonai-uia-scan-mta".to_string())
        .spawn(move || {
            let res = scan_window_password_nodes_in_mta(hwnd_raw);
            let _ = tx.send(res);
        });
    if spawned.is_err() {
        return UiaPasswordScanResult {
            nodes: Vec::new(),
            truncated: true,
        };
    }

    match rx.recv_timeout(Duration::from_millis(UIA_SECURE_SCAN_DEADLINE_MS)) {
        Ok(res) => res,
        Err(_) => UiaPasswordScanResult {
            nodes: Vec::new(),
            truncated: true,
        },
    }
}

#[cfg(not(windows))]
pub fn scan_foreground_password_nodes_windows() -> UiaPasswordScanResult {
    UiaPasswordScanResult::default()
}

#[cfg(windows)]
fn snapshot_from_uia_element(
    el: &windows::Win32::UI::Accessibility::IUIAutomationElement,
) -> UiaNodeSnapshot {
    let cached_is_password = unsafe { el.CachedIsPassword() }.ok().map(|b| b.as_bool());
    let control_type_id = unsafe { el.CachedControlType() }.map(|ct| ct.0).unwrap_or(0);
    let name = unsafe { el.CachedName() }
        .map(|s| s.to_string())
        .unwrap_or_default();
    let automation_id = unsafe { el.CachedAutomationId() }
        .map(|s| s.to_string())
        .unwrap_or_default();
    let class_name = unsafe { el.CachedClassName() }
        .map(|s| s.to_string())
        .unwrap_or_default();
    let bounding_rect = unsafe { el.CachedBoundingRectangle() }
        .ok()
        .and_then(|r| UiaRect::from_ltrb(r.left, r.top, r.right, r.bottom));

    UiaNodeSnapshot {
        cached_is_password,
        control_type_id,
        name,
        automation_id,
        class_name,
        aria_role: None,
        win32_style_bits: 0,
        bounding_rect,
    }
}

#[cfg(windows)]
fn scan_window_password_nodes_in_mta(hwnd_raw: usize) -> UiaPasswordScanResult {
    use std::time::{Duration, Instant};
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_MULTITHREADED,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, UIA_AutomationIdPropertyId, UIA_BoundingRectanglePropertyId,
        UIA_ClassNamePropertyId, UIA_ControlTypePropertyId, UIA_IsPasswordPropertyId,
        UIA_NamePropertyId,
    };

    struct ComMtaGuard(bool);
    impl Drop for ComMtaGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let _com_guard = ComMtaGuard(hr.is_ok());

    let automation: IUIAutomation =
        match unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) } {
            Ok(a) => a,
            Err(_) => {
                return UiaPasswordScanResult {
                    nodes: Vec::new(),
                    truncated: true,
                };
            }
        };

    let cache_req = match unsafe { automation.CreateCacheRequest() } {
        Ok(r) => r,
        Err(_) => {
            return UiaPasswordScanResult {
                nodes: Vec::new(),
                truncated: true,
            };
        }
    };
    let _ = unsafe { cache_req.AddProperty(UIA_IsPasswordPropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_BoundingRectanglePropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_ControlTypePropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_NamePropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_AutomationIdPropertyId) };
    let _ = unsafe { cache_req.AddProperty(UIA_ClassNamePropertyId) };

    let mut nodes = Vec::new();
    let mut truncated = false;
    let deadline = Instant::now() + Duration::from_millis(UIA_SECURE_SCAN_DEADLINE_MS);

    // Always inspect the focused element first in case it lives in an owned popup/dialog HWND.
    if let Ok(focused) = unsafe { automation.GetFocusedElementBuildCache(&cache_req) } {
        let snap = snapshot_from_uia_element(&focused);
        if is_password_uia_node(&snap) && snap.bounding_rect.is_some() {
            nodes.push(snap);
        }
    }

    let walker = match unsafe { automation.ControlViewWalker() } {
        Ok(w) => w,
        Err(_) => {
            return UiaPasswordScanResult {
                nodes,
                truncated: true,
            };
        }
    };

    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    let root = match unsafe { automation.ElementFromHandleBuildCache(hwnd, &cache_req) } {
        Ok(el) => el,
        Err(_) => {
            return UiaPasswordScanResult {
                nodes,
                truncated: true,
            };
        }
    };

    let mut stack = vec![root];
    let mut visited = 0usize;

    while let Some(el) = stack.pop() {
        if visited >= MAX_UIA_SECURE_SCAN_NODES || Instant::now() >= deadline {
            truncated = true;
            break;
        }
        visited += 1;

        let snap = snapshot_from_uia_element(&el);
        if is_password_uia_node(&snap) && snap.bounding_rect.is_some() {
            let duplicate = nodes.iter().any(|existing| existing.bounding_rect == snap.bounding_rect);
            if !duplicate {
                nodes.push(snap);
            }
        }

        if let Ok(mut child) = unsafe { walker.GetFirstChildElementBuildCache(&el, &cache_req) } {
            loop {
                if stack.len() + visited >= MAX_UIA_SECURE_SCAN_NODES || Instant::now() >= deadline
                {
                    truncated = true;
                    break;
                }
                let next = unsafe { walker.GetNextSiblingElementBuildCache(&child, &cache_req) };
                stack.push(child);
                match next {
                    Ok(sibling) => child = sibling,
                    Err(_) => break,
                }
            }
        }
    }

    UiaPasswordScanResult { nodes, truncated }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::PixelFormat;

    #[test]
    fn default_uia_descriptor_enforces_mta_com_and_cached_is_password() {
        let desc = UiaAutomationDescriptor::default();
        assert_eq!(desc.apartment_model, ComApartmentModel::MultiThreaded);
        assert!(desc.is_safe_mta_config());

        let unsafe_sta = UiaAutomationDescriptor {
            apartment_model: ComApartmentModel::SingleThreaded,
            ..desc
        };
        assert!(!unsafe_sta.is_safe_mta_config());
    }

    #[test]
    fn password_classifier_fails_closed_on_missing_or_true_property_and_heuristics() {
        // Explicit CachedIsPassword == true.
        let explicit = UiaNodeSnapshot {
            cached_is_password: Some(true),
            control_type_id: UIA_EDIT_CONTROL_TYPE_ID,
            name: "Field".to_string(),
            automation_id: String::new(),
            class_name: "Edit".to_string(),
            aria_role: None,
            win32_style_bits: 0,
            bounding_rect: Some(UiaRect::new(10, 10, 100, 24)),
        };
        assert!(is_password_uia_node(&explicit));

        // Fail-closed when CachedIsPassword retrieval failed (None).
        let error_node = UiaNodeSnapshot {
            cached_is_password: None,
            control_type_id: UIA_EDIT_CONTROL_TYPE_ID,
            name: "Search".to_string(),
            automation_id: "search".to_string(),
            class_name: "Edit".to_string(),
            aria_role: None,
            win32_style_bits: 0,
            bounding_rect: None,
        };
        assert!(is_password_uia_node(&error_node));

        // ES_PASSWORD style bit set even if CachedIsPassword returned false.
        let es_pw = UiaNodeSnapshot {
            cached_is_password: Some(false),
            control_type_id: UIA_EDIT_CONTROL_TYPE_ID,
            name: String::new(),
            automation_id: String::new(),
            class_name: "Edit".to_string(),
            aria_role: None,
            win32_style_bits: ES_PASSWORD_STYLE_BIT,
            bounding_rect: None,
        };
        assert!(is_password_uia_node(&es_pw));

        // WPF PasswordBox class name.
        let wpf_pw = UiaNodeSnapshot {
            cached_is_password: Some(false),
            control_type_id: UIA_CUSTOM_CONTROL_TYPE_ID,
            name: String::new(),
            automation_id: String::new(),
            class_name: "PasswordBox".to_string(),
            aria_role: None,
            win32_style_bits: 0,
            bounding_rect: None,
        };
        assert!(is_password_uia_node(&wpf_pw));

        // Ordinary search box and top-level window titled "Password Manager" are NOT masked.
        let normal_edit = UiaNodeSnapshot {
            cached_is_password: Some(false),
            control_type_id: UIA_EDIT_CONTROL_TYPE_ID,
            name: "Search".to_string(),
            automation_id: "search_box".to_string(),
            class_name: "Edit".to_string(),
            aria_role: Some("searchbox".to_string()),
            win32_style_bits: 0,
            bounding_rect: None,
        };
        assert!(!is_password_uia_node(&normal_edit));

        let top_window = UiaNodeSnapshot {
            cached_is_password: Some(false),
            control_type_id: UIA_WINDOW_CONTROL_TYPE_ID,
            name: "Password Manager".to_string(),
            automation_id: "main_win".to_string(),
            class_name: "Chrome_WidgetWin_1".to_string(),
            aria_role: None,
            win32_style_bits: 0,
            bounding_rect: None,
        };
        assert!(!is_password_uia_node(&top_window));
    }

    #[test]
    fn mask_uia_password_rects_handles_negative_display_origins_and_encodes_jpeg() {
        // Secondary display starting at x = -1920, y = 0, dimensions 16x12.
        let mut frame = CapturedFrame {
            display_id: "display-left".to_string(),
            width: 16,
            height: 12,
            stride: 16 * 4,
            format: PixelFormat::Bgra8,
            pixels: vec![220u8; 16 * 12 * 4],
            timestamp_ms: 1_700_000_000_000,
            scale_factor: 1.0,
        };

        let nodes = vec![
            UiaNodeSnapshot {
                cached_is_password: Some(true),
                control_type_id: UIA_EDIT_CONTROL_TYPE_ID,
                name: "Password".to_string(),
                automation_id: "pw".to_string(),
                class_name: "Edit".to_string(),
                aria_role: None,
                win32_style_bits: 0,
                // Virtual desktop (-1918, 2) -> frame-local (2, 2), size 4x3 = 12 pixels.
                bounding_rect: Some(UiaRect::new(-1918, 2, 4, 3)),
            },
            UiaNodeSnapshot {
                cached_is_password: Some(false),
                control_type_id: UIA_EDIT_CONTROL_TYPE_ID,
                name: "Username".to_string(),
                automation_id: "user".to_string(),
                class_name: "Edit".to_string(),
                aria_role: None,
                win32_style_bits: 0,
                // Non-password field must remain untouched.
                bounding_rect: Some(UiaRect::new(-1920, 0, 2, 2)),
            },
        ];

        let masked = mask_uia_password_rects(&mut frame, -1920, 0, &nodes);
        assert_eq!(masked, 12);

        // Unmasked username corner remains untouched.
        assert_eq!(&frame.pixels[0..4], &[220, 220, 220, 220]);

        // Masked password pixel at (2, 2) is opaque black.
        let idx = (2 * 16 + 2) * 4;
        assert_eq!(&frame.pixels[idx..idx + 4], &[0, 0, 0, 255]);

        // Masked frame still encodes cleanly to valid JPEG.
        let jpeg = frame.encode_jpeg(72).expect("encode masked BGRA frame");
        assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
    }
}
