//! Windows native synthetic HID input driver (`WinInputDriver`).
//!
//! Safety & accuracy invariants:
//! - Honors `PRAISONAI_NATIVE_DRIVER=0` (`DriverError::DisabledByFlag`).
//! - Uses `MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK` with exact pixel-center math from
//!   [`crate::windows::dpi::virtual_desk_normalized_coord`] and stamps
//!   `dwExtraInfo = event_tag_for_pid(pid) as usize` on every `SendInput` event.
//! - **Partial UTF-16 UIPI recovery (`utf16_recovery_keyups`):** if `SendInput` returns an odd
//!   event count (`sent % 2 == 1`), emits the matching `KEYEVENTF_UNICODE | KEYEVENTF_KEYUP` so
//!   keys never stick when UIPI interrupts mid-batch.
//! - **Win11 Notepad `VK_PACKET` pacing (`notepad_pacing_delay_ms`):** enforces a 15 ms delay
//!   for `notepad.exe` to prevent Win11 Notepad repeat/drop bugs.
//! - **UIPI `TokenElevation` pre-check (`should_block_uipi` / `check_uipi_elevation`):**
//!   returns [`DriverError::ElevatedTargetBlocked`] when an unelevated process targets an
//!   elevated Admin window so the UI displays a friendly Amber takeover banner instead of
//!   silently dropping input.
//! - **Extended-key scancode helper (`is_extended_scancode`):** detects `0xE0` (and `0xE1`)
//!   prefixes from `MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX)` to set `KEYEVENTF_EXTENDEDKEY`.
//! - **UWP `ApplicationFrameHost.exe` → `CoreWindow` background routing classification.**

use serde::{Deserialize, Serialize};

use crate::driver::{
    DisplayInfo, DriverError, InputAction, KeyModifier, MouseButton, NativeInputDriver,
    PermissionState, RuntimeFeatureFlags, ENV_NATIVE_DRIVER,
};
use crate::schema::event_tag_for_pid;
use crate::windows::dpi::{query_virtual_desktop_bounds, VirtualDesktopBounds};
use crate::windows::uia::is_focused_element_password;

/// Win32 `MOUSEEVENTF_MOVE` (`0x0001`).
pub const MOUSEEVENTF_MOVE: u32 = 0x0001;
/// Win32 `MOUSEEVENTF_LEFTDOWN` (`0x0002`).
pub const MOUSEEVENTF_LEFTDOWN: u32 = 0x0002;
/// Win32 `MOUSEEVENTF_LEFTUP` (`0x0004`).
pub const MOUSEEVENTF_LEFTUP: u32 = 0x0004;
/// Win32 `MOUSEEVENTF_RIGHTDOWN` (`0x0008`).
pub const MOUSEEVENTF_RIGHTDOWN: u32 = 0x0008;
/// Win32 `MOUSEEVENTF_RIGHTUP` (`0x0010`).
pub const MOUSEEVENTF_RIGHTUP: u32 = 0x0010;
/// Win32 `MOUSEEVENTF_MIDDLEDOWN` (`0x0020`).
pub const MOUSEEVENTF_MIDDLEDOWN: u32 = 0x0020;
/// Win32 `MOUSEEVENTF_MIDDLEUP` (`0x0040`).
pub const MOUSEEVENTF_MIDDLEUP: u32 = 0x0040;
/// Win32 `MOUSEEVENTF_WHEEL` (`0x0800`).
pub const MOUSEEVENTF_WHEEL: u32 = 0x0800;
/// Win32 `MOUSEEVENTF_HWHEEL` (`0x1000`).
pub const MOUSEEVENTF_HWHEEL: u32 = 0x1000;
/// Win32 `MOUSEEVENTF_VIRTUALDESK` (`0x4000`).
pub const MOUSEEVENTF_VIRTUALDESK: u32 = 0x4000;
/// Win32 `MOUSEEVENTF_ABSOLUTE` (`0x8000`).
pub const MOUSEEVENTF_ABSOLUTE: u32 = 0x8000;

/// Win32 `KEYEVENTF_EXTENDEDKEY` (`0x0001`).
pub const KEYEVENTF_EXTENDEDKEY: u32 = 0x0001;
/// Win32 `KEYEVENTF_KEYUP` (`0x0002`).
pub const KEYEVENTF_KEYUP: u32 = 0x0002;
/// Win32 `KEYEVENTF_UNICODE` (`0x0004`).
pub const KEYEVENTF_UNICODE: u32 = 0x0004;

/// Win32 `WHEEL_DELTA` (`120`).
pub const WHEEL_DELTA: i32 = 120;

/// Per-unit pacing delay (in ms) for Windows 11 `notepad.exe` `VK_PACKET` stability.
pub const NOTEPAD_VK_PACKET_PACING_MS: u64 = 15;

/// Win32 `ERROR_ACCESS_DENIED` (`5`) returned by `OpenProcess` / `OpenProcessToken`
/// when an unelevated process probes an elevated or Protected Process Light (PPL) target.
pub const WIN32_ERROR_ACCESS_DENIED: u32 = 5;

/// Fail-closed elevation classification for a Win32 error returned by `OpenProcess` /
/// `OpenProcessToken` / `GetTokenInformation`.
///
/// When `win32_error == ERROR_ACCESS_DENIED (5)` on a target process, treat the target as
/// elevated (`Some(true)`) so the UIPI pre-check fails closed with
/// [`DriverError::ElevatedTargetBlocked`] instead of silently dropping `SendInput`.
pub const fn elevation_from_win32_error(win32_error: u32) -> Option<bool> {
    if win32_error == WIN32_ERROR_ACCESS_DENIED {
        Some(true)
    } else {
        None
    }
}

/// Return `true` when an unelevated process is attempting to inject input into an elevated
/// (Admin) target window, which Windows UIPI would silently drop.
pub const fn should_block_uipi(self_elevated: bool, target_elevated: bool) -> bool {
    !self_elevated && target_elevated
}

/// Enforce the UIPI `TokenElevation` pre-check, returning [`DriverError::ElevatedTargetBlocked`]
/// when blocked so the UI presents the Amber takeover banner instead of silently failing.
pub fn check_uipi_elevation(
    self_elevated: bool,
    target_elevated: bool,
    target_label: Option<&str>,
) -> Result<(), DriverError> {
    if should_block_uipi(self_elevated, target_elevated) {
        let detail = target_label
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Administrator window");
        return Err(DriverError::ElevatedTargetBlocked(detail.to_string()));
    }
    Ok(())
}

/// Extract the lowercase executable filename from a Windows or POSIX path.
fn exe_basename_lower(target_exe: &str) -> String {
    let trimmed = target_exe.trim();
    let base = trimmed
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(trimmed);
    base.to_ascii_lowercase()
}

/// Return the inter-character `VK_PACKET` pacing delay (ms) for `target_exe`.
///
/// Returns `15 ms` for `notepad.exe` to defeat the Windows 11 Notepad repeat/drop bug,
/// and `0 ms` for all other targets.
pub fn notepad_pacing_delay_ms(target_exe: &str) -> u64 {
    match exe_basename_lower(target_exe).as_str() {
        "notepad.exe" | "notepad" => NOTEPAD_VK_PACKET_PACING_MS,
        _ => 0,
    }
}

/// Detect whether an extended virtual scancode (`MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX)`)
/// carries an `0xE0` (or `0xE1`) prefix and therefore requires `KEYEVENTF_EXTENDEDKEY`.
pub const fn is_extended_scancode(vsc_ex: u32) -> bool {
    let prefix = (vsc_ex >> 8) & 0xFF;
    prefix == 0xE0 || prefix == 0xE1
}

/// UWP background window routing classification.
///
/// Top-level UWP windows are owned by `ApplicationFrameHost.exe` (`ApplicationFrameWindow`),
/// while the actual hosted UWP app renders and receives input in its child
/// `Windows.UI.Core.CoreWindow`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "route", rename_all = "snake_case")]
pub enum UwpRoutingTarget {
    /// Standard Win32 HWND (or an already-resolved `CoreWindow` child).
    DirectHwnd,
    /// `ApplicationFrameHost.exe` shell frame: locate and route to the hosted `CoreWindow` child.
    CoreWindowChild { host_exe: String },
}

/// Classify whether input targeting `(target_exe, class_name)` must resolve through a UWP
/// `ApplicationFrameHost.exe` → `Windows.UI.Core.CoreWindow` child lookup.
pub fn classify_uwp_window_routing(
    target_exe: &str,
    class_name: &str,
    has_core_window_child: bool,
) -> UwpRoutingTarget {
    let exe = exe_basename_lower(target_exe);
    let cls = class_name.trim();
    if cls.eq_ignore_ascii_case("Windows.UI.Core.CoreWindow") {
        return UwpRoutingTarget::DirectHwnd;
    }
    if exe == "applicationframehost.exe"
        || (cls.eq_ignore_ascii_case("ApplicationFrameWindow") && has_core_window_child)
    {
        return UwpRoutingTarget::CoreWindowChild {
            host_exe: if exe.is_empty() {
                "applicationframehost.exe".to_string()
            } else {
                exe
            },
        };
    }
    UwpRoutingTarget::DirectHwnd
}

/// Pure cross-OS representation of a Win32 `KEYBDINPUT` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WinKeybdInput {
    pub vk: u16,
    pub scan: u16,
    pub flags: u32,
    pub extra_info: usize,
}

/// Pure cross-OS representation of a Win32 `MOUSEINPUT` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WinMouseInput {
    pub dx: i32,
    pub dy: i32,
    pub mouse_data: i32,
    pub flags: u32,
    pub extra_info: usize,
}

/// Pure cross-OS `SendInput` event descriptor built and verified on all platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WinSendInputEvent {
    Mouse(WinMouseInput),
    Keyboard(WinKeybdInput),
}

/// Compute matching `KEYEVENTF_UNICODE | KEYEVENTF_KEYUP` recovery events when a UTF-16
/// `SendInput` batch was partially accepted (e.g. interrupted by UIPI).
///
/// Each UTF-16 code unit in `units` emits `[DOWN, UP]` (2 events). If `SendInput` returns an
/// odd count (`sent_events % 2 == 1`), the code unit at `sent_events / 2` received its key-down
/// without its matching key-up; returning that exact `KEYEVENTF_KEYUP` prevents stuck keys.
pub fn utf16_recovery_keyups(sent_events: usize, units: &[u16]) -> Vec<WinKeybdInput> {
    utf16_recovery_keyups_tagged(sent_events, units, 0)
}

/// Tagged variant of [`utf16_recovery_keyups`] stamping `extra_info` (`event_tag_for_pid(pid)`).
pub fn utf16_recovery_keyups_tagged(
    sent_events: usize,
    units: &[u16],
    extra_info: usize,
) -> Vec<WinKeybdInput> {
    if sent_events.is_multiple_of(2) {
        return Vec::new();
    }
    let unit_idx = sent_events / 2;
    let Some(&unit) = units.get(unit_idx) else {
        return Vec::new();
    };
    vec![WinKeybdInput {
        vk: 0,
        scan: unit,
        flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
        extra_info,
    }]
}

/// Build tagged `[DOWN, UP]` UTF-16 `KEYEVENTF_UNICODE` events for `text`.
pub fn build_utf16_text_events(text: &str, extra_info: usize) -> (Vec<u16>, Vec<WinSendInputEvent>) {
    let units: Vec<u16> = text.encode_utf16().collect();
    let mut events = Vec::with_capacity(units.len() * 2);
    for &u in &units {
        events.push(WinSendInputEvent::Keyboard(WinKeybdInput {
            vk: 0,
            scan: u,
            flags: KEYEVENTF_UNICODE,
            extra_info,
        }));
        events.push(WinSendInputEvent::Keyboard(WinKeybdInput {
            vk: 0,
            scan: u,
            flags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
            extra_info,
        }));
    }
    (units, events)
}

/// Build a tagged `MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK` event.
pub fn build_mouse_move_event(
    x_px: i32,
    y_px: i32,
    bounds: VirtualDesktopBounds,
    extra_info: usize,
) -> WinSendInputEvent {
    let (dx, dy) = bounds.normalize_pixel(x_px, y_px);
    WinSendInputEvent::Mouse(WinMouseInput {
        dx,
        dy,
        mouse_data: 0,
        flags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        extra_info,
    })
}

/// Build tagged move + click (`clicks >= 1`) `SendInput` events for `button`.
pub fn build_mouse_click_events(
    x_px: i32,
    y_px: i32,
    button: MouseButton,
    clicks: u8,
    bounds: VirtualDesktopBounds,
    extra_info: usize,
) -> Vec<WinSendInputEvent> {
    let (dx, dy) = bounds.normalize_pixel(x_px, y_px);
    let (down_flag, up_flag) = match button {
        MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    };
    let count = clicks.max(1) as usize;
    let mut events = Vec::with_capacity(1 + count * 2);
    events.push(build_mouse_move_event(x_px, y_px, bounds, extra_info));
    for _ in 0..count {
        events.push(WinSendInputEvent::Mouse(WinMouseInput {
            dx,
            dy,
            mouse_data: 0,
            flags: down_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            extra_info,
        }));
        events.push(WinSendInputEvent::Mouse(WinMouseInput {
            dx,
            dy,
            mouse_data: 0,
            flags: up_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            extra_info,
        }));
    }
    events
}

/// Map a cross-platform [`KeyModifier`] to its Windows virtual key code and whether it is extended.
pub const fn modifier_to_vk(modifier: KeyModifier) -> (u16, bool) {
    match modifier {
        KeyModifier::Shift => (0x10, false),        // VK_SHIFT
        KeyModifier::Control => (0x11, false),      // VK_CONTROL
        KeyModifier::OptionAlt => (0x12, false),    // VK_MENU
        KeyModifier::CommandSuper => (0x5B, true),  // VK_LWIN (extended)
    }
}

/// Lookup a common key name into `(vk_code, is_extended)`.
pub fn lookup_win_vk(key: &str) -> Option<(u16, bool)> {
    let k = key.trim();
    if k.len() == 1 {
        let ch = k.chars().next()?.to_ascii_uppercase();
        if ch.is_ascii_alphanumeric() {
            return Some((ch as u16, false));
        }
    }
    match k.to_ascii_lowercase().as_str() {
        "enter" | "return" => Some((0x0D, false)),
        "tab" => Some((0x09, false)),
        "space" => Some((0x20, false)),
        "backspace" => Some((0x08, false)),
        "escape" | "esc" => Some((0x1B, false)),
        "insert" | "ins" => Some((0x2D, true)),
        "delete" | "del" => Some((0x2E, true)),
        "home" => Some((0x24, true)),
        "end" => Some((0x23, true)),
        "pageup" | "page_up" => Some((0x21, true)),
        "pagedown" | "page_down" => Some((0x22, true)),
        "left" | "arrowleft" => Some((0x25, true)),
        "up" | "arrowup" => Some((0x26, true)),
        "right" | "arrowright" => Some((0x27, true)),
        "down" | "arrowdown" => Some((0x28, true)),
        "f1" => Some((0x70, false)),
        "f2" => Some((0x71, false)),
        "f3" => Some((0x72, false)),
        "f4" => Some((0x73, false)),
        "f5" => Some((0x74, false)),
        "f6" => Some((0x75, false)),
        "f7" => Some((0x76, false)),
        "f8" => Some((0x77, false)),
        "f9" => Some((0x78, false)),
        "f10" => Some((0x79, false)),
        "f11" => Some((0x7A, false)),
        "f12" => Some((0x7B, false)),
        _ => None,
    }
}

/// Resolve an [`InputAction`] target coordinate into virtual-desktop physical pixel coordinates.
pub fn resolve_win_target_pixel(
    x: f64,
    y: f64,
    normalized: bool,
    display_id: Option<&str>,
    displays: &[DisplayInfo],
) -> Result<(i32, i32), DriverError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(DriverError::InvalidInput(
            "target coordinates must be finite".to_string(),
        ));
    }
    if !normalized {
        return Ok((x.round() as i32, y.round() as i32));
    }
    let display = if let Some(wanted) = display_id {
        displays
            .iter()
            .find(|d| d.id == wanted || d.numeric_id.to_string() == wanted)
            .ok_or_else(|| DriverError::InvalidInput(format!("unknown display_id: {wanted}")))?
    } else {
        displays
            .iter()
            .find(|d| d.is_primary)
            .or_else(|| displays.first())
            .ok_or_else(|| {
                DriverError::InvalidInput(
                    "cannot convert NORM1000 coordinates without at least one DisplayInfo"
                        .to_string(),
                )
            })?
    };

    let (px, py) = display.norm1000_to_point(x, y);
    Ok((px.round() as i32, py.round() as i32))
}

/// Native Windows synthetic HID input driver implementing [`NativeInputDriver`].
#[derive(Debug, Clone)]
pub struct WinInputDriver {
    emitter_pid: u32,
    flags: RuntimeFeatureFlags,
}

impl Default for WinInputDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl WinInputDriver {
    pub fn new() -> Self {
        Self::with_flags(RuntimeFeatureFlags::from_env())
    }

    pub fn with_flags(flags: RuntimeFeatureFlags) -> Self {
        Self {
            emitter_pid: std::process::id(),
            flags,
        }
    }

    pub fn with_pid_and_flags(emitter_pid: u32, flags: RuntimeFeatureFlags) -> Self {
        Self { emitter_pid, flags }
    }

    /// Return the `dwExtraInfo` tag stamped onto every `SendInput` event emitted by this driver.
    pub const fn extra_info_tag(&self) -> usize {
        event_tag_for_pid(self.emitter_pid) as usize
    }

    /// Return `true` when `PRAISONAI_NATIVE_DRIVER` is enabled.
    pub const fn is_native_driver_enabled(&self) -> bool {
        self.flags.native_driver
    }

    /// Build the exact sequence of tagged `SendInput` events for an [`InputAction`].
    pub fn plan_action(
        &self,
        action: &InputAction,
        displays: &[DisplayInfo],
        bounds_override: Option<VirtualDesktopBounds>,
    ) -> Result<Vec<WinSendInputEvent>, DriverError> {
        let tag = self.extra_info_tag();
        let resolve_bounds = || -> Result<VirtualDesktopBounds, DriverError> {
            bounds_override
                .or_else(query_virtual_desktop_bounds)
                .or_else(|| VirtualDesktopBounds::from_displays(displays))
                .ok_or_else(|| {
                    DriverError::InvalidInput(
                        "virtual desktop bounds unavailable for MOUSEEVENTF_VIRTUALDESK"
                            .to_string(),
                    )
                })
        };

        match action {
            InputAction::MouseMove {
                x,
                y,
                display_id,
                normalized,
            } => {
                let (px, py) =
                    resolve_win_target_pixel(*x, *y, *normalized, display_id.as_deref(), displays)?;
                let bounds = resolve_bounds()?;
                Ok(vec![build_mouse_move_event(px, py, bounds, tag)])
            }
            InputAction::MouseClick {
                x,
                y,
                button,
                clicks,
                display_id,
                normalized,
            } => {
                let (px, py) =
                    resolve_win_target_pixel(*x, *y, *normalized, display_id.as_deref(), displays)?;
                let bounds = resolve_bounds()?;
                Ok(build_mouse_click_events(
                    px, py, *button, *clicks, bounds, tag,
                ))
            }
            InputAction::MouseDrag {
                from_x,
                from_y,
                to_x,
                to_y,
                button,
                display_id,
                normalized,
                ..
            } => {
                let (sx, sy) = resolve_win_target_pixel(
                    *from_x,
                    *from_y,
                    *normalized,
                    display_id.as_deref(),
                    displays,
                )?;
                let (ex, ey) = resolve_win_target_pixel(
                    *to_x,
                    *to_y,
                    *normalized,
                    display_id.as_deref(),
                    displays,
                )?;
                let bounds = resolve_bounds()?;
                let (down_flag, up_flag) = match button {
                    MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
                    MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
                    MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
                };
                let (sdx, sdy) = bounds.normalize_pixel(sx, sy);
                let (edx, edy) = bounds.normalize_pixel(ex, ey);
                Ok(vec![
                    build_mouse_move_event(sx, sy, bounds, tag),
                    WinSendInputEvent::Mouse(WinMouseInput {
                        dx: sdx,
                        dy: sdy,
                        mouse_data: 0,
                        flags: down_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                        extra_info: tag,
                    }),
                    build_mouse_move_event(ex, ey, bounds, tag),
                    WinSendInputEvent::Mouse(WinMouseInput {
                        dx: edx,
                        dy: edy,
                        mouse_data: 0,
                        flags: up_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                        extra_info: tag,
                    }),
                ])
            }
            InputAction::MouseScroll {
                x,
                y,
                delta_x,
                delta_y,
                display_id,
                normalized,
            } => {
                let (px, py) =
                    resolve_win_target_pixel(*x, *y, *normalized, display_id.as_deref(), displays)?;
                let bounds = resolve_bounds()?;
                let (dx, dy) = bounds.normalize_pixel(px, py);
                let mut events = vec![build_mouse_move_event(px, py, bounds, tag)];
                if *delta_y != 0 {
                    events.push(WinSendInputEvent::Mouse(WinMouseInput {
                        dx,
                        dy,
                        mouse_data: delta_y.saturating_mul(WHEEL_DELTA),
                        flags: MOUSEEVENTF_WHEEL | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                        extra_info: tag,
                    }));
                }
                if *delta_x != 0 {
                    events.push(WinSendInputEvent::Mouse(WinMouseInput {
                        dx,
                        dy,
                        mouse_data: delta_x.saturating_mul(WHEEL_DELTA),
                        flags: MOUSEEVENTF_HWHEEL | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                        extra_info: tag,
                    }));
                }
                Ok(events)
            }
            InputAction::TypeText { text } => Ok(build_utf16_text_events(text, tag).1),
            InputAction::KeyCombo { key, modifiers } => {
                let (vk, is_ext) = lookup_win_vk(key).ok_or_else(|| {
                    DriverError::InvalidInput(format!("unsupported Windows key name: {key}"))
                })?;
                let mut events = Vec::with_capacity((modifiers.len() + 1) * 2);
                for &m in modifiers {
                    let (mvk, mext) = modifier_to_vk(m);
                    events.push(WinSendInputEvent::Keyboard(WinKeybdInput {
                        vk: mvk,
                        scan: 0,
                        flags: if mext { KEYEVENTF_EXTENDEDKEY } else { 0 },
                        extra_info: tag,
                    }));
                }
                let base_flag = if is_ext { KEYEVENTF_EXTENDEDKEY } else { 0 };
                events.push(WinSendInputEvent::Keyboard(WinKeybdInput {
                    vk,
                    scan: 0,
                    flags: base_flag,
                    extra_info: tag,
                }));
                events.push(WinSendInputEvent::Keyboard(WinKeybdInput {
                    vk,
                    scan: 0,
                    flags: base_flag | KEYEVENTF_KEYUP,
                    extra_info: tag,
                }));
                for &m in modifiers.iter().rev() {
                    let (mvk, mext) = modifier_to_vk(m);
                    events.push(WinSendInputEvent::Keyboard(WinKeybdInput {
                        vk: mvk,
                        scan: 0,
                        flags: KEYEVENTF_KEYUP | if mext { KEYEVENTF_EXTENDEDKEY } else { 0 },
                        extra_info: tag,
                    }));
                }
                Ok(events)
            }
        }
    }
}

#[cfg(windows)]
fn query_process_token_elevation(pid: u32) -> Option<bool> {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED, HANDLE};
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, OpenProcess, OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    debug_assert_eq!(ERROR_ACCESS_DENIED, WIN32_ERROR_ACCESS_DENIED);

    let own = pid == std::process::id();
    let proc_handle = if own {
        unsafe { GetCurrentProcess() }
    } else {
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h.is_null() {
            return elevation_from_win32_error(unsafe { GetLastError() });
        }
        h
    };

    let mut token: HANDLE = std::ptr::null_mut();
    let opened = unsafe { OpenProcessToken(proc_handle, TOKEN_QUERY, &mut token) };
    let open_token_err = if opened == 0 || token.is_null() {
        unsafe { GetLastError() }
    } else {
        0
    };
    if !own {
        unsafe { CloseHandle(proc_handle) };
    }
    if opened == 0 || token.is_null() {
        return elevation_from_win32_error(open_token_err);
    }

    let mut elev = TOKEN_ELEVATION { TokenIsElevated: 0 };
    let mut ret_len = 0u32;
    let ok = unsafe {
        GetTokenInformation(
            token,
            TokenElevation,
            (&mut elev as *mut TOKEN_ELEVATION).cast(),
            std::mem::size_of::<TOKEN_ELEVATION>() as u32,
            &mut ret_len,
        )
    };
    let info_err = if ok == 0 {
        unsafe { GetLastError() }
    } else {
        0
    };
    unsafe { CloseHandle(token) };
    if ok == 0 {
        return elevation_from_win32_error(info_err);
    }
    Some(elev.TokenIsElevated != 0)
}

#[cfg(windows)]
fn query_foreground_target_info() -> (Option<u32>, String) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.is_null() {
        return (None, String::new());
    }
    let mut pid = 0u32;
    unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
    if pid == 0 {
        return (None, String::new());
    }

    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return (Some(pid), String::new());
    }
    let mut buf = [0u16; 512];
    let mut len = buf.len() as u32;
    let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) };
    unsafe { CloseHandle(handle) };
    let exe = if ok != 0 && len > 0 {
        String::from_utf16_lossy(&buf[..len as usize])
    } else {
        String::new()
    };
    (Some(pid), exe)
}

#[cfg(windows)]
fn to_win32_input(ev: WinSendInputEvent) -> windows_sys::Win32::UI::Input::KeyboardAndMouse::INPUT {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        MapVirtualKeyW, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT,
        KEYEVENTF_EXTENDEDKEY as WIN_EXT, KEYEVENTF_UNICODE as WIN_UNI, MAPVK_VK_TO_VSC_EX,
        MOUSEINPUT,
    };

    match ev {
        WinSendInputEvent::Mouse(m) => INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: m.dx,
                    dy: m.dy,
                    mouseData: m.mouse_data as u32,
                    dwFlags: m.flags,
                    time: 0,
                    dwExtraInfo: m.extra_info,
                },
            },
        },
        WinSendInputEvent::Keyboard(k) => {
            let mut flags = k.flags;
            let mut scan = k.scan;
            if (flags & WIN_UNI) == 0 && k.vk != 0 {
                let vsc_ex = unsafe { MapVirtualKeyW(u32::from(k.vk), MAPVK_VK_TO_VSC_EX) };
                if scan == 0 {
                    scan = (vsc_ex & 0xFF) as u16;
                }
                if is_extended_scancode(vsc_ex) {
                    flags |= WIN_EXT;
                }
            }
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: k.vk,
                        wScan: scan,
                        dwFlags: flags,
                        time: 0,
                        dwExtraInfo: k.extra_info,
                    },
                },
            }
        }
    }
}

#[cfg(windows)]
fn send_win32_inputs(events: &[WinSendInputEvent]) -> usize {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{SendInput, INPUT};
    if events.is_empty() {
        return 0;
    }
    let raw: Vec<INPUT> = events.iter().copied().map(to_win32_input).collect();
    unsafe { SendInput(raw.len() as u32, raw.as_ptr(), std::mem::size_of::<INPUT>() as i32) as usize }
}

impl NativeInputDriver for WinInputDriver {
    fn dispatch(&self, action: &InputAction, displays: &[DisplayInfo]) -> Result<(), DriverError> {
        if !self.flags.native_driver {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_DRIVER));
        }
        if self.is_secure_input_active() {
            return Err(DriverError::SecureInputActive);
        }

        #[cfg(windows)]
        {
            use crate::windows::dpi::PerMonitorDpiGuard;
            let _dpi = PerMonitorDpiGuard::enter();

            let (fg_pid, fg_exe) = query_foreground_target_info();
            let self_elevated = query_process_token_elevation(std::process::id()).unwrap_or(false);
            if let Some(target_pid) = fg_pid {
                let target_elevated = query_process_token_elevation(target_pid).unwrap_or(false);
                check_uipi_elevation(
                    self_elevated,
                    target_elevated,
                    (!fg_exe.is_empty()).then_some(fg_exe.as_str()),
                )?;
            }

            if let InputAction::TypeText { text } = action {
                let tag = self.extra_info_tag();
                let (units, events) = build_utf16_text_events(text, tag);
                let pacing_ms = notepad_pacing_delay_ms(&fg_exe);
                if pacing_ms > 0 {
                    for (idx, chunk) in events.chunks(2).enumerate() {
                        let sent = send_win32_inputs(chunk);
                        if sent < chunk.len() {
                            let recovery = utf16_recovery_keyups_tagged(sent, &units[idx..=idx], tag);
                            if !recovery.is_empty() {
                                let rec_events: Vec<WinSendInputEvent> = recovery
                                    .into_iter()
                                    .map(WinSendInputEvent::Keyboard)
                                    .collect();
                                let _ = send_win32_inputs(&rec_events);
                            }
                            return Err(DriverError::ElevatedTargetBlocked(
                                "SendInput partially blocked by UIPI during paced typing"
                                    .to_string(),
                            ));
                        }
                        std::thread::sleep(std::time::Duration::from_millis(pacing_ms));
                    }
                    return Ok(());
                }

                let sent = send_win32_inputs(&events);
                if sent < events.len() {
                    let recovery = utf16_recovery_keyups_tagged(sent, &units, tag);
                    if !recovery.is_empty() {
                        let rec_events: Vec<WinSendInputEvent> = recovery
                            .into_iter()
                            .map(WinSendInputEvent::Keyboard)
                            .collect();
                        let _ = send_win32_inputs(&rec_events);
                    }
                    return Err(DriverError::ElevatedTargetBlocked(format!(
                        "SendInput accepted {sent}/{} UTF-16 events; recovery keyup dispatched",
                        events.len()
                    )));
                }
                return Ok(());
            }

            let events = self.plan_action(action, displays, None)?;
            let sent = send_win32_inputs(&events);
            if sent < events.len() {
                return Err(DriverError::Backend(format!(
                    "SendInput sent only {sent}/{} events",
                    events.len()
                )));
            }
            Ok(())
        }

        #[cfg(not(windows))]
        {
            let _ = (action, displays);
            Err(DriverError::Unsupported(
                "WinInputDriver requires Windows".to_string(),
            ))
        }
    }

    fn accessibility_permission(&self) -> PermissionState {
        #[cfg(windows)]
        {
            PermissionState::Granted
        }
        #[cfg(not(windows))]
        {
            PermissionState::Unknown
        }
    }

    fn is_secure_input_active(&self) -> bool {
        is_focused_element_password()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_utf16_uipi_recovery_emits_matching_keyup_on_odd_sent_count() {
        let units: Vec<u16> = "Hi🚀".encode_utf16().collect();
        // 'H', 'i', high-surrogate 0xD83D, low-surrogate 0xDE80 -> 4 UTF-16 units = 8 events.
        assert_eq!(units.len(), 4);

        // Even counts (0, 2, 4, 8): every down already had its matching up -> no recovery needed.
        assert!(utf16_recovery_keyups(0, &units).is_empty());
        assert!(utf16_recovery_keyups(2, &units).is_empty());
        assert!(utf16_recovery_keyups(8, &units).is_empty());

        // Odd count 1: unit[0] ('H') went DOWN without UP -> emit KEYUP for 'H'.
        let r1 = utf16_recovery_keyups(1, &units);
        assert_eq!(r1.len(), 1);
        assert_eq!(r1[0].scan, b'H' as u16);
        assert_eq!(r1[0].flags, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP);

        // Odd count 5: unit[2] (0xD83D high surrogate) went DOWN without UP -> emit KEYUP for 0xD83D!
        let r5 = utf16_recovery_keyups(5, &units);
        assert_eq!(r5.len(), 1);
        assert_eq!(r5[0].scan, 0xD83D);
        assert_eq!(r5[0].flags, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP);

        // Out-of-bounds odd count safely returns empty.
        assert!(utf16_recovery_keyups(99, &units).is_empty());
    }

    #[test]
    fn notepad_pacing_returns_15ms_only_for_notepad_exe() {
        assert_eq!(notepad_pacing_delay_ms("notepad.exe"), 15);
        assert_eq!(
            notepad_pacing_delay_ms(r"C:\Windows\System32\NOTEPAD.EXE"),
            15
        );
        assert_eq!(notepad_pacing_delay_ms("C:/Windows/notepad.exe"), 15);
        assert_eq!(notepad_pacing_delay_ms("code.exe"), 0);
        assert_eq!(notepad_pacing_delay_ms("notepad++.exe"), 0);
        assert_eq!(notepad_pacing_delay_ms(""), 0);
    }

    #[test]
    fn uipi_token_elevation_precheck_blocks_unelevated_to_elevated_with_structured_error() {
        assert!(should_block_uipi(false, true));
        assert!(!should_block_uipi(false, false));
        assert!(!should_block_uipi(true, false));
        assert!(!should_block_uipi(true, true));

        assert_eq!(
            check_uipi_elevation(false, true, Some("Taskmgr.exe")),
            Err(DriverError::ElevatedTargetBlocked("Taskmgr.exe".to_string()))
        );
        assert_eq!(check_uipi_elevation(true, true, Some("Taskmgr.exe")), Ok(()));
        assert_eq!(check_uipi_elevation(false, false, Some("chrome.exe")), Ok(()));
    }

    #[test]
    fn uipi_access_denied_on_target_probe_fails_closed_as_elevated() {
        // ERROR_ACCESS_DENIED (5) on OpenProcess / OpenProcessToken MUST treat the target
        // as elevated (Some(true)) so unelevated callers fail closed with ElevatedTargetBlocked.
        let elevated = elevation_from_win32_error(WIN32_ERROR_ACCESS_DENIED);
        assert_eq!(elevated, Some(true));
        assert_eq!(
            check_uipi_elevation(false, elevated.unwrap_or(false), None),
            Err(DriverError::ElevatedTargetBlocked(
                "Administrator window".to_string()
            ))
        );

        // Non-access-denied errors (e.g. ERROR_INVALID_PARAMETER = 87 when a process exited)
        // return None rather than falsely claiming elevation.
        assert_eq!(elevation_from_win32_error(87), None);
        assert_eq!(
            check_uipi_elevation(false, elevation_from_win32_error(87).unwrap_or(false), None),
            Ok(())
        );
    }

    #[test]
    fn extended_scancode_and_uwp_corewindow_routing_classification() {
        // Extended keys: 0xE0 prefix (e.g. Up arrow 0xE048, Delete 0xE053, RCtrl 0xE01D) and Pause 0xE11D.
        assert!(is_extended_scancode(0xE048));
        assert!(is_extended_scancode(0xE053));
        assert!(is_extended_scancode(0xE11D));
        // Standard keys without 0xE0/0xE1 prefix.
        assert!(!is_extended_scancode(0x001E));
        assert!(!is_extended_scancode(0x0000));

        // UWP ApplicationFrameHost -> CoreWindow child routing.
        assert_eq!(
            classify_uwp_window_routing(
                r"C:\Windows\System32\ApplicationFrameHost.exe",
                "ApplicationFrameWindow",
                true
            ),
            UwpRoutingTarget::CoreWindowChild {
                host_exe: "applicationframehost.exe".to_string()
            }
        );
        // Already targeting CoreWindow directly or normal Win32 HWND.
        assert_eq!(
            classify_uwp_window_routing(
                "CalculatorApp.exe",
                "Windows.UI.Core.CoreWindow",
                false
            ),
            UwpRoutingTarget::DirectHwnd
        );
        assert_eq!(
            classify_uwp_window_routing("chrome.exe", "Chrome_WidgetWin_1", false),
            UwpRoutingTarget::DirectHwnd
        );
    }

    #[test]
    fn send_input_builder_uses_virtualdesk_tag_and_honors_kill_switch() {
        let disabled = WinInputDriver::with_pid_and_flags(
            4242,
            RuntimeFeatureFlags {
                native_driver: false,
                ..RuntimeFeatureFlags::default()
            },
        );
        assert!(!disabled.is_native_driver_enabled());
        assert_eq!(
            disabled.dispatch(
                &InputAction::TypeText {
                    text: "hello".to_string()
                },
                &[]
            ),
            Err(DriverError::DisabledByFlag(ENV_NATIVE_DRIVER))
        );

        let driver = WinInputDriver::with_pid_and_flags(4242, RuntimeFeatureFlags::default());
        let expected_tag = event_tag_for_pid(4242) as usize;
        assert_eq!(driver.extra_info_tag(), expected_tag);

        let bounds = VirtualDesktopBounds::new(-1920, 0, 3840, 1080);
        let events = driver
            .plan_action(
                &InputAction::MouseClick {
                    x: 0.0,
                    y: 540.0,
                    button: MouseButton::Left,
                    clicks: 1,
                    display_id: None,
                    normalized: false,
                },
                &[],
                Some(bounds),
            )
            .expect("plan click");
        assert_eq!(events.len(), 3);
        for ev in &events {
            match ev {
                WinSendInputEvent::Mouse(m) => {
                    assert_ne!(m.flags & MOUSEEVENTF_VIRTUALDESK, 0);
                    assert_ne!(m.flags & MOUSEEVENTF_ABSOLUTE, 0);
                    assert_eq!(m.extra_info, expected_tag);
                    assert_eq!(m.dx, 32_776);
                }
                WinSendInputEvent::Keyboard(_) => panic!("expected mouse event"),
            }
        }
    }
}
