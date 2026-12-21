//! macOS native synthetic HID input driver (`MacInputDriver`).
//!
//! Features:
//! - Tagged synthetic `CGEvent` builder stamping `PRAISONAI_EVENT_TAG_PREFIX | pid` on
//!   `kCGEventSourceUserData` (`CGEventField::EventSourceUserData`) so preemption taps
//!   ignore our own synthetic input and ConfirmPill/HUD drop self-clicks.
//! - Sets `localEventsSuppressionInterval = 0.0` on the private `CGEventSource` so rapid
//!   automation does not suppress physical user mouse/keyboard takeover events.
//! - Supports `postToPid` targeting with window fields `91` (`MouseEventWindowUnderMousePointer`)
//!   and `92` (`MouseEventWindowUnderMousePointerThatCanHandleThisEvent`).
//! - Accurate `NORM1000` -> mixed-DPI display point conversion.
//! - Fail-closed block when OS Secure Event Input (`IsSecureEventInputEnabled`) is active.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::driver::{
    DisplayInfo, DriverError, InputAction, NativeInputDriver, PermissionState,
    RuntimeFeatureFlags, ENV_NATIVE_DRIVER,
};
#[cfg(target_os = "macos")]
use crate::driver::{KeyModifier, MouseButton};
use crate::macos::capture::find_display_by_id;
use crate::macos::keyboard::KeyLayout;
#[cfg(target_os = "macos")]
use crate::macos::keyboard::{
    chunk_utf16_for_cgevent, lookup_virtual_keycode, DEFAULT_CGEVENT_MAX_UTF16_UNITS,
};
use crate::macos::permissions::check_accessibility_permission;
use crate::macos::security::is_secure_event_input_enabled;
use crate::schema::event_tag_for_pid;

/// CGEvent field `91` (`kCGMouseEventWindowUnderMousePointer`).
pub const CGEVENT_FIELD_WINDOW_UNDER_POINTER: i64 = 91;

/// CGEvent field `92` (`kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent`).
pub const CGEVENT_FIELD_WINDOW_HANDLE_EVENT: i64 = 92;

/// Zero suppression interval so physical user HID input is never suppressed after synthetic posts.
pub const LOCAL_EVENTS_SUPPRESSION_INTERVAL_SECS: f64 = 0.0;

/// Dwell duration between synthetic mouse-down and mouse-up so Chromium/Electron/macOS buttons
/// never drop zero-delay clicks.
pub const CLICK_HOLD_DURATION_MS: u64 = 12;

/// Pre-click hover settle duration after cursor landing so macOS hover menus, Finder,
/// and Electron targets reliably register the subsequent click.
pub const CLICK_HOVER_SETTLE_MS: u64 = 30;

/// Reduced pre-click hover settle duration when `PRAISONAI_INSTANT_CURSOR=1` or Reduce Motion
/// is active.
pub const CLICK_HOVER_SETTLE_INSTANT_MS: u64 = 4;

/// Pre-drag hold duration after `MouseDown` before the first drag delta so macOS/Finder/Electron
/// targets latch drag selection reliably.
pub const DRAG_PRESS_HOLD_MS: u64 = 25;

/// Delay between consecutive taps in a synthetic double/triple click.
pub const MULTI_CLICK_GAP_MS: u64 = 25;

/// Settle dwell after synthetic `MouseMoved` before posting `MouseScroll` so WindowServer
/// routes the wheel event to the newly targeted monitor/window.
pub const SCROLL_MOVE_SETTLE_MS: u64 = 6;

/// Environment variable (`"1"`) opting out of smooth cursor glide in favor of 1-step jumps.
pub const ENV_INSTANT_CURSOR: &str = "PRAISONAI_INSTANT_CURSOR";

/// Smooth cursor glide frame step interval in milliseconds (~120 Hz).
pub const CURSOR_GLIDE_STEP_MS: u64 = 8;

/// Minimum non-zero smooth cursor glide duration in milliseconds.
pub const CURSOR_GLIDE_MIN_DURATION_MS: u64 = 90;

/// Maximum smooth cursor glide duration in milliseconds.
pub const CURSOR_GLIDE_MAX_DURATION_MS: u64 = 260;

/// Distance threshold (in macOS points) below which cursor moves jump directly in 1 step.
pub const CURSOR_GLIDE_INSTANT_THRESHOLD_PT: f64 = 4.0;

/// Compute a Fitts-like smooth cursor glide duration (ms) from Euclidean travel distance (pt).
///
/// Returns `0` for non-finite distances or sub-threshold moves (`< 4.0 pt`) so tiny nudges
/// jump immediately; otherwise scales logarithmically within `[90, 260]` ms so short hops feel
/// snappy and cross-monitor sweeps feel visibly fluid (~220 ms).
pub fn cursor_glide_duration_ms(distance_pt: f64) -> u64 {
    if !distance_pt.is_finite() || distance_pt < CURSOR_GLIDE_INSTANT_THRESHOLD_PT {
        return 0;
    }
    let raw = 55.0 + 22.0 * (1.0 + distance_pt / 8.0).log2();
    (raw.round() as u64).clamp(CURSOR_GLIDE_MIN_DURATION_MS, CURSOR_GLIDE_MAX_DURATION_MS)
}

/// Generate a minimum-jerk cursor trajectory from `from` to `to` sampled at `step_ms`.
///
/// Uses the classic minimum-jerk easing polynomial `e(t) = t^3 * (10 - 15t + 6t^2)` for
/// `t in [0, 1]`, guaranteeing exact endpoints, smooth ease-in/ease-out velocity, and a single
/// target point `vec![to]` for zero-distance or zero-duration moves.
pub fn minimum_jerk_points(
    from: (f64, f64),
    to: (f64, f64),
    duration_ms: u64,
    step_ms: u64,
) -> Vec<(f64, f64)> {
    if !from.0.is_finite() || !from.1.is_finite() || !to.0.is_finite() || !to.1.is_finite() {
        return vec![to];
    }
    let dx = to.0 - from.0;
    let dy = to.1 - from.1;
    let dist = dx.hypot(dy);
    if dist < 1e-6 || duration_ms == 0 || step_ms == 0 {
        return vec![to];
    }
    let steps = (duration_ms / step_ms).max(1);
    let mut points = Vec::with_capacity(steps as usize + 1);
    points.push(from);
    for i in 1..steps {
        let t = (i as f64) / (steps as f64);
        let ease = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
        points.push((from.0 + dx * ease, from.1 + dy * ease));
    }
    points.push(to);
    points
}

/// macOS virtual keycode for Return (`kVK_Return = 0x24`).
pub const MACOS_KEYCODE_RETURN: u16 = 0x24;

/// macOS virtual keycode for Tab (`kVK_Tab = 0x30`).
pub const MACOS_KEYCODE_TAB: u16 = 0x30;

/// Segmented text dispatch step separating raw Unicode chunks from Return/Tab hardware keycodes.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TypeTextSegment {
    Unicode(String),
    ReturnKey,
    TabKey,
}

/// Split text for `TypeText` so `\n` (and `\r\n`) dispatch as Return (`0x24`) and `\t` dispatches
/// as Tab (`0x30`) rather than `CGEventKeyboardSetUnicodeString` with keycode 0.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn split_type_text_segments(text: &str) -> Vec<TypeTextSegment> {
    let mut segments = Vec::new();
    let mut buf = String::new();
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                if !buf.is_empty() {
                    segments.push(TypeTextSegment::Unicode(std::mem::take(&mut buf)));
                }
                segments.push(TypeTextSegment::ReturnKey);
            }
            '\n' => {
                if !buf.is_empty() {
                    segments.push(TypeTextSegment::Unicode(std::mem::take(&mut buf)));
                }
                segments.push(TypeTextSegment::ReturnKey);
            }
            '\t' => {
                if !buf.is_empty() {
                    segments.push(TypeTextSegment::Unicode(std::mem::take(&mut buf)));
                }
                segments.push(TypeTextSegment::TabKey);
            }
            other => buf.push(other),
        }
    }

    if !buf.is_empty() {
        segments.push(TypeTextSegment::Unicode(buf));
    }
    segments
}

/// Pure metadata attached to every synthetic macOS `CGEvent` emitted by [`MacInputDriver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntheticEventMeta {
    pub source_user_data: i64,
    pub local_events_suppression_interval: f64,
    pub target_pid: Option<u32>,
    pub target_window_number: Option<i64>,
}

impl SyntheticEventMeta {
    /// Build metadata tagged with `PRAISONAI_EVENT_TAG_PREFIX | emitter_pid` and zero
    /// local event suppression interval.
    pub const fn for_emitter(
        emitter_pid: u32,
        target_pid: Option<u32>,
        target_window_number: Option<i64>,
    ) -> Self {
        Self {
            source_user_data: event_tag_for_pid(emitter_pid),
            local_events_suppression_interval: LOCAL_EVENTS_SUPPRESSION_INTERVAL_SECS,
            target_pid,
            target_window_number,
        }
    }
}

/// Convert an action coordinate (either raw OS points or `NORM1000` `[0.0, 1000.0]`) into
/// virtual desktop point coordinates using the requested or primary display.
pub fn resolve_target_point(
    x: f64,
    y: f64,
    normalized: bool,
    display_id: Option<&str>,
    displays: &[DisplayInfo],
) -> Result<(f64, f64), DriverError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(DriverError::InvalidInput(
            "target coordinates must be finite".to_string(),
        ));
    }

    if !normalized {
        return Ok((x, y));
    }

    if displays.is_empty() {
        return Err(DriverError::InvalidInput(
            "cannot convert NORM1000 coordinates without at least one DisplayInfo".to_string(),
        ));
    }

    let display = find_display_by_id(displays, display_id).ok_or_else(|| {
        DriverError::InvalidInput(format!(
            "unknown display_id: {}",
            display_id.unwrap_or("primary")
        ))
    })?;

    Ok(display.norm1000_to_point(x, y))
}

/// Native macOS synthetic HID input driver.
#[derive(Debug, Clone)]
pub struct MacInputDriver {
    emitter_pid: u32,
    layout: KeyLayout,
    target_pid: Option<u32>,
    target_window_number: Option<i64>,
    flags: RuntimeFeatureFlags,
    cancel_flag: Option<Arc<AtomicBool>>,
}

impl Default for MacInputDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl MacInputDriver {
    pub fn new() -> Self {
        Self::with_flags(RuntimeFeatureFlags::from_env())
    }

    pub fn with_flags(flags: RuntimeFeatureFlags) -> Self {
        Self {
            emitter_pid: std::process::id(),
            layout: KeyLayout::AnsiUs,
            target_pid: None,
            target_window_number: None,
            flags,
            cancel_flag: None,
        }
    }

    /// Configure the active keyboard layout (ANSI US / French AZERTY / JIS CJK).
    pub fn with_layout(mut self, layout: KeyLayout) -> Self {
        self.layout = layout;
        self
    }

    /// Configure Private Mode `postToPid` routing and fields `91`/`92` window targeting.
    pub fn with_private_target(mut self, pid: u32, window_number: Option<i64>) -> Self {
        self.target_pid = Some(pid);
        self.target_window_number = window_number;
        self
    }

    /// Attach a shared emergency-stop / cancellation flag checked before posting
    /// synthetic events and after inter-event dwells (such as scroll move settle).
    pub fn with_cancel_flag(mut self, cancel_flag: Arc<AtomicBool>) -> Self {
        self.cancel_flag = Some(cancel_flag);
        self
    }

    /// Inspect the synthetic event metadata stamped on all emitted `CGEvent`s.
    pub const fn synthetic_event_meta(&self) -> SyntheticEventMeta {
        SyntheticEventMeta::for_emitter(self.emitter_pid, self.target_pid, self.target_window_number)
    }

    /// Return `true` when `PRAISONAI_NATIVE_DRIVER` is enabled.
    pub const fn is_native_driver_enabled(&self) -> bool {
        self.flags.native_driver
    }
}

/// Fail-closed Accessibility permission guard enforced before posting any synthetic `CGEvent`.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn require_accessibility_permission(state: PermissionState) -> Result<(), DriverError> {
    if state == PermissionState::Granted {
        Ok(())
    } else {
        Err(DriverError::PermissionDenied(
            "macOS Accessibility permission is required to move the mouse or type. Grant Accessibility to PraisonAI in System Settings → Privacy & Security → Accessibility.".to_string(),
        ))
    }
}

impl NativeInputDriver for MacInputDriver {
    fn dispatch(&self, action: &InputAction, displays: &[DisplayInfo]) -> Result<(), DriverError> {
        if !self.flags.native_driver {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_DRIVER));
        }
        if is_cancelled(self.cancel_flag.as_deref()) {
            return Err(DriverError::Backend(
                "emergency stop active — input cancelled".to_string(),
            ));
        }
        if self.is_secure_input_active() {
            return Err(DriverError::SecureInputActive);
        }

        #[cfg(target_os = "macos")]
        {
            require_accessibility_permission(self.accessibility_permission())?;
            dispatch_macos_action(
                self.synthetic_event_meta(),
                self.layout,
                action,
                displays,
                self.cancel_flag.as_deref(),
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (action, displays);
            Err(DriverError::Unsupported(
                "MacInputDriver requires macOS".to_string(),
            ))
        }
    }

    fn accessibility_permission(&self) -> PermissionState {
        check_accessibility_permission()
    }

    fn is_secure_input_active(&self) -> bool {
        is_secure_event_input_enabled()
    }
}

fn is_cancelled(cancel_flag: Option<&AtomicBool>) -> bool {
    cancel_flag.is_some_and(|flag| flag.load(Ordering::SeqCst))
}

/// Step role in a pre-constructed synthetic event sequence so mid-sequence cancellation
/// never leaves a mouse button or key stuck down.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EventStepKind {
    /// Standalone or intermediate event (e.g. move, drag step, scroll). Safe to abort before posting.
    Normal,
    /// Press event (mouse down / key down). Once posted, its paired `Release` step must still post.
    Press,
    /// Release event (mouse up / key up). Always posted if a `Press` is currently active.
    Release,
}

/// Pre-construct an entire press/intermediate/release event sequence BEFORE posting any event
/// so a `CGEvent` constructor returning `None` can never leave a mouse button or key stuck down.
///
/// Re-checks `cancel_flag` before each step (including after dwells like `SCROLL_MOVE_SETTLE_MS`),
/// aborting cleanly while ensuring any already-pressed button/key still posts its `Release` event.
#[cfg(any(target_os = "macos", test))]
fn dispatch_preconstructed_events<E, FBuild, FPost>(
    cancel_flag: Option<&AtomicBool>,
    build_events: FBuild,
    mut post: FPost,
) -> Result<(), DriverError>
where
    FBuild: FnOnce() -> Result<Vec<(E, std::time::Duration, EventStepKind)>, DriverError>,
    FPost: FnMut(&E),
{
    if is_cancelled(cancel_flag) {
        return Err(DriverError::Backend(
            "emergency stop active — input cancelled".to_string(),
        ));
    }
    let events = build_events()?;
    let mut pressed = false;
    let mut cancelled = false;
    for (ev, sleep_after, kind) in &events {
        if !cancelled && is_cancelled(cancel_flag) {
            cancelled = true;
        }
        if cancelled {
            if pressed && *kind == EventStepKind::Release {
                post(ev);
                pressed = false;
            }
            if !pressed {
                return Err(DriverError::Backend(
                    "emergency stop active — input cancelled".to_string(),
                ));
            }
            continue;
        }
        post(ev);
        match kind {
            EventStepKind::Press => pressed = true,
            EventStepKind::Release => pressed = false,
            EventStepKind::Normal => {}
        }
        if !sleep_after.is_zero() {
            std::thread::sleep(*sleep_after);
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn instant_cursor_enabled() -> bool {
    if std::env::var(ENV_INSTANT_CURSOR).ok().as_deref() == Some("1") {
        return true;
    }
    crate::macos::canvas_layer::system_prefers_reduced_motion()
}

#[cfg(target_os = "macos")]
mod cursor_warp_ffi {
    use objc2_foundation::NSPoint as CGPoint;

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        pub fn CGWarpMouseCursorPosition(new_cursor_position: CGPoint) -> i32;
        pub fn CGAssociateMouseAndMouseCursorPosition(connected: u32) -> i32;
    }
}

#[cfg(target_os = "macos")]
fn dispatch_macos_action(
    meta: SyntheticEventMeta,
    layout: KeyLayout,
    action: &InputAction,
    displays: &[DisplayInfo],
    cancel_flag: Option<&AtomicBool>,
) -> Result<(), DriverError> {
    use objc2_core_graphics::{
        CGEvent, CGEventField, CGEventFlags, CGEventSource, CGEventSourceStateID,
        CGEventTapLocation, CGEventType, CGMouseButton, CGScrollEventUnit,
    };
    use objc2_foundation::NSPoint as CGPoint;

    let source = CGEventSource::new(CGEventSourceStateID::Private).ok_or_else(|| {
        DriverError::Backend("failed to create CGEventSource(Private)".to_string())
    })?;
    CGEventSource::set_local_events_suppression_interval(
        Some(&source),
        meta.local_events_suppression_interval,
    );
    CGEventSource::set_user_data(Some(&source), meta.source_user_data);

    let post_event = |ev: &CGEvent| {
        CGEvent::set_integer_value_field(
            Some(ev),
            CGEventField::EventSourceUserData,
            meta.source_user_data,
        );
        if let Some(win_num) = meta.target_window_number {
            CGEvent::set_integer_value_field(
                Some(ev),
                CGEventField::MouseEventWindowUnderMousePointer,
                win_num,
            );
            CGEvent::set_integer_value_field(
                Some(ev),
                CGEventField::MouseEventWindowUnderMousePointerThatCanHandleThisEvent,
                win_num,
            );
        }
        if let Some(pid) = meta.target_pid {
            CGEvent::post_to_pid(pid as libc::pid_t, Some(ev));
        } else {
            CGEvent::post(CGEventTapLocation::HIDEventTap, Some(ev));
        }
    };

    let post_moved_with_delta =
        |x: f64, y: f64, prev: (f64, f64)| -> Result<(), DriverError> {
            let ev = CGEvent::new_mouse_event(
                Some(&source),
                CGEventType::MouseMoved,
                CGPoint::new(x, y),
                CGMouseButton::Left,
            )
            .ok_or_else(|| {
                DriverError::Backend("failed to create MouseMoved CGEvent".to_string())
            })?;
            CGEvent::set_integer_value_field(
                Some(&ev),
                CGEventField::MouseEventDeltaX,
                (x - prev.0).round() as i64,
            );
            CGEvent::set_integer_value_field(
                Some(&ev),
                CGEventField::MouseEventDeltaY,
                (y - prev.1).round() as i64,
            );
            post_event(&ev);
            Ok(())
        };

    let instant_cursor = instant_cursor_enabled();
    let glide_cursor_to = |px: f64, py: f64| -> Result<(), DriverError> {
        if is_cancelled(cancel_flag) {
            return Err(DriverError::Backend(
                "emergency stop active — input cancelled".to_string(),
            ));
        }
        let current = CGEvent::new(Some(&source)).map(|ev| {
            let loc = CGEvent::location(Some(&ev));
            (loc.x, loc.y)
        });
        let points = if instant_cursor || meta.target_pid.is_some() {
            vec![(px, py)]
        } else if let Some(from) = current {
            let dist = (px - from.0).hypot(py - from.1);
            let dur_ms = cursor_glide_duration_ms(dist);
            minimum_jerk_points(from, (px, py), dur_ms, CURSOR_GLIDE_STEP_MS)
        } else {
            vec![(px, py)]
        };

        let step_sleep = std::time::Duration::from_millis(CURSOR_GLIDE_STEP_MS);
        let mut prev = if points.len() > 1 {
            points[0]
        } else {
            current.unwrap_or((px, py))
        };

        if points.len() > 2 {
            for &(x, y) in &points[1..points.len() - 1] {
                if is_cancelled(cancel_flag) {
                    return Err(DriverError::Backend(
                        "emergency stop active — input cancelled".to_string(),
                    ));
                }
                post_moved_with_delta(x, y, prev)?;
                prev = (x, y);
                std::thread::sleep(step_sleep);
            }
        }

        if is_cancelled(cancel_flag) {
            return Err(DriverError::Backend(
                "emergency stop active — input cancelled".to_string(),
            ));
        }

        // Warp + re-associate on global HID moves so macOS always visually moves the cursor
        // across mixed-DPI monitor seams, then emit a final tagged MouseMoved to update
        // NSTrackingArea and refresh the preemption tap's mouse anchor.
        if meta.target_pid.is_none() {
            unsafe {
                let _ = cursor_warp_ffi::CGWarpMouseCursorPosition(CGPoint::new(px, py));
                let _ = cursor_warp_ffi::CGAssociateMouseAndMouseCursorPosition(1);
            }
        }
        post_moved_with_delta(px, py, prev)
    };

    let hover_settle = std::time::Duration::from_millis(if instant_cursor {
        CLICK_HOVER_SETTLE_INSTANT_MS
    } else {
        CLICK_HOVER_SETTLE_MS
    });

    let map_button = |b: MouseButton| -> (CGMouseButton, CGEventType, CGEventType, CGEventType) {
        match b {
            MouseButton::Left => (
                CGMouseButton::Left,
                CGEventType::LeftMouseDown,
                CGEventType::LeftMouseUp,
                CGEventType::LeftMouseDragged,
            ),
            MouseButton::Right => (
                CGMouseButton::Right,
                CGEventType::RightMouseDown,
                CGEventType::RightMouseUp,
                CGEventType::RightMouseDragged,
            ),
            MouseButton::Middle => (
                CGMouseButton::Center,
                CGEventType::OtherMouseDown,
                CGEventType::OtherMouseUp,
                CGEventType::OtherMouseDragged,
            ),
        }
    };

    match action {
        InputAction::MouseMove {
            x,
            y,
            display_id,
            normalized,
        } => {
            let (px, py) =
                resolve_target_point(*x, *y, *normalized, display_id.as_deref(), displays)?;
            glide_cursor_to(px, py)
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
                resolve_target_point(*x, *y, *normalized, display_id.as_deref(), displays)?;
            let (cg_btn, down_ty, up_ty, _) = map_button(*button);
            let point = CGPoint::new(px, py);
            let click_count = (*clicks).max(1);

            glide_cursor_to(px, py)?;
            if !hover_settle.is_zero() {
                std::thread::sleep(hover_settle);
            }

            // Pre-construct every (down, up) pair before posting any down event so a
            // CGEvent constructor returning None can never leave a button stuck.
            let hold_sleep = std::time::Duration::from_millis(CLICK_HOLD_DURATION_MS);
            let gap_sleep = std::time::Duration::from_millis(MULTI_CLICK_GAP_MS);
            dispatch_preconstructed_events(
                cancel_flag,
                || {
                    let mut events = Vec::with_capacity(usize::from(click_count) * 2);
                    for click_idx in 1..=click_count {
                        let down =
                            CGEvent::new_mouse_event(Some(&source), down_ty, point, cg_btn)
                                .ok_or_else(|| {
                                    DriverError::Backend(
                                        "failed to create mouse down CGEvent".to_string(),
                                    )
                                })?;
                        CGEvent::set_integer_value_field(
                            Some(&down),
                            CGEventField::MouseEventClickState,
                            i64::from(click_idx),
                        );

                        let up = CGEvent::new_mouse_event(Some(&source), up_ty, point, cg_btn)
                            .ok_or_else(|| {
                                DriverError::Backend(
                                    "failed to create mouse up CGEvent".to_string(),
                                )
                            })?;
                        CGEvent::set_integer_value_field(
                            Some(&up),
                            CGEventField::MouseEventClickState,
                            i64::from(click_idx),
                        );
                        events.push((down, hold_sleep, EventStepKind::Press));
                        let after_up = if click_idx < click_count {
                            gap_sleep
                        } else {
                            std::time::Duration::ZERO
                        };
                        events.push((up, after_up, EventStepKind::Release));
                    }
                    Ok(events)
                },
                |ev| post_event(ev),
            )
        }
        InputAction::MouseDrag {
            from_x,
            from_y,
            to_x,
            to_y,
            button,
            duration_ms,
            display_id,
            normalized,
        } => {
            let (sx, sy) = resolve_target_point(
                *from_x,
                *from_y,
                *normalized,
                display_id.as_deref(),
                displays,
            )?;
            let (ex, ey) =
                resolve_target_point(*to_x, *to_y, *normalized, display_id.as_deref(), displays)?;
            let (cg_btn, down_ty, up_ty, drag_ty) = map_button(*button);

            glide_cursor_to(sx, sy)?;
            if !hover_settle.is_zero() {
                std::thread::sleep(hover_settle);
            }

            let steps = (*duration_ms / 16).clamp(1, 30);
            let step_sleep = if steps > 0 && *duration_ms > 0 {
                std::time::Duration::from_millis((*duration_ms / steps).min(50))
            } else {
                std::time::Duration::ZERO
            };
            let drag_press_hold = std::time::Duration::from_millis(DRAG_PRESS_HOLD_MS);

            // Pre-construct down, all bounded intermediate drag events, and up BEFORE posting
            // down so a constructor failure can never leave a button stuck down.
            dispatch_preconstructed_events(
                cancel_flag,
                || {
                    let mut events = Vec::with_capacity(steps as usize + 2);
                    let down = CGEvent::new_mouse_event(
                        Some(&source),
                        down_ty,
                        CGPoint::new(sx, sy),
                        cg_btn,
                    )
                    .ok_or_else(|| {
                        DriverError::Backend("failed to create drag down CGEvent".to_string())
                    })?;
                    events.push((down, drag_press_hold, EventStepKind::Press));

                    let mut prev_x = sx;
                    let mut prev_y = sy;
                    for step in 1..=steps {
                        let t = step as f64 / steps as f64;
                        let ix = sx + (ex - sx) * t;
                        let iy = sy + (ey - sy) * t;
                        let drag = CGEvent::new_mouse_event(
                            Some(&source),
                            drag_ty,
                            CGPoint::new(ix, iy),
                            cg_btn,
                        )
                        .ok_or_else(|| {
                            DriverError::Backend("failed to create mouse drag CGEvent".to_string())
                        })?;
                        CGEvent::set_integer_value_field(
                            Some(&drag),
                            CGEventField::MouseEventDeltaX,
                            (ix - prev_x).round() as i64,
                        );
                        CGEvent::set_integer_value_field(
                            Some(&drag),
                            CGEventField::MouseEventDeltaY,
                            (iy - prev_y).round() as i64,
                        );
                        prev_x = ix;
                        prev_y = iy;
                        events.push((drag, step_sleep, EventStepKind::Normal));
                    }

                    let up = CGEvent::new_mouse_event(
                        Some(&source),
                        up_ty,
                        CGPoint::new(ex, ey),
                        cg_btn,
                    )
                    .ok_or_else(|| {
                        DriverError::Backend("failed to create drag up CGEvent".to_string())
                    })?;
                    events.push((up, std::time::Duration::ZERO, EventStepKind::Release));
                    Ok(events)
                },
                |ev| post_event(ev),
            )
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
                resolve_target_point(*x, *y, *normalized, display_id.as_deref(), displays)?;
            let settle_sleep = std::time::Duration::from_millis(SCROLL_MOVE_SETTLE_MS);
            glide_cursor_to(px, py)?;
            if !settle_sleep.is_zero() {
                std::thread::sleep(settle_sleep);
            }
            dispatch_preconstructed_events(
                cancel_flag,
                || {
                    let scroll = CGEvent::new_scroll_wheel_event2(
                        Some(&source),
                        CGScrollEventUnit::Pixel,
                        2,
                        *delta_y,
                        *delta_x,
                        0,
                    )
                    .ok_or_else(|| {
                        DriverError::Backend("failed to create scroll CGEvent".to_string())
                    })?;
                    Ok(vec![(scroll, std::time::Duration::ZERO, EventStepKind::Normal)])
                },
                |ev| post_event(ev),
            )
        }
        InputAction::TypeText { text } => {
            for segment in split_type_text_segments(text) {
                match segment {
                    TypeTextSegment::ReturnKey | TypeTextSegment::TabKey => {
                        let keycode = match segment {
                            TypeTextSegment::ReturnKey => MACOS_KEYCODE_RETURN,
                            TypeTextSegment::TabKey => MACOS_KEYCODE_TAB,
                            TypeTextSegment::Unicode(_) => unreachable!(),
                        };
                        dispatch_preconstructed_events(
                            cancel_flag,
                            || {
                                let down =
                                    CGEvent::new_keyboard_event(Some(&source), keycode, true)
                                        .ok_or_else(|| {
                                            DriverError::Backend(
                                                "failed to create control keydown CGEvent"
                                                    .to_string(),
                                            )
                                        })?;
                                CGEvent::set_flags(Some(&down), CGEventFlags(0));

                                let up =
                                    CGEvent::new_keyboard_event(Some(&source), keycode, false)
                                        .ok_or_else(|| {
                                            DriverError::Backend(
                                                "failed to create control keyup CGEvent"
                                                    .to_string(),
                                            )
                                        })?;
                                CGEvent::set_flags(Some(&up), CGEventFlags(0));

                                Ok(vec![
                                    (down, std::time::Duration::ZERO, EventStepKind::Press),
                                    (up, std::time::Duration::ZERO, EventStepKind::Release),
                                ])
                            },
                            |ev| post_event(ev),
                        )?;
                    }
                    TypeTextSegment::Unicode(seg_text) => {
                        for chunk in
                            chunk_utf16_for_cgevent(&seg_text, DEFAULT_CGEVENT_MAX_UTF16_UNITS)
                        {
                            // Pre-construct both down and up events before posting down so keyup
                            // construction failure can never leave a key stuck down. Explicitly
                            // clear modifier flags so held modifiers cannot corrupt typed text.
                            dispatch_preconstructed_events(
                                cancel_flag,
                                || {
                                    let down = CGEvent::new_keyboard_event(Some(&source), 0, true)
                                        .ok_or_else(|| {
                                            DriverError::Backend(
                                                "failed to create unicode keydown CGEvent"
                                                    .to_string(),
                                            )
                                        })?;
                                    CGEvent::set_flags(Some(&down), CGEventFlags(0));
                                    unsafe {
                                        CGEvent::keyboard_set_unicode_string(
                                            Some(&down),
                                            chunk.len() as _,
                                            chunk.as_ptr(),
                                        );
                                    }

                                    let up = CGEvent::new_keyboard_event(Some(&source), 0, false)
                                        .ok_or_else(|| {
                                            DriverError::Backend(
                                                "failed to create unicode keyup CGEvent"
                                                    .to_string(),
                                            )
                                        })?;
                                    CGEvent::set_flags(Some(&up), CGEventFlags(0));
                                    unsafe {
                                        CGEvent::keyboard_set_unicode_string(
                                            Some(&up),
                                            chunk.len() as _,
                                            chunk.as_ptr(),
                                        );
                                    }

                                    Ok(vec![
                                        (down, std::time::Duration::ZERO, EventStepKind::Press),
                                        (up, std::time::Duration::ZERO, EventStepKind::Release),
                                    ])
                                },
                                |ev| post_event(ev),
                            )?;
                        }
                    }
                }
            }
            Ok(())
        }
        InputAction::KeyCombo { key, modifiers } => {
            let lookup = lookup_virtual_keycode(key, layout).ok_or_else(|| {
                DriverError::InvalidInput(format!("unsupported macOS key name: {key}"))
            })?;
            let mut flags = CGEventFlags(0);
            for m in modifiers {
                match m {
                    KeyModifier::Shift => flags |= CGEventFlags::MaskShift,
                    KeyModifier::Control => flags |= CGEventFlags::MaskControl,
                    KeyModifier::OptionAlt => flags |= CGEventFlags::MaskAlternate,
                    KeyModifier::CommandSuper => flags |= CGEventFlags::MaskCommand,
                }
            }
            if lookup.needs_shift {
                flags |= CGEventFlags::MaskShift;
            }

            // Pre-construct both down and up before posting down so keyup failure cannot
            // leave the key stuck down.
            dispatch_preconstructed_events(
                cancel_flag,
                || {
                    let down = CGEvent::new_keyboard_event(Some(&source), lookup.keycode, true)
                        .ok_or_else(|| {
                            DriverError::Backend("failed to create keydown CGEvent".to_string())
                        })?;
                    CGEvent::set_flags(Some(&down), flags);

                    let up = CGEvent::new_keyboard_event(Some(&source), lookup.keycode, false)
                        .ok_or_else(|| {
                            DriverError::Backend("failed to create keyup CGEvent".to_string())
                        })?;
                    CGEvent::set_flags(Some(&up), flags);

                    Ok(vec![
                        (down, std::time::Duration::ZERO, EventStepKind::Press),
                        (up, std::time::Duration::ZERO, EventStepKind::Release),
                    ])
                },
                |ev| post_event(ev),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{is_praisonai_event_tag, pid_from_event_tag};

    fn sample_displays() -> Vec<DisplayInfo> {
        vec![
            DisplayInfo {
                id: "display-1".to_string(),
                numeric_id: 1,
                name: "Built-in Retina".to_string(),
                origin_x: 0.0,
                origin_y: 0.0,
                width_pt: 1512.0,
                height_pt: 982.0,
                pixel_width: 3024,
                pixel_height: 1964,
                scale_factor: 2.0,
                is_primary: true,
            },
            DisplayInfo {
                id: "display-2".to_string(),
                numeric_id: 2,
                name: "External 1080p".to_string(),
                origin_x: 1512.0,
                origin_y: -98.0,
                width_pt: 1920.0,
                height_pt: 1080.0,
                pixel_width: 1920,
                pixel_height: 1080,
                scale_factor: 1.0,
                is_primary: false,
            },
        ]
    }

    #[test]
    fn synthetic_event_meta_tags_pid_and_disables_suppression_interval() {
        let meta = SyntheticEventMeta::for_emitter(9876, Some(1234), Some(555));
        assert!(is_praisonai_event_tag(meta.source_user_data));
        assert_eq!(pid_from_event_tag(meta.source_user_data), Some(9876));
        assert_eq!(meta.local_events_suppression_interval, 0.0);
        assert_eq!(meta.target_pid, Some(1234));
        assert_eq!(meta.target_window_number, Some(555));
        assert_eq!(CGEVENT_FIELD_WINDOW_UNDER_POINTER, 91);
        assert_eq!(CGEVENT_FIELD_WINDOW_HANDLE_EVENT, 92);
    }

    #[test]
    fn norm1000_resolves_across_mixed_dpi_displays() {
        let displays = sample_displays();

        // Primary Retina display (2x scale, 1512x982 pt).
        let (x1, y1) = resolve_target_point(500.0, 500.0, true, None, &displays).unwrap();
        assert!((x1 - 756.0).abs() < 1e-6);
        assert!((y1 - 491.0).abs() < 1e-6);

        // Secondary 1x display offset at (1512, -98).
        let (x2, y2) =
            resolve_target_point(250.0, 500.0, true, Some("display-2"), &displays).unwrap();
        assert!((x2 - (1512.0 + 480.0)).abs() < 1e-6);
        assert!((y2 - (-98.0 + 540.0)).abs() < 1e-6);

        // Unified aliases ("primary", "display-main", numeric CG ID, 0-based index).
        let (xp, yp) =
            resolve_target_point(500.0, 500.0, true, Some("primary"), &displays).unwrap();
        assert!((xp - 756.0).abs() < 1e-6);
        assert!((yp - 491.0).abs() < 1e-6);
        let (xm, ym) =
            resolve_target_point(500.0, 500.0, true, Some("display-main"), &displays).unwrap();
        assert!((xm - 756.0).abs() < 1e-6);
        assert!((ym - 491.0).abs() < 1e-6);
        let (xn, yn) = resolve_target_point(250.0, 500.0, true, Some("2"), &displays).unwrap();
        assert!((xn - (1512.0 + 480.0)).abs() < 1e-6);
        assert!((yn - (-98.0 + 540.0)).abs() < 1e-6);
        let (xi, yi) =
            resolve_target_point(500.0, 500.0, true, Some("display-0"), &displays).unwrap();
        assert!((xi - 756.0).abs() < 1e-6);
        assert!((yi - 491.0).abs() < 1e-6);
        assert_eq!(SCROLL_MOVE_SETTLE_MS, 6);

        // Raw point pass-through.
        let (rx, ry) = resolve_target_point(123.5, 456.5, false, None, &displays).unwrap();
        assert_eq!((rx, ry), (123.5, 456.5));
    }

    #[test]
    fn input_driver_respects_native_driver_kill_switch() {
        let flags = RuntimeFeatureFlags {
            native_overlay: true,
            native_driver: false,
            aec_enabled: true,
        };
        let driver = MacInputDriver::with_flags(flags);
        assert!(!driver.is_native_driver_enabled());
        let err = driver
            .dispatch(
                &InputAction::TypeText {
                    text: "hello".to_string(),
                },
                &sample_displays(),
            )
            .unwrap_err();
        assert_eq!(err, DriverError::DisabledByFlag(ENV_NATIVE_DRIVER));
    }

    #[test]
    fn preconstructed_dispatch_posts_nothing_when_up_event_construction_fails() {
        let mut posted: Vec<&'static str> = Vec::new();
        let err = dispatch_preconstructed_events::<&'static str, _, _>(
            None,
            || {
                let _down = "down";
                Err(DriverError::Backend(
                    "failed to create mouse up CGEvent".to_string(),
                ))
            },
            |ev| posted.push(*ev),
        )
        .unwrap_err();
        assert!(matches!(err, DriverError::Backend(_)));
        assert!(
            posted.is_empty(),
            "down event must never be posted when up construction fails"
        );

        let mut posted_ok: Vec<&'static str> = Vec::new();
        dispatch_preconstructed_events(
            None,
            || {
                Ok(vec![
                    ("down", std::time::Duration::ZERO, EventStepKind::Press),
                    ("drag", std::time::Duration::ZERO, EventStepKind::Normal),
                    ("up", std::time::Duration::ZERO, EventStepKind::Release),
                ])
            },
            |ev| posted_ok.push(*ev),
        )
        .expect("paired dispatch succeeds");
        assert_eq!(posted_ok, vec!["down", "drag", "up"]);
    }

    #[test]
    fn preconstructed_dispatch_aborts_after_scroll_dwell_and_releases_active_drag_on_emergency_stop()
    {
        // 1. Scroll sequence: emergency stop fires after `move` dwell -> `scroll` is NEVER posted.
        let stop_scroll = AtomicBool::new(false);
        let mut scroll_posted = Vec::new();
        let err = dispatch_preconstructed_events(
            Some(&stop_scroll),
            || {
                Ok(vec![
                    (
                        "move",
                        std::time::Duration::from_millis(1),
                        EventStepKind::Normal,
                    ),
                    ("scroll", std::time::Duration::ZERO, EventStepKind::Normal),
                ])
            },
            |ev| {
                scroll_posted.push(*ev);
                if *ev == "move" {
                    stop_scroll.store(true, Ordering::SeqCst);
                }
            },
        )
        .unwrap_err();
        assert!(matches!(err, DriverError::Backend(ref msg) if msg.contains("emergency stop")));
        assert_eq!(scroll_posted, vec!["move"]);

        // 2. Drag sequence: emergency stop fires after `drag1` -> skips `drag2` but STILL posts `up`.
        let stop_drag = AtomicBool::new(false);
        let mut drag_posted = Vec::new();
        let err2 = dispatch_preconstructed_events(
            Some(&stop_drag),
            || {
                Ok(vec![
                    ("move", std::time::Duration::ZERO, EventStepKind::Normal),
                    ("down", std::time::Duration::ZERO, EventStepKind::Press),
                    ("drag1", std::time::Duration::ZERO, EventStepKind::Normal),
                    ("drag2", std::time::Duration::ZERO, EventStepKind::Normal),
                    ("up", std::time::Duration::ZERO, EventStepKind::Release),
                ])
            },
            |ev| {
                drag_posted.push(*ev);
                if *ev == "drag1" {
                    stop_drag.store(true, Ordering::SeqCst);
                }
            },
        )
        .unwrap_err();
        assert!(matches!(err2, DriverError::Backend(ref msg) if msg.contains("emergency stop")));
        assert_eq!(drag_posted, vec!["move", "down", "drag1", "up"]);

        // 3. Driver-level dispatch fails closed immediately when cancel_flag is already true.
        let already_stopped = Arc::new(AtomicBool::new(true));
        let driver = MacInputDriver::with_flags(RuntimeFeatureFlags::default())
            .with_cancel_flag(already_stopped);
        let err3 = driver
            .dispatch(
                &InputAction::MouseScroll {
                    x: 500.0,
                    y: 500.0,
                    delta_x: 0,
                    delta_y: -120,
                    display_id: None,
                    normalized: true,
                },
                &sample_displays(),
            )
            .unwrap_err();
        assert!(matches!(err3, DriverError::Backend(ref msg) if msg.contains("emergency stop")));
    }

    #[test]
    fn type_text_segments_split_newlines_and_tabs_into_hardware_keycodes() {
        let segs = split_type_text_segments("hello\tworld\nline2\r\nend");
        assert_eq!(
            segs,
            vec![
                TypeTextSegment::Unicode("hello".to_string()),
                TypeTextSegment::TabKey,
                TypeTextSegment::Unicode("world".to_string()),
                TypeTextSegment::ReturnKey,
                TypeTextSegment::Unicode("line2".to_string()),
                TypeTextSegment::ReturnKey,
                TypeTextSegment::Unicode("end".to_string()),
            ]
        );
        assert_eq!(MACOS_KEYCODE_RETURN, 0x24);
        assert_eq!(MACOS_KEYCODE_TAB, 0x30);
        assert_eq!(CLICK_HOLD_DURATION_MS, 12);
        assert_eq!(MULTI_CLICK_GAP_MS, 25);
    }

    #[test]
    fn require_accessibility_permission_fails_closed_when_not_granted() {
        assert_eq!(
            require_accessibility_permission(PermissionState::Granted),
            Ok(())
        );
        for state in [
            PermissionState::Denied,
            PermissionState::GrantedNeedsRestart,
            PermissionState::RevokedButCached,
            PermissionState::Unknown,
        ] {
            let err = require_accessibility_permission(state).unwrap_err();
            assert!(
                matches!(err, DriverError::PermissionDenied(ref msg) if msg.contains("Accessibility")),
                "expected PermissionDenied for {state:?}, got {err:?}"
            );
        }

        #[cfg(target_os = "macos")]
        {
            let driver = MacInputDriver::with_flags(RuntimeFeatureFlags {
                native_overlay: true,
                native_driver: true,
                aec_enabled: true,
            });
            if driver.accessibility_permission() != PermissionState::Granted
                && !driver.is_secure_input_active()
            {
                let err = driver
                    .dispatch(
                        &InputAction::TypeText {
                            text: "test".to_string(),
                        },
                        &sample_displays(),
                    )
                    .unwrap_err();
                assert!(matches!(err, DriverError::PermissionDenied(_)));
            }
        }
    }

    #[test]
    fn minimum_jerk_points_has_exact_endpoints_monotonic_ease_and_zero_distance_shortcut() {
        // Zero-distance and zero-duration return a single exact target point.
        assert_eq!(
            minimum_jerk_points((100.0, 200.0), (100.0, 200.0), 200, 8),
            vec![(100.0, 200.0)]
        );
        assert_eq!(
            minimum_jerk_points((100.0, 200.0), (900.0, 400.0), 0, 8),
            vec![(900.0, 400.0)]
        );

        let from = (100.0, 50.0);
        let to = (1700.0, 850.0);
        let pts = minimum_jerk_points(from, to, 160, 8);
        assert_eq!(pts.len(), 21); // 0..=20
        assert_eq!(pts.first(), Some(&from));
        assert_eq!(pts.last(), Some(&to));

        // Coordinates advance strictly monotonically along both axes.
        let mut step_dists = Vec::with_capacity(pts.len() - 1);
        for pair in pts.windows(2) {
            assert!(pair[1].0 > pair[0].0, "x must increase monotonically");
            assert!(pair[1].1 > pair[0].1, "y must increase monotonically");
            step_dists.push((pair[1].0 - pair[0].0).hypot(pair[1].1 - pair[0].1));
        }
        // Minimum-jerk bell-shaped velocity: slow ease-in, peak at midpoint, slow ease-out.
        let mid = step_dists.len() / 2;
        assert!(
            step_dists[mid] > step_dists[0] * 5.0,
            "midpoint speed ({}) should exceed start speed ({})",
            step_dists[mid],
            step_dists[0]
        );
        assert!(
            step_dists[mid] > step_dists[step_dists.len() - 1] * 5.0,
            "midpoint speed ({}) should exceed end speed ({})",
            step_dists[mid],
            step_dists[step_dists.len() - 1]
        );
        // Symmetric ease-in / ease-out profile.
        assert!((step_dists[0] - step_dists[step_dists.len() - 1]).abs() < 1e-6);
    }

    #[test]
    fn cursor_glide_duration_scales_fitts_like_and_respects_bounds() {
        assert_eq!(cursor_glide_duration_ms(0.0), 0);
        assert_eq!(cursor_glide_duration_ms(3.9), 0);
        assert_eq!(cursor_glide_duration_ms(f64::NAN), 0);

        let d_short = cursor_glide_duration_ms(10.0);
        let d_med = cursor_glide_duration_ms(300.0);
        let d_cross = cursor_glide_duration_ms(1500.0);
        let d_huge = cursor_glide_duration_ms(20_000.0);

        assert!((CURSOR_GLIDE_MIN_DURATION_MS..=CURSOR_GLIDE_MAX_DURATION_MS).contains(&d_short));
        assert!(d_short <= d_med && d_med <= d_cross && d_cross <= d_huge);
        assert!(
            (190..=240).contains(&d_cross),
            "expected cross-monitor glide around ~220ms, got {d_cross}ms"
        );
        assert_eq!(d_huge, CURSOR_GLIDE_MAX_DURATION_MS);
        assert_eq!(CLICK_HOVER_SETTLE_MS, 30);
        assert_eq!(CLICK_HOVER_SETTLE_INSTANT_MS, 4);
        assert_eq!(DRAG_PRESS_HOLD_MS, 25);
    }
}
