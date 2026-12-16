//! macOS passive `kCGEventTapOptionListenOnly` event classifier & preemption state machine.
//!
//! Safety invariants:
//! - Never modifies or swallows user events (`kCGEventTapOptionListenOnly`).
//! - Auto-reenables on `kCGEventTapDisabledByTimeout`.
//! - Strips device-dependent modifier bits (`0xFFFF_0000` mask) so Karabiner-Elements
//!   virtual modifiers do not cause false positives.
//! - Exempts clicks targeting PraisonAI's own HUD/ConfirmPill windows via CGEvent field `92`
//!   (`kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent`).
//! - Detects physical Double-`Esc` (`<= 450 ms`, ignoring key autorepeat) and physical
//!   mouse takeover (`>= 30 pt` Euclidean displacement).

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::driver::{DriverError, NativePreemptionMonitor, PreemptionEvent};
use crate::schema::is_praisonai_event_tag;

/// Maximum interval between two physical `Escape` key presses to trigger Double-Esc stop.
pub const DOUBLE_ESC_WINDOW_MS: u64 = 450;

/// Minimum physical pointer movement (in macOS points) required to trigger user takeover.
pub const PHYSICAL_MOUSE_TAKEOVER_DISTANCE_PT: f64 = 30.0;

/// macOS virtual key code for `Escape` (`kVK_Escape`).
pub const MACOS_KEYCODE_ESCAPE: u16 = 53;

/// Device-independent modifier flag mask (`NSEventModifierFlagDeviceIndependentFlagsMask`).
///
/// Masking with this constant strips the lower 16 device-dependent bits set by
/// Karabiner-Elements and third-party HID remappers.
pub const DEVICE_INDEPENDENT_MODIFIER_MASK: u64 = 0xFFFF_0000;

/// CGEvent field `92` (`kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent`).
pub const CGEVENT_FIELD_HANDLING_WINDOW: i64 = 92;

/// Strip device-dependent bits from a raw `CGEventFlags` bitmask (Karabiner-safe).
pub const fn normalize_modifier_flags(raw_flags: u64) -> u64 {
    raw_flags & DEVICE_INDEPENDENT_MODIFIER_MASK
}

/// Normalized event payload observed from a passive `kCGEventTapOptionListenOnly` callback.
#[derive(Debug, Clone, PartialEq)]
pub enum TapRawEventKind {
    KeyDown { keycode: u16, is_autorepeat: bool },
    MouseMoved { x: f64, y: f64 },
    MouseDown { x: f64, y: f64 },
    TapDisabledByTimeout,
    Other,
}

/// Pure representation of an observed macOS `CGEvent` fed into [`PreemptionStateMachine`].
#[derive(Debug, Clone, PartialEq)]
pub struct TapRawEvent {
    pub kind: TapRawEventKind,
    pub timestamp_ms: u64,
    /// `kCGEventSourceUserData` (`CGEventField::EventSourceUserData`).
    pub user_data: i64,
    /// Raw `CGEventFlags` bits (filtered via [`normalize_modifier_flags`]).
    pub modifier_flags: u64,
    /// CGEvent field `92` (`kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent`).
    pub handling_window_number: i64,
}

/// Pure, deterministic preemption classifier for passive macOS event taps.
#[derive(Debug, Default)]
pub struct PreemptionStateMachine {
    own_hud_window_numbers: HashSet<i64>,
    last_escape_ms: Option<u64>,
    mouse_anchor: Option<(f64, f64)>,
    needs_reenable: bool,
}

impl PreemptionStateMachine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a PraisonAI HUD or ConfirmPill `NSWindow.windowNumber` to exempt from
    /// physical mouse takeover checks via field `92`.
    pub fn register_own_hud_window(&mut self, window_number: i64) {
        if window_number > 0 {
            self.own_hud_window_numbers.insert(window_number);
        }
    }

    /// Remove a previously registered HUD window number.
    pub fn unregister_own_hud_window(&mut self, window_number: i64) {
        self.own_hud_window_numbers.remove(&window_number);
    }

    /// Returns `true` if `TapDisabledByTimeout` was observed and the tap must be re-enabled.
    pub const fn needs_reenable(&self) -> bool {
        self.needs_reenable
    }

    /// Acknowledge that `CGEventTapEnable(tap, true)` has been called.
    pub fn clear_reenable_flag(&mut self) {
        self.needs_reenable = false;
    }

    /// Reset transient Double-Esc and mouse anchor state (e.g., when a new drive run starts).
    pub fn reset_run_state(&mut self) {
        self.last_escape_ms = None;
        self.mouse_anchor = None;
    }

    /// Classify one passive tap event into an optional [`PreemptionEvent`].
    pub fn classify(&mut self, event: &TapRawEvent) -> Option<PreemptionEvent> {
        if matches!(event.kind, TapRawEventKind::TapDisabledByTimeout) {
            self.needs_reenable = true;
            return Some(PreemptionEvent::TapReenabledAfterTimeout);
        }

        // Ignore our own tagged synthetic HID events (`PRAISONAI_EVENT_TAG_PREFIX | pid`).
        if is_praisonai_event_tag(event.user_data) {
            return None;
        }

        // Normalize Karabiner/virtual device-dependent modifier bits.
        let _clean_modifiers = normalize_modifier_flags(event.modifier_flags);

        match event.kind {
            TapRawEventKind::KeyDown {
                keycode,
                is_autorepeat,
            } => {
                if keycode == MACOS_KEYCODE_ESCAPE {
                    if is_autorepeat {
                        return None;
                    }
                    if let Some(prev_ms) = self.last_escape_ms {
                        let elapsed = event.timestamp_ms.saturating_sub(prev_ms);
                        if elapsed <= DOUBLE_ESC_WINDOW_MS {
                            self.last_escape_ms = None;
                            return Some(PreemptionEvent::DoubleEscape {
                                elapsed_ms: elapsed,
                            });
                        }
                    }
                    self.last_escape_ms = Some(event.timestamp_ms);
                    None
                } else {
                    None
                }
            }
            TapRawEventKind::MouseMoved { x, y } | TapRawEventKind::MouseDown { x, y } => {
                if !x.is_finite() || !y.is_finite() {
                    return None;
                }
                // Field-92 own-HUD click exemption: interacting with PraisonAI's HUD or
                // ConfirmPill must never falsely trip physical user takeover.
                if event.handling_window_number > 0
                    && self
                        .own_hud_window_numbers
                        .contains(&event.handling_window_number)
                {
                    return None;
                }

                if let Some((ax, ay)) = self.mouse_anchor {
                    let dist = ((x - ax).powi(2) + (y - ay).powi(2)).sqrt();
                    if dist >= PHYSICAL_MOUSE_TAKEOVER_DISTANCE_PT {
                        self.mouse_anchor = Some((x, y));
                        return Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt: dist });
                    }
                } else {
                    self.mouse_anchor = Some((x, y));
                }
                None
            }
            TapRawEventKind::TapDisabledByTimeout => unreachable!("handled above"),
            TapRawEventKind::Other => None,
        }
    }
}

/// Passive macOS preemption monitor wrapping [`PreemptionStateMachine`] behind
/// [`NativePreemptionMonitor`].
pub struct MacPreemptionMonitor {
    running: AtomicBool,
    state: Mutex<PreemptionStateMachine>,
    queue: Mutex<VecDeque<PreemptionEvent>>,
}

impl Default for MacPreemptionMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl MacPreemptionMonitor {
    pub fn new() -> Self {
        Self {
            running: AtomicBool::new(false),
            state: Mutex::new(PreemptionStateMachine::new()),
            queue: Mutex::new(VecDeque::new()),
        }
    }

    /// Register a PraisonAI HUD/ConfirmPill `NSWindow.windowNumber` for field-92 exemption.
    pub fn register_own_hud_window(&self, window_number: i64) {
        if let Ok(mut guard) = self.state.lock() {
            guard.register_own_hud_window(window_number);
        }
    }

    /// Remove a PraisonAI HUD/ConfirmPill `NSWindow.windowNumber` from field-92 exemption.
    pub fn unregister_own_hud_window(&self, window_number: i64) {
        if let Ok(mut guard) = self.state.lock() {
            guard.unregister_own_hud_window(window_number);
        }
    }

    /// Feed a passively observed raw event into the state machine and enqueue any resulting
    /// [`PreemptionEvent`].
    pub fn ingest_raw_event(&self, event: &TapRawEvent) -> Option<PreemptionEvent> {
        if !self.is_running() {
            return None;
        }
        let emitted = {
            let mut guard = self.state.lock().ok()?;
            guard.classify(event)
        };
        if let Some(ref ev) = emitted {
            if let Ok(mut q) = self.queue.lock() {
                q.push_back(ev.clone());
            }
        }
        emitted
    }

    /// Returns `true` if a `TapDisabledByTimeout` event requested tap re-enablement.
    pub fn needs_reenable(&self) -> bool {
        self.state
            .lock()
            .map(|s| s.needs_reenable())
            .unwrap_or(false)
    }

    /// Clear the auto-reenable flag after calling `CGEvent::tap_enable(tap, true)`.
    pub fn acknowledge_reenabled(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.clear_reenable_flag();
        }
    }
}

impl NativePreemptionMonitor for MacPreemptionMonitor {
    fn start(&self) -> Result<(), DriverError> {
        if let Ok(mut state) = self.state.lock() {
            state.reset_run_state();
        }
        self.running.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn stop(&self) -> Result<(), DriverError> {
        self.running.store(false, Ordering::SeqCst);
        if let Ok(mut q) = self.queue.lock() {
            q.clear();
        }
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    fn poll_event(&self) -> Option<PreemptionEvent> {
        self.queue.lock().ok()?.pop_front()
    }
}

/// Extract a [`TapRawEvent`] from a live macOS `CGEvent` inside a `kCGEventTapOptionListenOnly`
/// callback.
#[cfg(target_os = "macos")]
pub fn extract_raw_event_from_cg(
    event_type: objc2_core_graphics::CGEventType,
    event: &objc2_core_graphics::CGEvent,
    timestamp_ms: u64,
) -> TapRawEvent {
    use objc2_core_graphics::{CGEvent, CGEventField, CGEventType};

    let user_data = CGEvent::integer_value_field(Some(event), CGEventField::EventSourceUserData);
    let modifier_flags = CGEvent::flags(Some(event)).0;
    let handling_window_number = CGEvent::integer_value_field(
        Some(event),
        CGEventField::MouseEventWindowUnderMousePointerThatCanHandleThisEvent,
    );

    let kind = match event_type {
        CGEventType::TapDisabledByTimeout => TapRawEventKind::TapDisabledByTimeout,
        CGEventType::KeyDown => {
            let keycode =
                CGEvent::integer_value_field(Some(event), CGEventField::KeyboardEventKeycode)
                    as u16;
            let is_autorepeat =
                CGEvent::integer_value_field(Some(event), CGEventField::KeyboardEventAutorepeat)
                    != 0;
            TapRawEventKind::KeyDown {
                keycode,
                is_autorepeat,
            }
        }
        CGEventType::MouseMoved => {
            let loc = CGEvent::location(Some(event));
            TapRawEventKind::MouseMoved { x: loc.x, y: loc.y }
        }
        CGEventType::LeftMouseDown | CGEventType::RightMouseDown | CGEventType::OtherMouseDown => {
            let loc = CGEvent::location(Some(event));
            TapRawEventKind::MouseDown { x: loc.x, y: loc.y }
        }
        _ => TapRawEventKind::Other,
    };

    TapRawEvent {
        kind,
        timestamp_ms,
        user_data,
        modifier_flags,
        handling_window_number,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::event_tag_for_pid;

    #[test]
    fn double_esc_triggers_within_450ms_and_ignores_autorepeat() {
        let mut sm = PreemptionStateMachine::new();

        // First physical Esc at t=1000.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::KeyDown {
                    keycode: MACOS_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
                timestamp_ms: 1000,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            }),
            None
        );

        // Key autorepeat at t=1120 must NOT trigger Double-Esc.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::KeyDown {
                    keycode: MACOS_KEYCODE_ESCAPE,
                    is_autorepeat: true,
                },
                timestamp_ms: 1120,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            }),
            None
        );

        // Second physical Esc at t=1450 (exact 450 ms boundary) triggers Double-Esc.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::KeyDown {
                    keycode: MACOS_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
                timestamp_ms: 1450,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            }),
            Some(PreemptionEvent::DoubleEscape { elapsed_ms: 450 })
        );

        // Slow double-Esc (> 450 ms) does NOT trigger.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::KeyDown {
                    keycode: MACOS_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
                timestamp_ms: 2000,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            }),
            None
        );
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::KeyDown {
                    keycode: MACOS_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
                timestamp_ms: 2451,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            }),
            None
        );
    }

    #[test]
    fn mouse_takeover_requires_30pt_and_exempts_synthetic_and_own_hud_field_92() {
        let mut sm = PreemptionStateMachine::new();
        sm.register_own_hud_window(777);

        // Anchor physical pointer at (100, 100).
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 100.0, y: 100.0 },
                timestamp_ms: 10,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );

        // Synthetic AI mouse move 500pt away is ignored because of PRAI tag.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 600.0, y: 100.0 },
                timestamp_ms: 20,
                user_data: event_tag_for_pid(4242),
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );

        // Physical click on PraisonAI's own HUD (field 92 == 777) 300pt away is exempt.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseDown { x: 400.0, y: 100.0 },
                timestamp_ms: 30,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 777,
            }),
            None
        );

        // Small jitter (29.9 pt) does not trigger takeover.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 129.9, y: 100.0 },
                timestamp_ms: 40,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );

        // Physical move >= 30 pt triggers takeover.
        let ev = sm.classify(&TapRawEvent {
            kind: TapRawEventKind::MouseMoved { x: 130.0, y: 100.0 },
            timestamp_ms: 50,
            user_data: 0,
            modifier_flags: 0,
            handling_window_number: 12,
        });
        assert!(matches!(
            ev,
            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt }) if distance_pt >= 30.0
        ));
    }

    #[test]
    fn tap_disabled_by_timeout_sets_reenable_flag_and_karabiner_mask_strips_low_bits() {
        let monitor = MacPreemptionMonitor::new();
        monitor.start().expect("start monitor");

        let ev = monitor.ingest_raw_event(&TapRawEvent {
            kind: TapRawEventKind::TapDisabledByTimeout,
            timestamp_ms: 500,
            user_data: 0,
            modifier_flags: 0x0010_0108, // Command + device-dependent low bits
            handling_window_number: 0,
        });
        assert_eq!(ev, Some(PreemptionEvent::TapReenabledAfterTimeout));
        assert!(monitor.needs_reenable());
        assert_eq!(
            monitor.poll_event(),
            Some(PreemptionEvent::TapReenabledAfterTimeout)
        );
        monitor.acknowledge_reenabled();
        assert!(!monitor.needs_reenable());

        // Karabiner device-dependent lower 16 bits stripped cleanly.
        assert_eq!(normalize_modifier_flags(0x0012_0108), 0x0012_0000);
    }
}
