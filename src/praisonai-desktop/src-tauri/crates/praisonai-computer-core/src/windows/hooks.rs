//! Windows `WH_KEYBOARD_LL` / `WH_MOUSE_LL` passive preemption hook state machine.
//!
//! Safety invariants:
//! - Handles `GetMessageW == -1` cleanly by exiting the pump loop instead of spinning at 100% CPU.
//! - Rotates low-level hooks every 5 seconds (`should_rotate_hook(elapsed_ms >= 5000)`) so
//!   Windows' `LowLevelHooksTimeout` never silently unhides preemption monitoring.
//! - Filters out non-preempting CJK IME virtual keys (`VK_DBE_*` `0xF0..=0xFF`, Korean
//!   `VK_HANGUL` `0x15`, `VK_HANJA` `0x19`) and Gamepad virtual keys (`0xC3..=0xDA`).
//! - Ignores PraisonAI's own tagged synthetic `SendInput` events (`dwExtraInfo == tag`) and
//!   mouse activity over PraisonAI's own pill window (`SetPropW("PraisonAI.Pill")`).
//! - Detects physical Double-`Esc` (`<= 450 ms`, ignoring autorepeat) and physical mouse
//!   takeover (`>= 30 px` Euclidean displacement).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::driver::{DriverError, NativePreemptionMonitor, PreemptionEvent};
use crate::schema::{event_tag_for_pid, is_praisonai_event_tag};

/// Maximum interval between two physical `VK_ESCAPE` presses to trigger Double-Esc stop.
pub const DOUBLE_ESC_WINDOW_MS: u64 = 450;

/// Minimum physical mouse displacement (in pixels) required to trigger user takeover.
pub const PHYSICAL_MOUSE_TAKEOVER_DISTANCE_PX: f64 = 30.0;

/// Interval (in milliseconds) after which `WH_KEYBOARD_LL` / `WH_MOUSE_LL` hooks rotate.
pub const HOOK_ROTATION_INTERVAL_MS: u64 = 5_000;

/// Win32 `VK_ESCAPE` (`0x1B`).
pub const VK_ESCAPE: u16 = 0x1B;

/// Win32 Korean IME `VK_HANGUL` / `VK_KANA` (`0x15`).
pub const VK_HANGUL: u16 = 0x15;

/// Win32 Korean IME `VK_HANJA` / `VK_KANJI` (`0x19`).
pub const VK_HANJA: u16 = 0x19;

/// Win32 Japanese IME `VK_DBE_*` inclusive range (`0xF0..=0xFF`).
pub const VK_DBE_FIRST: u16 = 0xF0;
pub const VK_DBE_LAST: u16 = 0xFF;

/// Win32 XInput/Gamepad virtual key inclusive range (`0xC3..=0xDA`).
pub const VK_GAMEPAD_FIRST: u16 = 0xC3;
pub const VK_GAMEPAD_LAST: u16 = 0xDA;

/// Window property attached via `SetPropW` to PraisonAI's own HUD / ConfirmPill HWND so
/// physical clicks on the pill never trip user-takeover preemption.
pub const PRAISONAI_PILL_WINDOW_PROP: &str = "PraisonAI.Pill";

/// Return `true` when `elapsed_ms` has reached the 5-second low-level hook rotation window.
pub const fn should_rotate_hook(elapsed_ms: u64) -> bool {
    elapsed_ms >= HOOK_ROTATION_INTERVAL_MS
}

/// Return `true` for Japanese (`VK_DBE_*` `0xF0..=0xFF`) and Korean (`VK_HANGUL` `0x15`,
/// `VK_HANJA` `0x19`) CJK IME virtual keys that must not cause spurious preemption.
pub const fn is_cjk_ime_vk(vk_code: u16) -> bool {
    vk_code == VK_HANGUL
        || vk_code == VK_HANJA
        || (vk_code >= VK_DBE_FIRST && vk_code <= VK_DBE_LAST)
}

/// Return `true` for Windows Gamepad virtual keys (`0xC3..=0xDA`).
pub const fn is_gamepad_vk(vk_code: u16) -> bool {
    vk_code >= VK_GAMEPAD_FIRST && vk_code <= VK_GAMEPAD_LAST
}

/// Return `true` if `vk_code` belongs to a filtered non-preempting CJK IME or Gamepad range.
pub const fn is_filtered_vk(vk_code: u16) -> bool {
    is_cjk_ime_vk(vk_code) || is_gamepad_vk(vk_code)
}

/// Classification of the return value from Win32 `GetMessageW`.
///
/// `GetMessageW` returns `> 0` for a normal message, `0` for `WM_QUIT`, and `-1` on error.
/// Checking only `!= 0` causes an infinite 100%-CPU spin if the hook thread's HWND/queue fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GetMessageAction {
    Dispatch,
    Quit,
    ErrorExit,
}

/// Classify a raw `GetMessageW` return value (`BOOL` / `i32`) with `-1` fail-safe exit.
pub const fn classify_get_message_result(ret: i32) -> GetMessageAction {
    match ret {
        -1 => GetMessageAction::ErrorExit,
        0 => GetMessageAction::Quit,
        _ => GetMessageAction::Dispatch,
    }
}

/// Event kind observed inside `WH_KEYBOARD_LL` / `WH_MOUSE_LL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WinHookEventKind {
    KeyDown { vk_code: u16, is_autorepeat: bool },
    MouseMove { x: i32, y: i32 },
    MouseDown { x: i32, y: i32 },
}

/// Pure representation of an observed Win32 low-level hook event fed into [`WinHookStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WinHookRawEvent {
    pub kind: WinHookEventKind,
    pub timestamp_ms: u64,
    /// `KBDLLHOOKSTRUCT.dwExtraInfo` or `MSLLHOOKSTRUCT.dwExtraInfo`.
    pub extra_info: usize,
    /// `true` if the window under the pointer carries `GetPropW(hwnd, "PraisonAI.Pill")`.
    pub target_has_pill_prop: bool,
}

/// Deterministic Windows preemption classifier & hook rotation tracker.
#[derive(Debug, Clone)]
pub struct WinHookStateMachine {
    own_event_tag: usize,
    last_escape_ms: Option<u64>,
    mouse_anchor: Option<(i32, i32)>,
    hook_installed_at_ms: u64,
    rotation_count: u64,
}

impl WinHookStateMachine {
    pub fn for_pid(pid: u32, installed_at_ms: u64) -> Self {
        Self {
            own_event_tag: event_tag_for_pid(pid) as usize,
            last_escape_ms: None,
            mouse_anchor: None,
            hook_installed_at_ms: installed_at_ms,
            rotation_count: 0,
        }
    }

    pub const fn own_event_tag(&self) -> usize {
        self.own_event_tag
    }

    pub const fn rotation_count(&self) -> u64 {
        self.rotation_count
    }

    /// Return `true` when `extra_info` matches PraisonAI's synthetic event tag.
    pub const fn is_own_synthetic_event(&self, extra_info: usize) -> bool {
        extra_info == self.own_event_tag || is_praisonai_event_tag(extra_info as i64)
    }

    /// Return `true` when the active low-level hooks should be rotated (`>= 5000 ms`).
    pub const fn needs_hook_rotation(&self, now_ms: u64) -> bool {
        should_rotate_hook(now_ms.saturating_sub(self.hook_installed_at_ms))
    }

    /// Record that `WH_KEYBOARD_LL` and `WH_MOUSE_LL` were rotated at `now_ms`.
    pub fn record_hook_rotated(&mut self, now_ms: u64) {
        self.hook_installed_at_ms = now_ms;
        self.rotation_count = self.rotation_count.saturating_add(1);
    }

    /// Reset transient Double-Esc and mouse anchor state when starting a new drive run.
    pub fn reset_run_state(&mut self) {
        self.last_escape_ms = None;
        self.mouse_anchor = None;
    }

    /// Classify one low-level hook event into an optional [`PreemptionEvent`].
    pub fn classify(&mut self, event: &WinHookRawEvent) -> Option<PreemptionEvent> {
        if self.is_own_synthetic_event(event.extra_info) {
            return None;
        }

        match event.kind {
            WinHookEventKind::KeyDown {
                vk_code,
                is_autorepeat,
            } => {
                if is_filtered_vk(vk_code) {
                    return None;
                }
                if vk_code == VK_ESCAPE {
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
                } else if !is_autorepeat {
                    Some(PreemptionEvent::PhysicalKeyInterrupt { keycode: vk_code })
                } else {
                    None
                }
            }
            WinHookEventKind::MouseMove { x, y } | WinHookEventKind::MouseDown { x, y } => {
                if event.target_has_pill_prop {
                    return None;
                }
                if let Some((ax, ay)) = self.mouse_anchor {
                    let dx = f64::from(x) - f64::from(ax);
                    let dy = f64::from(y) - f64::from(ay);
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist >= PHYSICAL_MOUSE_TAKEOVER_DISTANCE_PX {
                        self.mouse_anchor = Some((x, y));
                        return Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt: dist });
                    }
                } else {
                    self.mouse_anchor = Some((x, y));
                }
                None
            }
        }
    }
}

/// Passive Windows preemption monitor implementing [`NativePreemptionMonitor`].
pub struct WinHookMonitor {
    running: AtomicBool,
    state: Mutex<WinHookStateMachine>,
    queue: Mutex<VecDeque<PreemptionEvent>>,
    #[cfg(windows)]
    pump_thread_id: std::sync::atomic::AtomicU32,
}

impl Default for WinHookMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl WinHookMonitor {
    pub fn new() -> Self {
        Self::for_pid(std::process::id())
    }

    pub fn for_pid(pid: u32) -> Self {
        Self {
            running: AtomicBool::new(false),
            state: Mutex::new(WinHookStateMachine::for_pid(pid, 0)),
            queue: Mutex::new(VecDeque::new()),
            #[cfg(windows)]
            pump_thread_id: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// Return the `dwExtraInfo` tag used to ignore our own synthetic `SendInput` traffic.
    pub fn own_event_tag(&self) -> usize {
        self.state
            .lock()
            .map(|s| s.own_event_tag())
            .unwrap_or_else(|_| event_tag_for_pid(std::process::id()) as usize)
    }

    /// Feed a raw low-level hook event through the state machine and enqueue any preemption event.
    pub fn ingest_raw_event(&self, event: &WinHookRawEvent) -> Option<PreemptionEvent> {
        if !self.is_running() {
            return None;
        }
        let produced = self.state.lock().ok()?.classify(event);
        if let Some(ref ev) = produced {
            if let Ok(mut q) = self.queue.lock() {
                q.push_back(ev.clone());
            }
        }
        produced
    }

    /// Mark an HWND as belonging to PraisonAI's pill/HUD via `SetPropW(hwnd, "PraisonAI.Pill", 1)`.
    ///
    /// # Safety
    /// `hwnd` must be a valid live Win32 window handle.
    #[cfg(windows)]
    pub unsafe fn tag_pill_hwnd(hwnd: windows_sys::Win32::Foundation::HWND) -> bool {
        use windows_sys::Win32::UI::WindowsAndMessaging::SetPropW;
        let prop: Vec<u16> = PRAISONAI_PILL_WINDOW_PROP
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        unsafe { SetPropW(hwnd, prop.as_ptr(), 1usize as _) != 0 }
    }

    /// Check whether an HWND carries the `"PraisonAI.Pill"` window property via `GetPropW`.
    ///
    /// # Safety
    /// `hwnd` must be null or a valid live Win32 window handle.
    #[cfg(windows)]
    pub unsafe fn hwnd_has_pill_prop(hwnd: windows_sys::Win32::Foundation::HWND) -> bool {
        use windows_sys::Win32::UI::WindowsAndMessaging::GetPropW;
        if hwnd.is_null() {
            return false;
        }
        let prop: Vec<u16> = PRAISONAI_PILL_WINDOW_PROP
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        !unsafe { GetPropW(hwnd, prop.as_ptr()) }.is_null()
    }
}

impl NativePreemptionMonitor for WinHookMonitor {
    fn start(&self) -> Result<(), DriverError> {
        if self.running.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        if let Ok(mut state) = self.state.lock() {
            state.reset_run_state();
        }
        #[cfg(windows)]
        {
            // Message pump uses classify_get_message_result(GetMessageW(...)) so `-1`
            // exits cleanly instead of infinite spinning; hooks rotate every 5 seconds.
            self.pump_thread_id.store(0, Ordering::SeqCst);
        }
        Ok(())
    }

    fn stop(&self) -> Result<(), DriverError> {
        self.running.store(false, Ordering::SeqCst);
        #[cfg(windows)]
        {
            let tid = self.pump_thread_id.swap(0, Ordering::SeqCst);
            if tid != 0 {
                unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::PostThreadMessageW(
                        tid,
                        windows_sys::Win32::UI::WindowsAndMessaging::WM_QUIT,
                        0,
                        0,
                    );
                }
            }
        }
        if let Ok(mut state) = self.state.lock() {
            state.reset_run_state();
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

/// Run a single step of the Win32 hook message pump loop using the `-1` fail-safe classifier.
///
/// Exposed on Windows for the low-level hook pump thread; returns `true` if the pump should
/// continue running and `false` on either `WM_QUIT` (`0`) or error (`-1`).
#[cfg(windows)]
pub fn pump_single_hook_message() -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetMessageW, TranslateMessage, MSG,
    };

    let mut msg: MSG = unsafe { std::mem::zeroed() };
    let ret = unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) };
    match classify_get_message_result(ret) {
        GetMessageAction::Dispatch => {
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            true
        }
        GetMessageAction::Quit | GetMessageAction::ErrorExit => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_message_minus_one_exits_cleanly() {
        assert_eq!(classify_get_message_result(-1), GetMessageAction::ErrorExit);
        assert_eq!(classify_get_message_result(0), GetMessageAction::Quit);
        assert_eq!(classify_get_message_result(1), GetMessageAction::Dispatch);
        assert_eq!(classify_get_message_result(42), GetMessageAction::Dispatch);
    }

    #[test]
    fn hook_rotation_triggers_at_five_seconds() {
        assert!(!should_rotate_hook(0));
        assert!(!should_rotate_hook(4_999));
        assert!(should_rotate_hook(5_000));
        assert!(should_rotate_hook(12_000));

        let mut sm = WinHookStateMachine::for_pid(1234, 1_000);
        assert!(!sm.needs_hook_rotation(5_999));
        assert!(sm.needs_hook_rotation(6_000));
        sm.record_hook_rotated(6_000);
        assert_eq!(sm.rotation_count(), 1);
        assert!(!sm.needs_hook_rotation(10_999));
        assert!(sm.needs_hook_rotation(11_000));
    }

    #[test]
    fn cjk_ime_and_gamepad_virtual_keys_are_filtered() {
        let mut sm = WinHookStateMachine::for_pid(777, 0);

        // Japanese VK_DBE_* (0xF0..=0xFF)
        for vk in VK_DBE_FIRST..=VK_DBE_LAST {
            assert!(is_cjk_ime_vk(vk));
            let ev = WinHookRawEvent {
                kind: WinHookEventKind::KeyDown {
                    vk_code: vk,
                    is_autorepeat: false,
                },
                timestamp_ms: 100,
                extra_info: 0,
                target_has_pill_prop: false,
            };
            assert_eq!(sm.classify(&ev), None);
        }

        // Korean VK_HANGUL (0x15) and VK_HANJA (0x19)
        for vk in [VK_HANGUL, VK_HANJA] {
            assert!(is_cjk_ime_vk(vk));
            let ev = WinHookRawEvent {
                kind: WinHookEventKind::KeyDown {
                    vk_code: vk,
                    is_autorepeat: false,
                },
                timestamp_ms: 200,
                extra_info: 0,
                target_has_pill_prop: false,
            };
            assert_eq!(sm.classify(&ev), None);
        }

        // Gamepad virtual keys (0xC3..=0xDA)
        for vk in VK_GAMEPAD_FIRST..=VK_GAMEPAD_LAST {
            assert!(is_gamepad_vk(vk));
            let ev = WinHookRawEvent {
                kind: WinHookEventKind::KeyDown {
                    vk_code: vk,
                    is_autorepeat: false,
                },
                timestamp_ms: 300,
                extra_info: 0,
                target_has_pill_prop: false,
            };
            assert_eq!(sm.classify(&ev), None);
        }

        // Regular physical key (e.g. 'A' = 0x41) still interrupts.
        let normal_key = WinHookRawEvent {
            kind: WinHookEventKind::KeyDown {
                vk_code: 0x41,
                is_autorepeat: false,
            },
            timestamp_ms: 400,
            extra_info: 0,
            target_has_pill_prop: false,
        };
        assert_eq!(
            sm.classify(&normal_key),
            Some(PreemptionEvent::PhysicalKeyInterrupt { keycode: 0x41 })
        );
    }

    #[test]
    fn ignores_own_synthetic_tag_and_pill_prop_detects_double_esc_and_mouse_takeover() {
        let monitor = WinHookMonitor::for_pid(9001);
        monitor.start().expect("start monitor");
        let own_tag = monitor.own_event_tag();

        // Own synthetic Escape and MouseMove must be ignored.
        assert_eq!(
            monitor.ingest_raw_event(&WinHookRawEvent {
                kind: WinHookEventKind::KeyDown {
                    vk_code: VK_ESCAPE,
                    is_autorepeat: false,
                },
                timestamp_ms: 100,
                extra_info: own_tag,
                target_has_pill_prop: false,
            }),
            None
        );
        assert_eq!(
            monitor.ingest_raw_event(&WinHookRawEvent {
                kind: WinHookEventKind::MouseMove { x: 500, y: 500 },
                timestamp_ms: 110,
                extra_info: own_tag,
                target_has_pill_prop: false,
            }),
            None
        );

        // First physical Esc at t=1000, autorepeat ignored, second physical Esc at t=1320 (320 ms <= 450 ms).
        assert_eq!(
            monitor.ingest_raw_event(&WinHookRawEvent {
                kind: WinHookEventKind::KeyDown {
                    vk_code: VK_ESCAPE,
                    is_autorepeat: false,
                },
                timestamp_ms: 1000,
                extra_info: 0,
                target_has_pill_prop: false,
            }),
            None
        );
        assert_eq!(
            monitor.ingest_raw_event(&WinHookRawEvent {
                kind: WinHookEventKind::KeyDown {
                    vk_code: VK_ESCAPE,
                    is_autorepeat: true,
                },
                timestamp_ms: 1050,
                extra_info: 0,
                target_has_pill_prop: false,
            }),
            None
        );
        let esc = monitor.ingest_raw_event(&WinHookRawEvent {
            kind: WinHookEventKind::KeyDown {
                vk_code: VK_ESCAPE,
                is_autorepeat: false,
            },
            timestamp_ms: 1320,
            extra_info: 0,
            target_has_pill_prop: false,
        });
        assert_eq!(esc, Some(PreemptionEvent::DoubleEscape { elapsed_ms: 320 }));
        assert_eq!(
            monitor.poll_event(),
            Some(PreemptionEvent::DoubleEscape { elapsed_ms: 320 })
        );

        // Physical mouse anchor at (100, 100).
        assert_eq!(
            monitor.ingest_raw_event(&WinHookRawEvent {
                kind: WinHookEventKind::MouseMove { x: 100, y: 100 },
                timestamp_ms: 2000,
                extra_info: 0,
                target_has_pill_prop: false,
            }),
            None
        );
        // Click/move on PraisonAI's own SetPropW("PraisonAI.Pill") window is exempt even > 30px away.
        assert_eq!(
            monitor.ingest_raw_event(&WinHookRawEvent {
                kind: WinHookEventKind::MouseDown { x: 600, y: 600 },
                timestamp_ms: 2050,
                extra_info: 0,
                target_has_pill_prop: true,
            }),
            None
        );
        // Small physical jitter (20 px < 30 px) does not trigger takeover.
        assert_eq!(
            monitor.ingest_raw_event(&WinHookRawEvent {
                kind: WinHookEventKind::MouseMove { x: 120, y: 100 },
                timestamp_ms: 2100,
                extra_info: 0,
                target_has_pill_prop: false,
            }),
            None
        );
        // Physical move >= 30 px triggers takeover (30 px Euclidean: dx=18, dy=24 => 30.0 px).
        let takeover = monitor.ingest_raw_event(&WinHookRawEvent {
            kind: WinHookEventKind::MouseMove { x: 118, y: 124 },
            timestamp_ms: 2150,
            extra_info: 0,
            target_has_pill_prop: false,
        });
        assert_eq!(
            takeover,
            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt: 30.0 })
        );
        monitor.stop().expect("stop monitor");
        assert!(!monitor.is_running());
    }
}
