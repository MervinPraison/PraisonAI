//! macOS passive `kCGEventTapOptionListenOnly` event classifier & preemption state machine.
//!
//! Safety invariants:
//! - Never modifies or swallows user events (`kCGEventTapOptionListenOnly`).
//! - Auto-reenables on `kCGEventTapDisabledByTimeout`.
//! - Strips device-dependent modifier bits (`0xFFFF_0000` mask) so Karabiner-Elements
//!   virtual modifiers do not cause false positives.
//! - Exempts clicks targeting PraisonAI's own HUD/ConfirmPill windows via CGEvent field `92`
//!   (`kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent`).
//! - Detects physical Double-`Esc` (`<= 450 ms`, ignoring key autorepeat), instant
//!   non-exempt physical `MouseDown`, and physical mouse takeover (`>= 90 pt` Euclidean
//!   displacement within a `600 ms` sliding window).

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub use crate::driver::PreemptionTrigger;
use crate::driver::{DriverError, NativePreemptionMonitor, PreemptionEvent};
use crate::schema::is_praisonai_event_tag;

/// Maximum interval between two physical `Escape` key presses to trigger Double-Esc stop.
pub const DOUBLE_ESC_WINDOW_MS: u64 = 450;

/// Minimum physical pointer movement (in macOS points) within [`PHYSICAL_MOUSE_WINDOW_MS`]
/// required to trigger user takeover.
pub const PHYSICAL_MOUSE_TAKEOVER_DISTANCE_PT: f64 = 90.0;

/// Sliding time window (ms) over which pointer displacement is measured for
/// [`PreemptionEvent::PhysicalMouseTakeover`]. Slow pointer drift older than this window
/// resets the anchor instead of accumulating false takeovers.
pub const PHYSICAL_MOUSE_WINDOW_MS: u64 = 600;

/// macOS virtual key code for `Escape` (`kVK_Escape`).
pub const MACOS_KEYCODE_ESCAPE: u16 = 53;

/// Device-independent modifier flag mask (`NSEventModifierFlagDeviceIndependentFlagsMask`).
///
/// Masking with this constant strips the lower 16 device-dependent bits set by
/// Karabiner-Elements and third-party HID remappers.
pub const DEVICE_INDEPENDENT_MODIFIER_MASK: u64 = 0xFFFF_0000;

/// CGEvent field `92` (`kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent`).
pub const CGEVENT_FIELD_HANDLING_WINDOW: i64 = 92;

/// Maximum number of unread [`PreemptionEvent`] entries retained in the poll queue.
///
/// Oldest events are evicted via `pop_front()` once full so unread events never grow
/// without bound.
pub const MAX_QUEUED_PREEMPTION_EVENTS: usize = 256;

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
    last_cursor_pos: Option<(f64, f64, u64)>,
    physical_window_start_ms: Option<u64>,
    physical_net_dx: f64,
    physical_net_dy: f64,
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

    /// Reset transient Double-Esc and mouse tracking state (e.g., when a new drive run starts).
    pub fn reset_run_state(&mut self) {
        self.last_escape_ms = None;
        self.last_cursor_pos = None;
        self.physical_window_start_ms = None;
        self.physical_net_dx = 0.0;
        self.physical_net_dy = 0.0;
    }

    fn reset_physical_mouse_window(&mut self, start_ms: Option<u64>) {
        self.physical_window_start_ms = start_ms;
        self.physical_net_dx = 0.0;
        self.physical_net_dy = 0.0;
    }

    /// Classify one passive tap event into an optional [`PreemptionEvent`].
    pub fn classify(&mut self, event: &TapRawEvent) -> Option<PreemptionEvent> {
        if matches!(event.kind, TapRawEventKind::TapDisabledByTimeout) {
            self.needs_reenable = true;
            return Some(PreemptionEvent::TapReenabledAfterTimeout);
        }

        // Ignore our own tagged synthetic HID events (`PRAISONAI_EVENT_TAG_PREFIX | pid`),
        // updating `last_cursor_pos` ONLY (never resetting the physical drag accumulator)
        // so small physical jitter after a synthetic jump never triggers false takeover
        // while genuine physical motion interleaved with an 8ms synthetic glide still fires.
        if is_praisonai_event_tag(event.user_data) {
            if let TapRawEventKind::MouseMoved { x, y } | TapRawEventKind::MouseDown { x, y } =
                event.kind
            {
                if x.is_finite() && y.is_finite() {
                    self.last_cursor_pos = Some((x, y, event.timestamp_ms));
                }
            }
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
            TapRawEventKind::MouseDown { x, y } => {
                if !x.is_finite() || !y.is_finite() {
                    return None;
                }
                // Field-92 own-window exemption (main, HUD, ConfirmPill): refresh cursor
                // position and clear physical drag accumulation before returning so exiting
                // our own window never computes snap-distance against a stale pre-HUD anchor.
                if event.handling_window_number > 0
                    && self
                        .own_hud_window_numbers
                        .contains(&event.handling_window_number)
                {
                    self.last_cursor_pos = Some((x, y, event.timestamp_ms));
                    self.reset_physical_mouse_window(None);
                    return None;
                }

                // Non-exempt physical mouse click triggers takeover immediately.
                let dist = self
                    .last_cursor_pos
                    .map(|(lx, ly, _)| (x - lx).hypot(y - ly))
                    .unwrap_or(0.0);
                self.last_cursor_pos = Some((x, y, event.timestamp_ms));
                self.reset_physical_mouse_window(Some(event.timestamp_ms));
                Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt: dist })
            }
            TapRawEventKind::MouseMoved { x, y } => {
                if !x.is_finite() || !y.is_finite() {
                    return None;
                }
                // Field-92 own-window exemption (main, HUD, ConfirmPill): refresh cursor
                // position and clear physical drag accumulation before returning so exiting
                // our own window never computes snap-distance against a stale pre-HUD anchor.
                if event.handling_window_number > 0
                    && self
                        .own_hud_window_numbers
                        .contains(&event.handling_window_number)
                {
                    self.last_cursor_pos = Some((x, y, event.timestamp_ms));
                    self.reset_physical_mouse_window(None);
                    return None;
                }

                let window_expired = match self.physical_window_start_ms {
                    Some(start_ms) => {
                        event.timestamp_ms.saturating_sub(start_ms) > PHYSICAL_MOUSE_WINDOW_MS
                    }
                    None => true,
                };
                if window_expired {
                    self.reset_physical_mouse_window(Some(event.timestamp_ms));
                }

                if let Some((lx, ly, last_ms)) = self.last_cursor_pos {
                    if event.timestamp_ms.saturating_sub(last_ms) <= PHYSICAL_MOUSE_WINDOW_MS {
                        self.physical_net_dx += x - lx;
                        self.physical_net_dy += y - ly;
                    }
                }
                self.last_cursor_pos = Some((x, y, event.timestamp_ms));

                let dist = self.physical_net_dx.hypot(self.physical_net_dy);
                if dist >= PHYSICAL_MOUSE_TAKEOVER_DISTANCE_PT {
                    self.reset_physical_mouse_window(Some(event.timestamp_ms));
                    return Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt: dist });
                }
                None
            }
            TapRawEventKind::TapDisabledByTimeout => unreachable!("handled above"),
            TapRawEventKind::Other => None,
        }
    }
}

#[cfg(target_os = "macos")]
struct TapThreadHandle {
    run_loop_addr: usize,
    stop_requested: Arc<AtomicBool>,
    exited: Arc<AtomicBool>,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(target_os = "macos")]
fn stop_tap_handle(mut h: TapThreadHandle) {
    h.stop_requested.store(true, Ordering::SeqCst);
    let rl_ptr = h.run_loop_addr as *mut std::ffi::c_void;
    if !rl_ptr.is_null() {
        unsafe {
            tap_ffi::CFRunLoopStop(rl_ptr);
            tap_ffi::CFRunLoopWakeUp(rl_ptr);
        }
    }
    if let Some(jh) = h.join_handle.take() {
        if std::thread::current().id() != jh.thread().id() {
            // Bounded retry loop closes any race where the initial CFRunLoopStop fires
            // between `init_tx.send(...)` and `CFRunLoopRun()` entering its wait state.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !h.exited.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                if !rl_ptr.is_null() {
                    unsafe {
                        tap_ffi::CFRunLoopStop(rl_ptr);
                        tap_ffi::CFRunLoopWakeUp(rl_ptr);
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if h.exited.load(Ordering::Acquire) {
                let _ = jh.join();
            }
        }
    }
    if !rl_ptr.is_null() {
        unsafe {
            tap_ffi::CFRelease(rl_ptr as *const std::ffi::c_void);
        }
    }
}

/// Passive macOS preemption monitor wrapping [`PreemptionStateMachine`] behind
/// [`NativePreemptionMonitor`], plus live `CGEventTapCreate` + `CFRunLoop` integration.
pub struct MacPreemptionMonitor {
    running: Arc<AtomicBool>,
    state: Arc<Mutex<PreemptionStateMachine>>,
    queue: Arc<Mutex<VecDeque<PreemptionEvent>>>,
    #[cfg(target_os = "macos")]
    tap_handle: Mutex<Option<TapThreadHandle>>,
}

impl Default for MacPreemptionMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl MacPreemptionMonitor {
    pub fn new() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            state: Arc::new(Mutex::new(PreemptionStateMachine::new())),
            queue: Arc::new(Mutex::new(VecDeque::new())),
            #[cfg(target_os = "macos")]
            tap_handle: Mutex::new(None),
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
        ingest_raw_event_shared(&self.running, &self.state, &self.queue, event)
    }

    /// Alias for [`Self::ingest_raw_event`] used by live tap callbacks.
    pub fn process_raw_event(&self, event: &TapRawEvent) -> Option<PreemptionEvent> {
        self.ingest_raw_event(event)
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

    /// Reset transient Double-Esc and mouse anchor state (e.g., when a session starts or resumes).
    pub fn reset_run_state(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.reset_run_state();
        }
    }

    /// Start a real passive `kCGEventTapOptionListenOnly` session event tap on a dedicated
    /// `CFRunLoop` background thread and invoke `on_preempt` whenever Double-Esc, non-exempt
    /// physical `MouseDown`, or `>= 90 pt` physical pointer movement/drag within `600 ms` occurs.
    ///
    /// Returns `Err("accessibility_required")` cleanly without panicking if `CGEventTapCreate`
    /// returns `NULL` (e.g. Accessibility permission is not granted).
    pub fn start_with_callback(
        &self,
        on_preempt: Arc<dyn Fn(PreemptionTrigger) + Send + Sync>,
    ) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        {
            // Hold `tap_handle` across check-stop-spawn-store so concurrent starts can never
            // leak a background thread or `CFRunLoop`.
            let mut handle_guard = self
                .tap_handle
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(prev) = handle_guard.take() {
                self.running.store(false, Ordering::SeqCst);
                stop_tap_handle(prev);
            }

            if let Ok(mut state) = self.state.lock() {
                state.reset_run_state();
            }
            if let Ok(mut q) = self.queue.lock() {
                q.clear();
            }

            let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<usize, String>>(1);
            let running = Arc::clone(&self.running);
            let state = Arc::clone(&self.state);
            let stop_requested = Arc::new(AtomicBool::new(false));
            let exited = Arc::new(AtomicBool::new(false));
            let stop_req_thread = Arc::clone(&stop_requested);
            let exited_thread = Arc::clone(&exited);

            let join_handle = std::thread::Builder::new()
                .name("praisonai-cg-event-tap".to_string())
                .spawn(move || {
                    run_macos_event_tap_loop(
                        running,
                        state,
                        on_preempt,
                        stop_req_thread,
                        exited_thread,
                        init_tx,
                    );
                })
                .map_err(|err| format!("failed to spawn macOS event tap thread: {err}"))?;

            match init_rx.recv() {
                Ok(Ok(run_loop_addr)) => {
                    *handle_guard = Some(TapThreadHandle {
                        run_loop_addr,
                        stop_requested,
                        exited,
                        join_handle: Some(join_handle),
                    });
                    Ok(())
                }
                Ok(Err(reason)) => {
                    self.running.store(false, Ordering::SeqCst);
                    let _ = join_handle.join();
                    Err(reason)
                }
                Err(_) => {
                    self.running.store(false, Ordering::SeqCst);
                    let _ = join_handle.join();
                    Err("event tap thread exited unexpectedly during startup".to_string())
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = on_preempt;
            Err("macos_required".to_string())
        }
    }

    #[cfg(target_os = "macos")]
    fn stop_live_tap(&self) {
        let handle = self
            .tap_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(h) = handle {
            stop_tap_handle(h);
        }
    }
}

impl Drop for MacPreemptionMonitor {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn classify_raw_event_shared(
    running: &AtomicBool,
    state: &Mutex<PreemptionStateMachine>,
    event: &TapRawEvent,
) -> Option<PreemptionEvent> {
    if !running.load(Ordering::SeqCst) {
        return None;
    }
    let mut guard = state.lock().ok()?;
    guard.classify(event)
}

fn ingest_raw_event_shared(
    running: &AtomicBool,
    state: &Mutex<PreemptionStateMachine>,
    queue: &Mutex<VecDeque<PreemptionEvent>>,
    event: &TapRawEvent,
) -> Option<PreemptionEvent> {
    let emitted = classify_raw_event_shared(running, state, event)?;
    if let Ok(mut q) = queue.lock() {
        while q.len() >= MAX_QUEUED_PREEMPTION_EVENTS {
            q.pop_front();
        }
        q.push_back(emitted.clone());
    }
    Some(emitted)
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
        #[cfg(target_os = "macos")]
        self.stop_live_tap();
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

/// Returns `true` when `event` represents a physical user preemption trigger suitable for
/// notifying live `start_with_callback` listeners.
pub const fn is_user_preemption_trigger(event: &PreemptionEvent) -> bool {
    matches!(
        event,
        PreemptionEvent::DoubleEscape { .. }
            | PreemptionEvent::PhysicalMouseTakeover { .. }
            | PreemptionEvent::PhysicalKeyInterrupt { .. }
    )
}

#[cfg(target_os = "macos")]
mod tap_ffi {
    use std::ffi::c_void;

    pub type CGEventTapCallBack = unsafe extern "C" fn(
        proxy: *mut c_void,
        event_type: u32,
        event: *mut c_void,
        user_info: *mut c_void,
    ) -> *mut c_void;

    pub const K_CG_SESSION_EVENT_TAP: u32 = 1;
    pub const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    pub const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 1;
    pub const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        pub fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: u64,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> *mut c_void;
        pub fn CGEventTapEnable(tap: *mut c_void, enable: bool);
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        pub static kCFRunLoopCommonModes: *const c_void;
        pub fn CFMachPortCreateRunLoopSource(
            allocator: *const c_void,
            port: *mut c_void,
            order: isize,
        ) -> *mut c_void;
        pub fn CFMachPortInvalidate(port: *mut c_void);
        pub fn CFRunLoopGetCurrent() -> *mut c_void;
        pub fn CFRunLoopAddSource(rl: *mut c_void, source: *mut c_void, mode: *const c_void);
        pub fn CFRunLoopRemoveSource(rl: *mut c_void, source: *mut c_void, mode: *const c_void);
        pub fn CFRunLoopRun();
        pub fn CFRunLoopStop(rl: *mut c_void);
        pub fn CFRunLoopWakeUp(rl: *mut c_void);
        pub fn CFRetain(cf: *const c_void) -> *const c_void;
        pub fn CFRelease(cf: *const c_void);
    }
}

#[cfg(target_os = "macos")]
struct TapCallbackContext {
    running: Arc<AtomicBool>,
    state: Arc<Mutex<PreemptionStateMachine>>,
    on_preempt: Arc<dyn Fn(PreemptionTrigger) + Send + Sync>,
    tap_port: std::sync::atomic::AtomicPtr<std::ffi::c_void>,
}

#[cfg(target_os = "macos")]
fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(target_os = "macos")]
unsafe extern "C" fn cg_event_tap_callback(
    _proxy: *mut std::ffi::c_void,
    event_type: u32,
    event: *mut std::ffi::c_void,
    user_info: *mut std::ffi::c_void,
) -> *mut std::ffi::c_void {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if user_info.is_null() {
            return event;
        }
        let ctx = unsafe { &*(user_info.cast::<TapCallbackContext>()) };

        if event_type == tap_ffi::K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT {
            let port = ctx.tap_port.load(Ordering::Acquire);
            if !port.is_null() {
                unsafe {
                    tap_ffi::CGEventTapEnable(port, true);
                }
            }
            let raw = TapRawEvent {
                kind: TapRawEventKind::TapDisabledByTimeout,
                timestamp_ms: now_epoch_ms(),
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            };
            let _ = classify_raw_event_shared(&ctx.running, &ctx.state, &raw);
            if let Ok(mut s) = ctx.state.lock() {
                s.clear_reenable_flag();
            }
            return event;
        }

        if event.is_null() || !ctx.running.load(Ordering::Acquire) {
            return event;
        }

        let cg_event = unsafe { &*(event.cast::<objc2_core_graphics::CGEvent>()) };
        let cg_type = objc2_core_graphics::CGEventType(event_type);
        let raw = extract_raw_event_from_cg(cg_type, cg_event, now_epoch_ms());
        // Live callback path delivers directly to `on_preempt` without accumulating unread
        // events into `MacPreemptionMonitor::queue`.
        if let Some(ev) = classify_raw_event_shared(&ctx.running, &ctx.state, &raw) {
            if is_user_preemption_trigger(&ev) {
                (ctx.on_preempt)(ev);
            }
        }

        event
    }))
    .unwrap_or(event)
}

#[cfg(target_os = "macos")]
struct TapExitGuard(Arc<AtomicBool>);

#[cfg(target_os = "macos")]
impl Drop for TapExitGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[cfg(target_os = "macos")]
fn run_macos_event_tap_loop(
    running: Arc<AtomicBool>,
    state: Arc<Mutex<PreemptionStateMachine>>,
    on_preempt: Arc<dyn Fn(PreemptionTrigger) + Send + Sync>,
    stop_requested: Arc<AtomicBool>,
    exited: Arc<AtomicBool>,
    init_tx: std::sync::mpsc::SyncSender<Result<usize, String>>,
) {
    use objc2_core_graphics::CGEventType;
    use std::ffi::c_void;
    use std::ptr::null;
    use std::sync::atomic::AtomicPtr;

    let _exit_guard = TapExitGuard(exited);

    let mask: u64 = (1u64 << CGEventType::KeyDown.0)
        | (1u64 << CGEventType::MouseMoved.0)
        | (1u64 << CGEventType::LeftMouseDown.0)
        | (1u64 << CGEventType::RightMouseDown.0)
        | (1u64 << CGEventType::OtherMouseDown.0)
        | (1u64 << CGEventType::LeftMouseDragged.0)
        | (1u64 << CGEventType::RightMouseDragged.0)
        | (1u64 << CGEventType::OtherMouseDragged.0);

    let ctx = Box::new(TapCallbackContext {
        running: Arc::clone(&running),
        state,
        on_preempt,
        tap_port: AtomicPtr::new(std::ptr::null_mut()),
    });
    let ctx_ptr = Box::into_raw(ctx);

    let tap_port = unsafe {
        tap_ffi::CGEventTapCreate(
            tap_ffi::K_CG_SESSION_EVENT_TAP,
            tap_ffi::K_CG_HEAD_INSERT_EVENT_TAP,
            tap_ffi::K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
            mask,
            cg_event_tap_callback,
            ctx_ptr.cast::<c_void>(),
        )
    };

    if tap_port.is_null() {
        unsafe {
            drop(Box::from_raw(ctx_ptr));
        }
        let _ = init_tx.send(Err("accessibility_required".to_string()));
        return;
    }

    unsafe {
        (*ctx_ptr).tap_port.store(tap_port, Ordering::Release);
    }

    let run_loop_source = unsafe { tap_ffi::CFMachPortCreateRunLoopSource(null(), tap_port, 0) };
    if run_loop_source.is_null() {
        unsafe {
            tap_ffi::CFMachPortInvalidate(tap_port);
            tap_ffi::CFRelease(tap_port as *const c_void);
            drop(Box::from_raw(ctx_ptr));
        }
        let _ = init_tx.send(Err("failed to create CFRunLoopSource for CGEventTap".to_string()));
        return;
    }

    let run_loop = unsafe { tap_ffi::CFRunLoopGetCurrent() };
    unsafe {
        // Retain one reference owned by `TapThreadHandle` for thread-safe `CFRunLoopStop`.
        tap_ffi::CFRetain(run_loop as *const c_void);
        tap_ffi::CFRunLoopAddSource(run_loop, run_loop_source, tap_ffi::kCFRunLoopCommonModes);
        tap_ffi::CGEventTapEnable(tap_port, true);
    }

    running.store(true, Ordering::SeqCst);
    let _ = init_tx.send(Ok(run_loop as usize));

    if !stop_requested.load(Ordering::SeqCst) {
        unsafe {
            tap_ffi::CFRunLoopRun();
        }
    }
    unsafe {
        tap_ffi::CGEventTapEnable(tap_port, false);
        tap_ffi::CFRunLoopRemoveSource(run_loop, run_loop_source, tap_ffi::kCFRunLoopCommonModes);
        tap_ffi::CFMachPortInvalidate(tap_port);
        tap_ffi::CFRelease(run_loop_source as *const c_void);
        tap_ffi::CFRelease(tap_port as *const c_void);
        drop(Box::from_raw(ctx_ptr));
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
        CGEventType::MouseMoved
        | CGEventType::LeftMouseDragged
        | CGEventType::RightMouseDragged
        | CGEventType::OtherMouseDragged => {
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
    fn mouse_takeover_requires_90pt_within_window_and_exempts_synthetic_and_own_windows() {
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

        // Synthetic AI mouse move 500pt away is ignored because of PRAI tag,
        // and refreshes mouse_anchor to (600, 100) so nearby physical jitter does not snap-trigger.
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

        // Small jitter (89.9 pt from the synthetic cursor landing within 600ms) does not trigger takeover.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 689.9, y: 100.0 },
                timestamp_ms: 40,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );

        // Fast physical drag >= 90 pt from (600, 100) within 600ms triggers takeover.
        let ev = sm.classify(&TapRawEvent {
            kind: TapRawEventKind::MouseMoved { x: 690.0, y: 100.0 },
            timestamp_ms: 50,
            user_data: 0,
            modifier_flags: 0,
            handling_window_number: 12,
        });
        assert!(matches!(
            ev,
            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt }) if distance_pt >= 90.0
        ));

        // Physical click/move on PraisonAI's own window (field 92 == 777) 300pt away is exempt
        // AND updates the anchor to (490, 100) so exiting the window never snap-triggers.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseDown { x: 490.0, y: 100.0 },
                timestamp_ms: 80,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 777,
            }),
            None
        );
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 510.0, y: 105.0 },
                timestamp_ms: 100,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None,
            "exiting exempted own-window must not snap-trigger against stale pre-HUD anchor"
        );
    }

    #[test]
    fn slow_pointer_drift_over_600ms_does_not_trigger_takeover() {
        let mut sm = PreemptionStateMachine::new();
        // Drift 40pt every 700ms across 10 steps (400pt total over 7s) — must NEVER trigger.
        for step in 0..10u64 {
            let ev = sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved {
                    x: 100.0 + (step as f64) * 40.0,
                    y: 100.0,
                },
                timestamp_ms: 1_000 + step * (PHYSICAL_MOUSE_WINDOW_MS + 100),
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            });
            assert_eq!(ev, None, "slow drift at step {step} must reset anchor, not trigger");
        }
    }

    #[test]
    fn non_exempt_physical_mouse_down_triggers_immediately() {
        let mut sm = PreemptionStateMachine::new();
        sm.register_own_hud_window(777);

        // Even with no prior mouse anchor, clicking a non-exempt window triggers immediately.
        let ev = sm.classify(&TapRawEvent {
            kind: TapRawEventKind::MouseDown { x: 250.0, y: 250.0 },
            timestamp_ms: 100,
            user_data: 0,
            modifier_flags: 0,
            handling_window_number: 12,
        });
        assert!(matches!(
            ev,
            Some(PreemptionEvent::PhysicalMouseTakeover { .. })
        ));

        // Clicking the exact same coordinate (0pt displacement) still triggers immediately.
        let ev2 = sm.classify(&TapRawEvent {
            kind: TapRawEventKind::MouseDown { x: 250.0, y: 250.0 },
            timestamp_ms: 150,
            user_data: 0,
            modifier_flags: 0,
            handling_window_number: 12,
        });
        assert!(matches!(
            ev2,
            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt }) if distance_pt == 0.0
        ));
    }

    #[test]
    fn monitor_reset_run_state_clears_escape_and_mouse_anchors() {
        let monitor = MacPreemptionMonitor::new();
        monitor.start().expect("start monitor");

        // Prime first Esc and a mouse anchor at (100, 100).
        assert_eq!(
            monitor.process_raw_event(&TapRawEvent {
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
        assert_eq!(
            monitor.process_raw_event(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 100.0, y: 100.0 },
                timestamp_ms: 1000,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );

        // Reset run state: subsequent Esc within 450ms and move 200pt away must re-anchor cleanly.
        monitor.reset_run_state();

        assert_eq!(
            monitor.process_raw_event(&TapRawEvent {
                kind: TapRawEventKind::KeyDown {
                    keycode: MACOS_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
                timestamp_ms: 1100,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            }),
            None
        );
        assert_eq!(
            monitor.process_raw_event(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 300.0, y: 100.0 },
                timestamp_ms: 1100,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );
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

    #[test]
    fn start_with_callback_handles_accessibility_state_cleanly_and_classifies_triggers() {
        assert!(is_user_preemption_trigger(&PreemptionTrigger::DoubleEscape {
            elapsed_ms: 120
        }));
        assert!(is_user_preemption_trigger(
            &PreemptionTrigger::PhysicalMouseTakeover { distance_pt: 45.0 }
        ));
        assert!(!is_user_preemption_trigger(
            &PreemptionTrigger::TapReenabledAfterTimeout
        ));

        let monitor = MacPreemptionMonitor::new();
        let res = monitor.start_with_callback(Arc::new(|_trigger| {}));
        match res {
            Ok(()) => {
                assert!(monitor.is_running());
                monitor.stop().expect("stop live tap cleanly");
                assert!(!monitor.is_running());
            }
            Err(err) => {
                // On headless / ungranted CI runners, returns structured error without panicking.
                assert!(!err.is_empty());
                assert!(!monitor.is_running());
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cg_event_tap_callback_catches_panics_and_never_unwinds_across_ffi() {
        use objc2_core_graphics::{CGEvent, CGEventType};
        use std::sync::atomic::AtomicPtr;

        let running = Arc::new(AtomicBool::new(true));
        let state = Arc::new(Mutex::new(PreemptionStateMachine::new()));
        // Prime first Escape press so the next Escape press immediately fires `on_preempt`.
        let _ = classify_raw_event_shared(
            &running,
            &state,
            &TapRawEvent {
                kind: TapRawEventKind::KeyDown {
                    keycode: MACOS_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
                timestamp_ms: now_epoch_ms(),
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            },
        );
        let ctx = TapCallbackContext {
            running,
            state,
            on_preempt: Arc::new(|_| panic!("simulated panic inside preemption callback")),
            tap_port: AtomicPtr::new(std::ptr::null_mut()),
        };
        let ev = CGEvent::new_keyboard_event(None, MACOS_KEYCODE_ESCAPE, true)
            .expect("create synthetic Escape CGEvent");
        let ev_ptr = std::ptr::from_ref(&*ev) as *mut std::ffi::c_void;
        let ctx_ptr = std::ptr::from_ref(&ctx) as *mut std::ffi::c_void;
        let ret = unsafe {
            cg_event_tap_callback(
                std::ptr::null_mut(),
                CGEventType::KeyDown.0,
                ev_ptr,
                ctx_ptr,
            )
        };
        assert_eq!(ret, ev_ptr, "callback must swallow panic and return event");
    }

    #[test]
    fn concurrent_start_and_stop_do_not_deadlock() {
        let monitor = Arc::new(MacPreemptionMonitor::new());
        let mut threads = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&monitor);
            threads.push(std::thread::spawn(move || {
                let _ = m.start_with_callback(Arc::new(|_| {}));
                let _ = m.stop();
            }));
        }
        for t in threads {
            t.join().expect("concurrent start/stop thread panicked");
        }
        assert!(!monitor.is_running());
    }

    #[test]
    fn preemption_event_queue_stays_bounded_at_256_after_1000_events() {
        let monitor = MacPreemptionMonitor::new();
        monitor.start().expect("start monitor");

        // Establish initial mouse anchor at x = 0.0.
        assert_eq!(
            monitor.process_raw_event(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 0.0, y: 0.0 },
                timestamp_ms: 1,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            }),
            None
        );

        // Emit 1,000 physical mouse takeover events with monotonically increasing step size
        // so we can verify both the <= 256 cap and oldest-first eviction.
        let mut x = 0.0;
        for i in 1..=1_000usize {
            let step = PHYSICAL_MOUSE_TAKEOVER_DISTANCE_PT + i as f64;
            x += step;
            let emitted = monitor.process_raw_event(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x, y: 0.0 },
                timestamp_ms: 1 + i as u64,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 0,
            });
            assert!(matches!(
                emitted,
                Some(PreemptionEvent::PhysicalMouseTakeover { .. })
            ));
        }

        let queued_len = monitor.queue.lock().unwrap().len();
        assert!(
            queued_len <= MAX_QUEUED_PREEMPTION_EVENTS,
            "queue length {queued_len} exceeded MAX_QUEUED_PREEMPTION_EVENTS ({MAX_QUEUED_PREEMPTION_EVENTS})"
        );
        assert_eq!(queued_len, MAX_QUEUED_PREEMPTION_EVENTS);

        let mut drained = Vec::new();
        while let Some(ev) = monitor.poll_event() {
            drained.push(ev);
        }
        assert_eq!(drained.len(), MAX_QUEUED_PREEMPTION_EVENTS);
        // Oldest surviving event should be iteration 1_000 - 256 + 1 = 745 (step = 835.0).
        match drained.first() {
            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt }) => {
                assert!((distance_pt - 835.0).abs() < 1e-6, "got {distance_pt}");
            }
            other => panic!("expected PhysicalMouseTakeover, got {other:?}"),
        }
        // Newest surviving event should be iteration 1_000 (step = 1090.0).
        match drained.last() {
            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt }) => {
                assert!((distance_pt - 1090.0).abs() < 1e-6, "got {distance_pt}");
            }
            other => panic!("expected PhysicalMouseTakeover, got {other:?}"),
        }
    }

    #[test]
    fn synthetic_cursor_move_refreshes_mouse_anchor_preventing_false_takeover() {
        let mut sm = PreemptionStateMachine::new();

        // 1. Physical mouse starts at (100, 100).
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 100.0, y: 100.0 },
                timestamp_ms: 100,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );

        // 2. PraisonAI synthetically moves cursor 1500+ pt away to (1600, 500).
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 1600.0, y: 500.0 },
                timestamp_ms: 200,
                user_data: event_tag_for_pid(9001),
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );

        // 3. 3px physical jitter near the new synthetic cursor position within 200ms
        // MUST return None (no false PhysicalMouseTakeover).
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 1603.0, y: 500.0 },
                timestamp_ms: 300,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );

        // 4. Genuine physical user drag >= 90pt from (1600, 500)/(1603, 500) to (1750, 500)
        // MUST still trigger PhysicalMouseTakeover.
        let takeover = sm.classify(&TapRawEvent {
            kind: TapRawEventKind::MouseMoved { x: 1750.0, y: 500.0 },
            timestamp_ms: 350,
            user_data: 0,
            modifier_flags: 0,
            handling_window_number: 12,
        });
        assert!(matches!(
            takeover,
            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt }) if distance_pt >= 90.0
        ));

        // 5. Synthetic tagged MouseDown also refreshes anchor cleanly.
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseDown { x: 200.0, y: 200.0 },
                timestamp_ms: 400,
                user_data: event_tag_for_pid(9001),
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );
        assert_eq!(
            sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved { x: 202.0, y: 201.0 },
                timestamp_ms: 450,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            }),
            None
        );
    }

    #[test]
    fn physical_mouse_drag_interleaved_with_synthetic_glide_triggers_takeover() {
        let mut sm = PreemptionStateMachine::new();
        let tag = event_tag_for_pid(9001);

        // Interleave 8ms synthetic glide ticks moving right with physical user pulls moving left.
        // Synthetic ticks must NOT reset the physical displacement accumulator.
        let mut fired: Option<PreemptionEvent> = None;
        let mut synth_x = 200.0;
        let mut ts = 1000_u64;
        for _ in 0..4 {
            assert_eq!(
                sm.classify(&TapRawEvent {
                    kind: TapRawEventKind::MouseMoved { x: synth_x, y: 200.0 },
                    timestamp_ms: ts,
                    user_data: tag,
                    modifier_flags: 0,
                    handling_window_number: 12,
                }),
                None
            );
            ts += 4;
            // User yanks physical mouse 32pt left from wherever the synthetic tick just placed it.
            let res = sm.classify(&TapRawEvent {
                kind: TapRawEventKind::MouseMoved {
                    x: synth_x - 32.0,
                    y: 200.0,
                },
                timestamp_ms: ts,
                user_data: 0,
                modifier_flags: 0,
                handling_window_number: 12,
            });
            if res.is_some() {
                fired = res;
                break;
            }
            ts += 4;
            synth_x += 40.0;
        }

        assert!(
            matches!(
                fired,
                Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt }) if distance_pt >= 90.0
            ),
            "expected PhysicalMouseTakeover during interleaved synthetic glide, got {fired:?}"
        );

        // Back-and-forth 2px sensor jitter must not accumulate to takeover.
        sm.reset_run_state();
        for i in 0..40_u64 {
            let x = if i % 2 == 0 { 500.0 } else { 502.0 };
            assert_eq!(
                sm.classify(&TapRawEvent {
                    kind: TapRawEventKind::MouseMoved { x, y: 300.0 },
                    timestamp_ms: 2000 + i * 10,
                    user_data: 0,
                    modifier_flags: 0,
                    handling_window_number: 12,
                }),
                None
            );
        }
    }
}
