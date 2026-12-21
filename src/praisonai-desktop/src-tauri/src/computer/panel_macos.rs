//! Safe macOS floating overlay window configuration, local-monitor anti-self-click
//! filtering, primary-screen notch inset calculation, and ConfirmPill-scoped passive
//! `Escape` monitor.
//!
//! Safety invariants:
//! 1. **Zero runtime ISA swizzling (macOS 26/27 crash elimination)**: Never mutates an
//!    `NSWindow` or `NSView` class pointer or style mask at runtime. Non-activating focus
//!    and single-click interaction rely natively on `tao 0.38` `.focusable(false)` and
//!    `wry 0.58` `.accept_first_mouse(true)`, plus `orderFrontRegardless` for reveal.
//! 2. **Main-thread & panic safety**: Never sends raw `NSWindow` pointers across threads.
//!    Every `run_on_main_thread` closure clones the `WebviewWindow`, queries `ns_window()`
//!    strictly on the main thread, and runs inside `std::panic::catch_unwind`.
//! 3. **Anti-self-click via local `NSEvent` monitor**: A single process-wide local event
//!    monitor inspects mouse/key events targeting registered interactive overlay window
//!    numbers (`computer-hud`, `computer-confirm`) and drops any event tagged with
//!    `PRAISONAI_EVENT_TAG_PREFIX` before AppKit or WKWebView sees it.
//! 4. **Zero key swallowing**: The ConfirmPill passive Escape monitor observes `KeyDown`
//!    (`keyCode == 53`) only while `confirm_pill_active == true`, returns the original
//!    event untouched from the local monitor, and removes both monitors on `Drop`.

use std::collections::HashSet;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock};

use praisonai_computer_core::schema::is_praisonai_event_tag;

/// macOS window level for canvas and HUD overlay windows (above normal apps & menu bar).
pub const OVERLAY_WINDOW_LEVEL: isize = 1000;

/// macOS window level for the `ConfirmPill` overlay (strictly above canvas & HUD).
pub const CONFIRM_WINDOW_LEVEL: isize = 1001;

/// macOS virtual key code for the `Escape` key (`kVK_Escape`).
pub const MACOS_KEYCODE_ESCAPE: u16 = 53;

/// Thread-safe registry of active interactive overlay `NSWindow.windowNumber` values
/// (`computer-hud`, `computer-confirm`) protected by the local anti-self-click monitor.
static INTERACTIVE_OVERLAY_WINDOWS: OnceLock<Mutex<HashSet<isize>>> = OnceLock::new();

fn interactive_overlay_registry() -> &'static Mutex<HashSet<isize>> {
    INTERACTIVE_OVERLAY_WINDOWS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Register an interactive overlay `NSWindow.windowNumber` for anti-self-click filtering.
pub fn register_overlay_window_number(window_number: isize) {
    if window_number > 0 {
        let mut guard = interactive_overlay_registry()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(window_number);
    }
}

/// Unregister an interactive overlay `NSWindow.windowNumber` when hidden or closed.
pub fn unregister_overlay_window_number(window_number: isize) {
    if window_number > 0 {
        let mut guard = interactive_overlay_registry()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.remove(&window_number);
    }
}

/// Return `true` if `window_number` is currently registered as an interactive overlay.
pub fn is_registered_overlay_window_number(window_number: isize) -> bool {
    if window_number <= 0 {
        return false;
    }
    let guard = interactive_overlay_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.contains(&window_number)
}

/// Pure predicate deciding whether an interactive overlay must drop an event.
///
/// Any mouse or keyboard event tagged with `PRAISONAI_EVENT_TAG_PREFIX` was injected
/// synthetically by PraisonAI itself and must never reach ConfirmPill or HUD controls.
pub const fn should_drop_synthetic_panel_event(
    is_mouse_or_key: bool,
    cg_event_user_data: i64,
) -> bool {
    is_mouse_or_key && is_praisonai_event_tag(cg_event_user_data)
}

/// Pure predicate for the local `NSEvent` anti-self-click monitor.
///
/// Drops only synthetic AI-tagged mouse/key events whose destination `windowNumber`
/// belongs to a registered interactive overlay window (`computer-hud`, `computer-confirm`).
pub const fn should_drop_local_overlay_event(
    window_number: isize,
    is_registered_overlay: bool,
    is_mouse_or_key: bool,
    cg_event_user_data: i64,
) -> bool {
    window_number > 0
        && is_registered_overlay
        && should_drop_synthetic_panel_event(is_mouse_or_key, cg_event_user_data)
}

/// Pure predicate deciding whether closing/answering `ConfirmPill` should restore
/// activation to the application that was frontmost before the pill appeared.
///
/// Returns `Some(prev_pid)` ONLY when:
/// 1. Our own process (`self_pid`) is currently frontmost (because clicking the
///    `ConfirmPill` window activated PraisonAI), AND
/// 2. `previous_pid` is a valid distinct external application (`prev_pid > 0 && prev_pid != self_pid`).
///
/// If the user explicitly switched to a different third-party app while ConfirmPill was open,
/// `current_frontmost_pid != Some(self_pid)` so this returns `None` and never overrides
/// the post-confirmation TOCTOU drift check.
pub const fn should_restore_previous_app(
    current_frontmost_pid: Option<u32>,
    self_pid: u32,
    previous_pid: Option<u32>,
) -> Option<u32> {
    match (current_frontmost_pid, previous_pid) {
        (Some(cur), Some(prev)) if cur == self_pid && prev > 0 && prev != self_pid => Some(prev),
        _ => None,
    }
}

/// Pure notch inset helper from macOS `NSScreen` metrics (`safeAreaInsets.top` and
/// top menu-bar inset derived from `frame` vs `visibleFrame`).
pub fn compute_macos_notch_inset(safe_area_top: f64, visible_top_inset: f64) -> f64 {
    let safe_top = if safe_area_top.is_finite() {
        safe_area_top.max(0.0)
    } else {
        0.0
    };
    if safe_top > 0.0 {
        return safe_top;
    }
    // On older macOS builds without `safeAreaInsets`, only treat unusually tall top
    // bars (> 25pt standard menu bar) as notch overhang.
    let vis_top = if visible_top_inset.is_finite() {
        visible_top_inset.max(0.0)
    } else {
        0.0
    };
    (vis_top - 25.0).max(0.0)
}

/// Populate `slot` lazily via `init`, caching `Some(value)` on success while leaving
/// `None` uncached so transient installation failures can be retried on subsequent calls.
#[cfg(any(target_os = "macos", test))]
fn ensure_retryable_slot<T, F>(slot: &Mutex<Option<T>>, init: F) -> bool
where
    F: FnOnce() -> Option<T>,
{
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return true;
    }
    if let Some(value) = init() {
        *guard = Some(value);
        true
    } else {
        false
    }
}

/// Pure helper executing a reveal closure only if `cancelled` has not been latched.
#[cfg(any(target_os = "macos", test))]
fn run_if_not_cancelled<F>(cancelled: &AtomicBool, action: F) -> Option<Result<(), String>>
where
    F: FnOnce() -> Result<(), String>,
{
    if cancelled.load(std::sync::atomic::Ordering::SeqCst) {
        return None;
    }
    Some(action())
}

#[cfg(target_os = "macos")]
mod imp {
    use super::*;

    use std::ptr::NonNull;
    use std::sync::atomic::Ordering;

    use block2::RcBlock;
    use objc2::runtime::{AnyObject, Bool};
    use objc2::{ffi, msg_send, sel, MainThreadMarker};
    use objc2_app_kit::{
        NSEvent, NSEventMask, NSEventType, NSScreen, NSWindow, NSWindowCollectionBehavior,
        NSWindowSharingType,
    };
    use objc2_core_graphics::{CGEvent, CGEventField};
    use tauri::Runtime;

    fn is_mouse_or_key_event(event_type: NSEventType) -> bool {
        matches!(
            event_type,
            NSEventType::LeftMouseDown
                | NSEventType::LeftMouseUp
                | NSEventType::LeftMouseDragged
                | NSEventType::RightMouseDown
                | NSEventType::RightMouseUp
                | NSEventType::RightMouseDragged
                | NSEventType::OtherMouseDown
                | NSEventType::OtherMouseUp
                | NSEventType::OtherMouseDragged
                | NSEventType::MouseMoved
                | NSEventType::ScrollWheel
                | NSEventType::KeyDown
                | NSEventType::KeyUp
                | NSEventType::FlagsChanged
        )
    }

    fn event_user_data_tag(event: &NSEvent) -> i64 {
        event
            .CGEvent()
            .map(|cg| CGEvent::integer_value_field(Some(&cg), CGEventField::EventSourceUserData))
            .unwrap_or(0)
    }

    /// Install the single process-wide local `NSEvent` anti-self-click monitor on the
    /// macOS main thread. Must only be called on the main thread.
    ///
    /// Uses `OnceLock<Mutex<Option<MonitorToken>>>` so if AppKit ever returns `None`,
    /// failure is not permanently cached and the next interactive overlay retries.
    fn ensure_anti_self_click_monitor_on_main(_mtm: MainThreadMarker) -> bool {
        static LOCAL_EVENT_MONITOR: OnceLock<Mutex<Option<MonitorToken>>> = OnceLock::new();
        let cell = LOCAL_EVENT_MONITOR.get_or_init(|| Mutex::new(None));
        ensure_retryable_slot(cell, || {
            let mask = NSEventMask::LeftMouseDown
                | NSEventMask::LeftMouseUp
                | NSEventMask::LeftMouseDragged
                | NSEventMask::RightMouseDown
                | NSEventMask::RightMouseUp
                | NSEventMask::RightMouseDragged
                | NSEventMask::OtherMouseDown
                | NSEventMask::OtherMouseUp
                | NSEventMask::OtherMouseDragged
                | NSEventMask::MouseMoved
                | NSEventMask::ScrollWheel
                | NSEventMask::KeyDown
                | NSEventMask::KeyUp
                | NSEventMask::FlagsChanged;

            let local_block = RcBlock::new(move |event_ptr: NonNull<NSEvent>| -> *mut NSEvent {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let event = unsafe { event_ptr.as_ref() };
                    let win_num = event.windowNumber();
                    let is_registered = is_registered_overlay_window_number(win_num);
                    if !is_registered {
                        return event_ptr.as_ptr();
                    }
                    let mouse_or_key = is_mouse_or_key_event(event.r#type());
                    let user_data = event_user_data_tag(event);
                    if should_drop_local_overlay_event(
                        win_num,
                        is_registered,
                        mouse_or_key,
                        user_data,
                    ) {
                        std::ptr::null_mut()
                    } else {
                        event_ptr.as_ptr()
                    }
                }))
                .unwrap_or(event_ptr.as_ptr())
            });

            unsafe { NSEvent::addLocalMonitorForEventsMatchingMask_handler(mask, &local_block) }
                .map(|retained| MonitorToken(objc2::rc::Retained::into_raw(retained)))
        })
    }

    /// Apply native macOS floating overlay window properties atomically on the main thread
    /// with zero runtime class swizzling or style-mask mutations.
    fn apply_macos_overlay_window_on_main<R: Runtime>(
        mtm: MainThreadMarker,
        window: &tauri::WebviewWindow<R>,
        is_confirm: bool,
        interactive: bool,
    ) -> bool {
        let Ok(raw_ptr) = window.ns_window() else {
            return false;
        };
        if raw_ptr.is_null() {
            return false;
        }

        // SAFETY: Verified on the macOS main thread (`mtm`) and non-null `NSWindow`
        // obtained directly from `window.ns_window()` on this thread.
        let ns_window = unsafe { &*(raw_ptr.cast::<NSWindow>()) };

        unsafe {
            ns_window.setReleasedWhenClosed(false);
        }

        // Keep ConfirmPill strictly above canvas/HUD and above menu bar / full-screen spaces.
        let level = if is_confirm {
            CONFIRM_WINDOW_LEVEL
        } else {
            OVERLAY_WINDOW_LEVEL
        };
        ns_window.setLevel(level);

        // Visible across all Spaces and full-screen apps; never enters Cmd+Tab/window cycle.
        let behavior = NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle;
        ns_window.setCollectionBehavior(behavior);

        ns_window.setHidesOnDeactivate(false);
        ns_window.setHasShadow(false);
        ns_window.setIgnoresMouseEvents(!interactive);

        // Exclude overlay from screen capture / ScreenCaptureKit / screenshots.
        ns_window.setSharingType(NSWindowSharingType::None);

        let win_num = ns_window.windowNumber();
        if interactive {
            register_overlay_window_number(win_num);
            if !ensure_anti_self_click_monitor_on_main(mtm) {
                return false;
            }
        } else {
            unregister_overlay_window_number(win_num);
        }

        true
    }

    /// Configure a Tauri overlay window on macOS atomically on the main thread without
    /// any runtime class swizzling.
    pub fn configure_macos_overlay_window<R: Runtime>(
        window: &tauri::WebviewWindow<R>,
        is_confirm: bool,
        interactive: bool,
    ) -> bool {
        if let Some(mtm) = MainThreadMarker::new() {
            return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                apply_macos_overlay_window_on_main(mtm, window, is_confirm, interactive)
            }))
            .unwrap_or(false);
        }

        let (tx, rx) = std::sync::mpsc::sync_channel::<bool>(1);
        let win = window.clone();
        let dispatch_res = window.run_on_main_thread(move || {
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let Some(mtm) = MainThreadMarker::new() else {
                    return false;
                };
                apply_macos_overlay_window_on_main(mtm, &win, is_confirm, interactive)
            }))
            .unwrap_or(false);
            let _ = tx.send(ok);
        });
        if dispatch_res.is_err() {
            return false;
        }
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or(false)
    }

    /// Backward-compatible wrapper for [`configure_macos_overlay_window`] assuming an
    /// interactive overlay window.
    #[allow(dead_code)]
    pub fn configure_macos_overlay_panel<R: Runtime>(
        window: &tauri::WebviewWindow<R>,
        is_confirm: bool,
    ) -> bool {
        configure_macos_overlay_window(window, is_confirm, true)
    }

    /// Reveal an overlay window on macOS via `-[NSWindow orderFrontRegardless]` so it
    /// appears at its configured window level without activating the app or stealing focus.
    ///
    /// Returns `Err` if main-thread dispatch fails, panics, or times out; on timeout,
    /// sets a shared cancellation flag so a late main-thread closure skips `orderFrontRegardless`.
    pub fn show_overlay_without_activating<R: Runtime>(
        window: &tauri::WebviewWindow<R>,
    ) -> Result<(), String> {
        let reveal_on_main = |w: &tauri::WebviewWindow<R>| -> Result<(), String> {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let raw_ptr = w
                    .ns_window()
                    .map_err(|e| format!("failed to access ns_window for reveal: {e}"))?;
                if raw_ptr.is_null() {
                    return Err("ns_window returned null pointer for reveal".to_string());
                }
                let ns_window = unsafe { &*(raw_ptr.cast::<NSWindow>()) };
                ns_window.orderFrontRegardless();
                Ok(())
            }))
            .unwrap_or_else(|_| Err("panic while revealing macOS overlay window".to_string()))
        };

        if MainThreadMarker::new().is_some() {
            return reveal_on_main(window);
        }

        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_on_main = Arc::clone(&cancelled);
        let win = window.clone();
        window
            .run_on_main_thread(move || {
                if let Some(res) =
                    run_if_not_cancelled(&cancelled_on_main, || reveal_on_main(&win))
                {
                    let _ = tx.send(res);
                }
            })
            .map_err(|e| format!("failed to dispatch overlay reveal to main thread: {e}"))?;

        match rx.recv_timeout(std::time::Duration::from_secs(2)) {
            Ok(res) => res,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                cancelled.store(true, Ordering::SeqCst);
                Err("timed out waiting for main thread to reveal macOS overlay window".to_string())
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                cancelled.store(true, Ordering::SeqCst);
                Err("main thread overlay reveal channel disconnected".to_string())
            }
        }
    }

    /// Remove a Tauri overlay window's `NSWindow.windowNumber` from the anti-self-click
    /// registry when hiding or closing the overlay.
    pub fn unregister_overlay_window<R: Runtime>(window: &tauri::WebviewWindow<R>) {
        if let Some(win_num) = macos_window_number(window) {
            unregister_overlay_window_number(win_num as isize);
        }
    }

    /// Read the primary monitor's (`NSScreen.screens.firstObject`, origin `(0, 0)`)
    /// `safeAreaInsets.top` / `visibleFrame` on the main thread so HUD placement never
    /// follows whichever secondary display happens to be focused.
    pub fn macos_notch_top_inset() -> f64 {
        let Some(mtm) = MainThreadMarker::new() else {
            return 0.0;
        };
        let screens = NSScreen::screens(mtm);
        let Some(screen) = screens.firstObject() else {
            return 0.0;
        };

        let frame = screen.frame();
        let visible = screen.visibleFrame();
        let visible_top_inset =
            (frame.origin.y + frame.size.height) - (visible.origin.y + visible.size.height);

        let responds_safe_area: Bool =
            unsafe { msg_send![&*screen, respondsToSelector: sel!(safeAreaInsets)] };
        let safe_top = if responds_safe_area.as_bool() {
            screen.safeAreaInsets().top
        } else {
            0.0
        };

        compute_macos_notch_inset(safe_top, visible_top_inset)
    }

    /// Read `macos_notch_top_inset()` safely from any thread via `AppHandle::run_on_main_thread`.
    pub fn macos_notch_top_inset_for_app<R: Runtime>(app: &tauri::AppHandle<R>) -> f64 {
        if MainThreadMarker::new().is_some() {
            return std::panic::catch_unwind(std::panic::AssertUnwindSafe(macos_notch_top_inset))
                .unwrap_or(0.0);
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<f64>(1);
        if app
            .run_on_main_thread(move || {
                let inset =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(macos_notch_top_inset))
                        .unwrap_or(0.0);
                let _ = tx.send(inset);
            })
            .is_err()
        {
            return 0.0;
        }
        rx.recv_timeout(std::time::Duration::from_secs(1))
            .unwrap_or(0.0)
    }

    #[repr(C)]
    struct DispatchQueueOpaque {
        _private: [u8; 0],
    }

    extern "C" {
        static _dispatch_main_q: DispatchQueueOpaque;
        fn dispatch_async_f(
            queue: *const DispatchQueueOpaque,
            context: *mut std::ffi::c_void,
            work: extern "C" fn(*mut std::ffi::c_void),
        );
    }

    extern "C" fn remove_monitor_on_main(ctx: *mut std::ffi::c_void) {
        if ctx.is_null() {
            return;
        }
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            let ptr = ctx.cast::<AnyObject>();
            let obj = &*ptr;
            NSEvent::removeMonitor(obj);
            ffi::objc_release(ptr);
        }));
    }

    extern "C" fn run_boxed_closure_on_main(ctx: *mut std::ffi::c_void) {
        if ctx.is_null() {
            return;
        }
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let work = unsafe { Box::from_raw(ctx.cast::<Box<dyn FnOnce() + Send>>()) };
            work();
        }));
    }

    fn dispatch_to_main_queue<F>(f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let boxed: Box<Box<dyn FnOnce() + Send>> = Box::new(Box::new(f));
        let raw = Box::into_raw(boxed).cast::<std::ffi::c_void>();
        unsafe {
            dispatch_async_f(
                std::ptr::addr_of!(_dispatch_main_q),
                raw,
                run_boxed_closure_on_main,
            );
        }
    }

    /// Raw retained `NSEvent` monitor token wrapped for cross-thread cleanup on `Drop`.
    struct MonitorToken(*mut AnyObject);
    unsafe impl Send for MonitorToken {}
    unsafe impl Sync for MonitorToken {}

    impl Drop for MonitorToken {
        fn drop(&mut self) {
            let ptr = self.0;
            if !ptr.is_null() {
                self.0 = std::ptr::null_mut();
                if MainThreadMarker::new().is_some() {
                    remove_monitor_on_main(ptr.cast::<std::ffi::c_void>());
                } else {
                    unsafe {
                        dispatch_async_f(
                            std::ptr::addr_of!(_dispatch_main_q),
                            ptr.cast::<std::ffi::c_void>(),
                            remove_monitor_on_main,
                        );
                    }
                }
            }
        }
    }

    /// RAII drop-guard for ConfirmPill-scoped passive macOS `Escape` monitoring.
    ///
    /// Dropping this guard immediately removes both the global and local `NSEvent`
    /// monitors on the macOS main thread so no background keyboard listener persists
    /// after ConfirmPill closes.
    pub struct MacosEscapeMonitorGuard {
        _global: Option<MonitorToken>,
        _local: Option<MonitorToken>,
    }

    impl MacosEscapeMonitorGuard {
        pub fn inactive() -> Self {
            Self {
                _global: None,
                _local: None,
            }
        }
    }

    fn install_macos_escape_monitors_on_main(
        confirm_pill_active: Arc<AtomicBool>,
        on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
    ) -> MacosEscapeMonitorGuard {
        if !confirm_pill_active.load(Ordering::SeqCst) {
            return MacosEscapeMonitorGuard::inactive();
        }

        let active_global = Arc::clone(&confirm_pill_active);
        let cb_global = Arc::clone(&on_escape);
        let global_block = RcBlock::new(move |event_ptr: NonNull<NSEvent>| {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if !active_global.load(Ordering::SeqCst) {
                    return;
                }
                let event = unsafe { event_ptr.as_ref() };
                if event.keyCode() == MACOS_KEYCODE_ESCAPE
                    && !is_praisonai_event_tag(event_user_data_tag(event))
                {
                    cb_global();
                }
            }));
        });

        let active_local = Arc::clone(&confirm_pill_active);
        let cb_local = Arc::clone(&on_escape);
        let local_block = RcBlock::new(move |event_ptr: NonNull<NSEvent>| -> *mut NSEvent {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if active_local.load(Ordering::SeqCst) {
                    let event = unsafe { event_ptr.as_ref() };
                    if event.keyCode() == MACOS_KEYCODE_ESCAPE
                        && !is_praisonai_event_tag(event_user_data_tag(event))
                    {
                        cb_local();
                    }
                }
            }));
            // Zero key swallowing: always pass the event through untouched.
            event_ptr.as_ptr()
        });

        let global_monitor = NSEvent::addGlobalMonitorForEventsMatchingMask_handler(
            NSEventMask::KeyDown,
            &global_block,
        )
        .map(|retained| MonitorToken(objc2::rc::Retained::into_raw(retained)));

        let local_monitor = unsafe {
            NSEvent::addLocalMonitorForEventsMatchingMask_handler(
                NSEventMask::KeyDown,
                &local_block,
            )
        }
        .map(|retained| MonitorToken(objc2::rc::Retained::into_raw(retained)));

        MacosEscapeMonitorGuard {
            _global: global_monitor,
            _local: local_monitor,
        }
    }

    /// Start ConfirmPill-scoped passive `Escape` (`keyCode == 53`) monitors on the macOS
    /// main thread using both `addGlobalMonitorForEventsMatchingMask` and
    /// `addLocalMonitorForEventsMatchingMask`.
    pub fn start_macos_escape_monitor(
        confirm_pill_active: Arc<AtomicBool>,
        on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
    ) -> MacosEscapeMonitorGuard {
        if !confirm_pill_active.load(Ordering::SeqCst) {
            return MacosEscapeMonitorGuard::inactive();
        }
        if MainThreadMarker::new().is_some() {
            return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                install_macos_escape_monitors_on_main(confirm_pill_active, on_escape)
            }))
            .unwrap_or_else(|_| MacosEscapeMonitorGuard::inactive());
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<MacosEscapeMonitorGuard>(1);
        dispatch_to_main_queue(move || {
            let guard = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                install_macos_escape_monitors_on_main(confirm_pill_active, on_escape)
            }))
            .unwrap_or_else(|_| MacosEscapeMonitorGuard::inactive());
            let _ = tx.send(guard);
        });
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or_else(|_| MacosEscapeMonitorGuard::inactive())
    }

    /// Start ConfirmPill-scoped passive `Escape` monitors via `AppHandle::run_on_main_thread`
    /// so AppKit `NSEvent` monitors are always installed on the macOS main thread.
    pub fn start_macos_escape_monitor_for_app<R: Runtime>(
        app: &tauri::AppHandle<R>,
        confirm_pill_active: Arc<AtomicBool>,
        on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
    ) -> MacosEscapeMonitorGuard {
        if !confirm_pill_active.load(Ordering::SeqCst) {
            return MacosEscapeMonitorGuard::inactive();
        }
        if MainThreadMarker::new().is_some() {
            return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                install_macos_escape_monitors_on_main(confirm_pill_active, on_escape)
            }))
            .unwrap_or_else(|_| MacosEscapeMonitorGuard::inactive());
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<MacosEscapeMonitorGuard>(1);
        if app
            .run_on_main_thread(move || {
                let guard = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    install_macos_escape_monitors_on_main(confirm_pill_active, on_escape)
                }))
                .unwrap_or_else(|_| MacosEscapeMonitorGuard::inactive());
                let _ = tx.send(guard);
            })
            .is_err()
        {
            return MacosEscapeMonitorGuard::inactive();
        }
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or_else(|_| MacosEscapeMonitorGuard::inactive())
    }

    /// Snapshot the currently frontmost external application's PID on macOS before showing
    /// `ConfirmPill`. Returns `None` if PraisonAI itself is already frontmost.
    pub fn capture_previous_non_self_frontmost_pid() -> Option<u32> {
        let self_pid = std::process::id();
        praisonai_computer_core::macos::frontmost_app_macos()
            .pid
            .filter(|&pid| pid > 0 && pid != self_pid)
    }

    /// If clicking `ConfirmPill` activated PraisonAI (`frontmost == self_pid`), ask macOS
    /// AppKit to transfer activation back to `previous_pid` without blocking the main thread.
    ///
    /// On macOS 14+, cooperates with `NSApplication.yieldActivationToApplication:` before
    /// activating the target `NSRunningApplication`, with `activateWithOptions` as fallback.
    /// Returns `Some(prev_pid)` when restoration was requested so background bridge threads
    /// can briefly wait for AppKit to complete the handoff before TOCTOU drift recheck.
    pub fn request_restore_previous_app_if_self_active(previous_pid: Option<u32>) -> Option<u32> {
        let self_pid = std::process::id();
        let current_pid = praisonai_computer_core::macos::frontmost_app_macos().pid;
        let target_pid = should_restore_previous_app(current_pid, self_pid, previous_pid)?;
        let cls = objc2::runtime::AnyClass::get(c"NSRunningApplication")?;
        let target_app: Option<objc2::rc::Retained<AnyObject>> = unsafe {
            msg_send![cls, runningApplicationWithProcessIdentifier: target_pid as libc::pid_t]
        };
        let target_app = target_app?;
        // macOS 14+ cooperative activation: yield from our active NSApplication first when supported.
        if let Some(app_cls) = objc2::runtime::AnyClass::get(c"NSApplication") {
            let ns_app: Option<objc2::rc::Retained<AnyObject>> =
                unsafe { msg_send![app_cls, sharedApplication] };
            if let Some(ns_app) = ns_app {
                let responds_yield: Bool = unsafe {
                    msg_send![&*ns_app, respondsToSelector: sel!(yieldActivationToApplication:)]
                };
                if responds_yield.as_bool() {
                    let _: () =
                        unsafe { msg_send![&*ns_app, yieldActivationToApplication: &*target_app] };
                }
            }
        }
        // Activate target application (NSApplicationActivateIgnoringOtherApps = 2 on <= macOS 13;
        // cooperative activation after yieldActivationToApplication: on macOS 14+).
        let activated: Bool = unsafe { msg_send![&*target_app, activateWithOptions: 2usize] };
        if activated.as_bool() {
            Some(target_pid)
        } else {
            None
        }
    }

    /// Poll `NSWorkspace.sharedWorkspace.frontmostApplication` on a background thread until
    /// `expected_pid` becomes frontmost (or `timeout` elapses). Never call on the main thread.
    pub fn wait_for_frontmost_pid(expected_pid: u32, timeout: std::time::Duration) -> bool {
        if expected_pid == 0 || MainThreadMarker::new().is_some() {
            return false;
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if praisonai_computer_core::macos::frontmost_app_macos().pid == Some(expected_pid) {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
    }

    /// Query the native macOS `NSWindow.windowNumber` for a Tauri window (used for
    /// `CGEvent` field-92 own-HUD preemption exemption and anti-self-click registration).
    pub fn macos_window_number<R: Runtime>(window: &tauri::WebviewWindow<R>) -> Option<i64> {
        if MainThreadMarker::new().is_some() {
            return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let raw_ptr = window.ns_window().ok()?;
                if raw_ptr.is_null() {
                    return None;
                }
                let num = unsafe {
                    let ns_window = &*(raw_ptr.cast::<NSWindow>());
                    ns_window.windowNumber() as i64
                };
                (num > 0).then_some(num)
            }))
            .ok()
            .flatten();
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<Option<i64>>(1);
        let w = window.clone();
        if window
            .run_on_main_thread(move || {
                let num = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w.ns_window().ok().and_then(|raw_ptr| {
                        if raw_ptr.is_null() {
                            return None;
                        }
                        let n = unsafe {
                            let ns_window = &*(raw_ptr.cast::<NSWindow>());
                            ns_window.windowNumber() as i64
                        };
                        (n > 0).then_some(n)
                    })
                }))
                .ok()
                .flatten();
                let _ = tx.send(num);
            })
            .is_err()
        {
            return None;
        }
        rx.recv_timeout(std::time::Duration::from_secs(1))
            .ok()
            .flatten()
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::*;
    use tauri::Runtime;

    /// Cross-OS no-op guard for non-macOS targets.
    pub struct MacosEscapeMonitorGuard;

    impl MacosEscapeMonitorGuard {
        pub fn inactive() -> Self {
            Self
        }
    }

    impl Drop for MacosEscapeMonitorGuard {
        fn drop(&mut self) {}
    }

    pub fn configure_macos_overlay_window<R: Runtime>(
        _window: &tauri::WebviewWindow<R>,
        _is_confirm: bool,
        _interactive: bool,
    ) -> bool {
        false
    }

    #[allow(dead_code)]
    pub fn configure_macos_overlay_panel<R: Runtime>(
        _window: &tauri::WebviewWindow<R>,
        _is_confirm: bool,
    ) -> bool {
        false
    }

    pub fn show_overlay_without_activating<R: Runtime>(
        window: &tauri::WebviewWindow<R>,
    ) -> Result<(), String> {
        window
            .show()
            .map_err(|e| format!("failed to show overlay window: {e}"))
    }

    pub fn unregister_overlay_window<R: Runtime>(_window: &tauri::WebviewWindow<R>) {}

    pub fn macos_notch_top_inset() -> f64 {
        0.0
    }

    pub fn macos_notch_top_inset_for_app<R: Runtime>(_app: &tauri::AppHandle<R>) -> f64 {
        0.0
    }

    pub fn capture_previous_non_self_frontmost_pid() -> Option<u32> {
        None
    }

    pub fn request_restore_previous_app_if_self_active(_previous_pid: Option<u32>) -> Option<u32> {
        None
    }

    pub fn wait_for_frontmost_pid(_expected_pid: u32, _timeout: std::time::Duration) -> bool {
        false
    }

    pub fn macos_window_number<R: Runtime>(_window: &tauri::WebviewWindow<R>) -> Option<i64> {
        None
    }

    pub fn start_macos_escape_monitor(
        _confirm_pill_active: Arc<AtomicBool>,
        _on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
    ) -> MacosEscapeMonitorGuard {
        MacosEscapeMonitorGuard::inactive()
    }

    pub fn start_macos_escape_monitor_for_app<R: Runtime>(
        _app: &tauri::AppHandle<R>,
        _confirm_pill_active: Arc<AtomicBool>,
        _on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
    ) -> MacosEscapeMonitorGuard {
        MacosEscapeMonitorGuard::inactive()
    }
}

pub use imp::{
    capture_previous_non_self_frontmost_pid, configure_macos_overlay_panel,
    configure_macos_overlay_window, macos_notch_top_inset, macos_notch_top_inset_for_app,
    macos_window_number, request_restore_previous_app_if_self_active,
    show_overlay_without_activating, start_macos_escape_monitor,
    start_macos_escape_monitor_for_app, unregister_overlay_window, wait_for_frontmost_pid,
    MacosEscapeMonitorGuard,
};

#[cfg(test)]
mod tests {
    use super::*;
    use praisonai_computer_core::schema::event_tag_for_pid;

    #[test]
    fn synthetic_event_drop_blocks_ai_tagged_mouse_and_key_only() {
        let ai_tag = event_tag_for_pid(9999);
        assert!(should_drop_synthetic_panel_event(true, ai_tag));
        assert!(!should_drop_synthetic_panel_event(false, ai_tag));
        assert!(!should_drop_synthetic_panel_event(true, 0));
        assert!(!should_drop_synthetic_panel_event(true, 0x1234_5678));
    }

    #[test]
    fn local_overlay_event_filter_scopes_drops_to_registered_overlay_windows() {
        let ai_tag = event_tag_for_pid(4321);
        assert!(should_drop_local_overlay_event(777, true, true, ai_tag));
        // Unregistered windows (e.g. main app window) are never dropped.
        assert!(!should_drop_local_overlay_event(777, false, true, ai_tag));
        // Invalid window number is never dropped.
        assert!(!should_drop_local_overlay_event(0, true, true, ai_tag));
        assert!(!should_drop_local_overlay_event(-1, true, true, ai_tag));
        // Real user clicks/keys on registered overlays pass through untouched.
        assert!(!should_drop_local_overlay_event(777, true, true, 0));
        // Non-mouse/key events pass through untouched.
        assert!(!should_drop_local_overlay_event(777, true, false, ai_tag));
    }

    #[test]
    fn interactive_overlay_window_registry_tracks_and_cleans_up_window_numbers() {
        let win_num: isize = 98_765_432;
        unregister_overlay_window_number(win_num);
        assert!(!is_registered_overlay_window_number(win_num));

        register_overlay_window_number(0);
        register_overlay_window_number(-5);
        assert!(!is_registered_overlay_window_number(0));
        assert!(!is_registered_overlay_window_number(-5));

        register_overlay_window_number(win_num);
        assert!(is_registered_overlay_window_number(win_num));

        unregister_overlay_window_number(win_num);
        assert!(!is_registered_overlay_window_number(win_num));
    }

    #[test]
    fn notch_inset_prefers_safe_area_and_handles_fallback() {
        assert_eq!(compute_macos_notch_inset(32.0, 38.0), 32.0);
        assert_eq!(compute_macos_notch_inset(0.0, 25.0), 0.0);
        assert_eq!(compute_macos_notch_inset(0.0, 38.0), 13.0);
        assert_eq!(compute_macos_notch_inset(f64::NAN, f64::INFINITY), 0.0);
    }

    #[test]
    fn escape_monitor_is_inactive_when_confirm_pill_flag_is_false() {
        let active = Arc::new(AtomicBool::new(false));
        let called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called);
        let guard = start_macos_escape_monitor(
            active,
            Arc::new(move || {
                called_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            }),
        );
        drop(guard);
        assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn panel_macos_contains_zero_runtime_class_swizzling() {
        let src = include_str!("panel_macos.rs");
        for forbidden in [
            concat!("object_", "setClass"),
            concat!("objc_", "allocateClassPair"),
            concat!("Class", "Builder"),
            concat!("Nonactivating", "Panel"),
            concat!("PraisonAI", "FirstMouse"),
            concat!("PraisonAI", "OverlayPanel"),
        ] {
            assert!(
                !src.contains(forbidden),
                "panel_macos.rs must not contain runtime swizzling primitive `{forbidden}`"
            );
        }
    }

    #[test]
    fn retryable_monitor_slot_retries_after_none_and_caches_once_installed() {
        let slot: Mutex<Option<usize>> = Mutex::new(None);
        let mut attempts = 0usize;

        // First attempt returns None -> returns false and does NOT cache failure.
        assert!(!ensure_retryable_slot(&slot, || {
            attempts += 1;
            None
        }));
        assert_eq!(attempts, 1);
        assert!(slot.lock().unwrap().is_none());

        // Second attempt returns Some -> returns true and caches the token.
        assert!(ensure_retryable_slot(&slot, || {
            attempts += 1;
            Some(42)
        }));
        assert_eq!(attempts, 2);
        assert_eq!(*slot.lock().unwrap(), Some(42));

        // Third call sees cached Some and does NOT re-run initializer.
        assert!(ensure_retryable_slot(&slot, || {
            attempts += 1;
            Some(99)
        }));
        assert_eq!(attempts, 2);
        assert_eq!(*slot.lock().unwrap(), Some(42));
    }

    #[test]
    fn should_restore_previous_app_only_when_self_is_active_and_previous_is_external() {
        // Clicking ConfirmPill activated PraisonAI (pid 100) while Terminal (pid 200) was active.
        assert_eq!(should_restore_previous_app(Some(100), 100, Some(200)), Some(200));
        // User switched to a third-party app (pid 300): NEVER override TOCTOU drift check.
        assert_eq!(should_restore_previous_app(Some(300), 100, Some(200)), None);
        // Terminal stayed frontmost (e.g. voice or Esc without focus steal): no-op.
        assert_eq!(should_restore_previous_app(Some(200), 100, Some(200)), None);
        // PraisonAI was already frontmost before ConfirmPill opened: no external app to restore.
        assert_eq!(should_restore_previous_app(Some(100), 100, Some(100)), None);
        assert_eq!(should_restore_previous_app(Some(100), 100, None), None);
        assert_eq!(should_restore_previous_app(Some(100), 100, Some(0)), None);
        assert_eq!(should_restore_previous_app(None, 100, Some(200)), None);
    }

    #[test]
    fn cancellable_reveal_skips_action_once_cancelled_flag_is_set() {
        let cancelled = AtomicBool::new(false);
        let mut ran = false;
        assert_eq!(
            run_if_not_cancelled(&cancelled, || {
                ran = true;
                Ok(())
            }),
            Some(Ok(()))
        );
        assert!(ran);

        cancelled.store(true, std::sync::atomic::Ordering::SeqCst);
        let mut ran_after_cancel = false;
        assert_eq!(
            run_if_not_cancelled(&cancelled, || {
                ran_after_cancel = true;
                Ok(())
            }),
            None
        );
        assert!(!ran_after_cancel);
    }
}
