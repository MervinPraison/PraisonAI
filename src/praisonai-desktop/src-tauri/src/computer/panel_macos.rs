//! Safe macOS non-activating `NSPanel` configuration, single-click `acceptsFirstMouse`,
//! MacBook Pro notch inset calculation, and ConfirmPill-scoped passive `Escape` monitor.
//!
//! Safety invariants:
//! 1. **CRITICAL `SIGABRT` GUARD**: Before calling `object_setClass` to upgrade a
//!    `tao 0.35.3` `NSWindow` into our `NSPanel` subclass, we verify
//!    `class_getInstanceSize(panel_cls) <= class_getInstanceSize(orig_cls)`. If the
//!    condition fails (e.g. a future macOS / tao layout widens `NSPanel`), we skip
//!    `object_setClass` and fall back gracefully to standard floating window config.
//! 2. **Ivar parity with `tao 0.35.3`**: Our `NSPanel` subclass declares the exact
//!    `"focusable"` `Bool` ivar that `tao`'s `TaoWindow` expects, and never touches or
//!    replaces `tao`'s `NSWindowDelegate`.
//! 3. **Anti-self-click**: `sendEvent:` inspects each mouse/keyboard `NSEvent`'s
//!    `CGEvent` `kCGEventSourceUserData` field and drops any event tagged with
//!    `PRAISONAI_EVENT_TAG_PREFIX`, making it impossible for synthetic AI HID events
//!    to click ConfirmPill Allow/Deny or HUD controls.
//! 4. **Zero key swallowing**: The ConfirmPill passive Escape monitor observes `KeyDown`
//!    (`keyCode == 53`) only while `confirm_pill_active == true`, returns the original
//!    event untouched from the local monitor, and removes both monitors on `Drop`.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use praisonai_computer_core::schema::is_praisonai_event_tag;

/// macOS window level for canvas and HUD overlay windows (above normal apps & menu bar).
pub const OVERLAY_WINDOW_LEVEL: isize = 1000;

/// macOS window level for the `ConfirmPill` overlay (strictly above canvas & HUD).
pub const CONFIRM_WINDOW_LEVEL: isize = 1001;

/// macOS virtual key code for the `Escape` key (`kVK_Escape`).
pub const MACOS_KEYCODE_ESCAPE: u16 = 53;

/// Pure safety predicate checked before calling `objc2::ffi::object_setClass`.
///
/// Swizzling an instance's `isa` pointer to a class with a larger instance size
/// corrupts adjacent heap allocations and triggers `SIGABRT` in the ObjC runtime.
pub const fn is_safe_class_swizzle_size(target_size: usize, orig_size: usize) -> bool {
    target_size > 0 && target_size <= orig_size
}

/// Pure predicate deciding whether `PraisonAIOverlayPanel::sendEvent:` must drop an event.
///
/// Any mouse or keyboard event tagged with `PRAISONAI_EVENT_TAG_PREFIX` was injected
/// synthetically by PraisonAI itself and must never reach ConfirmPill or HUD controls.
pub const fn should_drop_synthetic_panel_event(
    is_mouse_or_key: bool,
    cg_event_user_data: i64,
) -> bool {
    is_mouse_or_key && is_praisonai_event_tag(cg_event_user_data)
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

#[cfg(target_os = "macos")]
mod imp {
    use super::*;

    use std::collections::HashMap;
    #[cfg(test)]
    use std::ffi::CStr;
    use std::ffi::CString;
    use std::ptr::NonNull;
    use std::sync::atomic::Ordering;
    use std::sync::{Mutex, OnceLock};

    use block2::RcBlock;
    use objc2::runtime::{AnyClass, AnyObject, Bool, ClassBuilder, Sel};
    use objc2::{ffi, msg_send, sel, ClassType, MainThreadMarker};
    use objc2_app_kit::{
        NSEvent, NSEventMask, NSEventType, NSPanel, NSScreen, NSView, NSWindow,
        NSWindowCollectionBehavior, NSWindowSharingType, NSWindowStyleMask,
    };
    use objc2_core_graphics::{CGEvent, CGEventField};
    use tauri::Runtime;

    struct SendClass(&'static AnyClass);
    unsafe impl Send for SendClass {}
    unsafe impl Sync for SendClass {}

    /// Register our `NSPanel` subclass once with `tao 0.35.3`'s `"focusable"` `Bool` ivar,
    /// `canBecomeKeyWindow` -> `NO`, `canBecomeMainWindow` -> `NO`, and anti-self-click `sendEvent:`.
    fn overlay_panel_class() -> &'static AnyClass {
        static PANEL_CLS: OnceLock<SendClass> = OnceLock::new();
        PANEL_CLS
            .get_or_init(|| {
                let cls_name = c"PraisonAIOverlayPanel";
                if let Some(existing) = AnyClass::get(cls_name) {
                    return SendClass(existing);
                }

                let superclass = NSPanel::class();
                let mut builder = ClassBuilder::new(cls_name, superclass)
                    .expect("failed to create PraisonAIOverlayPanel class");

                // Match `tao 0.35.3`'s `TaoWindow` ivar layout so `tao::set_focusable`
                // and any `get_ivar::<Bool>("focusable")` calls remain valid.
                builder.add_ivar::<Bool>(c"focusable");

                unsafe {
                    builder.add_method(
                        sel!(canBecomeKeyWindow),
                        panel_can_become_key_window as extern "C" fn(_, _) -> _,
                    );
                    builder.add_method(
                        sel!(canBecomeMainWindow),
                        panel_can_become_main_window as extern "C" fn(_, _) -> _,
                    );
                    builder.add_method(
                        sel!(sendEvent:),
                        panel_send_event as extern "C" fn(_, _, _),
                    );
                }

                SendClass(builder.register())
            })
            .0
    }

    extern "C" fn panel_can_become_key_window(_this: &AnyObject, _sel: Sel) -> Bool {
        Bool::NO
    }

    extern "C" fn panel_can_become_main_window(_this: &AnyObject, _sel: Sel) -> Bool {
        Bool::NO
    }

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

    extern "C" fn panel_send_event(this: &AnyObject, _sel: Sel, event: &NSEvent) {
        let mouse_or_key = is_mouse_or_key_event(event.r#type());
        let user_data = event_user_data_tag(event);
        if should_drop_synthetic_panel_event(mouse_or_key, user_data) {
            return;
        }
        unsafe {
            let _: () = msg_send![super(this, NSPanel::class()), sendEvent: event];
        }
    }

    extern "C" fn filtered_window_send_event(this: &AnyObject, _sel: Sel, event: &NSEvent) {
        let mouse_or_key = is_mouse_or_key_event(event.r#type());
        let user_data = event_user_data_tag(event);
        if should_drop_synthetic_panel_event(mouse_or_key, user_data) {
            return;
        }
        unsafe {
            let mut cls_ptr = ffi::object_getClass(this as *const AnyObject);
            let mut target_super: &AnyClass = NSWindow::class();
            while !cls_ptr.is_null() {
                let cls = &*cls_ptr;
                let super_ptr = ffi::class_getSuperclass(cls_ptr);
                if cls
                    .name()
                    .to_str()
                    .is_ok_and(|n| n.starts_with("PraisonAIFilteredWindow_"))
                {
                    if !super_ptr.is_null() {
                        target_super = &*super_ptr;
                    }
                    break;
                }
                cls_ptr = super_ptr;
            }
            let _: () = msg_send![super(this, target_super), sendEvent: event];
        }
    }

    /// Create or fetch a zero-ivar dynamic subclass of `orig_cls` overriding
    /// `sendEvent:` with the synthetic-input anti-self-click filter so ConfirmPill
    /// and HUD retain synthetic-input filtering even if `NSPanel` swizzling is
    /// skipped due to an instance-size mismatch.
    fn filtered_window_subclass_for(orig_cls: &'static AnyClass) -> Option<&'static AnyClass> {
        static CACHE: OnceLock<Mutex<HashMap<usize, SendClass>>> = OnceLock::new();
        let orig_name = orig_cls.name().to_str().ok()?;
        if orig_name.starts_with("PraisonAIFilteredWindow_")
            || orig_name == "PraisonAIOverlayPanel"
            || orig_name.starts_with("NSKVONotifying_")
        {
            return None;
        }

        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (orig_cls as *const AnyClass) as usize;
        {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.get(&key) {
                return Some(entry.0);
            }
        }

        let sub_name_str = format!("PraisonAIFilteredWindow_{orig_name}");
        let sub_name = CString::new(sub_name_str).ok()?;
        let registered = if let Some(existing) = AnyClass::get(sub_name.as_c_str()) {
            existing
        } else {
            let mut builder = ClassBuilder::new(sub_name.as_c_str(), orig_cls)?;
            unsafe {
                builder.add_method(
                    sel!(canBecomeKeyWindow),
                    panel_can_become_key_window as extern "C" fn(_, _) -> _,
                );
                builder.add_method(
                    sel!(canBecomeMainWindow),
                    panel_can_become_main_window as extern "C" fn(_, _) -> _,
                );
                builder.add_method(
                    sel!(sendEvent:),
                    filtered_window_send_event as extern "C" fn(_, _, _),
                );
            }
            builder.register()
        };

        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(key, SendClass(registered));
        Some(registered)
    }

    extern "C" fn view_accepts_first_mouse(
        _this: &AnyObject,
        _sel: Sel,
        _event: *const AnyObject,
    ) -> Bool {
        Bool::YES
    }

    /// Create or fetch a zero-ivar dynamic subclass of `orig_cls` overriding
    /// `acceptsFirstMouse:` -> `YES` so clicks on HUD / ConfirmPill work on a
    /// single click without activating the application.
    fn first_mouse_subclass_for(orig_cls: &'static AnyClass) -> Option<&'static AnyClass> {
        static CACHE: OnceLock<Mutex<HashMap<usize, SendClass>>> = OnceLock::new();
        let orig_name = orig_cls.name().to_str().ok()?;
        if orig_name.starts_with("PraisonAIFirstMouse_")
            || orig_name.starts_with("NSKVONotifying_")
        {
            return None;
        }

        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (orig_cls as *const AnyClass) as usize;
        {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.get(&key) {
                return Some(entry.0);
            }
        }

        let sub_name_str = format!("PraisonAIFirstMouse_{orig_name}");
        let sub_name = CString::new(sub_name_str).ok()?;
        let registered = if let Some(existing) = AnyClass::get(sub_name.as_c_str()) {
            existing
        } else {
            let mut builder = ClassBuilder::new(sub_name.as_c_str(), orig_cls)?;
            unsafe {
                builder.add_method(
                    sel!(acceptsFirstMouse:),
                    view_accepts_first_mouse as extern "C" fn(_, _, _) -> _,
                );
            }
            builder.register()
        };

        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(key, SendClass(registered));
        Some(registered)
    }

    /// Safely enable `acceptsFirstMouse:` -> `YES` on an overlay `NSView` and its
    /// immediate subviews (e.g. `WKWebView` / `WryWebView`) without touching other windows.
    unsafe fn enable_first_mouse_on_view(view: &NSView) {
        let raw_obj = (view as *const NSView).cast::<AnyObject>().cast_mut();
        if raw_obj.is_null() {
            return;
        }
        let orig_cls_ptr = ffi::object_getClass(raw_obj);
        if orig_cls_ptr.is_null() {
            return;
        }
        let orig_cls: &'static AnyClass = &*orig_cls_ptr;
        if let Some(sub_cls) = first_mouse_subclass_for(orig_cls) {
            let sub_ptr: *const AnyClass = sub_cls;
            let sub_size = ffi::class_getInstanceSize(sub_ptr);
            let orig_size = ffi::class_getInstanceSize(orig_cls_ptr);
            if is_safe_class_swizzle_size(sub_size, orig_size) {
                ffi::object_setClass(raw_obj, sub_ptr);
            }
        }
    }

    /// Apply native macOS non-activating panel settings on the main thread.
    unsafe fn apply_macos_overlay_panel_on_main(
        ns_win_ptr: *mut std::ffi::c_void,
        is_confirm: bool,
    ) -> bool {
        if ns_win_ptr.is_null() {
            return false;
        }

        let obj_ptr = ns_win_ptr.cast::<AnyObject>();
        let orig_cls = ffi::object_getClass(obj_ptr);
        if orig_cls.is_null() {
            return false;
        }

        // CRITICAL SIGABRT GUARD: verify `NSPanel` subclass instance size fits within
        // the allocated `TaoWindow` object before calling `object_setClass`.
        let panel_cls = overlay_panel_class();
        let panel_cls_ptr: *const AnyClass = panel_cls;
        let panel_size = ffi::class_getInstanceSize(panel_cls_ptr);
        let orig_size = ffi::class_getInstanceSize(orig_cls);

        let upgraded_to_panel = if is_safe_class_swizzle_size(panel_size, orig_size) {
            ffi::object_setClass(obj_ptr, panel_cls_ptr);
            true
        } else {
            eprintln!(
                "[praisonai] macOS NSPanel instance size ({panel_size}) > NSWindow ({orig_size}); \
                 falling back to synthetic-event-filtered floating window configuration"
            );
            let orig_cls_ref: &'static AnyClass = &*orig_cls;
            if let Some(filtered_cls) = filtered_window_subclass_for(orig_cls_ref) {
                let filtered_ptr: *const AnyClass = filtered_cls;
                let filtered_size = ffi::class_getInstanceSize(filtered_ptr);
                if is_safe_class_swizzle_size(filtered_size, orig_size) {
                    ffi::object_setClass(obj_ptr, filtered_ptr);
                }
            }
            false
        };

        let ns_window = &*(ns_win_ptr.cast::<NSWindow>());

        // Apply non-activating panel style mask when safely upgraded to NSPanel.
        if upgraded_to_panel {
            let mut style = ns_window.styleMask();
            style |= NSWindowStyleMask::NonactivatingPanel;
            ns_window.setStyleMask(style);

            let ns_panel = &*(ns_win_ptr.cast::<NSPanel>());
            ns_panel.setFloatingPanel(true);
            ns_panel.setBecomesKeyOnlyIfNeeded(true);
        }

        // Visible across all Spaces and full-screen apps, never steals window cycle.
        let behavior = NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle;
        ns_window.setCollectionBehavior(behavior);

        // Keep ConfirmPill strictly above canvas/HUD.
        let level = if is_confirm {
            CONFIRM_WINDOW_LEVEL
        } else {
            OVERLAY_WINDOW_LEVEL
        };
        ns_window.setLevel(level);

        // Exclude overlay from screen capture / ScreenCaptureKit / screenshots.
        ns_window.setSharingType(NSWindowSharingType::None);
        ns_window.setHidesOnDeactivate(false);

        // Enable single-click interaction without app activation on content view & subviews.
        if let Some(content_view) = ns_window.contentView() {
            enable_first_mouse_on_view(&content_view);
            let subviews = content_view.subviews();
            for i in 0..subviews.count() {
                let child = subviews.objectAtIndex(i);
                enable_first_mouse_on_view(&child);
            }
        }

        upgraded_to_panel
    }

    /// Configure a Tauri overlay window as a non-activating macOS `NSPanel`
    /// (with safe `SIGABRT` size guard and fallback to floating `NSWindow`).
    ///
    /// Returns `true` if upgraded to `PraisonAIOverlayPanel`, or `false` if the
    /// standard floating window fallback was used (or handle unavailable).
    pub fn configure_macos_overlay_panel<R: Runtime>(
        window: &tauri::WebviewWindow<R>,
        is_confirm: bool,
    ) -> bool {
        let Ok(raw_ptr) = window.ns_window() else {
            return false;
        };
        let raw_addr = raw_ptr as usize;
        if MainThreadMarker::new().is_some() {
            // SAFETY: verified main thread and non-null `NSWindow` from Tauri.
            return unsafe {
                apply_macos_overlay_panel_on_main(raw_addr as *mut std::ffi::c_void, is_confirm)
            };
        }

        let (tx, rx) = std::sync::mpsc::sync_channel::<bool>(1);
        let dispatch_res = window.run_on_main_thread(move || {
            let upgraded = unsafe {
                apply_macos_overlay_panel_on_main(raw_addr as *mut std::ffi::c_void, is_confirm)
            };
            let _ = tx.send(upgraded);
        });
        if dispatch_res.is_err() {
            return false;
        }
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or(false)
    }

    /// Read `NSScreen.mainScreen` `safeAreaInsets.top` / `visibleFrame` on the main
    /// thread so HUD never collides with MacBook Pro notch or menu bar.
    pub fn macos_notch_top_inset() -> f64 {
        let Some(mtm) = MainThreadMarker::new() else {
            return 0.0;
        };
        let Some(screen) = NSScreen::mainScreen(mtm) else {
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
            return macos_notch_top_inset();
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<f64>(1);
        if app
            .run_on_main_thread(move || {
                let _ = tx.send(macos_notch_top_inset());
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
        unsafe {
            let ptr = ctx.cast::<AnyObject>();
            let obj = &*ptr;
            NSEvent::removeMonitor(obj);
            ffi::objc_release(ptr);
        }
    }

    extern "C" fn run_boxed_closure_on_main(ctx: *mut std::ffi::c_void) {
        if ctx.is_null() {
            return;
        }
        let work = unsafe { Box::from_raw(ctx.cast::<Box<dyn FnOnce() + Send>>()) };
        work();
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
            if !active_global.load(Ordering::SeqCst) {
                return;
            }
            let event = unsafe { event_ptr.as_ref() };
            if event.keyCode() == MACOS_KEYCODE_ESCAPE
                && !is_praisonai_event_tag(event_user_data_tag(event))
            {
                cb_global();
            }
        });

        let active_local = Arc::clone(&confirm_pill_active);
        let cb_local = Arc::clone(&on_escape);
        let local_block = RcBlock::new(move |event_ptr: NonNull<NSEvent>| -> *mut NSEvent {
            if active_local.load(Ordering::SeqCst) {
                let event = unsafe { event_ptr.as_ref() };
                if event.keyCode() == MACOS_KEYCODE_ESCAPE
                    && !is_praisonai_event_tag(event_user_data_tag(event))
                {
                    cb_local();
                }
            }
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
    ///
    /// - Fires `on_escape` ONLY while `confirm_pill_active` is `true` and the event is
    ///   not tagged with `PRAISONAI_EVENT_TAG_PREFIX`.
    /// - Zero key swallowing: the local monitor always returns the original event pointer.
    /// - Both monitors are automatically removed on the main thread when dropped.
    pub fn start_macos_escape_monitor(
        confirm_pill_active: Arc<AtomicBool>,
        on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
    ) -> MacosEscapeMonitorGuard {
        if !confirm_pill_active.load(Ordering::SeqCst) {
            return MacosEscapeMonitorGuard::inactive();
        }
        if MainThreadMarker::new().is_some() {
            return install_macos_escape_monitors_on_main(confirm_pill_active, on_escape);
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<MacosEscapeMonitorGuard>(1);
        dispatch_to_main_queue(move || {
            let guard = install_macos_escape_monitors_on_main(confirm_pill_active, on_escape);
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
            return install_macos_escape_monitors_on_main(confirm_pill_active, on_escape);
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<MacosEscapeMonitorGuard>(1);
        if app
            .run_on_main_thread(move || {
                let guard = install_macos_escape_monitors_on_main(confirm_pill_active, on_escape);
                let _ = tx.send(guard);
            })
            .is_err()
        {
            return MacosEscapeMonitorGuard::inactive();
        }
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .unwrap_or_else(|_| MacosEscapeMonitorGuard::inactive())
    }

    /// Query the native macOS `NSWindow.windowNumber` for a Tauri window (used for
    /// `CGEvent` field-92 own-HUD preemption exemption).
    pub fn macos_window_number<R: Runtime>(window: &tauri::WebviewWindow<R>) -> Option<i64> {
        if MainThreadMarker::new().is_some() {
            let raw_ptr = window.ns_window().ok()?;
            if raw_ptr.is_null() {
                return None;
            }
            let num = unsafe {
                let ns_window = &*(raw_ptr.cast::<NSWindow>());
                ns_window.windowNumber() as i64
            };
            return (num > 0).then_some(num);
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<Option<i64>>(1);
        let w = window.clone();
        if window
            .run_on_main_thread(move || {
                let num = w.ns_window().ok().and_then(|raw_ptr| {
                    if raw_ptr.is_null() {
                        return None;
                    }
                    let n = unsafe {
                        let ns_window = &*(raw_ptr.cast::<NSWindow>());
                        ns_window.windowNumber() as i64
                    };
                    (n > 0).then_some(n)
                });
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

    /// Expose the registered panel class name for macOS runtime verification tests.
    #[cfg(test)]
    pub(super) fn registered_panel_class_name() -> &'static CStr {
        overlay_panel_class().name()
    }

    #[cfg(test)]
    pub(super) fn registered_panel_has_focusable_ivar() -> bool {
        overlay_panel_class()
            .instance_variable(c"focusable")
            .is_some()
    }

    #[cfg(test)]
    pub(super) fn filtered_nswindow_fallback_info() -> Option<(&'static CStr, usize, usize, bool)> {
        let orig = NSWindow::class();
        let sub = filtered_window_subclass_for(orig)?;
        let orig_size = unsafe { ffi::class_getInstanceSize(orig as *const AnyClass) };
        let sub_size = unsafe { ffi::class_getInstanceSize(sub as *const AnyClass) };
        let sub_key_m = sub.instance_method(sel!(canBecomeKeyWindow));
        let orig_key_m = orig.instance_method(sel!(canBecomeKeyWindow));
        let sub_main_m = sub.instance_method(sel!(canBecomeMainWindow));
        let orig_main_m = orig.instance_method(sel!(canBecomeMainWindow));
        let non_activating_overridden = match (sub_key_m, orig_key_m, sub_main_m, orig_main_m) {
            (Some(sk), Some(ok), Some(sm), Some(om)) => {
                !std::ptr::eq(sk, ok) && !std::ptr::eq(sm, om)
            }
            _ => false,
        };
        Some((sub.name(), sub_size, orig_size, non_activating_overridden))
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

    pub fn configure_macos_overlay_panel<R: Runtime>(
        _window: &tauri::WebviewWindow<R>,
        _is_confirm: bool,
    ) -> bool {
        false
    }

    pub fn macos_notch_top_inset() -> f64 {
        0.0
    }

    pub fn macos_notch_top_inset_for_app<R: Runtime>(_app: &tauri::AppHandle<R>) -> f64 {
        0.0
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
    configure_macos_overlay_panel, macos_notch_top_inset, macos_notch_top_inset_for_app,
    macos_window_number, start_macos_escape_monitor, start_macos_escape_monitor_for_app,
    MacosEscapeMonitorGuard,
};

#[cfg(test)]
mod tests {
    use super::*;
    use praisonai_computer_core::schema::event_tag_for_pid;

    #[test]
    fn class_swizzle_guard_blocks_oversized_target_class() {
        assert!(is_safe_class_swizzle_size(128, 128));
        assert!(is_safe_class_swizzle_size(120, 128));
        assert!(!is_safe_class_swizzle_size(136, 128));
        assert!(!is_safe_class_swizzle_size(0, 128));
    }

    #[test]
    fn synthetic_event_drop_blocks_ai_tagged_mouse_and_key_only() {
        let ai_tag = event_tag_for_pid(9999);
        assert!(should_drop_synthetic_panel_event(true, ai_tag));
        assert!(!should_drop_synthetic_panel_event(false, ai_tag));
        assert!(!should_drop_synthetic_panel_event(true, 0));
        assert!(!should_drop_synthetic_panel_event(true, 0x1234_5678));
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

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_panel_subclass_registers_with_tao_focusable_ivar() {
        assert_eq!(
            imp::registered_panel_class_name(),
            c"PraisonAIOverlayPanel"
        );
        assert!(imp::registered_panel_has_focusable_ivar());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_filtered_window_fallback_registers_zero_ivar_subclass_with_safe_size() {
        let (name, sub_size, orig_size, non_activating_overridden) =
            imp::filtered_nswindow_fallback_info()
                .expect("filtered fallback subclass must register for NSWindow");
        assert_eq!(name, c"PraisonAIFilteredWindow_NSWindow");
        assert!(
            is_safe_class_swizzle_size(sub_size, orig_size),
            "zero-ivar fallback subclass size ({sub_size}) must fit in orig size ({orig_size})"
        );
        assert_eq!(sub_size, orig_size);
        assert!(
            non_activating_overridden,
            "fallback subclass must override canBecomeKeyWindow and canBecomeMainWindow"
        );
    }
}
