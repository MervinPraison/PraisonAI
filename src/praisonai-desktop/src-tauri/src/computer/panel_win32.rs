//! Windows non-activating overlay styling, capture-exclusion verification,
//! and ConfirmPill-scoped passive `Escape` poller.
//!
//! Guarantees:
//! - Applies `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` so overlay windows never steal
//!   focus or appear in Alt-Tab / taskbar.
//! - Calls `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` and verifies
//!   the resulting affinity via `GetWindowDisplayAffinity`, returning `bool` so the
//!   caller knows whether hardware capture exclusion succeeded.
//! - Runs a 25 ms `GetAsyncKeyState(VK_ESCAPE)` polling thread *only* while
//!   `confirm_pill_active == true` — zero global keyboard hooks, zero key swallowing.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

/// Polling cadence for the ConfirmPill-scoped passive Win32 Escape watcher.
pub const WIN32_ESCAPE_POLL_INTERVAL: Duration = Duration::from_millis(25);

/// `WS_EX_TOOLWINDOW` extended window style flag (`0x0000_0080`).
pub const WIN32_WS_EX_TOOLWINDOW: isize = 0x0000_0080;

/// `WS_EX_NOACTIVATE` extended window style flag (`0x0800_0000`).
pub const WIN32_WS_EX_NOACTIVATE: isize = 0x0800_0000;

/// `WDA_EXCLUDEFROMCAPTURE` display affinity value (`0x0000_0011`).
pub const WIN32_WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;

/// Pure helper merging `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` into an existing `GWL_EXSTYLE`.
pub const fn merge_overlay_ex_style(current_ex_style: isize) -> isize {
    current_ex_style | WIN32_WS_EX_NOACTIVATE | WIN32_WS_EX_TOOLWINDOW
}

/// Pure verification predicate for `SetWindowDisplayAffinity` + `GetWindowDisplayAffinity`.
pub const fn verify_display_affinity(set_ok: bool, get_ok: bool, actual_affinity: u32) -> bool {
    set_ok && get_ok && actual_affinity == WIN32_WDA_EXCLUDEFROMCAPTURE
}

/// Edge-triggered Escape state machine so a held Escape key before ConfirmPill opens
/// never misfires, and a single key press invokes the callback once.
#[derive(Debug, Default)]
pub struct EscapeEdgeDetector {
    was_down: bool,
}

impl EscapeEdgeDetector {
    pub fn new(initially_down: bool) -> Self {
        Self {
            was_down: initially_down,
        }
    }

    /// Feed the raw `GetAsyncKeyState(VK_ESCAPE)` result (`< 0` means currently pressed).
    /// Returns `true` only on the rising edge (up -> down).
    pub fn update_raw(&mut self, async_key_state: i16) -> bool {
        let is_down = (async_key_state as u16 & 0x8000) != 0;
        let rising_edge = is_down && !self.was_down;
        self.was_down = is_down;
        rising_edge
    }
}

#[cfg(windows)]
mod imp {
    use super::*;

    use std::sync::atomic::Ordering;
    use std::thread::JoinHandle;

    use tauri::Runtime;
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_ESCAPE};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowDisplayAffinity, SetWindowDisplayAffinity, GWL_EXSTYLE, WDA_EXCLUDEFROMCAPTURE,
        WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    };

    #[cfg(target_pointer_width = "64")]
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowLongPtrW, SetWindowLongPtrW};
    #[cfg(target_pointer_width = "32")]
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowLongW as GetWindowLongPtrW, SetWindowLongW as SetWindowLongPtrW,
    };

    /// Apply `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` and `WDA_EXCLUDEFROMCAPTURE` to a
    /// Tauri overlay window, returning `true` iff `GetWindowDisplayAffinity` confirms
    /// `WDA_EXCLUDEFROMCAPTURE` is active.
    pub fn configure_win32_overlay_window<R: Runtime>(
        window: &tauri::WebviewWindow<R>,
        _is_confirm: bool,
    ) -> bool {
        let Ok(raw_hwnd) = window.hwnd() else {
            return false;
        };
        let hwnd: HWND = raw_hwnd.0.cast();
        if hwnd.is_null() {
            return false;
        }

        #[cfg(target_pointer_width = "64")]
        let style_bits = (WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW) as isize;
        #[cfg(target_pointer_width = "32")]
        let style_bits = (WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW) as i32;

        unsafe {
            let current_ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            let _ = SetWindowLongPtrW(hwnd, GWL_EXSTYLE, current_ex | style_bits);

            let set_ok = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) != 0;
            let mut actual_affinity: u32 = 0;
            let get_ok = GetWindowDisplayAffinity(hwnd, &mut actual_affinity) != 0;
            verify_display_affinity(set_ok, get_ok, actual_affinity)
        }
    }

    /// RAII drop-guard stopping the 25 ms passive Win32 Escape poller thread.
    pub struct Win32EscapePollerGuard {
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl Win32EscapePollerGuard {
        pub fn inactive() -> Self {
            Self {
                stop: Arc::new(AtomicBool::new(true)),
                thread: None,
            }
        }
    }

    impl Drop for Win32EscapePollerGuard {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.thread.take() {
                // Avoid self-join deadlock when `on_escape` itself drops this guard.
                if handle.thread().id() != std::thread::current().id() {
                    let _ = handle.join();
                }
            }
        }
    }

    /// Start the ConfirmPill-scoped 25 ms passive `GetAsyncKeyState(VK_ESCAPE)` poller.
    ///
    /// Active ONLY while `confirm_pill_active == true`; zero hooks, zero key swallowing.
    pub fn start_win32_escape_poller(
        confirm_pill_active: Arc<AtomicBool>,
        on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
    ) -> Win32EscapePollerGuard {
        if !confirm_pill_active.load(Ordering::SeqCst) {
            return Win32EscapePollerGuard::inactive();
        }

        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);

        let handle = std::thread::Builder::new()
            .name("praisonai-win32-esc-poll".into())
            .spawn(move || {
                let initial_down =
                    (unsafe { GetAsyncKeyState(i32::from(VK_ESCAPE)) } as u16 & 0x8000) != 0;
                let mut detector = EscapeEdgeDetector::new(initial_down);

                while !stop_thread.load(Ordering::SeqCst)
                    && confirm_pill_active.load(Ordering::SeqCst)
                {
                    let state = unsafe { GetAsyncKeyState(i32::from(VK_ESCAPE)) };
                    if detector.update_raw(state) {
                        on_escape();
                        break;
                    }
                    std::thread::sleep(WIN32_ESCAPE_POLL_INTERVAL);
                }
            })
            .ok();

        Win32EscapePollerGuard {
            stop,
            thread: handle,
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    use tauri::Runtime;

    /// Cross-OS no-op guard for non-Windows targets.
    pub struct Win32EscapePollerGuard;

    impl Win32EscapePollerGuard {
        pub fn inactive() -> Self {
            Self
        }
    }

    impl Drop for Win32EscapePollerGuard {
        fn drop(&mut self) {}
    }

    pub fn configure_win32_overlay_window<R: Runtime>(
        _window: &tauri::WebviewWindow<R>,
        _is_confirm: bool,
    ) -> bool {
        false
    }

    pub fn start_win32_escape_poller(
        _confirm_pill_active: Arc<AtomicBool>,
        _on_escape: Arc<dyn Fn() + Send + Sync + 'static>,
    ) -> Win32EscapePollerGuard {
        Win32EscapePollerGuard::inactive()
    }
}

pub use imp::{
    configure_win32_overlay_window, start_win32_escape_poller, Win32EscapePollerGuard,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_noactivate_and_toolwindow_extended_styles() {
        let base: isize = 0x0008_0000; // WS_EX_LAYERED
        let merged = merge_overlay_ex_style(base);
        assert_ne!(merged & WIN32_WS_EX_NOACTIVATE, 0);
        assert_ne!(merged & WIN32_WS_EX_TOOLWINDOW, 0);
        assert_ne!(merged & base, 0);
    }

    #[test]
    fn verifies_display_affinity_strictly() {
        assert!(verify_display_affinity(
            true,
            true,
            WIN32_WDA_EXCLUDEFROMCAPTURE
        ));
        assert!(!verify_display_affinity(
            false,
            true,
            WIN32_WDA_EXCLUDEFROMCAPTURE
        ));
        assert!(!verify_display_affinity(
            true,
            false,
            WIN32_WDA_EXCLUDEFROMCAPTURE
        ));
        assert!(!verify_display_affinity(true, true, 0x0000_0001));
        assert!(!verify_display_affinity(true, true, 0));
    }

    #[test]
    fn escape_edge_detector_fires_once_on_rising_edge_only() {
        // Key initially held before ConfirmPill opened must not misfire.
        let mut held = EscapeEdgeDetector::new(true);
        assert!(!held.update_raw(i16::MIN)); // still held (0x8000)
        assert!(!held.update_raw(0)); // released
        assert!(held.update_raw(i16::MIN)); // fresh press -> fires
        assert!(!held.update_raw(i16::MIN)); // continued hold -> does not refire
        assert!(!held.update_raw(0)); // released
        assert!(held.update_raw(-32767)); // pressed again (0x8001) -> fires
    }

    #[test]
    fn poller_is_inactive_when_confirm_pill_flag_is_false() {
        let active = Arc::new(AtomicBool::new(false));
        let called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called);
        let guard = start_win32_escape_poller(
            active,
            Arc::new(move || {
                called_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            }),
        );
        drop(guard);
        assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
    }
}
