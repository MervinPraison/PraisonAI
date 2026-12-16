//! Pure-Rust X11 capture, input, and XI 2.1 preemption driver built on `x11rb`
//! (zero `libX11` / `libXtst` C linkage).
//!
//! Features:
//! - MIT-SHM 1.2 capture helper (`shm_create_segment` owned `shm_fd` path on Linux +
//!   `GetImage` fallback) paired with hide-overlay + X11 round-trip sync before capture
//!   (since Linux X11 has no native window capture-exclusion API).
//! - [`TemporaryKeys`] vacant-keycode dynamic Unicode allocator (`allocate_vacant_keycode`,
//!   `release_keycode`) for XTest typing of arbitrary Unicode without clobbering user keymaps.
//! - XI 2.1 `sourceid` exact physical takeover ([`X11PreemptionClassifier`]) separating
//!   `" XTEST pointer"` / `" XTEST keyboard"` synthetic device IDs from physical hardware,
//!   with Double-`Esc` (`<= 450 ms`, ignoring autorepeat) and `>= 30 px` physical takeover.
//! - [`X11Driver`] implementing [`NativeCaptureDriver`] & [`NativeInputDriver`] while
//!   honoring `PRAISONAI_NATIVE_DRIVER=0` and AT-SPI2 secure-input blocking.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::driver::{
    CaptureError, CapturedFrame, DisplayInfo, DriverError, InputAction, KeyModifier, MouseButton,
    NativeCaptureDriver, NativeInputDriver, NativePreemptionMonitor, PermissionState, PixelFormat,
    PreemptionEvent, RuntimeFeatureFlags, ENV_NATIVE_DRIVER,
};

/// Standard X11 keycode for `Escape` (`evdev KEY_ESC (1) + 8 = 9`).
pub const X11_KEYCODE_ESCAPE: u16 = 9;

/// Maximum interval (ms) between two physical `Escape` key presses to trigger Double-Esc stop.
pub const X11_DOUBLE_ESC_WINDOW_MS: u64 = 450;

/// Minimum physical pointer movement (in pixels) required to trigger physical mouse takeover.
pub const X11_MOUSE_TAKEOVER_DISTANCE_PX: f64 = 30.0;

/// X11 `NoSymbol` keysym value indicating an unbound keycode slot.
pub const X11_KEYSYM_NO_SYMBOL: u32 = 0;

/// X11 Unicode KeySym prefix (`0x0100_0000 | codepoint`) for code points `>= U+0100`.
pub const X11_UNICODE_KEYSYM_OFFSET: u32 = 0x0100_0000;

/// Selected X11 framebuffer capture mechanism after extension negotiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum X11CaptureBackendKind {
    /// MIT-SHM 1.2 (`shm_create_segment` returning a server-allocated `shm_fd`).
    MitShm12Fd,
    /// Core X11 `GetImage` fallback when MIT-SHM 1.2 or FD passing is unavailable.
    CoreGetImageFallback,
}

/// Choose between MIT-SHM 1.2 (`shm_create_segment` owned `shm_fd`) and `GetImage` fallback.
pub const fn negotiate_x11_capture_backend(
    shm_extension_present: bool,
    major_version: u16,
    minor_version: u16,
    fd_passing_supported: bool,
) -> X11CaptureBackendKind {
    if shm_extension_present
        && fd_passing_supported
        && (major_version > 1 || (major_version == 1 && minor_version >= 2))
    {
        X11CaptureBackendKind::MitShm12Fd
    } else {
        X11CaptureBackendKind::CoreGetImageFallback
    }
}

/// Ordered lifecycle stages of a Linux X11 paired hide-overlay + sync + capture sequence.
///
/// Because X11 has no native capture-exclusion flag (unlike macOS `NSWindowSharingNone` or
/// Windows `WDA_EXCLUDEFROMCAPTURE`), the driver MUST hide the overlay, complete an X11
/// round-trip sync so the server processes the unmap, grab the framebuffer, and always
/// restore the overlay (even if capture fails).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureSyncPhase {
    HideOverlay,
    X11SyncBeforeCapture,
    CaptureFrame,
    RestoreOverlay,
    X11SyncAfterRestore,
}

/// Execute the mandatory X11 paired hide-overlay + X11 sync + capture + guaranteed-restore
/// sequence, returning the captured output alongside the exact phase trace.
///
/// If `capture` fails, `restore_overlay` and `x11_sync` STILL execute before propagating
/// the capture error so the trust border overlay is never left permanently hidden.
pub fn execute_paired_hide_sync_capture<T, HideFn, SyncFn, CaptureFn, RestoreFn>(
    mut hide_overlay: HideFn,
    mut x11_sync: SyncFn,
    mut capture: CaptureFn,
    mut restore_overlay: RestoreFn,
) -> (Result<T, CaptureError>, Vec<CaptureSyncPhase>)
where
    HideFn: FnMut() -> Result<(), CaptureError>,
    SyncFn: FnMut() -> Result<(), CaptureError>,
    CaptureFn: FnMut() -> Result<T, CaptureError>,
    RestoreFn: FnMut() -> Result<(), CaptureError>,
{
    let mut phases = Vec::with_capacity(5);

    phases.push(CaptureSyncPhase::HideOverlay);
    if let Err(err) = hide_overlay() {
        return (Err(err), phases);
    }

    phases.push(CaptureSyncPhase::X11SyncBeforeCapture);
    if let Err(err) = x11_sync() {
        phases.push(CaptureSyncPhase::RestoreOverlay);
        let _ = restore_overlay();
        return (Err(err), phases);
    }

    phases.push(CaptureSyncPhase::CaptureFrame);
    let capture_result = capture();

    phases.push(CaptureSyncPhase::RestoreOverlay);
    let restore_result = restore_overlay();

    phases.push(CaptureSyncPhase::X11SyncAfterRestore);
    let post_sync_result = x11_sync();

    let final_result = match capture_result {
        Ok(val) => {
            if let Err(err) = restore_result {
                Err(err)
            } else if let Err(err) = post_sync_result {
                Err(err)
            } else {
                Ok(val)
            }
        }
        Err(capture_err) => Err(capture_err),
    };

    (final_result, phases)
}

/// Normalize raw X11 24-bit/32-bit ZPixmap BGRX/BGRA pixels into an opaque `CapturedFrame`.
pub fn unpack_x11_zpixmap_to_frame(
    display_id: impl Into<String>,
    width: u32,
    height: u32,
    raw_bytes: &[u8],
    scale_factor: f64,
    timestamp_ms: u64,
) -> Result<CapturedFrame, CaptureError> {
    if width == 0 || height == 0 {
        return Err(CaptureError::EncodingFailed(
            "X11 capture returned zero-dimension image".to_string(),
        ));
    }
    let stride = (width as usize).saturating_mul(4);
    let expected = stride.saturating_mul(height as usize);
    if raw_bytes.len() < expected {
        return Err(CaptureError::EncodingFailed(format!(
            "X11 ZPixmap buffer truncated: got {} bytes, need {expected}",
            raw_bytes.len()
        )));
    }

    let mut pixels = raw_bytes[..expected].to_vec();
    // Ensure alpha channel is opaque (24-bit ZPixmap often leaves the padding byte zeroed).
    for px in pixels.as_chunks_mut::<4>().0 {
        px[3] = 0xFF;
    }

    Ok(CapturedFrame {
        display_id: display_id.into(),
        width,
        height,
        stride,
        format: PixelFormat::Bgra8,
        pixels,
        timestamp_ms,
        scale_factor: if scale_factor.is_finite() && scale_factor > 0.0 {
            scale_factor
        } else {
            1.0
        },
    })
}

/// Convert a Unicode scalar value to its canonical X11 KeySym value.
pub const fn unicode_to_x11_keysym(ch: char) -> u32 {
    match ch {
        '\n' | '\r' => 0xFF0D, // XK_Return
        '\t' => 0xFF09,        // XK_Tab
        '\x08' => 0xFF08,      // XK_BackSpace
        '\x1B' => 0xFF1B,      // XK_Escape
        c => {
            let cp = c as u32;
            if matches!(cp, 0x0020..=0x007E | 0x00A0..=0x00FF) {
                cp
            } else {
                X11_UNICODE_KEYSYM_OFFSET | cp
            }
        }
    }
}

/// One dynamically allocated vacant-keycode lease created by [`TemporaryKeys`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TemporaryKeyBinding {
    pub keycode: u8,
    pub keysym: u32,
    pub ch: char,
}

/// Vacant-keycode dynamic Unicode allocator for XTest typing.
///
/// Scans the X11 server's keyboard mapping (`GetKeyboardMapping`) for keycodes whose keysym
/// rows are entirely `NoSymbol` (`0`), dynamically leases vacant keycodes for arbitrary
/// Unicode characters (CJK, emoji, accented glyphs), and releases them back to `NoSymbol`
/// without ever clobbering a user-bound keycode.
#[derive(Debug, Clone)]
pub struct TemporaryKeys {
    min_keycode: u8,
    max_keycode: u8,
    vacant_keycodes: BTreeSet<u8>,
    user_occupied_keycodes: BTreeSet<u8>,
    allocated_by_keycode: BTreeMap<u8, TemporaryKeyBinding>,
    keycode_by_char: HashMap<char, u8>,
}

impl TemporaryKeys {
    /// Build a [`TemporaryKeys`] pool from an X11 `GetKeyboardMapping` reply snapshot.
    ///
    /// A keycode `kc` in `min_keycode..=max_keycode` is classified as vacant iff all
    /// `keysyms_per_keycode` entries in its row equal `0` (`NoSymbol`).
    pub fn from_keyboard_mapping(
        min_keycode: u8,
        max_keycode: u8,
        keysyms_per_keycode: usize,
        keysyms: &[u32],
    ) -> Result<Self, DriverError> {
        if min_keycode > max_keycode || keysyms_per_keycode == 0 {
            return Err(DriverError::InvalidInput(
                "invalid X11 keyboard mapping bounds".to_string(),
            ));
        }

        let count = usize::from(max_keycode - min_keycode) + 1;
        let expected = count.saturating_mul(keysyms_per_keycode);
        if keysyms.len() < expected {
            return Err(DriverError::InvalidInput(format!(
                "keyboard mapping truncated: got {} keysyms, need {expected}",
                keysyms.len()
            )));
        }

        let mut vacant_keycodes = BTreeSet::new();
        let mut user_occupied_keycodes = BTreeSet::new();

        for idx in 0..count {
            let keycode = min_keycode + idx as u8;
            let row_start = idx * keysyms_per_keycode;
            let row = &keysyms[row_start..row_start + keysyms_per_keycode];
            if row.iter().all(|&sym| sym == X11_KEYSYM_NO_SYMBOL) {
                vacant_keycodes.insert(keycode);
            } else {
                user_occupied_keycodes.insert(keycode);
            }
        }

        Ok(Self {
            min_keycode,
            max_keycode,
            vacant_keycodes,
            user_occupied_keycodes,
            allocated_by_keycode: BTreeMap::new(),
            keycode_by_char: HashMap::new(),
        })
    }

    pub const fn keycode_range(&self) -> (u8, u8) {
        (self.min_keycode, self.max_keycode)
    }

    pub fn vacant_count(&self) -> usize {
        self.vacant_keycodes.len()
    }

    pub fn active_count(&self) -> usize {
        self.allocated_by_keycode.len()
    }

    pub fn is_user_occupied(&self, keycode: u8) -> bool {
        self.user_occupied_keycodes.contains(&keycode)
    }

    /// Allocate (or reuse an existing lease for) a vacant keycode bound to `ch`'s Unicode
    /// X11 KeySym. Picks from the highest vacant keycode first to stay furthest from standard
    /// evdev hardware scancodes, and NEVER clobbers a user-occupied keycode.
    pub fn allocate_vacant_keycode(&mut self, ch: char) -> Result<TemporaryKeyBinding, DriverError> {
        if let Some(&existing_kc) = self.keycode_by_char.get(&ch) {
            if let Some(&binding) = self.allocated_by_keycode.get(&existing_kc) {
                return Ok(binding);
            }
        }

        let Some(keycode) = self.vacant_keycodes.pop_last() else {
            return Err(DriverError::Backend(
                "no vacant X11 keycodes available for dynamic Unicode binding".to_string(),
            ));
        };

        let binding = TemporaryKeyBinding {
            keycode,
            keysym: unicode_to_x11_keysym(ch),
            ch,
        };
        self.allocated_by_keycode.insert(keycode, binding);
        self.keycode_by_char.insert(ch, keycode);
        Ok(binding)
    }

    /// Release a previously leased temporary keycode back into the vacant pool.
    ///
    /// Returns `Err` if the caller attempts to release a user-occupied keycode, protecting
    /// the user's existing keymap from accidental erasure.
    pub fn release_keycode(
        &mut self,
        keycode: u8,
    ) -> Result<Option<TemporaryKeyBinding>, DriverError> {
        if self.user_occupied_keycodes.contains(&keycode) {
            return Err(DriverError::InvalidInput(format!(
                "refusing to release user-occupied X11 keycode {keycode}"
            )));
        }
        let Some(binding) = self.allocated_by_keycode.remove(&keycode) else {
            return Ok(None);
        };
        self.keycode_by_char.remove(&binding.ch);
        self.vacant_keycodes.insert(keycode);
        Ok(Some(binding))
    }

    /// Release all currently leased temporary keycodes so the caller can restore every one
    /// of them to `NoSymbol` in a single teardown pass.
    pub fn release_all(&mut self) -> Vec<TemporaryKeyBinding> {
        let bindings: Vec<TemporaryKeyBinding> =
            self.allocated_by_keycode.values().copied().collect();
        self.allocated_by_keycode.clear();
        self.keycode_by_char.clear();
        for binding in &bindings {
            self.vacant_keycodes.insert(binding.keycode);
        }
        bindings
    }
}

/// Returns `true` when an XInput2 device name belongs to X11's synthetic XTEST slave devices
/// (`" XTEST pointer"`, `" XTEST keyboard"`, `"Virtual core XTEST pointer"`, etc.).
pub fn is_xtest_device_name(device_name: &str) -> bool {
    let trimmed = device_name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    device_name.contains(" XTEST pointer")
        || device_name.contains(" XTEST keyboard")
        || lower == "xtest pointer"
        || lower == "xtest keyboard"
        || lower.ends_with("xtest pointer")
        || lower.ends_with("xtest keyboard")
        || lower.contains("virtual core xtest")
}

/// XI 2.1 input device descriptor discovered via `XIQueryDevice`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct X11InputDevice {
    pub device_id: u16,
    pub name: String,
    pub is_xtest_synthetic: bool,
}

impl X11InputDevice {
    pub fn new(device_id: u16, name: impl Into<String>) -> Self {
        let name = name.into();
        let is_xtest_synthetic = is_xtest_device_name(&name);
        Self {
            device_id,
            name,
            is_xtest_synthetic,
        }
    }
}

/// Normalized XI 2.1 raw input event fed into [`X11PreemptionClassifier`].
#[derive(Debug, Clone, PartialEq)]
pub enum X11RawEventKind {
    RawKeyPress { keycode: u16, is_autorepeat: bool },
    RawMotion { x: f64, y: f64 },
    RawButtonPress { x: f64, y: f64, button: u8 },
}

/// One passive XI 2.1 event tagged with its hardware/virtual `sourceid`.
#[derive(Debug, Clone, PartialEq)]
pub struct X11RawInputEvent {
    /// XI 2.1 `sourceid` identifying the physical slave device or XTEST synthetic slave.
    pub source_id: u16,
    pub timestamp_ms: u64,
    pub kind: X11RawEventKind,
}

/// Exact XI 2.1 `sourceid`-based physical takeover classifier.
///
/// Safety invariants:
/// - Synthetic events originating from `" XTEST pointer"` / `" XTEST keyboard"` slave
///   `sourceid`s are ALWAYS ignored (zero false self-preemption).
/// - Physical Double-`Esc` (`keycode == 9`, `<= 450 ms`, ignoring key autorepeat) triggers
///   [`PreemptionEvent::DoubleEscape`].
/// - Physical pointer movement `>= 30 px` Euclidean distance from the first physical anchor
///   triggers [`PreemptionEvent::PhysicalMouseTakeover`].
#[derive(Debug, Default, Clone)]
pub struct X11PreemptionClassifier {
    devices: HashMap<u16, X11InputDevice>,
    last_escape_ms: Option<u64>,
    mouse_anchor: Option<(f64, f64)>,
}

impl X11PreemptionClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a classifier pre-populated from an `XIQueryDevice` device list.
    pub fn from_devices(devices: impl IntoIterator<Item = X11InputDevice>) -> Self {
        let mut classifier = Self::new();
        for dev in devices {
            classifier.register_device(dev);
        }
        classifier
    }

    /// Register or update an XI 2.1 slave device descriptor.
    pub fn register_device(&mut self, device: X11InputDevice) {
        self.devices.insert(device.device_id, device);
    }

    /// Returns `true` if `source_id` corresponds to a synthetic XTEST pointer/keyboard device.
    pub fn is_xtest_source(&self, source_id: u16) -> bool {
        self.devices
            .get(&source_id)
            .is_some_and(|d| d.is_xtest_synthetic)
    }

    /// Reset transient Double-Esc and physical mouse anchor state when starting a new run.
    pub fn reset_run_state(&mut self) {
        self.last_escape_ms = None;
        self.mouse_anchor = None;
    }

    /// Classify one passive XI 2.1 raw event into an optional [`PreemptionEvent`].
    pub fn classify(&mut self, event: &X11RawInputEvent) -> Option<PreemptionEvent> {
        // Ignore XTEST synthetic pointer/keyboard slave devices via exact XI 2.1 `sourceid`.
        if self.is_xtest_source(event.source_id) {
            return None;
        }

        match event.kind {
            X11RawEventKind::RawKeyPress {
                keycode,
                is_autorepeat,
            } => {
                if keycode == X11_KEYCODE_ESCAPE {
                    if is_autorepeat {
                        return None;
                    }
                    if let Some(prev_ms) = self.last_escape_ms {
                        let elapsed = event.timestamp_ms.saturating_sub(prev_ms);
                        if elapsed <= X11_DOUBLE_ESC_WINDOW_MS {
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
            X11RawEventKind::RawMotion { x, y } | X11RawEventKind::RawButtonPress { x, y, .. } => {
                if !x.is_finite() || !y.is_finite() {
                    return None;
                }
                match self.mouse_anchor {
                    None => {
                        self.mouse_anchor = Some((x, y));
                        None
                    }
                    Some((ax, ay)) => {
                        let dist = ((x - ax).powi(2) + (y - ay).powi(2)).sqrt();
                        if dist >= X11_MOUSE_TAKEOVER_DISTANCE_PX {
                            self.mouse_anchor = Some((x, y));
                            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt: dist })
                        } else {
                            None
                        }
                    }
                }
            }
        }
    }
}

/// Thread-safe [`NativePreemptionMonitor`] backed by [`X11PreemptionClassifier`].
#[derive(Debug, Default)]
pub struct X11PreemptionMonitor {
    running: AtomicBool,
    classifier: Mutex<X11PreemptionClassifier>,
    queue: Mutex<VecDeque<PreemptionEvent>>,
}

impl X11PreemptionMonitor {
    pub fn new(classifier: X11PreemptionClassifier) -> Self {
        Self {
            running: AtomicBool::new(false),
            classifier: Mutex::new(classifier),
            queue: Mutex::new(VecDeque::new()),
        }
    }

    /// Feed a raw XI 2.1 event into the monitor (used by the live X11 listener thread and tests).
    pub fn push_raw_event(&self, event: &X11RawInputEvent) {
        if !self.is_running() {
            return;
        }
        let maybe_event = self.classifier.lock().ok().and_then(|mut c| c.classify(event));
        if let Some(ev) = maybe_event {
            if let Ok(mut q) = self.queue.lock() {
                q.push_back(ev);
            }
        }
    }
}

impl NativePreemptionMonitor for X11PreemptionMonitor {
    fn start(&self) -> Result<(), DriverError> {
        if let Ok(mut c) = self.classifier.lock() {
            c.reset_run_state();
        }
        self.running.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn stop(&self) -> Result<(), DriverError> {
        self.running.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    fn poll_event(&self) -> Option<PreemptionEvent> {
        self.queue.lock().ok().and_then(|mut q| q.pop_front())
    }
}

/// Resolve an X11 input coordinate (either raw pixel/point or `NORM1000` `[0.0, 1000.0]`)
/// onto the requested or primary display.
pub fn resolve_x11_target_point(
    x: f64,
    y: f64,
    normalized: bool,
    display_id: Option<&str>,
    displays: &[DisplayInfo],
) -> Result<(f64, f64), DriverError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(DriverError::InvalidInput(
            "X11 target coordinates must be finite".to_string(),
        ));
    }
    if !normalized {
        return Ok((x, y));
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
                    "normalized coordinates require at least one DisplayInfo".to_string(),
                )
            })?
    };
    let (px, py) = display.norm1000_to_point(x, y);
    let max_x = display.origin_x + (display.width_pt - 1.0).max(0.0);
    let max_y = display.origin_y + (display.height_pt - 1.0).max(0.0);
    Ok((
        px.clamp(display.origin_x, max_x),
        py.clamp(display.origin_y, max_y),
    ))
}

/// Resolve a recognized named key (e.g. `"Escape"`, `"Enter"`, `"Tab"`) to its X11 KeySym.
pub fn resolve_named_x11_keysym(name: &str) -> Option<u32> {
    match name.trim().to_ascii_lowercase().as_str() {
        "escape" | "esc" => Some(0xFF1B),
        "enter" | "return" => Some(0xFF0D),
        "tab" => Some(0xFF09),
        "backspace" => Some(0xFF08),
        "space" => Some(0x0020),
        "delete" | "del" => Some(0xFFFF),
        "home" => Some(0xFF50),
        "end" => Some(0xFF57),
        "pageup" | "page_up" => Some(0xFF55),
        "pagedown" | "page_down" => Some(0xFF56),
        "left" | "arrowleft" => Some(0xFF51),
        "up" | "arrowup" => Some(0xFF52),
        "right" | "arrowright" => Some(0xFF53),
        "down" | "arrowdown" => Some(0xFF54),
        "f1" => Some(0xFFBE),
        "f2" => Some(0xFFBF),
        "f3" => Some(0xFFC0),
        "f4" => Some(0xFFC1),
        "f5" => Some(0xFFC2),
        "f6" => Some(0xFFC3),
        "f7" => Some(0xFFC4),
        "f8" => Some(0xFFC5),
        "f9" => Some(0xFFC6),
        "f10" => Some(0xFFC7),
        "f11" => Some(0xFFC8),
        "f12" => Some(0xFFC9),
        _ => None,
    }
}

/// Map a cross-platform [`MouseButton`] to its X11 core button number (`1` = left, `2` = middle, `3` = right).
pub const fn mouse_button_to_x11(button: MouseButton) -> u8 {
    match button {
        MouseButton::Left => 1,
        MouseButton::Middle => 2,
        MouseButton::Right => 3,
    }
}

/// Map a cross-platform [`KeyModifier`] to its X11 KeySym value.
pub const fn modifier_to_x11_keysym(modifier: KeyModifier) -> u32 {
    match modifier {
        KeyModifier::Shift => 0xFFE1,        // XK_Shift_L
        KeyModifier::Control => 0xFFE3,      // XK_Control_L
        KeyModifier::OptionAlt => 0xFFE9,    // XK_Alt_L
        KeyModifier::CommandSuper => 0xFFEB, // XK_Super_L
    }
}

/// Pure-Rust X11 capture & synthetic input driver (`x11rb`, zero `libX11`/`libXtst` link).
#[derive(Debug)]
pub struct X11Driver {
    flags: RuntimeFeatureFlags,
    secure_input_active: AtomicBool,
}

impl Default for X11Driver {
    fn default() -> Self {
        Self::from_env()
    }
}

impl X11Driver {
    pub fn from_env() -> Self {
        Self::with_flags(RuntimeFeatureFlags::from_env())
    }

    pub const fn with_flags(flags: RuntimeFeatureFlags) -> Self {
        Self {
            flags,
            secure_input_active: AtomicBool::new(false),
        }
    }

    pub const fn flags(&self) -> RuntimeFeatureFlags {
        self.flags
    }

    /// Update AT-SPI2-derived password/private focus protection flag.
    pub fn set_secure_input_active(&self, active: bool) {
        self.secure_input_active.store(active, Ordering::SeqCst);
    }

    /// Capture a single root-window region on Linux via MIT-SHM 1.2 (`shm_create_segment`
    /// owned `shm_fd`) with automatic fallback to core X11 `GetImage`, wrapped inside a
    /// paired hide-overlay + X11 round-trip sync sequence.
    #[cfg(target_os = "linux")]
    pub fn capture_region_paired_linux<HideFn, RestoreFn>(
        &self,
        display: &DisplayInfo,
        hide_overlay: HideFn,
        restore_overlay: RestoreFn,
    ) -> Result<CapturedFrame, CaptureError>
    where
        HideFn: FnMut() -> Result<(), CaptureError>,
        RestoreFn: FnMut() -> Result<(), CaptureError>,
    {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }

        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::ConnectionExt as _;
        use x11rb::rust_connection::RustConnection;

        let (conn, screen_num) = RustConnection::connect(None)
            .map_err(|e| CaptureError::Backend(format!("x11rb connect failed: {e}")))?;
        let root = conn.setup().roots[screen_num].root;

        let x = display.origin_x.round() as i16;
        let y = display.origin_y.round() as i16;
        let width = u16::try_from(display.pixel_width)
            .map_err(|_| CaptureError::EncodingFailed("display width exceeds u16".to_string()))?;
        let height = u16::try_from(display.pixel_height)
            .map_err(|_| CaptureError::EncodingFailed("display height exceeds u16".to_string()))?;

        let (result, _phases) = execute_paired_hide_sync_capture(
            hide_overlay,
            || {
                conn.flush()
                    .map_err(|e| CaptureError::Backend(format!("x11rb flush failed: {e}")))?;
                conn.get_input_focus()
                    .map_err(|e| CaptureError::Backend(format!("x11rb sync request failed: {e}")))?
                    .reply()
                    .map_err(|e| CaptureError::Backend(format!("x11rb sync reply failed: {e}")))?;
                Ok(())
            },
            || capture_x11_shm_or_get_image(&conn, root, display, x, y, width, height),
            restore_overlay,
        );
        result
    }
}

#[cfg(target_os = "linux")]
fn capture_x11_shm_or_get_image(
    conn: &x11rb::rust_connection::RustConnection,
    root: x11rb::protocol::xproto::Window,
    display: &DisplayInfo,
    x: i16,
    y: i16,
    width: u16,
    height: u16,
) -> Result<CapturedFrame, CaptureError> {
    use std::os::fd::AsRawFd;
    use std::time::{SystemTime, UNIX_EPOCH};

    use x11rb::connection::Connection;
    use x11rb::protocol::shm::{self, ConnectionExt as _};
    use x11rb::protocol::xproto::{ConnectionExt as _, ImageFormat};

    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    // Probe MIT-SHM 1.2 (`shm_create_segment` with owned `shm_fd`).
    let shm_backend = match conn.shm_query_version().ok().and_then(|c| c.reply().ok()) {
        Some(ver) => negotiate_x11_capture_backend(true, ver.major_version, ver.minor_version, true),
        None => X11CaptureBackendKind::CoreGetImageFallback,
    };

    if shm_backend == X11CaptureBackendKind::MitShm12Fd {
        let byte_len = u32::from(width)
            .saturating_mul(u32::from(height))
            .saturating_mul(4);
        if let Ok(shmseg) = conn.generate_id() {
            if let Ok(Ok(seg_reply)) = conn
                .shm_create_segment(shmseg, byte_len, false)
                .map(|c| c.reply())
            {
                let shm_fd = seg_reply.shm_fd.as_raw_fd();
                let map_len = byte_len as usize;
                // SAFETY: `shm_fd` is a valid shared memory descriptor returned by X server
                // MIT-SHM 1.2 `CreateSegment` of size `map_len`; we unmap before detaching.
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        map_len,
                        libc::PROT_READ,
                        libc::MAP_SHARED,
                        shm_fd,
                        0,
                    )
                };
                if ptr != libc::MAP_FAILED {
                    let img_res = conn
                        .shm_get_image(
                            root,
                            x,
                            y,
                            width,
                            height,
                            u32::MAX,
                            u8::from(ImageFormat::Z_PIXMAP),
                            shmseg,
                            0,
                        )
                        .map_err(|e| {
                            CaptureError::Backend(format!(
                                "x11rb shm_get_image request failed: {e}"
                            ))
                        })
                        .and_then(|c| {
                            c.reply().map_err(|e| {
                                CaptureError::Backend(format!(
                                    "x11rb shm_get_image reply failed: {e}"
                                ))
                            })
                        });
                    let frame_res = match img_res {
                        Ok(_) => {
                            // SAFETY: `ptr` is valid for `map_len` bytes until `munmap`.
                            let slice =
                                unsafe { std::slice::from_raw_parts(ptr as *const u8, map_len) };
                            unpack_x11_zpixmap_to_frame(
                                &display.id,
                                u32::from(width),
                                u32::from(height),
                                slice,
                                display.scale_factor,
                                timestamp_ms,
                            )
                        }
                        Err(err) => Err(err),
                    };
                    // SAFETY: `ptr` was returned by `mmap` with length `map_len`.
                    unsafe {
                        libc::munmap(ptr, map_len);
                    }
                    let _ = shm::detach(conn, shmseg);
                    if frame_res.is_ok() {
                        return frame_res;
                    }
                } else {
                    let _ = shm::detach(conn, shmseg);
                }
            }
        }
    }

    // Core X11 `GetImage` fallback.
    let reply = conn
        .get_image(ImageFormat::Z_PIXMAP, root, x, y, width, height, u32::MAX)
        .map_err(|e| CaptureError::Backend(format!("x11rb get_image request failed: {e}")))?
        .reply()
        .map_err(|e| CaptureError::Backend(format!("x11rb get_image reply failed: {e}")))?;

    unpack_x11_zpixmap_to_frame(
        &display.id,
        u32::from(width),
        u32::from(height),
        &reply.data,
        display.scale_factor,
        timestamp_ms,
    )
}

#[cfg(target_os = "linux")]
fn list_x11_displays_linux() -> Result<Vec<DisplayInfo>, CaptureError> {
    use x11rb::connection::Connection;
    use x11rb::protocol::randr::ConnectionExt as _;
    use x11rb::rust_connection::RustConnection;

    let (conn, screen_num) = RustConnection::connect(None)
        .map_err(|e| CaptureError::Backend(format!("x11rb connect failed: {e}")))?;
    let screen = &conn.setup().roots[screen_num];
    let root = screen.root;

    let primary_output = conn
        .randr_get_output_primary(root)
        .ok()
        .and_then(|c| c.reply().ok())
        .map(|r| r.output);

    if let Ok(Ok(resources)) = conn
        .randr_get_screen_resources_current(root)
        .map(|c| c.reply())
    {
        let mut displays = Vec::new();
        for (idx, &output) in resources.outputs.iter().enumerate() {
            let Ok(Ok(out_info)) = conn
                .randr_get_output_info(output, resources.config_timestamp)
                .map(|c| c.reply())
            else {
                continue;
            };
            if out_info.crtc == 0 {
                continue;
            }
            let Ok(Ok(crtc)) = conn
                .randr_get_crtc_info(out_info.crtc, resources.config_timestamp)
                .map(|c| c.reply())
            else {
                continue;
            };
            if crtc.width == 0 || crtc.height == 0 {
                continue;
            }
            let name = String::from_utf8_lossy(&out_info.name).to_string();
            let is_primary = primary_output.map_or(idx == 0, |p| p == output);
            displays.push(DisplayInfo {
                id: format!("x11-{output}"),
                numeric_id: output,
                name: if name.is_empty() {
                    format!("X11 Output {}", idx + 1)
                } else {
                    name
                },
                origin_x: f64::from(crtc.x),
                origin_y: f64::from(crtc.y),
                width_pt: f64::from(crtc.width),
                height_pt: f64::from(crtc.height),
                pixel_width: u32::from(crtc.width),
                pixel_height: u32::from(crtc.height),
                scale_factor: 1.0,
                is_primary,
            });
        }
        if !displays.is_empty() {
            return Ok(displays);
        }
    }

    Ok(vec![DisplayInfo {
        id: format!("x11-screen-{screen_num}"),
        numeric_id: screen_num as u32,
        name: format!("X11 Screen {screen_num}"),
        origin_x: 0.0,
        origin_y: 0.0,
        width_pt: f64::from(screen.width_in_pixels),
        height_pt: f64::from(screen.height_in_pixels),
        pixel_width: u32::from(screen.width_in_pixels),
        pixel_height: u32::from(screen.height_in_pixels),
        scale_factor: 1.0,
        is_primary: true,
    }])
}

#[cfg(any(target_os = "linux", test))]
fn execute_x11_mouse_drag<FMoveStart, FPress, FMoveEnd, FRelease, FFlush>(
    move_start: FMoveStart,
    press: FPress,
    move_end: FMoveEnd,
    release: FRelease,
    flush_on_err: FFlush,
) -> Result<(), DriverError>
where
    FMoveStart: FnOnce() -> Result<(), DriverError>,
    FPress: FnOnce() -> Result<(), DriverError>,
    FMoveEnd: FnOnce() -> Result<(), DriverError>,
    FRelease: FnOnce(bool) -> Result<(), DriverError>,
    FFlush: FnOnce(),
{
    move_start()?;
    press()?;
    let move_res = move_end();
    // Always send BUTTON_RELEASE_EVENT even if moving to the end point failed after press.
    let release_res = release(move_res.is_ok());
    if move_res.is_err() || release_res.is_err() {
        flush_on_err();
    }
    move_res?;
    release_res?;
    Ok(())
}

#[cfg(any(target_os = "linux", test))]
#[allow(clippy::too_many_arguments)]
fn execute_x11_key_combo<FBind, FPress, FRelease, FClear, FFlush>(
    temp_keys: &mut TemporaryKeys,
    mapped_target_kc: Option<u8>,
    fallback_char: Option<char>,
    mod_codes: &[u8],
    bind_temp: FBind,
    mut press_key: FPress,
    mut release_key: FRelease,
    clear_temp: FClear,
    flush_on_err: FFlush,
) -> Result<(), DriverError>
where
    FBind: FnOnce(u8) -> Result<(), DriverError>,
    FPress: FnMut(u8) -> Result<(), DriverError>,
    FRelease: FnMut(u8) -> Result<(), DriverError>,
    FClear: FnOnce(u8) -> Result<(), DriverError>,
    FFlush: FnOnce(),
{
    // Resolve target keycode and allocate/bind any needed TemporaryKeys keycode BEFORE
    // pressing modifiers so allocation or keymap errors can never leave modifiers stuck down.
    let (target_kc, temp_kc) = if let Some(kc) = mapped_target_kc {
        (kc, None)
    } else if let Some(ch) = fallback_char {
        let binding = temp_keys.allocate_vacant_keycode(ch)?;
        if let Err(err) = bind_temp(binding.keycode) {
            let _ = temp_keys.release_keycode(binding.keycode);
            return Err(err);
        }
        (binding.keycode, Some(binding.keycode))
    } else {
        return Err(DriverError::InvalidInput(
            "unable to resolve X11 keycode for key combo".to_string(),
        ));
    };

    let mut pressed_mods = Vec::with_capacity(mod_codes.len());
    let mut op_result: Result<(), DriverError> = Ok(());
    for &kc in mod_codes {
        if let Err(err) = press_key(kc) {
            op_result = Err(err);
            break;
        }
        pressed_mods.push(kc);
    }

    if op_result.is_ok() {
        match press_key(target_kc) {
            Ok(()) => {
                if let Err(err) = release_key(target_kc) {
                    op_result = Err(err);
                }
            }
            Err(err) => {
                op_result = Err(err);
            }
        }
    }

    // Always release every pressed modifier in reverse order even after intermediate errors.
    for kc in pressed_mods.into_iter().rev() {
        if let Err(err) = release_key(kc) {
            if op_result.is_ok() {
                op_result = Err(err);
            }
        }
    }

    // Always restore any temporary keymap binding and release its keycode lease.
    if let Some(kc) = temp_kc {
        if let Err(err) = clear_temp(kc) {
            if op_result.is_ok() {
                op_result = Err(err);
            }
        }
        let _ = temp_keys.release_keycode(kc);
    }

    if op_result.is_err() {
        flush_on_err();
    }
    op_result
}

#[cfg(target_os = "linux")]
fn dispatch_x11_input_linux(
    action: &InputAction,
    displays: &[DisplayInfo],
) -> Result<(), DriverError> {
    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::{
        self, ConnectionExt as _, BUTTON_PRESS_EVENT, BUTTON_RELEASE_EVENT, KEY_PRESS_EVENT,
        KEY_RELEASE_EVENT, MOTION_NOTIFY_EVENT,
    };
    use x11rb::protocol::xtest::ConnectionExt as _;
    use x11rb::rust_connection::RustConnection;

    let (conn, screen_num) = RustConnection::connect(None)
        .map_err(|e| DriverError::Backend(format!("x11rb connect failed: {e}")))?;
    let root = conn.setup().roots[screen_num].root;

    match action {
        InputAction::MouseMove {
            x,
            y,
            display_id,
            normalized,
        } => {
            let (px, py) =
                resolve_x11_target_point(*x, *y, *normalized, display_id.as_deref(), displays)?;
            conn.xtest_fake_input(
                MOTION_NOTIFY_EVENT,
                0,
                0,
                root,
                px.round() as i16,
                py.round() as i16,
                0,
            )
            .map_err(|e| DriverError::Backend(format!("xtest motion failed: {e}")))?;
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
                resolve_x11_target_point(*x, *y, *normalized, display_id.as_deref(), displays)?;
            let btn = mouse_button_to_x11(*button);
            let rx = px.round() as i16;
            let ry = py.round() as i16;
            conn.xtest_fake_input(MOTION_NOTIFY_EVENT, 0, 0, root, rx, ry, 0)
                .map_err(|e| DriverError::Backend(format!("xtest motion failed: {e}")))?;
            for _ in 0..(*clicks).max(1) {
                conn.xtest_fake_input(BUTTON_PRESS_EVENT, btn, 0, root, rx, ry, 0)
                    .map_err(|e| DriverError::Backend(format!("xtest press failed: {e}")))?;
                conn.xtest_fake_input(BUTTON_RELEASE_EVENT, btn, 0, root, rx, ry, 0)
                    .map_err(|e| DriverError::Backend(format!("xtest release failed: {e}")))?;
            }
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
            let (sx, sy) = resolve_x11_target_point(
                *from_x,
                *from_y,
                *normalized,
                display_id.as_deref(),
                displays,
            )?;
            let (ex, ey) = resolve_x11_target_point(
                *to_x,
                *to_y,
                *normalized,
                display_id.as_deref(),
                displays,
            )?;
            let btn = mouse_button_to_x11(*button);
            let start_x = sx.round() as i16;
            let start_y = sy.round() as i16;
            let end_x = ex.round() as i16;
            let end_y = ey.round() as i16;
            execute_x11_mouse_drag(
                || {
                    conn.xtest_fake_input(MOTION_NOTIFY_EVENT, 0, 0, root, start_x, start_y, 0)
                        .map_err(|e| DriverError::Backend(format!("xtest drag move failed: {e}")))?;
                    Ok(())
                },
                || {
                    conn.xtest_fake_input(BUTTON_PRESS_EVENT, btn, 0, root, start_x, start_y, 0)
                        .map_err(|e| {
                            DriverError::Backend(format!("xtest drag press failed: {e}"))
                        })?;
                    Ok(())
                },
                || {
                    conn.xtest_fake_input(MOTION_NOTIFY_EVENT, 0, 0, root, end_x, end_y, 0)
                        .map_err(|e| {
                            DriverError::Backend(format!("xtest drag move end failed: {e}"))
                        })?;
                    Ok(())
                },
                |reached_end| {
                    let (rel_x, rel_y) = if reached_end {
                        (end_x, end_y)
                    } else {
                        (start_x, start_y)
                    };
                    conn.xtest_fake_input(BUTTON_RELEASE_EVENT, btn, 0, root, rel_x, rel_y, 0)
                        .map_err(|e| {
                            DriverError::Backend(format!("xtest drag release failed: {e}"))
                        })?;
                    Ok(())
                },
                || {
                    let _ = conn.flush();
                },
            )?;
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
                resolve_x11_target_point(*x, *y, *normalized, display_id.as_deref(), displays)?;
            let rx = px.round() as i16;
            let ry = py.round() as i16;
            conn.xtest_fake_input(MOTION_NOTIFY_EVENT, 0, 0, root, rx, ry, 0)
                .map_err(|e| DriverError::Backend(format!("xtest scroll move failed: {e}")))?;
            let vert_btn = if *delta_y >= 0 { 4u8 } else { 5u8 };
            for _ in 0..delta_y.unsigned_abs().min(32) {
                conn.xtest_fake_input(BUTTON_PRESS_EVENT, vert_btn, 0, root, rx, ry, 0)
                    .map_err(|e| DriverError::Backend(format!("xtest scroll failed: {e}")))?;
                conn.xtest_fake_input(BUTTON_RELEASE_EVENT, vert_btn, 0, root, rx, ry, 0)
                    .map_err(|e| DriverError::Backend(format!("xtest scroll failed: {e}")))?;
            }
            let horiz_btn = if *delta_x >= 0 { 7u8 } else { 6u8 };
            for _ in 0..delta_x.unsigned_abs().min(32) {
                conn.xtest_fake_input(BUTTON_PRESS_EVENT, horiz_btn, 0, root, rx, ry, 0)
                    .map_err(|e| DriverError::Backend(format!("xtest hscroll failed: {e}")))?;
                conn.xtest_fake_input(BUTTON_RELEASE_EVENT, horiz_btn, 0, root, rx, ry, 0)
                    .map_err(|e| DriverError::Backend(format!("xtest hscroll failed: {e}")))?;
            }
        }
        InputAction::TypeText { text } => {
            let min_kc = conn.setup().min_keycode;
            let max_kc = conn.setup().max_keycode;
            let count = max_kc.saturating_sub(min_kc).saturating_add(1);
            let mapping = conn
                .get_keyboard_mapping(min_kc, count)
                .map_err(|e| DriverError::Backend(format!("get_keyboard_mapping failed: {e}")))?
                .reply()
                .map_err(|e| DriverError::Backend(format!("get_keyboard_mapping reply: {e}")))?;

            let per_kc = usize::from(mapping.keysyms_per_keycode);
            let mut temp_keys =
                TemporaryKeys::from_keyboard_mapping(min_kc, max_kc, per_kc, &mapping.keysyms)?;

            let mut type_result = Ok(());
            for ch in text.chars() {
                match temp_keys.allocate_vacant_keycode(ch) {
                    Ok(binding) => {
                        let syms = [binding.keysym];
                        if let Err(e) =
                            xproto::change_keyboard_mapping(&conn, 1, binding.keycode, 1, &syms)
                        {
                            type_result =
                                Err(DriverError::Backend(format!("change_keyboard_mapping: {e}")));
                            break;
                        }
                        let _ = conn.flush();
                        let _ = conn.xtest_fake_input(
                            KEY_PRESS_EVENT,
                            binding.keycode,
                            0,
                            root,
                            0,
                            0,
                            0,
                        );
                        let _ = conn.xtest_fake_input(
                            KEY_RELEASE_EVENT,
                            binding.keycode,
                            0,
                            root,
                            0,
                            0,
                            0,
                        );
                        let _ = conn.flush();
                        let _ = temp_keys.release_keycode(binding.keycode);
                        let clear_syms = [X11_KEYSYM_NO_SYMBOL];
                        let _ = xproto::change_keyboard_mapping(
                            &conn,
                            1,
                            binding.keycode,
                            1,
                            &clear_syms,
                        );
                    }
                    Err(e) => {
                        type_result = Err(e);
                        break;
                    }
                }
            }

            // Guaranteed cleanup of any remaining temporary bindings.
            for leaked in temp_keys.release_all() {
                let clear_syms = [X11_KEYSYM_NO_SYMBOL];
                let _ = xproto::change_keyboard_mapping(&conn, 1, leaked.keycode, 1, &clear_syms);
            }
            type_result?;
        }
        InputAction::KeyCombo { key, modifiers } => {
            let min_kc = conn.setup().min_keycode;
            let max_kc = conn.setup().max_keycode;
            let count = max_kc.saturating_sub(min_kc).saturating_add(1);
            let mapping = conn
                .get_keyboard_mapping(min_kc, count)
                .map_err(|e| DriverError::Backend(format!("get_keyboard_mapping failed: {e}")))?
                .reply()
                .map_err(|e| DriverError::Backend(format!("get_keyboard_mapping reply: {e}")))?;
            let per_kc = usize::from(mapping.keysyms_per_keycode);
            let mut temp_keys =
                TemporaryKeys::from_keyboard_mapping(min_kc, max_kc, per_kc, &mapping.keysyms)?;

            let resolved_sym = if let Some(sym) = resolve_named_x11_keysym(key) {
                Some(sym)
            } else {
                let mut chars = key.chars();
                match (chars.next(), chars.next()) {
                    (Some(ch), None) => Some(unicode_to_x11_keysym(ch)),
                    _ => None,
                }
            };
            let target_sym = resolved_sym.ok_or_else(|| {
                DriverError::InvalidInput(format!("unknown X11 key name: {key}"))
            })?;

            let mut mod_codes = Vec::with_capacity(modifiers.len());
            for &m in modifiers {
                let sym = modifier_to_x11_keysym(m);
                if let Some(idx) = mapping.keysyms.chunks(per_kc).position(|row| row.contains(&sym))
                {
                    mod_codes.push(min_kc + idx as u8);
                }
            }

            let mapped_target_kc = mapping
                .keysyms
                .chunks(per_kc)
                .position(|row| row.contains(&target_sym))
                .map(|idx| min_kc + idx as u8);
            let fallback_char = key.chars().next();

            execute_x11_key_combo(
                &mut temp_keys,
                mapped_target_kc,
                fallback_char,
                &mod_codes,
                |kc| {
                    let syms = [target_sym];
                    xproto::change_keyboard_mapping(&conn, 1, kc, 1, &syms).map_err(|e| {
                        DriverError::Backend(format!("change_keyboard_mapping failed: {e}"))
                    })?;
                    conn.flush()
                        .map_err(|e| DriverError::Backend(format!("x11rb flush failed: {e}")))?;
                    Ok(())
                },
                |kc| {
                    conn.xtest_fake_input(KEY_PRESS_EVENT, kc, 0, root, 0, 0, 0)
                        .map_err(|e| DriverError::Backend(format!("xtest key press failed: {e}")))?;
                    Ok(())
                },
                |kc| {
                    conn.xtest_fake_input(KEY_RELEASE_EVENT, kc, 0, root, 0, 0, 0)
                        .map_err(|e| {
                            DriverError::Backend(format!("xtest key release failed: {e}"))
                        })?;
                    Ok(())
                },
                |kc| {
                    let clear_syms = [X11_KEYSYM_NO_SYMBOL];
                    xproto::change_keyboard_mapping(&conn, 1, kc, 1, &clear_syms).map_err(|e| {
                        DriverError::Backend(format!(
                            "change_keyboard_mapping restore failed: {e}"
                        ))
                    })?;
                    Ok(())
                },
                || {
                    let _ = conn.flush();
                },
            )?;
        }
    }

    conn.flush()
        .map_err(|e| DriverError::Backend(format!("x11rb flush failed: {e}")))?;
    Ok(())
}

impl NativeCaptureDriver for X11Driver {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }
        #[cfg(target_os = "linux")]
        {
            list_x11_displays_linux()
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(CaptureError::Unsupported(
                "X11 RandR display enumeration requires Linux".to_string(),
            ))
        }
    }

    fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }
        #[cfg(target_os = "linux")]
        {
            let displays = self.list_displays()?;
            let target = if let Some(wanted) = display_id {
                displays
                    .iter()
                    .find(|d| d.id == wanted || d.numeric_id.to_string() == wanted)
                    .ok_or_else(|| CaptureError::DisplayNotFound(wanted.to_string()))?
            } else {
                displays
                    .iter()
                    .find(|d| d.is_primary)
                    .or_else(|| displays.first())
                    .ok_or_else(|| CaptureError::DisplayNotFound("primary".to_string()))?
            };
            self.capture_region_paired_linux(target, || Ok(()), || Ok(()))
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = display_id;
            Err(CaptureError::Unsupported(
                "X11 MIT-SHM / GetImage capture requires Linux".to_string(),
            ))
        }
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        Ok(())
    }

    fn screen_capture_permission(&self) -> PermissionState {
        if !self.flags.native_driver {
            return PermissionState::Unknown;
        }
        #[cfg(target_os = "linux")]
        {
            if std::env::var_os("DISPLAY").is_some() {
                PermissionState::Granted
            } else {
                PermissionState::Denied
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            PermissionState::Unknown
        }
    }
}

impl NativeInputDriver for X11Driver {
    fn dispatch(&self, action: &InputAction, displays: &[DisplayInfo]) -> Result<(), DriverError> {
        if !self.flags.native_driver {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_DRIVER));
        }
        if self.is_secure_input_active() {
            return Err(DriverError::SecureInputActive);
        }
        // Validate action coordinates cross-platform before attempting live XTest dispatch.
        match action {
            InputAction::MouseMove {
                x,
                y,
                display_id,
                normalized,
            }
            | InputAction::MouseClick {
                x,
                y,
                display_id,
                normalized,
                ..
            }
            | InputAction::MouseScroll {
                x,
                y,
                display_id,
                normalized,
                ..
            } => {
                let _ = resolve_x11_target_point(*x, *y, *normalized, display_id.as_deref(), displays)?;
            }
            InputAction::MouseDrag {
                from_x,
                from_y,
                to_x,
                to_y,
                display_id,
                normalized,
                ..
            } => {
                let _ = resolve_x11_target_point(
                    *from_x,
                    *from_y,
                    *normalized,
                    display_id.as_deref(),
                    displays,
                )?;
                let _ = resolve_x11_target_point(
                    *to_x,
                    *to_y,
                    *normalized,
                    display_id.as_deref(),
                    displays,
                )?;
            }
            InputAction::TypeText { .. } | InputAction::KeyCombo { .. } => {}
        }

        #[cfg(target_os = "linux")]
        {
            dispatch_x11_input_linux(action, displays)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(DriverError::Unsupported(
                "X11 XTest input dispatch requires Linux".to_string(),
            ))
        }
    }

    fn accessibility_permission(&self) -> PermissionState {
        self.screen_capture_permission()
    }

    fn is_secure_input_active(&self) -> bool {
        self.secure_input_active.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mit_shm_1_2_negotiation_and_paired_hide_sync_capture_always_restores_overlay() {
        assert_eq!(
            negotiate_x11_capture_backend(true, 1, 2, true),
            X11CaptureBackendKind::MitShm12Fd
        );
        assert_eq!(
            negotiate_x11_capture_backend(true, 1, 1, true),
            X11CaptureBackendKind::CoreGetImageFallback
        );
        assert_eq!(
            negotiate_x11_capture_backend(true, 1, 2, false),
            X11CaptureBackendKind::CoreGetImageFallback
        );
        assert_eq!(
            negotiate_x11_capture_backend(false, 1, 2, true),
            X11CaptureBackendKind::CoreGetImageFallback
        );

        // Success path runs exact Hide -> Sync -> Capture -> Restore -> Sync sequence
        let overlay_visible = std::cell::Cell::new(true);
        let (res, phases) = execute_paired_hide_sync_capture(
            || {
                overlay_visible.set(false);
                Ok(())
            },
            || Ok(()),
            || {
                assert!(
                    !overlay_visible.get(),
                    "overlay must be hidden during capture"
                );
                Ok(42u32)
            },
            || {
                overlay_visible.set(true);
                Ok(())
            },
        );
        assert_eq!(res, Ok(42));
        assert!(overlay_visible.get(), "overlay must be restored after capture");
        assert_eq!(
            phases,
            vec![
                CaptureSyncPhase::HideOverlay,
                CaptureSyncPhase::X11SyncBeforeCapture,
                CaptureSyncPhase::CaptureFrame,
                CaptureSyncPhase::RestoreOverlay,
                CaptureSyncPhase::X11SyncAfterRestore,
            ]
        );

        // Capture error STILL restores the overlay!
        let mut restored_on_err = false;
        let (err_res, err_phases) = execute_paired_hide_sync_capture(
            || Ok(()),
            || Ok(()),
            || -> Result<(), CaptureError> { Err(CaptureError::Backend("shm failed".to_string())) },
            || {
                restored_on_err = true;
                Ok(())
            },
        );
        assert!(err_res.is_err());
        assert!(restored_on_err, "overlay must be restored even on capture failure");
        assert!(err_phases.contains(&CaptureSyncPhase::RestoreOverlay));
    }

    #[test]
    fn temporary_keys_allocates_vacant_keycodes_for_unicode_without_clobbering_user_keymap() {
        // Keycodes 8..=12, 2 keysyms per keycode:
        // kc 8: occupied (0x0061 'a'), kc 9: occupied (Escape 0xFF1B),
        // kc 10: vacant, kc 11: occupied (0x0062 'b'), kc 12: vacant
        let keysyms = vec![
            0x0061, 0x0041, // kc 8 (user)
            0xFF1B, 0x0000, // kc 9 (user)
            0x0000, 0x0000, // kc 10 (vacant)
            0x0062, 0x0042, // kc 11 (user)
            0x0000, 0x0000, // kc 12 (vacant)
        ];
        let mut pool = TemporaryKeys::from_keyboard_mapping(8, 12, 2, &keysyms).expect("valid");
        assert_eq!(pool.vacant_count(), 2);
        assert!(pool.is_user_occupied(8));
        assert!(pool.is_user_occupied(9));
        assert!(pool.is_user_occupied(11));
        assert!(!pool.is_user_occupied(10));
        assert!(!pool.is_user_occupied(12));

        // Allocate emoji 🚀 (U+1F680) -> picks highest vacant keycode 12
        let b1 = pool.allocate_vacant_keycode('🚀').expect("lease rocket");
        assert_eq!(b1.keycode, 12);
        assert_eq!(b1.keysym, X11_UNICODE_KEYSYM_OFFSET | ('🚀' as u32));

        // Re-allocating same char reuses existing lease
        let b1_again = pool.allocate_vacant_keycode('🚀').expect("reuse rocket");
        assert_eq!(b1_again, b1);

        // Allocate CJK 中 (U+4E2D) -> picks remaining vacant keycode 10
        let b2 = pool.allocate_vacant_keycode('中').expect("lease cjk");
        assert_eq!(b2.keycode, 10);
        assert_eq!(b2.keysym, X11_UNICODE_KEYSYM_OFFSET | ('中' as u32));
        assert_eq!(pool.vacant_count(), 0);

        // Pool exhausted -> never clobbers user keycodes 8, 9, 11
        assert!(pool.allocate_vacant_keycode('é').is_err());

        // Refuses to release user-occupied keycode
        assert!(pool.release_keycode(9).is_err());

        // Release returns keycode 12 to vacant pool so 'é' can be leased
        let released = pool.release_keycode(12).expect("release 12");
        assert_eq!(released, Some(b1));
        assert_eq!(pool.vacant_count(), 1);
        let b3 = pool.allocate_vacant_keycode('é').expect("lease latin1");
        assert_eq!(b3.keycode, 12);
        assert_eq!(b3.keysym, 'é' as u32);
    }

    #[test]
    fn xi2_sourceid_classifier_ignores_xtest_and_triggers_double_esc_and_30px_takeover() {
        let mut classifier = X11PreemptionClassifier::from_devices([
            X11InputDevice::new(4, "Virtual core XTEST pointer"),
            X11InputDevice::new(5, "Virtual core XTEST keyboard"),
            X11InputDevice::new(6, " XTEST pointer"),
            X11InputDevice::new(7, " XTEST keyboard"),
            X11InputDevice::new(11, "Logitech USB Optical Mouse"),
            X11InputDevice::new(12, "AT Translated Set 2 keyboard"),
        ]);

        assert!(classifier.is_xtest_source(4));
        assert!(classifier.is_xtest_source(5));
        assert!(classifier.is_xtest_source(6));
        assert!(classifier.is_xtest_source(7));
        assert!(!classifier.is_xtest_source(11));
        assert!(!classifier.is_xtest_source(12));

        // Synthetic XTEST pointer jumping 500px MUST NOT trigger takeover
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 6,
                timestamp_ms: 100,
                kind: X11RawEventKind::RawMotion { x: 10.0, y: 10.0 },
            }),
            None
        );
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 4,
                timestamp_ms: 120,
                kind: X11RawEventKind::RawMotion { x: 510.0, y: 10.0 },
            }),
            None
        );

        // Synthetic XTEST double-Escape MUST NOT trigger stop
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 7,
                timestamp_ms: 200,
                kind: X11RawEventKind::RawKeyPress {
                    keycode: X11_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
            }),
            None
        );
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 5,
                timestamp_ms: 300,
                kind: X11RawEventKind::RawKeyPress {
                    keycode: X11_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
            }),
            None
        );

        // Physical mouse: < 30px does not trigger; >= 30px triggers PhysicalMouseTakeover
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 11,
                timestamp_ms: 400,
                kind: X11RawEventKind::RawMotion { x: 100.0, y: 100.0 },
            }),
            None
        );
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 11,
                timestamp_ms: 420,
                kind: X11RawEventKind::RawMotion { x: 120.0, y: 110.0 }, // ~22.36 px
            }),
            None
        );
        let takeover = classifier.classify(&X11RawInputEvent {
            source_id: 11,
            timestamp_ms: 440,
            kind: X11RawEventKind::RawMotion { x: 130.0, y: 100.0 }, // exact 30.0 px
        });
        assert!(matches!(
            takeover,
            Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt })
                if (distance_pt - 30.0).abs() < 1e-6
        ));

        // Physical keyboard: autorepeat Escape ignored; two presses <= 450ms triggers DoubleEscape
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 12,
                timestamp_ms: 1_000,
                kind: X11RawEventKind::RawKeyPress {
                    keycode: X11_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
            }),
            None
        );
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 12,
                timestamp_ms: 1_050,
                kind: X11RawEventKind::RawKeyPress {
                    keycode: X11_KEYCODE_ESCAPE,
                    is_autorepeat: true,
                },
            }),
            None
        );
        assert_eq!(
            classifier.classify(&X11RawInputEvent {
                source_id: 12,
                timestamp_ms: 1_450,
                kind: X11RawEventKind::RawKeyPress {
                    keycode: X11_KEYCODE_ESCAPE,
                    is_autorepeat: false,
                },
            }),
            Some(PreemptionEvent::DoubleEscape { elapsed_ms: 450 })
        );
    }

    #[test]
    fn x11_driver_honors_native_driver_kill_switch_and_secure_input() {
        let disabled = X11Driver::with_flags(RuntimeFeatureFlags {
            native_driver: false,
            ..RuntimeFeatureFlags::default()
        });
        assert!(disabled.list_displays().is_err());
        assert!(disabled.capture_display(None).is_err());
        let move_action = InputAction::MouseMove {
            x: 10.0,
            y: 20.0,
            display_id: None,
            normalized: false,
        };
        assert_eq!(
            disabled.dispatch(&move_action, &[]),
            Err(DriverError::DisabledByFlag(ENV_NATIVE_DRIVER))
        );

        let enabled = X11Driver::with_flags(RuntimeFeatureFlags::default());
        enabled.set_secure_input_active(true);
        assert_eq!(
            enabled.dispatch(&move_action, &[]),
            Err(DriverError::SecureInputActive)
        );
    }

    #[test]
    fn x11_mouse_drag_always_releases_button_when_move_to_end_fails() {
        let trace = std::cell::RefCell::new(Vec::new());
        let flushed = std::cell::Cell::new(false);
        let res = execute_x11_mouse_drag(
            || {
                trace.borrow_mut().push("move_start");
                Ok(())
            },
            || {
                trace.borrow_mut().push("press");
                Ok(())
            },
            || {
                trace.borrow_mut().push("move_end_err");
                Err(DriverError::Backend("xtest drag move end failed".to_string()))
            },
            |reached_end| {
                assert!(!reached_end);
                trace.borrow_mut().push("release");
                Ok(())
            },
            || {
                flushed.set(true);
            },
        );
        assert!(res.is_err());
        assert_eq!(
            *trace.borrow(),
            vec!["move_start", "press", "move_end_err", "release"]
        );
        assert!(flushed.get());
    }

    #[test]
    fn x11_key_combo_allocates_before_pressing_modifiers_and_always_cleans_up() {
        // Case 1: Exhausted TemporaryKeys pool -> allocation fails BEFORE any modifier is pressed.
        let full_keysyms = vec![0x0061, 0x0041, 0xFFE3, 0x0000];
        let mut exhausted_pool =
            TemporaryKeys::from_keyboard_mapping(8, 9, 2, &full_keysyms).expect("valid pool");
        let mut pressed = Vec::new();
        let err = execute_x11_key_combo(
            &mut exhausted_pool,
            None,
            Some('🚀'),
            &[9],
            |_| Ok(()),
            |kc| {
                pressed.push(kc);
                Ok(())
            },
            |_| Ok(()),
            |_| Ok(()),
            || {},
        )
        .unwrap_err();
        assert!(matches!(err, DriverError::Backend(_)));
        assert!(
            pressed.is_empty(),
            "no modifier may be pressed when key allocation fails"
        );

        // Case 2: Intermediate key press failure AFTER modifiers pressed & temp key mapped ->
        // all pressed modifiers are released in reverse AND temporary keymap is restored.
        let keysyms_with_vacant = vec![
            0xFFE3, 0x0000, // kc 8: Control
            0xFFE1, 0x0000, // kc 9: Shift
            0x0000, 0x0000, // kc 10: vacant
        ];
        let mut pool =
            TemporaryKeys::from_keyboard_mapping(8, 10, 2, &keysyms_with_vacant).expect("valid");
        let events = std::cell::RefCell::new(Vec::<String>::new());
        let flushed = std::cell::Cell::new(false);
        let err = execute_x11_key_combo(
            &mut pool,
            None,
            Some('中'),
            &[8, 9],
            |kc| {
                events.borrow_mut().push(format!("bind:{kc}"));
                Ok(())
            },
            |kc| {
                events.borrow_mut().push(format!("press:{kc}"));
                if kc == 10 {
                    return Err(DriverError::Backend("target press failed".to_string()));
                }
                Ok(())
            },
            |kc| {
                events.borrow_mut().push(format!("release:{kc}"));
                Ok(())
            },
            |kc| {
                events.borrow_mut().push(format!("clear:{kc}"));
                Ok(())
            },
            || {
                flushed.set(true);
            },
        )
        .unwrap_err();
        assert!(matches!(err, DriverError::Backend(_)));
        assert_eq!(
            *events.borrow(),
            vec![
                "bind:10",
                "press:8",
                "press:9",
                "press:10",
                "release:9",
                "release:8",
                "clear:10",
            ]
        );
        assert!(flushed.get());
        assert_eq!(pool.active_count(), 0);
        assert_eq!(pool.vacant_count(), 1);
    }
}
