//! macOS 4-state SkyLight TCC Screen Recording detector, Accessibility check,
//! and macOS 14.4+ Core Audio Process Tap version gate.
//!
//! macOS caches `CGPreflightScreenCaptureAccess()` per process lifetime:
//! - Toggling Screen Recording **ON** while the app is running leaves preflight `false`
//!   until relaunch (`GrantedNeedsRestart`), even if a cache-bypassing probe succeeds.
//! - Revoking or expiring Screen Recording while running leaves preflight `true`
//!   until relaunch (`RevokedButCached`), while a cache-bypassing probe fails.

use serde::{Deserialize, Serialize};

use crate::driver::PermissionState;

/// Cross-platform microphone TCC permission state (`AVCaptureDevice` on macOS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicrophonePermissionState {
    Granted,
    Denied,
    NotDetermined,
    Restricted,
    Unavailable,
}

/// Map macOS `AVAuthorizationStatus` raw integer values (`0..=3`) into [`MicrophonePermissionState`].
pub const fn classify_av_authorization_status(raw: isize) -> MicrophonePermissionState {
    match raw {
        0 => MicrophonePermissionState::NotDetermined,
        1 => MicrophonePermissionState::Restricted,
        2 => MicrophonePermissionState::Denied,
        3 => MicrophonePermissionState::Granted,
        _ => MicrophonePermissionState::Unavailable,
    }
}

/// Map a Windows CapabilityAccessManager consent string plus device presence.
pub fn classify_windows_mic_consent(
    consent: Option<&str>,
    device_present: bool,
) -> MicrophonePermissionState {
    if !device_present {
        return MicrophonePermissionState::Unavailable;
    }
    match consent.map(|s| s.trim()) {
        Some(v) if v.eq_ignore_ascii_case("Allow") => MicrophonePermissionState::Granted,
        Some(v) if v.eq_ignore_ascii_case("Deny") => MicrophonePermissionState::Denied,
        Some(v) if v.eq_ignore_ascii_case("Prompt") => MicrophonePermissionState::NotDetermined,
        Some(_) | None => MicrophonePermissionState::NotDetermined,
    }
}

fn microphone_device_present() -> bool {
    match crate::audio::list_audio_devices() {
        Ok(devices) => devices.iter().any(|d| d.supports_input),
        Err(_) => false,
    }
}

#[cfg(windows)]
fn read_windows_reg_sz(subkey: &str, value_name: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{
        RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_SZ,
    };

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    let subkey_w = wide(subkey);
    let value_w = wide(value_name);
    let mut buf = [0u16; 64];
    let mut buf_bytes = (buf.len() * 2) as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            subkey_w.as_ptr(),
            value_w.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &mut buf_bytes,
        )
    };
    if status != 0 || buf_bytes < 2 {
        return None;
    }
    let chars = (buf_bytes as usize / 2).saturating_sub(1);
    Some(String::from_utf16_lossy(&buf[..chars.min(buf.len())]))
}

#[cfg(windows)]
fn windows_microphone_consent() -> Option<String> {
    const MIC: &str =
        r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone";
    const NONPACKAGED: &str = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone\NonPackaged";
    // Desktop Win32 apps are gated by NonPackaged first, then the parent key.
    read_windows_reg_sz(NONPACKAGED, "Value").or_else(|| read_windows_reg_sz(MIC, "Value"))
}

/// Minimum macOS major version supporting Core Audio Process Tap (`CATapDescription`).
pub const PROCESS_TAP_MIN_MAJOR: u32 = 14;

/// Minimum macOS minor version (within major 14) supporting Core Audio Process Tap.
pub const PROCESS_TAP_MIN_MINOR: u32 = 4;

/// Classify the 4-state SkyLight TCC Screen Recording state by combining the
/// process-cached `CGPreflightScreenCaptureAccess()` result with a cache-bypassing
/// live probe result.
pub const fn classify_skylight_tcc_state(
    cached_preflight: bool,
    live_probe_granted: bool,
) -> PermissionState {
    match (cached_preflight, live_probe_granted) {
        (true, true) => PermissionState::Granted,
        (false, false) => PermissionState::Denied,
        (false, true) => PermissionState::GrantedNeedsRestart,
        (true, false) => PermissionState::RevokedButCached,
    }
}

/// Return `true` if macOS `(major, minor)` supports Core Audio Process Tap (`>= 14.4`).
pub const fn macos_process_tap_supported(major: u32, minor: u32) -> bool {
    major > PROCESS_TAP_MIN_MAJOR
        || (major == PROCESS_TAP_MIN_MAJOR && minor >= PROCESS_TAP_MIN_MINOR)
}

/// Parse a macOS product version string such as `"14.4.1"`, `"15.2"`, or `"26.0"` into `(major, minor)`.
pub fn parse_macos_product_version(raw: &str) -> Option<(u32, u32)> {
    let mut parts = raw.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor))
}

/// Default bundle identifier used when the binary is not running inside a `.app` bundle.
pub const DEFAULT_MACOS_BUNDLE_ID: &str = "ai.praison.desktop";

/// macOS system window owners whose titles remain visible in `CGWindowListCopyWindowInfo`
/// even when Screen Recording permission is denied, and therefore must be excluded from
/// the live SkyLight window-title probe.
pub const EXCLUDED_SYSTEM_WINDOW_OWNERS: &[&str] = &[
    "Window Server",
    "WindowManager",
    "Dock",
    "SystemUIServer",
    "Control Center",
    "Control Centre",
    "Notification Center",
    "Notification Centre",
    "Spotlight",
    "Wallpaper",
    "loginwindow",
    "AccessibilityVisualsAgent",
    "UniversalControl",
];

/// Returns `true` when a `CGWindowListCopyWindowInfo` entry represents a normal (layer 0)
/// window belonging to a third-party application rather than the current process or macOS
/// system UI.
pub fn is_candidate_third_party_window(
    owner_pid: Option<i64>,
    my_pid: i64,
    layer: Option<i64>,
    owner_name: Option<&str>,
) -> bool {
    let Some(pid) = owner_pid else {
        return false;
    };
    if pid <= 0 || pid == my_pid {
        return false;
    }
    if layer != Some(0) {
        return false;
    }
    if let Some(owner) = owner_name.map(str::trim) {
        if EXCLUDED_SYSTEM_WINDOW_OWNERS
            .iter()
            .any(|excluded| excluded.eq_ignore_ascii_case(owner))
        {
            return false;
        }
    }
    true
}

/// Pure predicate deciding whether a `CGWindowListCopyWindowInfo` window entry proves that
/// WindowServer is currently exposing foreign window titles (i.e. Screen Recording is active).
pub fn is_qualifying_third_party_window(
    owner_pid: Option<i64>,
    my_pid: i64,
    layer: Option<i64>,
    owner_name: Option<&str>,
    window_name: Option<&str>,
) -> bool {
    if !is_candidate_third_party_window(owner_pid, my_pid, layer, owner_name) {
        return false;
    }
    window_name.is_some_and(|name| !name.trim().is_empty())
}

/// Code-signing metadata inspected for the running macOS binary/bundle so the UI and CLI
/// can detect ad-hoc `CDHash` drift and duplicate `.app` installs that confuse macOS TCC.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacosSigningInfo {
    pub is_adhoc: bool,
    pub cdhash: Option<String>,
    pub team_id: Option<String>,
    pub bundle_id: String,
    pub bundle_path: Option<String>,
    pub duplicate_bundles: Vec<String>,
}

/// Parsed fields extracted from `/usr/bin/codesign -dvvv` stderr output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedCodesignOutput {
    pub is_adhoc: bool,
    pub cdhash: Option<String>,
    pub team_id: Option<String>,
    pub identifier: Option<String>,
}

/// Parse `/usr/bin/codesign -dvvv` stderr output for ad-hoc flag, `CDHash`,
/// `TeamIdentifier`, and `Identifier`.
pub fn parse_codesign_output(stderr: &str) -> ParsedCodesignOutput {
    let mut parsed = ParsedCodesignOutput::default();
    for raw_line in stderr.lines() {
        let line = raw_line.trim();
        if let Some(val) = line.strip_prefix("Signature=") {
            if val.trim().eq_ignore_ascii_case("adhoc") {
                parsed.is_adhoc = true;
            }
        } else if line.starts_with("CodeDirectory ") && line.contains("(adhoc)") {
            parsed.is_adhoc = true;
        } else if let Some(val) = line.strip_prefix("CDHash=") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                parsed.cdhash = Some(trimmed.to_string());
            }
        } else if let Some(val) = line.strip_prefix("TeamIdentifier=") {
            let trimmed = val.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("not set") {
                parsed.team_id = Some(trimmed.to_string());
            }
        } else if let Some(val) = line.strip_prefix("Identifier=") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                parsed.identifier = Some(trimmed.to_string());
            }
        }
    }
    parsed
}

/// Walk up from an executable path to locate an enclosing `.app` bundle directory.
pub fn find_app_bundle_path(exe_path: &std::path::Path) -> Option<String> {
    for ancestor in exe_path.ancestors() {
        if ancestor
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("app"))
        {
            return Some(ancestor.to_string_lossy().into_owned());
        }
    }
    None
}

/// Return whether `bundle_id` contains only safe identifier characters (`[A-Za-z0-9._-]`)
/// and does not start with `'-'` (preventing CLI option injection).
pub fn is_valid_bundle_id(bundle_id: &str) -> bool {
    !bundle_id.is_empty()
        && !bundle_id.starts_with('-')
        && bundle_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Filter `mdfind` `.app` bundle results down to duplicate installs that can cause TCC
/// `authReason=5` code-requirement mismatches.
pub fn filter_duplicate_bundles(
    found: &[String],
    current_bundle_path: Option<&str>,
) -> Vec<String> {
    let mut unique: Vec<String> = Vec::new();
    for raw in found {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !trimmed.to_ascii_lowercase().ends_with(".app") {
            continue;
        }
        if !unique.iter().any(|existing| existing == trimmed) {
            unique.push(trimmed.to_string());
        }
    }
    unique.sort();

    if let Some(current) = current_bundle_path.map(str::trim).filter(|s| !s.is_empty()) {
        let current_canon = std::fs::canonicalize(current).ok();
        unique
            .into_iter()
            .filter(|candidate| {
                if candidate == current {
                    return false;
                }
                if let (Some(ref cur), Ok(cand_canon)) =
                    (&current_canon, std::fs::canonicalize(candidate))
                {
                    return &cand_canon != cur;
                }
                true
            })
            .collect()
    } else if unique.len() > 1 {
        unique
    } else {
        Vec::new()
    }
}

/// Map a user/API permission kind to the corresponding `/usr/bin/tccutil reset` service name.
pub fn tcc_service_for_kind(kind: &str) -> Result<&'static str, String> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "screen_recording" | "screencapture" | "screen_capture" => Ok("ScreenCapture"),
        "accessibility" => Ok("Accessibility"),
        "microphone" | "mic" => Ok("Microphone"),
        "all" => Ok("All"),
        other => Err(format!("unsupported macOS TCC permission kind: '{other}'")),
    }
}

/// Parse the JSON output emitted by `praisonai-desktop --probe-permissions` and extract
/// the authoritative `"screen_recording"` boolean.
pub fn parse_probe_permissions_json(raw: &str) -> Option<bool> {
    let value: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    value.get("screen_recording")?.as_bool()
}

/// Guard deciding whether the current process is allowed to spawn an ephemeral
/// `praisonai-desktop --probe-permissions` child process.
pub fn should_run_subprocess_probe(
    in_perm_probe: bool,
    disable_subprocess_probe: bool,
    exe_path: Option<&std::path::Path>,
) -> bool {
    if in_perm_probe || disable_subprocess_probe {
        return false;
    }
    exe_path
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        == Some("praisonai-desktop")
}

/// Directly query `CGPreflightScreenCaptureAccess()` and `AXIsProcessTrusted()` without
/// spawning any subprocess, formatted as JSON for the `--probe-permissions` fast path.
#[cfg(target_os = "macos")]
pub fn probe_permissions_fast_json() -> String {
    let screen_recording = objc2_core_graphics::CGPreflightScreenCaptureAccess();
    let accessibility = check_accessibility_permission() == PermissionState::Granted;
    serde_json::json!({
        "screen_recording": screen_recording,
        "accessibility": accessibility,
    })
    .to_string()
}

#[cfg(not(target_os = "macos"))]
pub fn probe_permissions_fast_json() -> String {
    serde_json::json!({
        "screen_recording": false,
        "accessibility": false,
    })
    .to_string()
}

#[cfg(target_os = "macos")]
mod probe_cache {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    pub const SUBPROCESS_PROBE_TTL: Duration = Duration::from_millis(500);
    pub const SUBPROCESS_PROBE_TIMEOUT: Duration = Duration::from_millis(1500);

    static SUBPROCESS_PROBE_CACHE: OnceLock<Mutex<Option<(Instant, bool)>>> = OnceLock::new();
    static PROBE_CACHE_GEN: AtomicU64 = AtomicU64::new(0);

    pub fn generation() -> u64 {
        PROBE_CACHE_GEN.load(Ordering::SeqCst)
    }

    pub fn get() -> Option<bool> {
        let guard = SUBPROCESS_PROBE_CACHE
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (ts, value) = (*guard)?;
        if ts.elapsed() < SUBPROCESS_PROBE_TTL {
            Some(value)
        } else {
            None
        }
    }

    /// Write `value` into `SUBPROCESS_PROBE_CACHE` ONLY if `PROBE_CACHE_GEN` has not
    /// changed since `gen_before` was captured prior to running the probe subprocess.
    pub fn set_if_generation(gen_before: u64, value: bool) -> bool {
        let mut guard = SUBPROCESS_PROBE_CACHE
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if PROBE_CACHE_GEN.load(Ordering::SeqCst) != gen_before {
            return false;
        }
        *guard = Some((Instant::now(), value));
        true
    }

    pub fn invalidate() {
        let cell = SUBPROCESS_PROBE_CACHE.get_or_init(|| Mutex::new(None));
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        PROBE_CACHE_GEN.fetch_add(1, Ordering::SeqCst);
        *guard = None;
    }
}

/// Invalidate any cached ephemeral `--probe-permissions` subprocess result so the next
/// [`check_screen_capture_permission`] call immediately re-probes macOS TCC.
pub fn invalidate_permission_probe_cache() {
    #[cfg(target_os = "macos")]
    probe_cache::invalidate();
}

/// No-op on macOS; satisfies workspace `reclaim::spawn_hygiene` audit that every
/// `std::process::Command::new(...)` call explicitly suppresses console windows.
#[cfg(target_os = "macos")]
fn no_console(_cmd: &mut std::process::Command) {}

#[cfg(target_os = "macos")]
fn run_command_with_timeout(
    cmd: &mut std::process::Command,
    timeout: std::time::Duration,
) -> Option<std::process::Output> {
    use std::io::Read;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;

    // Drain stdout and stderr concurrently on dedicated reader threads before polling
    // `try_wait()` so children emitting >16 KiB never deadlock on a full OS pipe buffer.
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let stdout_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(remaining.min(Duration::from_millis(10)));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    status.map(|status| std::process::Output {
        status,
        stdout,
        stderr,
    })
}

#[cfg(target_os = "macos")]
fn probe_screen_capture_via_subprocess() -> Option<bool> {
    let in_probe = std::env::var("PRAISONAI_IN_PERM_PROBE").as_deref() == Ok("1");
    let disabled = std::env::var("PRAISONAI_DISABLE_SUBPROCESS_PROBE").as_deref() == Ok("1");
    let exe = std::env::current_exe().ok()?;
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    if !should_run_subprocess_probe(in_probe, disabled, Some(exe.as_path())) {
        return None;
    }

    if let Some(cached) = probe_cache::get() {
        return Some(cached);
    }

    let gen_before = probe_cache::generation();

    let mut cmd = std::process::Command::new(&exe);
    no_console(&mut cmd);
    cmd.arg("--probe-permissions")
        .env("PRAISONAI_IN_PERM_PROBE", "1");

    let output = run_command_with_timeout(&mut cmd, probe_cache::SUBPROCESS_PROBE_TIMEOUT)?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let granted = parse_probe_permissions_json(&stdout)?;
    let _ = probe_cache::set_if_generation(gen_before, granted);
    Some(granted)
}

/// Inspect Screen Recording permission using the 4-state SkyLight TCC detector.
///
/// Combines the process-cached `CGPreflightScreenCaptureAccess()` flag with an
/// authoritative ephemeral `--probe-permissions` self-probe (falling back to the
/// filtered `CGWindowListCopyWindowInfo` live probe when running outside the desktop
/// binary or if the subprocess probe is unavailable).
#[cfg(target_os = "macos")]
pub fn check_screen_capture_permission() -> PermissionState {
    let cached = objc2_core_graphics::CGPreflightScreenCaptureAccess();
    let live = probe_screen_capture_via_subprocess()
        .unwrap_or_else(probe_skylight_screen_capture_live);
    classify_skylight_tcc_state(cached, live)
}

#[cfg(not(target_os = "macos"))]
pub fn check_screen_capture_permission() -> PermissionState {
    PermissionState::Unknown
}

/// Trigger the OS Screen Recording permission prompt (returns preflight result).
#[cfg(target_os = "macos")]
pub fn request_screen_capture_permission() -> bool {
    let granted = objc2_core_graphics::CGRequestScreenCaptureAccess();
    invalidate_permission_probe_cache();
    granted
}

#[cfg(not(target_os = "macos"))]
pub fn request_screen_capture_permission() -> bool {
    false
}

/// Check macOS Accessibility permission via ApplicationServices `AXIsProcessTrusted`.
#[cfg(target_os = "macos")]
pub fn check_accessibility_permission() -> PermissionState {
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        // Carbon `Boolean` is `unsigned char` (`u8`), not C `_Bool`.
        fn AXIsProcessTrusted() -> u8;
    }
    if unsafe { AXIsProcessTrusted() } != 0 {
        PermissionState::Granted
    } else {
        PermissionState::Denied
    }
}

#[cfg(not(target_os = "macos"))]
pub fn check_accessibility_permission() -> PermissionState {
    PermissionState::Unknown
}

/// Trigger the native macOS Accessibility permission prompt via
/// `AXIsProcessTrustedWithOptions({ kAXTrustedCheckOptionPrompt: kCFBooleanTrue })`.
#[cfg(target_os = "macos")]
pub fn request_accessibility_permission() -> bool {
    use std::ffi::c_void;
    use std::ptr;

    #[repr(C)]
    struct OpaqueCFCallBacks {
        _private: [u8; 0],
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        static kAXTrustedCheckOptionPrompt: *const c_void;
        // Carbon `Boolean` is `unsigned char` (`u8`), not C `_Bool`.
        fn AXIsProcessTrustedWithOptions(options: *const c_void) -> u8;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFBooleanTrue: *const c_void;
        static kCFTypeDictionaryKeyCallBacks: OpaqueCFCallBacks;
        static kCFTypeDictionaryValueCallBacks: OpaqueCFCallBacks;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: isize,
            key_call_backs: *const c_void,
            value_call_backs: *const c_void,
        ) -> *const c_void;
        fn CFRelease(cf: *const c_void);
    }

    unsafe {
        let keys = [kAXTrustedCheckOptionPrompt];
        let values = [kCFBooleanTrue];
        let dict = CFDictionaryCreate(
            ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            1,
            ptr::addr_of!(kCFTypeDictionaryKeyCallBacks).cast::<c_void>(),
            ptr::addr_of!(kCFTypeDictionaryValueCallBacks).cast::<c_void>(),
        );
        if dict.is_null() {
            return AXIsProcessTrustedWithOptions(ptr::null()) != 0;
        }
        let trusted = AXIsProcessTrustedWithOptions(dict) != 0;
        CFRelease(dict);
        trusted
    }
}

#[cfg(not(target_os = "macos"))]
pub fn request_accessibility_permission() -> bool {
    false
}

/// Inspect code-signing metadata (`is_adhoc`, `cdhash`, `team_id`, `bundle_id`,
/// `bundle_path`) and duplicate `.app` bundles for the running macOS process.
#[cfg(target_os = "macos")]
pub fn inspect_macos_signing_info() -> MacosSigningInfo {
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    #[derive(Clone)]
    struct StaticSigningInfo {
        is_adhoc: bool,
        cdhash: Option<String>,
        team_id: Option<String>,
        bundle_id: String,
        bundle_path: Option<String>,
    }

    static STATIC_SIGNING: OnceLock<StaticSigningInfo> = OnceLock::new();
    let base = STATIC_SIGNING.get_or_init(|| {
        let exe = std::env::current_exe()
            .ok()
            .map(|p| std::fs::canonicalize(&p).unwrap_or(p));
        let bundle_path = exe.as_deref().and_then(find_app_bundle_path);
        let target_path = bundle_path
            .clone()
            .or_else(|| exe.as_ref().map(|p| p.to_string_lossy().into_owned()));

        let parsed = target_path
            .as_deref()
            .and_then(|target| {
                let mut cmd = std::process::Command::new("/usr/bin/codesign");
                no_console(&mut cmd);
                cmd.args(["-dvvv", "--", target]);
                let out = run_command_with_timeout(&mut cmd, Duration::from_secs(2))?;
                let stderr = String::from_utf8_lossy(&out.stderr);
                Some(parse_codesign_output(&stderr))
            })
            .unwrap_or_default();

        let bundle_id = if bundle_path.is_some() {
            parsed
                .identifier
                .filter(|id| is_valid_bundle_id(id) && id.contains('.'))
                .unwrap_or_else(|| DEFAULT_MACOS_BUNDLE_ID.to_string())
        } else {
            DEFAULT_MACOS_BUNDLE_ID.to_string()
        };

        StaticSigningInfo {
            is_adhoc: parsed.is_adhoc,
            cdhash: parsed.cdhash,
            team_id: parsed.team_id,
            bundle_id,
            bundle_path,
        }
    });

    // Duplicate-bundle Spotlight scan (`mdfind`) can take 2-3s cold, so never block the
    // synchronous `inspect_macos_signing_info()` hot path. Return the cached list
    // immediately and refresh asynchronously in a detached background thread (60s TTL).
    type DupCacheState = (Option<Instant>, Vec<String>, bool);
    const DUP_CACHE_TTL: Duration = Duration::from_secs(60);
    static DUP_CACHE: OnceLock<Mutex<DupCacheState>> = OnceLock::new();
    let cell = DUP_CACHE.get_or_init(|| Mutex::new((None, Vec::new(), false)));
    let (duplicate_bundles, should_spawn) = {
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        let stale = guard
            .0
            .is_none_or(|last_fetched| last_fetched.elapsed() >= DUP_CACHE_TTL);
        let spawn = stale && !guard.2 && is_valid_bundle_id(&base.bundle_id);
        if spawn {
            guard.2 = true;
        }
        (guard.1.clone(), spawn)
    };

    if should_spawn {
        let bundle_id = base.bundle_id.clone();
        let bundle_path = base.bundle_path.clone();
        let spawn_res = std::thread::Builder::new()
            .name("tcc-dup-scan".into())
            .spawn(move || {
                struct InFlightReset<'a>(&'a Mutex<DupCacheState>);
                impl Drop for InFlightReset<'_> {
                    fn drop(&mut self) {
                        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
                        guard.2 = false;
                    }
                }
                let _reset = InFlightReset(cell);

                let query = format!("kMDItemCFBundleIdentifier == '{bundle_id}'");
                let mut cmd = std::process::Command::new("/usr/bin/mdfind");
                no_console(&mut cmd);
                cmd.arg(&query);
                let maybe_found = run_command_with_timeout(&mut cmd, Duration::from_secs(5))
                    .filter(|out| out.status.success())
                    .map(|out| {
                        String::from_utf8_lossy(&out.stdout)
                            .lines()
                            .map(str::to_string)
                            .collect::<Vec<_>>()
                    });

                let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
                guard.0 = Some(Instant::now());
                if let Some(found) = maybe_found {
                    guard.1 = filter_duplicate_bundles(&found, bundle_path.as_deref());
                }
                guard.2 = false;
            });
        if spawn_res.is_err() {
            let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
            guard.2 = false;
        }
    }

    MacosSigningInfo {
        is_adhoc: base.is_adhoc,
        cdhash: base.cdhash.clone(),
        team_id: base.team_id.clone(),
        bundle_id: base.bundle_id.clone(),
        bundle_path: base.bundle_path.clone(),
        duplicate_bundles,
    }
}

#[cfg(not(target_os = "macos"))]
pub fn inspect_macos_signing_info() -> MacosSigningInfo {
    MacosSigningInfo {
        is_adhoc: false,
        cdhash: None,
        team_id: None,
        bundle_id: DEFAULT_MACOS_BUNDLE_ID.to_string(),
        bundle_path: None,
        duplicate_bundles: Vec::new(),
    }
}

/// Reset a macOS TCC permission entry for the PraisonAI bundle via
/// `/usr/bin/tccutil reset <Service> <bundle_id>` (no `sudo` required) and
/// invalidate any cached permission probe result.
#[cfg(target_os = "macos")]
pub fn reset_macos_permission(kind: &str) -> Result<String, String> {
    use std::time::Duration;

    let service = tcc_service_for_kind(kind)?;
    let info = inspect_macos_signing_info();
    let bundle_id = if is_valid_bundle_id(&info.bundle_id) {
        info.bundle_id
    } else {
        DEFAULT_MACOS_BUNDLE_ID.to_string()
    };

    let mut cmd = std::process::Command::new("/usr/bin/tccutil");
    no_console(&mut cmd);
    cmd.args(["reset", service, &bundle_id]);

    let output = run_command_with_timeout(&mut cmd, Duration::from_secs(5))
        .ok_or_else(|| format!("tccutil reset {service} {bundle_id} timed out or failed to launch"))?;

    if output.status.success() {
        invalidate_permission_probe_cache();
        Ok(service.to_string())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            format!("exit status {}", output.status)
        };
        Err(format!("tccutil reset {service} {bundle_id} failed: {detail}"))
    }
}

#[cfg(not(target_os = "macos"))]
pub fn reset_macos_permission(kind: &str) -> Result<String, String> {
    let _service = tcc_service_for_kind(kind)?;
    Err("tccutil reset is only supported on macOS".to_string())
}

#[cfg(target_os = "macos")]
fn ensure_avfoundation_loaded() -> bool {
    use std::sync::OnceLock;
    static LOADED: OnceLock<bool> = OnceLock::new();
    *LOADED.get_or_init(|| {
        let path = c"/System/Library/Frameworks/AVFoundation.framework/AVFoundation";
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_GLOBAL) };
        !handle.is_null()
    })
}

/// Inspect macOS Microphone TCC permission via `[AVCaptureDevice authorizationStatusForMediaType:@"soun"]`.
#[cfg(target_os = "macos")]
pub fn check_microphone_permission() -> MicrophonePermissionState {
    if !ensure_avfoundation_loaded() {
        return MicrophonePermissionState::Unavailable;
    }
    let Some(cls) = objc2::runtime::AnyClass::get(c"AVCaptureDevice") else {
        return MicrophonePermissionState::Unavailable;
    };
    let media_type = objc2_foundation::NSString::from_str("soun");
    let raw_status: isize =
        unsafe { objc2::msg_send![cls, authorizationStatusForMediaType: &*media_type] };
    classify_av_authorization_status(raw_status)
}

#[cfg(windows)]
pub fn check_microphone_permission() -> MicrophonePermissionState {
    classify_windows_mic_consent(
        windows_microphone_consent().as_deref(),
        microphone_device_present(),
    )
}

#[cfg(all(not(target_os = "macos"), not(windows)))]
pub fn check_microphone_permission() -> MicrophonePermissionState {
    if microphone_device_present() {
        MicrophonePermissionState::Granted
    } else {
        MicrophonePermissionState::Unavailable
    }
}

/// Request macOS Microphone TCC permission via `[AVCaptureDevice requestAccessForMediaType:@"soun" completionHandler:]`.
///
/// If authorization is already determined (`Granted`, `Denied`, `Restricted`, or `Unavailable`),
/// returns the current state immediately without prompting or blocking. If `NotDetermined`,
/// triggers the asynchronous macOS permission prompt cleanly without blocking indefinitely.
#[cfg(target_os = "macos")]
pub fn request_microphone_permission() -> MicrophonePermissionState {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    let current = check_microphone_permission();
    if current != MicrophonePermissionState::NotDetermined {
        return current;
    }

    let Some(cls) = objc2::runtime::AnyClass::get(c"AVCaptureDevice") else {
        return MicrophonePermissionState::Unavailable;
    };

    #[repr(C)]
    struct BlockDescriptor {
        reserved: libc::c_ulong,
        size: libc::c_ulong,
    }

    #[repr(C)]
    struct GlobalBlock {
        isa: *const c_void,
        flags: libc::c_int,
        reserved: libc::c_int,
        invoke: unsafe extern "C" fn(*mut GlobalBlock, objc2::runtime::Bool),
        descriptor: *const BlockDescriptor,
    }

    // Safety: GlobalBlock is immutable once initialized and lives for `'static`.
    struct SyncBlockPtr(*const GlobalBlock);
    unsafe impl Send for SyncBlockPtr {}
    unsafe impl Sync for SyncBlockPtr {}

    unsafe extern "C" fn mic_request_noop_invoke(
        _block: *mut GlobalBlock,
        _granted: objc2::runtime::Bool,
    ) {
    }

    static DESCRIPTOR: BlockDescriptor = BlockDescriptor {
        reserved: 0,
        size: std::mem::size_of::<GlobalBlock>() as libc::c_ulong,
    };

    static COMPLETION_BLOCK: OnceLock<Option<SyncBlockPtr>> = OnceLock::new();
    let block_ptr = COMPLETION_BLOCK.get_or_init(|| {
        let isa = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"_NSConcreteGlobalBlock".as_ptr()) };
        if isa.is_null() {
            return None;
        }
        // BLOCK_IS_GLOBAL = (1 << 28)
        let block = Box::new(GlobalBlock {
            isa,
            flags: 1 << 28,
            reserved: 0,
            invoke: mic_request_noop_invoke,
            descriptor: std::ptr::addr_of!(DESCRIPTOR),
        });
        Some(SyncBlockPtr(Box::into_raw(block) as *const GlobalBlock))
    });

    if let Some(SyncBlockPtr(ptr)) = block_ptr {
        let media_type = objc2_foundation::NSString::from_str("soun");
        unsafe {
            let _: () = objc2::msg_send![
                cls,
                requestAccessForMediaType: &*media_type,
                completionHandler: *ptr as *const c_void
            ];
        }
    }

    check_microphone_permission()
}

#[cfg(windows)]
pub fn request_microphone_permission() -> MicrophonePermissionState {
    let current = check_microphone_permission();
    if matches!(
        current,
        MicrophonePermissionState::Granted | MicrophonePermissionState::Unavailable
    ) {
        return current;
    }
    // Re-enumerate devices so WASAPI can surface a Windows consent prompt.
    // Settings is the durable fallback if the prompt cannot run.
    let _ = crate::audio::list_audio_devices();
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", "ms-settings:privacy-microphone"])
        .spawn();
    check_microphone_permission()
}

#[cfg(all(not(target_os = "macos"), not(windows)))]
pub fn request_microphone_permission() -> MicrophonePermissionState {
    check_microphone_permission()
}

/// Cache-bypassing live probe for macOS Screen Recording access.
///
/// Inspects normal (layer `0`), non-system, non-self on-screen window dictionaries via
/// `CGWindowListCopyWindowInfo` and checks whether WindowServer exposes `kCGWindowName`
/// for any qualifying third-party app window (WindowServer strips foreign app window titles
/// when Screen Recording consent is revoked or absent, while still exposing titles for
/// system owners like `Window Server` and `Dock` at non-zero layers).
#[cfg(target_os = "macos")]
fn probe_skylight_screen_capture_live() -> bool {
    use objc2_core_graphics::{
        kCGNullWindowID, kCGWindowLayer, kCGWindowName, kCGWindowOwnerName, kCGWindowOwnerPID,
        CGWindowListCopyWindowInfo, CGWindowListOption,
    };
    use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString};

    let Some(cf_list) = CGWindowListCopyWindowInfo(
        CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements,
        kCGNullWindowID,
    ) else {
        return false;
    };

    let self_pid = std::process::id() as i64;
    // Safety: `CFArray` is toll-free bridged to `NSArray`.
    let ns_list: &NSArray = unsafe { &*(std::ptr::from_ref(&*cf_list).cast::<NSArray>()) };
    let pid_key: &NSString = unsafe { &*(kCGWindowOwnerPID as *const _ as *const NSString) };
    let layer_key: &NSString = unsafe { &*(kCGWindowLayer as *const _ as *const NSString) };
    let owner_key: &NSString = unsafe { &*(kCGWindowOwnerName as *const _ as *const NSString) };
    let name_key: &NSString = unsafe { &*(kCGWindowName as *const _ as *const NSString) };

    let mut saw_foreign_window = false;
    let count = ns_list.count();
    for idx in 0..count {
        let obj = ns_list.objectAtIndex(idx);
        let Some(dict) = obj.downcast_ref::<NSDictionary>() else {
            continue;
        };
        let owner_pid = dict
            .objectForKey(pid_key)
            .and_then(|v| v.downcast::<NSNumber>().ok())
            .map(|n| n.longLongValue());
        let layer = dict
            .objectForKey(layer_key)
            .and_then(|v| v.downcast::<NSNumber>().ok())
            .map(|n| n.longLongValue());
        let owner_name = dict
            .objectForKey(owner_key)
            .and_then(|v| v.downcast::<NSString>().ok())
            .map(|s| s.to_string());

        if !is_candidate_third_party_window(owner_pid, self_pid, layer, owner_name.as_deref()) {
            continue;
        }
        saw_foreign_window = true;

        let window_name = dict
            .objectForKey(name_key)
            .and_then(|v| v.downcast::<NSString>().ok())
            .map(|s| s.to_string());

        if is_qualifying_third_party_window(
            owner_pid,
            self_pid,
            layer,
            owner_name.as_deref(),
            window_name.as_deref(),
        ) {
            return true;
        }
    }

    // If no other normal third-party windows exist on screen (e.g. headless CI session),
    // fall back to the preflight flag rather than reporting a false revocation.
    if !saw_foreign_window {
        return objc2_core_graphics::CGPreflightScreenCaptureAccess();
    }
    false
}

/// Query the live macOS OS version via `NSProcessInfo.operatingSystemVersion`.
#[cfg(target_os = "macos")]
pub fn current_macos_version() -> (u32, u32) {
    let ver = objc2_foundation::NSProcessInfo::processInfo().operatingSystemVersion();
    (
        ver.majorVersion.max(0) as u32,
        ver.minorVersion.max(0) as u32,
    )
}

#[cfg(not(target_os = "macos"))]
pub fn current_macos_version() -> (u32, u32) {
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skylight_tcc_4_state_matrix() {
        assert_eq!(
            classify_skylight_tcc_state(true, true),
            PermissionState::Granted
        );
        assert_eq!(
            classify_skylight_tcc_state(false, false),
            PermissionState::Denied
        );
        assert_eq!(
            classify_skylight_tcc_state(false, true),
            PermissionState::GrantedNeedsRestart
        );
        assert_eq!(
            classify_skylight_tcc_state(true, false),
            PermissionState::RevokedButCached
        );
    }

    #[test]
    fn process_tap_version_gate_requires_14_4_or_newer() {
        assert!(!macos_process_tap_supported(13, 6));
        assert!(!macos_process_tap_supported(14, 0));
        assert!(!macos_process_tap_supported(14, 3));
        assert!(macos_process_tap_supported(14, 4));
        assert!(macos_process_tap_supported(14, 7));
        assert!(macos_process_tap_supported(15, 0));
        assert!(macos_process_tap_supported(26, 0));
    }

    #[test]
    fn parses_macos_version_strings() {
        assert_eq!(parse_macos_product_version("14.4.1"), Some((14, 4)));
        assert_eq!(parse_macos_product_version("15.0"), Some((15, 0)));
        assert_eq!(parse_macos_product_version("26"), Some((26, 0)));
        assert_eq!(parse_macos_product_version("invalid"), None);
    }

    #[test]
    fn classifies_av_authorization_status_and_probes_mic_permission_safely() {
        assert_eq!(
            classify_av_authorization_status(0),
            MicrophonePermissionState::NotDetermined
        );
        assert_eq!(
            classify_av_authorization_status(1),
            MicrophonePermissionState::Restricted
        );
        assert_eq!(
            classify_av_authorization_status(2),
            MicrophonePermissionState::Denied
        );
        assert_eq!(
            classify_av_authorization_status(3),
            MicrophonePermissionState::Granted
        );
        assert_eq!(
            classify_av_authorization_status(99),
            MicrophonePermissionState::Unavailable
        );

        let state = check_microphone_permission();
        let serialized = serde_json::to_string(&state).expect("serialize MicrophonePermissionState");
        assert!(matches!(
            serialized.as_str(),
            "\"granted\"" | "\"denied\"" | "\"not_determined\"" | "\"restricted\"" | "\"unavailable\""
        ));
    }

    #[test]
    fn classifies_windows_microphone_consent_without_using_unavailable_as_a_stub() {
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), true),
            MicrophonePermissionState::Granted
        );
        assert_eq!(
            classify_windows_mic_consent(Some("Deny"), true),
            MicrophonePermissionState::Denied
        );
        assert_eq!(
            classify_windows_mic_consent(Some("Prompt"), true),
            MicrophonePermissionState::NotDetermined
        );
        assert_eq!(
            classify_windows_mic_consent(None, true),
            MicrophonePermissionState::NotDetermined
        );
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), false),
            MicrophonePermissionState::Unavailable
        );
    }

    #[test]
    fn live_window_probe_rejects_system_windows_nonzero_layers_and_self_pid() {
        let my_pid = 4242;

        // Window Server system windows (Cursor, StatusIndicator, Menubar) must NEVER trigger true.
        assert!(!is_qualifying_third_party_window(
            Some(120),
            my_pid,
            Some(2_147_483_630),
            Some("Window Server"),
            Some("Cursor"),
        ));
        assert!(!is_qualifying_third_party_window(
            Some(120),
            my_pid,
            Some(24),
            Some("Window Server"),
            Some("Menubar"),
        ));
        assert!(!is_qualifying_third_party_window(
            Some(120),
            my_pid,
            Some(0),
            Some("Window Server"),
            Some("StatusIndicator"),
        ));
        assert!(!is_qualifying_third_party_window(
            Some(200),
            my_pid,
            Some(20),
            Some("Dock"),
            Some("Dock"),
        ));
        assert!(!is_qualifying_third_party_window(
            Some(200),
            my_pid,
            Some(0),
            Some("Dock"),
            Some("Dock"),
        ));
        for owner in EXCLUDED_SYSTEM_WINDOW_OWNERS {
            assert!(
                !is_qualifying_third_party_window(
                    Some(300),
                    my_pid,
                    Some(0),
                    Some(owner),
                    Some("Title"),
                ),
                "excluded system owner {owner} must return false"
            );
        }

        // Own PID must never qualify.
        assert!(!is_qualifying_third_party_window(
            Some(my_pid),
            my_pid,
            Some(0),
            Some("PraisonAI"),
            Some("Main Window"),
        ));

        // Non-zero layer of a third-party app (e.g. menu bar extra or overlay) must not qualify.
        assert!(!is_qualifying_third_party_window(
            Some(500),
            my_pid,
            Some(25),
            Some("Safari"),
            Some("Status"),
        ));

        // Normal layer-0 third-party app with stripped/empty name is a candidate, not qualifying.
        assert!(is_candidate_third_party_window(
            Some(500),
            my_pid,
            Some(0),
            Some("Safari"),
        ));
        assert!(!is_qualifying_third_party_window(
            Some(500),
            my_pid,
            Some(0),
            Some("Safari"),
            None,
        ));
        assert!(!is_qualifying_third_party_window(
            Some(500),
            my_pid,
            Some(0),
            Some("Safari"),
            Some("   "),
        ));

        // Normal layer-0 third-party app WITH a real title qualifies!
        assert!(is_qualifying_third_party_window(
            Some(500),
            my_pid,
            Some(0),
            Some("Safari"),
            Some("PraisonAI Documentation"),
        ));
        assert!(is_qualifying_third_party_window(
            Some(501),
            my_pid,
            Some(0),
            Some("Finder"),
            Some("Applications"),
        ));
    }

    #[test]
    fn parses_adhoc_and_developer_id_codesign_output() {
        let adhoc_stderr = "\
Executable=/Applications/PraisonAI.app/Contents/MacOS/praisonai-desktop
Identifier=ai.praison.desktop
Format=app bundle with Mach-O thin (arm64)
CodeDirectory v=20400 size=1234 flags=0x2(adhoc) hashes=30+7 location=embedded
CDHash=723bd06d1d40694c6cc5194f2b1ff3e8b6b4b437
Signature=adhoc
TeamIdentifier=not set
";
        let parsed = parse_codesign_output(adhoc_stderr);
        assert!(parsed.is_adhoc);
        assert_eq!(
            parsed.cdhash.as_deref(),
            Some("723bd06d1d40694c6cc5194f2b1ff3e8b6b4b437")
        );
        assert_eq!(parsed.team_id, None);
        assert_eq!(parsed.identifier.as_deref(), Some("ai.praison.desktop"));

        let dev_id_stderr = "\
Executable=/Applications/PraisonAI.app/Contents/MacOS/praisonai-desktop
Identifier=ai.praison.desktop
Format=app bundle with Mach-O universal (x86_64 arm64)
CodeDirectory v=20500 size=2048 flags=0x10000(runtime) hashes=50+7 location=embedded
CDHash=abcdef0123456789abcdef0123456789abcdef01
Signature size=9024
Authority=Developer ID Application: PraisonAI Inc. (ABCDE12345)
TeamIdentifier=ABCDE12345
";
        let parsed_dev = parse_codesign_output(dev_id_stderr);
        assert!(!parsed_dev.is_adhoc);
        assert_eq!(
            parsed_dev.cdhash.as_deref(),
            Some("abcdef0123456789abcdef0123456789abcdef01")
        );
        assert_eq!(parsed_dev.team_id.as_deref(), Some("ABCDE12345"));
        assert_eq!(parsed_dev.identifier.as_deref(), Some("ai.praison.desktop"));
    }

    #[test]
    fn maps_tcc_services_and_validates_bundle_ids() {
        assert_eq!(tcc_service_for_kind("screen_recording"), Ok("ScreenCapture"));
        assert_eq!(tcc_service_for_kind("ScreenCapture"), Ok("ScreenCapture"));
        assert_eq!(tcc_service_for_kind("accessibility"), Ok("Accessibility"));
        assert_eq!(tcc_service_for_kind("microphone"), Ok("Microphone"));
        assert_eq!(tcc_service_for_kind("all"), Ok("All"));
        assert!(tcc_service_for_kind("camera").is_err());
        assert!(tcc_service_for_kind("").is_err());

        assert!(is_valid_bundle_id("ai.praison.desktop"));
        assert!(is_valid_bundle_id("com.example.my-app_1"));
        assert!(!is_valid_bundle_id(""));
        assert!(!is_valid_bundle_id("-rf"));
        assert!(!is_valid_bundle_id("--all"));
        assert!(!is_valid_bundle_id("ai.praison.desktop; rm -rf /"));
        assert!(!is_valid_bundle_id("ai.praison.desktop' OR '1'='1"));
    }

    #[test]
    fn finds_app_bundle_path_and_filters_duplicate_bundles() {
        let exe = std::path::Path::new("/Applications/PraisonAI.app/Contents/MacOS/praisonai-desktop");
        assert_eq!(
            find_app_bundle_path(exe).as_deref(),
            Some("/Applications/PraisonAI.app")
        );
        let dev_exe = std::path::Path::new("/Users/dev/target/debug/praisonai-desktop");
        assert_eq!(find_app_bundle_path(dev_exe), None);

        let single = vec!["/Applications/PraisonAI.app".to_string()];
        assert!(filter_duplicate_bundles(&single, Some("/Applications/PraisonAI.app")).is_empty());
        assert!(filter_duplicate_bundles(&single, None).is_empty());

        let dupes = vec![
            "/Applications/PraisonAI.app".to_string(),
            "/Users/me/Downloads/PraisonAI.app".to_string(),
            "/Users/me/Downloads/not-a-bundle.txt".to_string(),
        ];
        assert_eq!(
            filter_duplicate_bundles(&dupes, Some("/Applications/PraisonAI.app")),
            vec!["/Users/me/Downloads/PraisonAI.app".to_string()]
        );
        assert_eq!(
            filter_duplicate_bundles(&dupes, None),
            vec![
                "/Applications/PraisonAI.app".to_string(),
                "/Users/me/Downloads/PraisonAI.app".to_string(),
            ]
        );
    }

    #[test]
    fn subprocess_probe_guards_and_json_parser_work() {
        assert_eq!(
            parse_probe_permissions_json(r#"{"screen_recording":true,"accessibility":false}"#),
            Some(true)
        );
        assert_eq!(
            parse_probe_permissions_json(r#"{"screen_recording":false,"accessibility":true}"#),
            Some(false)
        );
        assert_eq!(parse_probe_permissions_json("not json"), None);

        let desktop_exe = std::path::Path::new("/Applications/PraisonAI.app/Contents/MacOS/praisonai-desktop");
        let test_exe = std::path::Path::new("/target/debug/deps/praisonai_computer_core-123456");
        assert!(should_run_subprocess_probe(false, false, Some(desktop_exe)));
        assert!(!should_run_subprocess_probe(true, false, Some(desktop_exe)));
        assert!(!should_run_subprocess_probe(false, true, Some(desktop_exe)));
        assert!(!should_run_subprocess_probe(false, false, Some(test_exe)));
        assert!(!should_run_subprocess_probe(false, false, None));

        // Fast JSON probe returns valid JSON with both boolean fields.
        let fast_json = probe_permissions_fast_json();
        let parsed: serde_json::Value =
            serde_json::from_str(&fast_json).expect("probe_permissions_fast_json must emit JSON");
        assert!(parsed.get("screen_recording").and_then(|v| v.as_bool()).is_some());
        assert!(parsed.get("accessibility").and_then(|v| v.as_bool()).is_some());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn run_command_with_timeout_drains_large_pipes_without_deadlocking_and_kills_on_timeout() {
        use std::time::{Duration, Instant};

        // Emit 128 KiB (> macOS 16/64 KiB pipe buffer) to stdout AND stderr concurrently.
        let mut big = std::process::Command::new("/bin/sh");
        big.args([
            "-c",
            "head -c 131072 /dev/zero | tr '\\0' 'A'; head -c 131072 /dev/zero | tr '\\0' 'B' >&2",
        ]);
        let out = run_command_with_timeout(&mut big, Duration::from_secs(5))
            .expect("large-output child must not deadlock on pipe buffer");
        assert!(out.status.success());
        assert_eq!(out.stdout.len(), 131_072);
        assert_eq!(out.stderr.len(), 131_072);

        // Slow child exceeds timeout -> killed cleanly well before its full sleep.
        let mut slow = std::process::Command::new("/bin/sleep");
        slow.arg("5");
        let t0 = Instant::now();
        let timed_out = run_command_with_timeout(&mut slow, Duration::from_millis(80));
        assert!(timed_out.is_none());
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "timeout kill took too long: {:?}",
            t0.elapsed()
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inspect_macos_signing_info_does_not_block_on_mdfind() {
        use std::time::{Duration, Instant};

        // Warm static codesign once, then verify subsequent hot-path calls return immediately
        // without blocking on Spotlight `mdfind`.
        let _ = inspect_macos_signing_info();
        let t0 = Instant::now();
        let info = inspect_macos_signing_info();
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "inspect_macos_signing_info blocked for {:?}",
            t0.elapsed()
        );
        assert!(!info.bundle_id.is_empty());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn probe_cache_skips_writing_stale_result_after_invalidation() {
        invalidate_permission_probe_cache();
        assert_eq!(probe_cache::get(), None);

        // Capture generation before an in-flight probe starts.
        let gen_before = probe_cache::generation();

        // Concurrent invalidation bumps generation and clears the cache.
        invalidate_permission_probe_cache();
        assert!(probe_cache::generation() > gen_before);

        // The stale probe finishing with `gen_before` MUST NOT repopulate the cache.
        assert!(!probe_cache::set_if_generation(gen_before, true));
        assert_eq!(probe_cache::get(), None);

        // A fresh probe starting after invalidation caches normally.
        let gen_after = probe_cache::generation();
        assert!(probe_cache::set_if_generation(gen_after, true));
        assert_eq!(probe_cache::get(), Some(true));

        invalidate_permission_probe_cache();
        assert_eq!(probe_cache::get(), None);
    }
}
