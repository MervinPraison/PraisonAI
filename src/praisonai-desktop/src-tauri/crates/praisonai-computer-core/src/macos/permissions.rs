//! macOS 4-state SkyLight TCC Screen Recording detector, Accessibility check,
//! and macOS 14.4+ Core Audio Process Tap version gate.
//!
//! macOS caches `CGPreflightScreenCaptureAccess()` per process lifetime:
//! - Toggling Screen Recording **ON** while the app is running leaves preflight `false`
//!   until relaunch (`GrantedNeedsRestart`), even if a cache-bypassing probe succeeds.
//! - Revoking or expiring Screen Recording while running leaves preflight `true`
//!   until relaunch (`RevokedButCached`), while a cache-bypassing probe fails.

use crate::driver::PermissionState;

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

/// Inspect Screen Recording permission using the 4-state SkyLight TCC detector.
#[cfg(target_os = "macos")]
pub fn check_screen_capture_permission() -> PermissionState {
    let cached = objc2_core_graphics::CGPreflightScreenCaptureAccess();
    let live = probe_skylight_screen_capture_live();
    classify_skylight_tcc_state(cached, live)
}

#[cfg(not(target_os = "macos"))]
pub fn check_screen_capture_permission() -> PermissionState {
    PermissionState::Unknown
}

/// Trigger the OS Screen Recording permission prompt (returns preflight result).
#[cfg(target_os = "macos")]
pub fn request_screen_capture_permission() -> bool {
    objc2_core_graphics::CGRequestScreenCaptureAccess()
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
        fn AXIsProcessTrusted() -> bool;
    }
    if unsafe { AXIsProcessTrusted() } {
        PermissionState::Granted
    } else {
        PermissionState::Denied
    }
}

#[cfg(not(target_os = "macos"))]
pub fn check_accessibility_permission() -> PermissionState {
    PermissionState::Unknown
}

/// Cache-bypassing live probe for macOS Screen Recording access.
///
/// Inspects on-screen window dictionaries via `CGWindowListCopyWindowInfo` and checks
/// whether WindowServer exposes `kCGWindowName` for any non-self window (WindowServer
/// strips foreign window titles when Screen Recording consent is revoked or absent).
#[cfg(target_os = "macos")]
fn probe_skylight_screen_capture_live() -> bool {
    use objc2_core_graphics::{
        kCGNullWindowID, kCGWindowName, kCGWindowOwnerPID, CGWindowListCopyWindowInfo,
        CGWindowListOption,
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
        if owner_pid == Some(self_pid) {
            continue;
        }
        saw_foreign_window = true;
        if let Some(name_obj) = dict.objectForKey(name_key) {
            if let Ok(name) = name_obj.downcast::<NSString>() {
                if !name.is_empty() {
                    return true;
                }
            }
        }
    }

    // If no other windows exist on screen (e.g. headless CI session), fall back to
    // the preflight flag rather than reporting a false revocation.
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
}
