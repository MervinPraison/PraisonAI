//! Windows microphone privacy consent and capture-device checks.
//!
//! Windows gates Win32 (non-packaged) desktop apps behind a strict AND-gate of
//! CapabilityAccessManager registry keys plus optional AppPrivacy Group Policy:
//! - `HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone` (`Value`)
//! - `HKCU\SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone` (`Value`)
//! - `HKCU\SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone\NonPackaged` (`Value`)
//! - `HKLM\SOFTWARE\Policies\Microsoft\Windows\AppPrivacy` (`LetAppsAccessMicrophone` DWORD: `1` = Force Allow, `2` = Force Deny)
//!
//! Capture-device presence uses WinMM `waveInGetNumDevs()` rather than `cpal` / WASAPI so
//! permission checks never initialize a thread-affine COM STA enumerator.

#[cfg(any(windows, test))]
use crate::macos::permissions::MicrophonePermissionState;

/// Classify Windows microphone access from the three CapabilityAccessManager registry keys
/// (`HKLM`, `HKCU`, `HKCU\...\NonPackaged`) and hardware capture-device presence.
#[cfg(test)]
fn classify_windows_mic_consent(
    hklm: Option<&str>,
    hkcu: Option<&str>,
    nonpackaged: Option<&str>,
    device_present: bool,
) -> MicrophonePermissionState {
    classify_windows_mic_consent_with_policy(hklm, hkcu, nonpackaged, None, device_present)
}

/// Classify Windows microphone access including the optional Group Policy
/// `HKLM\SOFTWARE\Policies\Microsoft\Windows\AppPrivacy\LetAppsAccessMicrophone` DWORD
/// (`1` = Force Allow, `2` = Force Deny).
#[cfg(any(windows, test))]
pub(crate) fn classify_windows_mic_consent_with_policy(
    hklm: Option<&str>,
    hkcu: Option<&str>,
    nonpackaged: Option<&str>,
    policy_let_apps_access_microphone: Option<u32>,
    device_present: bool,
) -> MicrophonePermissionState {
    if !device_present {
        return MicrophonePermissionState::Unavailable;
    }
    if policy_let_apps_access_microphone == Some(2) {
        return MicrophonePermissionState::Denied;
    }
    if policy_let_apps_access_microphone == Some(1) {
        return MicrophonePermissionState::Granted;
    }

    let values = [hklm, hkcu, nonpackaged];
    if values
        .iter()
        .flatten()
        .any(|v| v.trim().eq_ignore_ascii_case("Deny"))
    {
        return MicrophonePermissionState::Denied;
    }
    if values
        .iter()
        .flatten()
        .any(|v| v.trim().eq_ignore_ascii_case("Prompt"))
    {
        return MicrophonePermissionState::NotDetermined;
    }
    MicrophonePermissionState::Granted
}

/// Return `true` if opening Windows Microphone Privacy Settings can help the user grant access.
///
/// Returns `false` when access is already `Granted`, no hardware is `Unavailable`, or
/// Group Policy forces Deny (`LetAppsAccessMicrophone == 2`) where Settings toggles are locked.
#[cfg(any(windows, test))]
pub(crate) fn should_open_windows_mic_settings(
    state: MicrophonePermissionState,
    policy_let_apps_access_microphone: Option<u32>,
) -> bool {
    !matches!(
        state,
        MicrophonePermissionState::Granted | MicrophonePermissionState::Unavailable
    ) && policy_let_apps_access_microphone != Some(2)
}

#[cfg(windows)]
const MIC_CONSENT_SUBKEY: &str =
    r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone";

#[cfg(windows)]
const MIC_NONPACKAGED_SUBKEY: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone\NonPackaged";

#[cfg(windows)]
const APP_PRIVACY_POLICY_SUBKEY: &str = r"SOFTWARE\Policies\Microsoft\Windows\AppPrivacy";

#[cfg(windows)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn read_windows_reg_sz(
    root: windows_sys::Win32::System::Registry::HKEY,
    subkey: &str,
    value_name: &str,
) -> Option<String> {
    use windows_sys::Win32::System::Registry::{RegGetValueW, RRF_RT_REG_SZ};

    let subkey_w = wide(subkey);
    let value_w = wide(value_name);
    let mut buf = [0u16; 64];
    let mut buf_bytes = (buf.len() * std::mem::size_of::<u16>()) as u32;
    let status = unsafe {
        RegGetValueW(
            root,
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
    let chars = (buf_bytes as usize / std::mem::size_of::<u16>()).saturating_sub(1);
    Some(String::from_utf16_lossy(&buf[..chars.min(buf.len())]))
}

#[cfg(windows)]
fn read_windows_reg_dword(
    root: windows_sys::Win32::System::Registry::HKEY,
    subkey: &str,
    value_name: &str,
) -> Option<u32> {
    use windows_sys::Win32::System::Registry::{RegGetValueW, RRF_RT_REG_DWORD};

    let subkey_w = wide(subkey);
    let value_w = wide(value_name);
    let mut value: u32 = 0;
    let mut buf_bytes = std::mem::size_of::<u32>() as u32;
    let status = unsafe {
        RegGetValueW(
            root,
            subkey_w.as_ptr(),
            value_w.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            std::ptr::from_mut(&mut value).cast(),
            &mut buf_bytes,
        )
    };
    if status != 0 || buf_bytes != std::mem::size_of::<u32>() as u32 {
        return None;
    }
    Some(value)
}

#[cfg(windows)]
fn windows_microphone_device_present() -> bool {
    // WinMM `waveInGetNumDevs()` requires no COM initialization and avoids cpal's
    // thread-affine STA enumerator crash (`0xc0000005`).
    unsafe { windows_sys::Win32::Media::Audio::waveInGetNumDevs() > 0 }
}

#[cfg(windows)]
fn inspect_windows_microphone_permission() -> (MicrophonePermissionState, Option<u32>) {
    use windows_sys::Win32::System::Registry::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE};

    let device_present = windows_microphone_device_present();
    if !device_present {
        return (MicrophonePermissionState::Unavailable, None);
    }
    let hklm = read_windows_reg_sz(HKEY_LOCAL_MACHINE, MIC_CONSENT_SUBKEY, "Value");
    let hkcu = read_windows_reg_sz(HKEY_CURRENT_USER, MIC_CONSENT_SUBKEY, "Value");
    let nonpackaged = read_windows_reg_sz(HKEY_CURRENT_USER, MIC_NONPACKAGED_SUBKEY, "Value");
    let policy = read_windows_reg_dword(
        HKEY_LOCAL_MACHINE,
        APP_PRIVACY_POLICY_SUBKEY,
        "LetAppsAccessMicrophone",
    );
    let state = classify_windows_mic_consent_with_policy(
        hklm.as_deref(),
        hkcu.as_deref(),
        nonpackaged.as_deref(),
        policy,
        device_present,
    );
    (state, policy)
}

/// Inspect live Windows microphone permission and capture-device availability.
#[cfg(windows)]
pub(crate) fn check_windows_microphone_permission() -> MicrophonePermissionState {
    inspect_windows_microphone_permission().0
}

/// Request Windows microphone permission by opening Windows Microphone Privacy Settings
/// when a capture device is present, consent is not already granted, and Group Policy
/// does not force Deny.
#[cfg(windows)]
pub(crate) fn request_windows_microphone_permission() -> MicrophonePermissionState {
    let (current, policy) = inspect_windows_microphone_permission();
    if !should_open_windows_mic_settings(current, policy) {
        return current;
    }
    let mut cmd = std::process::Command::new("explorer.exe");
    crate::macos::permissions::no_console(&mut cmd);
    if let Err(err) = cmd.arg("ms-settings:privacy-microphone").spawn() {
        eprintln!(
            "praisonai-computer-core: failed to launch Windows Microphone privacy settings: {err}"
        );
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_mic_consent_and_gate_blocks_when_any_level_denies() {
        // Device-wide HKLM Deny overrides HKCU Allow and NonPackaged Allow.
        assert_eq!(
            classify_windows_mic_consent(Some("Deny"), Some("Allow"), Some("Allow"), true),
            MicrophonePermissionState::Denied
        );
        // User-wide HKCU Deny overrides HKLM Allow and NonPackaged Allow.
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), Some("Deny"), Some("Allow"), true),
            MicrophonePermissionState::Denied
        );
        // Desktop-app NonPackaged Deny overrides HKLM Allow and HKCU Allow.
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), Some("Allow"), Some("Deny"), true),
            MicrophonePermissionState::Denied
        );
        // Deny takes precedence over Prompt.
        assert_eq!(
            classify_windows_mic_consent(Some("Deny"), Some("Prompt"), None, true),
            MicrophonePermissionState::Denied
        );
        // Group Policy Force Deny (2) overrides Allow at all consent levels.
        assert_eq!(
            classify_windows_mic_consent_with_policy(
                Some("Allow"),
                Some("Allow"),
                Some("Allow"),
                Some(2),
                true,
            ),
            MicrophonePermissionState::Denied
        );
        // Group Policy Force Allow (1) overrides user-level Deny when hardware is present.
        assert_eq!(
            classify_windows_mic_consent_with_policy(
                Some("Deny"),
                Some("Deny"),
                Some("Deny"),
                Some(1),
                true,
            ),
            MicrophonePermissionState::Granted
        );
    }

    #[test]
    fn windows_mic_consent_handles_allow_absent_prompt_and_missing_device() {
        // All Allow -> Granted.
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), Some("Allow"), Some("Allow"), true),
            MicrophonePermissionState::Granted
        );
        // All keys absent on a fresh/minimal Windows install with hardware present -> Granted.
        assert_eq!(
            classify_windows_mic_consent(None, None, None, true),
            MicrophonePermissionState::Granted
        );
        // Policy User-in-control (0) or Force-Allow (1) with Allow -> Granted.
        assert_eq!(
            classify_windows_mic_consent_with_policy(
                Some("Allow"),
                Some("Allow"),
                Some("Allow"),
                Some(0),
                true,
            ),
            MicrophonePermissionState::Granted
        );
        assert_eq!(
            classify_windows_mic_consent_with_policy(None, None, None, Some(1), true),
            MicrophonePermissionState::Granted
        );

        // Prompt at any level (without Deny) -> NotDetermined.
        assert_eq!(
            classify_windows_mic_consent(Some("Prompt"), Some("Allow"), Some("Allow"), true),
            MicrophonePermissionState::NotDetermined
        );
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), Some("Prompt"), Some("Allow"), true),
            MicrophonePermissionState::NotDetermined
        );
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), Some("Allow"), Some("Prompt"), true),
            MicrophonePermissionState::NotDetermined
        );

        // Missing capture device -> Unavailable regardless of registry/policy values.
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), Some("Allow"), Some("Allow"), false),
            MicrophonePermissionState::Unavailable
        );
        assert_eq!(
            classify_windows_mic_consent(Some("Deny"), Some("Deny"), Some("Deny"), false),
            MicrophonePermissionState::Unavailable
        );
        assert_eq!(
            classify_windows_mic_consent(None, None, None, false),
            MicrophonePermissionState::Unavailable
        );
        assert_eq!(
            classify_windows_mic_consent_with_policy(
                Some("Allow"),
                Some("Allow"),
                Some("Allow"),
                Some(2),
                false,
            ),
            MicrophonePermissionState::Unavailable
        );
        assert_eq!(
            classify_windows_mic_consent_with_policy(
                Some("Deny"),
                Some("Deny"),
                Some("Deny"),
                Some(1),
                false,
            ),
            MicrophonePermissionState::Unavailable
        );
    }

    #[test]
    fn windows_mic_consent_trims_whitespace_and_ignores_case() {
        assert_eq!(
            classify_windows_mic_consent(Some("  ALLOW "), Some("\tallow"), Some("Allow\n"), true),
            MicrophonePermissionState::Granted
        );
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), Some("  dEnY\r\n"), Some("Allow"), true),
            MicrophonePermissionState::Denied
        );
        assert_eq!(
            classify_windows_mic_consent(Some("Allow"), None, Some(" prompt "), true),
            MicrophonePermissionState::NotDetermined
        );
    }

    #[test]
    fn windows_settings_launch_skips_granted_unavailable_and_policy_force_deny() {
        assert!(!should_open_windows_mic_settings(
            MicrophonePermissionState::Granted,
            None
        ));
        assert!(!should_open_windows_mic_settings(
            MicrophonePermissionState::Unavailable,
            None
        ));
        assert!(!should_open_windows_mic_settings(
            MicrophonePermissionState::Denied,
            Some(2)
        ));
        assert!(should_open_windows_mic_settings(
            MicrophonePermissionState::Denied,
            None
        ));
        assert!(should_open_windows_mic_settings(
            MicrophonePermissionState::NotDetermined,
            Some(0)
        ));
    }
}
