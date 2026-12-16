//! Defensive Linux NVIDIA + Wayland / AppImage WebKitGTK bootstrap.
//!
//! WebKitGTK's DMA-BUF renderer and NVIDIA's explicit sync path frequently
//! produce blank/black transparent overlay webviews or segfaults inside
//! Wayland/AppImage environments. Calling [`configure_linux_webkit_env`] in
//! `main()` *before* GTK / Tauri initialization sets the required workarounds
//! automatically unless the user explicitly opted out via
//! `PRAISONAI_WEBKIT_DMABUF=1`.
//!
//! All detection and planning logic is pure and unit-tested on every OS.

use std::path::Path;

/// PCI vendor ID for NVIDIA Corporation (`0x10de`).
pub const NVIDIA_PCI_VENDOR_ID: &str = "0x10de";

/// Opt-out environment variable allowing users to keep WebKit DMA-BUF enabled.
pub const OPT_OUT_ENV_VAR: &str = "PRAISONAI_WEBKIT_DMABUF";

/// Environment variable disabling WebKitGTK's DMA-BUF renderer.
pub const WEBKIT_DISABLE_DMABUF_VAR: &str = "WEBKIT_DISABLE_DMABUF_RENDERER";

/// Environment variable disabling NVIDIA explicit sync in Wayland compositors.
pub const NV_DISABLE_EXPLICIT_SYNC_VAR: &str = "__NV_DISABLE_EXPLICIT_SYNC";

/// Return `true` if an NVIDIA GPU/driver is detected via `/proc/driver/nvidia/version`
/// or any `/sys/bus/pci/devices/*/vendor` file matching `0x10de`.
pub fn has_nvidia_gpu(proc_nvidia_version: &Path, pci_devices_dir: &Path) -> bool {
    if proc_nvidia_version.exists() {
        return true;
    }

    let Ok(entries) = std::fs::read_dir(pci_devices_dir) else {
        return false;
    };

    for entry in entries.flatten() {
        let vendor_path = entry.path().join("vendor");
        if let Ok(raw) = std::fs::read_to_string(&vendor_path) {
            if raw.trim().eq_ignore_ascii_case(NVIDIA_PCI_VENDOR_ID) {
                return true;
            }
        }
    }

    false
}

/// Compute which WebKit/NVIDIA defensive environment variables should be set.
///
/// Pure decision helper testable on any OS:
/// - Returns empty if `PRAISONAI_WEBKIT_DMABUF == "1"`.
/// - Returns empty if no NVIDIA GPU was detected.
/// - Returns empty unless either `WAYLAND_DISPLAY` or `APPIMAGE` is set and non-empty.
/// - Only emits `WEBKIT_DISABLE_DMABUF_RENDERER=1` and `__NV_DISABLE_EXPLICIT_SYNC=1`
///   when not already present in the environment.
pub fn planned_linux_webkit_env<F>(
    nvidia_detected: bool,
    get_env: F,
) -> Vec<(&'static str, &'static str)>
where
    F: Fn(&str) -> Option<String>,
{
    if get_env(OPT_OUT_ENV_VAR).as_deref() == Some("1") {
        return Vec::new();
    }
    if !nvidia_detected {
        return Vec::new();
    }

    let wayland = get_env("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
    let appimage = get_env("APPIMAGE").is_some_and(|v| !v.is_empty());
    if !wayland && !appimage {
        return Vec::new();
    }

    let mut to_set = Vec::new();
    for (key, val) in [
        (WEBKIT_DISABLE_DMABUF_VAR, "1"),
        (NV_DISABLE_EXPLICIT_SYNC_VAR, "1"),
    ] {
        if get_env(key).is_none() {
            to_set.push((key, val));
        }
    }
    to_set
}

/// Apply defensive Linux WebKitGTK environment variables before GTK initializes.
///
/// Must be called in `main()` before `tauri::Builder::default()`. Safe no-op on
/// macOS and Windows.
pub fn configure_linux_webkit_env() {
    #[cfg(target_os = "linux")]
    {
        let nvidia = has_nvidia_gpu(
            Path::new("/proc/driver/nvidia/version"),
            Path::new("/sys/bus/pci/devices"),
        );
        let planned = planned_linux_webkit_env(nvidia, |k| std::env::var(k).ok());
        for (key, val) in planned {
            // SAFETY: invoked at process startup before spawning threads or initializing GTK.
            std::env::set_var(key, val);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "praisonai-linux-webkit-env-{}-{}",
            std::process::id(),
            tag
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn detects_nvidia_from_proc_driver_version() {
        let dir = temp_test_dir("proc");
        let proc_file = dir.join("version");
        let pci_dir = dir.join("pci");
        std::fs::write(&proc_file, "NVRM version: NVIDIA UNIX x86_64\n").unwrap();

        assert!(has_nvidia_gpu(&proc_file, &pci_dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_nvidia_from_pci_vendor_case_insensitively() {
        let dir = temp_test_dir("pci");
        let missing_proc = dir.join("no-proc");
        let pci_dir = dir.join("pci");
        let dev_intel = pci_dir.join("pci_0000_00_02.0");
        let dev_nv = pci_dir.join("pci_0000_01_00.0");
        std::fs::create_dir_all(&dev_intel).unwrap();
        std::fs::create_dir_all(&dev_nv).unwrap();
        std::fs::write(dev_intel.join("vendor"), "0x8086\n").unwrap();
        std::fs::write(dev_nv.join("vendor"), "0x10DE\n").unwrap();

        assert!(has_nvidia_gpu(&missing_proc, &pci_dir));

        // Removing the NVIDIA device leaves only Intel -> false.
        std::fs::remove_dir_all(&dev_nv).unwrap();
        assert!(!has_nvidia_gpu(&missing_proc, &pci_dir));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plans_both_vars_on_nvidia_wayland_or_appimage() {
        let mut wayland_env = HashMap::new();
        wayland_env.insert("WAYLAND_DISPLAY", "wayland-0");
        let planned = planned_linux_webkit_env(true, |k| wayland_env.get(k).map(|s| (*s).into()));
        assert_eq!(
            planned,
            vec![
                (WEBKIT_DISABLE_DMABUF_VAR, "1"),
                (NV_DISABLE_EXPLICIT_SYNC_VAR, "1"),
            ]
        );

        let mut appimage_env = HashMap::new();
        appimage_env.insert("APPIMAGE", "/home/user/PraisonAI.AppImage");
        let planned_ai =
            planned_linux_webkit_env(true, |k| appimage_env.get(k).map(|s| (*s).into()));
        assert_eq!(
            planned_ai,
            vec![
                (WEBKIT_DISABLE_DMABUF_VAR, "1"),
                (NV_DISABLE_EXPLICIT_SYNC_VAR, "1"),
            ]
        );
    }

    #[test]
    fn respects_opt_out_non_nvidia_non_wayland_and_existing_env() {
        // Opt-out via PRAISONAI_WEBKIT_DMABUF=1
        let mut opt_out = HashMap::new();
        opt_out.insert("WAYLAND_DISPLAY", "wayland-0");
        opt_out.insert("PRAISONAI_WEBKIT_DMABUF", "1");
        assert!(planned_linux_webkit_env(true, |k| opt_out.get(k).map(|s| (*s).into())).is_empty());

        // Non-NVIDIA GPU
        let mut no_nv = HashMap::new();
        no_nv.insert("WAYLAND_DISPLAY", "wayland-0");
        assert!(planned_linux_webkit_env(false, |k| no_nv.get(k).map(|s| (*s).into())).is_empty());

        // Plain X11 without APPIMAGE
        let mut x11_only = HashMap::new();
        x11_only.insert("DISPLAY", ":0");
        assert!(
            planned_linux_webkit_env(true, |k| x11_only.get(k).map(|s| (*s).into())).is_empty()
        );

        // Already-set var is preserved
        let mut preset = HashMap::new();
        preset.insert("WAYLAND_DISPLAY", "wayland-1");
        preset.insert("WEBKIT_DISABLE_DMABUF_RENDERER", "0");
        assert_eq!(
            planned_linux_webkit_env(true, |k| preset.get(k).map(|s| (*s).into())),
            vec![(NV_DISABLE_EXPLICIT_SYNC_VAR, "1")]
        );
    }

    #[test]
    fn configure_is_safe_to_call_on_any_os() {
        configure_linux_webkit_env();
    }
}
