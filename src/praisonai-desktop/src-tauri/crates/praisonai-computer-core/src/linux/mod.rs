//! Linux X11 + Wayland Tier-1/Tier-2 native driver, AT-SPI2 privacy scrubber, and native overlay.
//!
//! Submodules:
//! - [`x11`]: Pure-Rust `x11rb` MIT-SHM 1.2 / `GetImage` capture, `TemporaryKeys` dynamic Unicode
//!   allocator, and XI 2.1 `sourceid` physical preemption.
//! - [`portal`]: `xdg-desktop-portal` (`ashpd` + `reis`) `ScreenCast` + `RemoteDesktop` +
//!   `ConnectToEIS` driver, atomic `0600` `restore_token` rotation, and GNOME `Mutter.IdleMonitor`
//!   synthetic-input timestamp correlation.
//! - [`wlroots`]: Sway / Hyprland XKB `+srvr_ctrl(no_srvr_keys)` hardening and window-origin
//!   coordinate translation.
//! - [`atspi`]: Pure-Rust `zbus` AT-SPI2 bus wake and fail-closed `ROLE_PASSWORD_TEXT` /
//!   `STATE_SENSITIVE` / `PRIVATE` scrubber.
//! - [`overlay_native`]: Native Linux overlay (`ShapeInput 1.1` / `zwlr_layer_shell_v1` /
//!   GNOME Tier-2 degraded HUD).

pub mod atspi;
pub mod overlay_native;
pub mod portal;
pub mod wlroots;
pub mod x11;

use serde::{Deserialize, Serialize};

use crate::driver::{
    CaptureError, CapturedFrame, DisplayInfo, DriverError, InputAction, NativeCaptureDriver,
    NativeInputDriver, PermissionState, RuntimeFeatureFlags,
};

/// Detected Linux display server / Wayland compositor family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinuxDesktopSession {
    X11,
    WaylandGnome,
    WaylandKde,
    WaylandWlroots,
    WaylandOther,
    Headless,
}

/// Explicit Linux overlay capability tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinuxOverlayTier {
    /// Full click-through native overlay (X11 `ShapeInput 1.1` or KDE/wlroots `zwlr_layer_shell_v1`).
    Tier1FullNativeOverlay,
    /// GNOME Wayland degraded non-fullscreen HUD notification mode (never spawns broken fullscreen GTK window).
    Tier2GnomeDegradedHud,
    /// No display server or unsupported Wayland compositor without layer-shell support.
    Unavailable,
}

impl LinuxDesktopSession {
    /// Map this desktop session to its explicit [`LinuxOverlayTier`].
    ///
    /// - `X11` → `Tier1FullNativeOverlay`
    /// - `WaylandKde` / `WaylandWlroots` (Sway/Hyprland) → `Tier1FullNativeOverlay` (`zwlr_layer_shell_v1`)
    /// - `WaylandGnome` → `Tier2GnomeDegradedHud` (explicitly NEVER spawns broken fullscreen GTK window)
    /// - `WaylandOther` / `Headless` → `Unavailable`
    pub const fn overlay_tier(self) -> LinuxOverlayTier {
        match self {
            Self::X11 | Self::WaylandKde | Self::WaylandWlroots => {
                LinuxOverlayTier::Tier1FullNativeOverlay
            }
            Self::WaylandGnome => LinuxOverlayTier::Tier2GnomeDegradedHud,
            Self::WaylandOther | Self::Headless => LinuxOverlayTier::Unavailable,
        }
    }

    /// Returns `true` for any Wayland session variant.
    pub const fn is_wayland(self) -> bool {
        matches!(
            self,
            Self::WaylandGnome | Self::WaylandKde | Self::WaylandWlroots | Self::WaylandOther
        )
    }

    /// Returns `true` when the compositor supports `zwlr_layer_shell_v1`.
    pub const fn supports_layer_shell(self) -> bool {
        matches!(self, Self::WaylandKde | Self::WaylandWlroots)
    }

    /// Returns `true` only when a full click-through native overlay window may be spawned.
    /// Explicitly `false` for `WaylandGnome`, `WaylandOther`, and `Headless`.
    pub const fn allows_fullscreen_overlay(self) -> bool {
        matches!(self.overlay_tier(), LinuxOverlayTier::Tier1FullNativeOverlay)
    }
}

fn non_empty(val: Option<&str>) -> Option<&str> {
    val.map(str::trim).filter(|s| !s.is_empty())
}

/// Pure deterministic Linux compositor & explicit Wayland tier detector.
///
/// Inspects the standard Linux session environment variables without performing any I/O:
/// - `WAYLAND_DISPLAY`
/// - `DISPLAY`
/// - `XDG_CURRENT_DESKTOP` (colon-separated tokens such as `ubuntu:GNOME`, `KDE`, `sway`, `Hyprland`)
/// - `HYPRLAND_INSTANCE_SIGNATURE`
/// - `SWAYSOCK`
pub fn detect_linux_session(
    wayland_display: Option<&str>,
    x11_display: Option<&str>,
    xdg_current_desktop: Option<&str>,
    hyprland_sig: Option<&str>,
    sway_sock: Option<&str>,
) -> (LinuxDesktopSession, LinuxOverlayTier) {
    let has_wayland = non_empty(wayland_display).is_some();
    let has_x11 = non_empty(x11_display).is_some();
    let has_hyprland = non_empty(hyprland_sig).is_some();
    let has_sway = non_empty(sway_sock).is_some();

    let session = if has_wayland || has_hyprland || has_sway {
        let tokens: Vec<String> = non_empty(xdg_current_desktop)
            .map(|raw| {
                raw.split(':')
                    .map(|part| part.trim().to_ascii_lowercase())
                    .filter(|part| !part.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        if has_hyprland
            || has_sway
            || tokens.iter().any(|tok| {
                matches!(
                    tok.as_str(),
                    "sway"
                        | "hyprland"
                        | "wlroots"
                        | "river"
                        | "wayfire"
                        | "niri"
                        | "labwc"
                        | "cage"
                        | "dwl"
                )
            })
        {
            LinuxDesktopSession::WaylandWlroots
        } else if tokens
            .iter()
            .any(|tok| tok == "kde" || tok == "plasma" || tok.starts_with("kde-"))
        {
            LinuxDesktopSession::WaylandKde
        } else if tokens.iter().any(|tok| {
            tok == "gnome"
                || tok.starts_with("gnome-")
                || tok == "pop"
                || tok == "budgie"
                || tok == "pantheon"
        }) {
            LinuxDesktopSession::WaylandGnome
        } else {
            LinuxDesktopSession::WaylandOther
        }
    } else if has_x11 {
        LinuxDesktopSession::X11
    } else {
        LinuxDesktopSession::Headless
    };

    (session, session.overlay_tier())
}

/// Detect the active Linux desktop session and overlay tier from process environment variables.
pub fn detect_linux_session_from_env() -> (LinuxDesktopSession, LinuxOverlayTier) {
    let wayland = std::env::var("WAYLAND_DISPLAY").ok();
    let x11 = std::env::var("DISPLAY").ok();
    let desktop = std::env::var("XDG_CURRENT_DESKTOP").ok();
    let hyprland = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok();
    let sway = std::env::var("SWAYSOCK").ok();
    detect_linux_session(
        wayland.as_deref(),
        x11.as_deref(),
        desktop.as_deref(),
        hyprland.as_deref(),
        sway.as_deref(),
    )
}

/// Unified Linux native driver facade routing X11 sessions to [`x11::X11Driver`] and
/// Wayland sessions to [`portal::PortalDriver`].
#[derive(Debug)]
pub struct LinuxDriver {
    session: LinuxDesktopSession,
    tier: LinuxOverlayTier,
    x11: x11::X11Driver,
    portal: portal::PortalDriver,
}

impl Default for LinuxDriver {
    fn default() -> Self {
        Self::from_env()
    }
}

impl LinuxDriver {
    pub fn from_env() -> Self {
        let (session, tier) = detect_linux_session_from_env();
        let flags = RuntimeFeatureFlags::from_env();
        Self {
            session,
            tier,
            x11: x11::X11Driver::with_flags(flags),
            portal: portal::PortalDriver::with_config_and_flags(
                portal::PortalSessionConfig::default(),
                flags,
            ),
        }
    }

    pub fn with_session_and_flags(
        session: LinuxDesktopSession,
        flags: RuntimeFeatureFlags,
    ) -> Self {
        Self {
            session,
            tier: session.overlay_tier(),
            x11: x11::X11Driver::with_flags(flags),
            portal: portal::PortalDriver::with_config_and_flags(
                portal::PortalSessionConfig::default(),
                flags,
            ),
        }
    }

    pub const fn session(&self) -> LinuxDesktopSession {
        self.session
    }

    pub const fn overlay_tier(&self) -> LinuxOverlayTier {
        self.tier
    }

    pub fn x11_driver(&self) -> &x11::X11Driver {
        &self.x11
    }

    pub fn portal_driver(&self) -> &portal::PortalDriver {
        &self.portal
    }
}

impl NativeCaptureDriver for LinuxDriver {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        match self.session {
            LinuxDesktopSession::X11 => self.x11.list_displays(),
            LinuxDesktopSession::WaylandGnome
            | LinuxDesktopSession::WaylandKde
            | LinuxDesktopSession::WaylandWlroots
            | LinuxDesktopSession::WaylandOther => self.portal.list_displays(),
            LinuxDesktopSession::Headless => Err(CaptureError::Unsupported(
                "no X11 or Wayland display server detected (Headless)".to_string(),
            )),
        }
    }

    fn capture_display(&self, display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        match self.session {
            LinuxDesktopSession::X11 => self.x11.capture_display(display_id),
            LinuxDesktopSession::WaylandGnome
            | LinuxDesktopSession::WaylandKde
            | LinuxDesktopSession::WaylandWlroots
            | LinuxDesktopSession::WaylandOther => self.portal.capture_display(display_id),
            LinuxDesktopSession::Headless => Err(CaptureError::Unsupported(
                "no X11 or Wayland display server detected (Headless)".to_string(),
            )),
        }
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        match self.session {
            LinuxDesktopSession::X11 => self.x11.stop_idle_stream(),
            LinuxDesktopSession::WaylandGnome
            | LinuxDesktopSession::WaylandKde
            | LinuxDesktopSession::WaylandWlroots
            | LinuxDesktopSession::WaylandOther => self.portal.stop_idle_stream(),
            LinuxDesktopSession::Headless => Ok(()),
        }
    }

    fn screen_capture_permission(&self) -> PermissionState {
        match self.session {
            LinuxDesktopSession::X11 => self.x11.screen_capture_permission(),
            LinuxDesktopSession::WaylandGnome
            | LinuxDesktopSession::WaylandKde
            | LinuxDesktopSession::WaylandWlroots
            | LinuxDesktopSession::WaylandOther => self.portal.screen_capture_permission(),
            LinuxDesktopSession::Headless => PermissionState::Denied,
        }
    }
}

impl NativeInputDriver for LinuxDriver {
    fn dispatch(&self, action: &InputAction, displays: &[DisplayInfo]) -> Result<(), DriverError> {
        match self.session {
            LinuxDesktopSession::X11 => self.x11.dispatch(action, displays),
            LinuxDesktopSession::WaylandGnome
            | LinuxDesktopSession::WaylandKde
            | LinuxDesktopSession::WaylandWlroots
            | LinuxDesktopSession::WaylandOther => self.portal.dispatch(action, displays),
            LinuxDesktopSession::Headless => Err(DriverError::Unsupported(
                "no X11 or Wayland display server detected (Headless)".to_string(),
            )),
        }
    }

    fn accessibility_permission(&self) -> PermissionState {
        match self.session {
            LinuxDesktopSession::X11 => self.x11.accessibility_permission(),
            LinuxDesktopSession::WaylandGnome
            | LinuxDesktopSession::WaylandKde
            | LinuxDesktopSession::WaylandWlroots
            | LinuxDesktopSession::WaylandOther => self.portal.accessibility_permission(),
            LinuxDesktopSession::Headless => PermissionState::Denied,
        }
    }

    fn is_secure_input_active(&self) -> bool {
        match self.session {
            LinuxDesktopSession::X11 => self.x11.is_secure_input_active(),
            LinuxDesktopSession::WaylandGnome
            | LinuxDesktopSession::WaylandKde
            | LinuxDesktopSession::WaylandWlroots
            | LinuxDesktopSession::WaylandOther => self.portal.is_secure_input_active(),
            LinuxDesktopSession::Headless => false,
        }
    }
}

/// Backward-compatible stub retained for callers migrating from Stage 2C.0 scaffolding.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxDriverStub;

impl NativeCaptureDriver for LinuxDriverStub {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        Err(CaptureError::Unsupported(
            "use LinuxDriver / X11Driver / PortalDriver for native Linux capture".to_string(),
        ))
    }

    fn capture_display(&self, _display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        Err(CaptureError::Unsupported(
            "use LinuxDriver / X11Driver / PortalDriver for native Linux capture".to_string(),
        ))
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        Ok(())
    }

    fn screen_capture_permission(&self) -> PermissionState {
        PermissionState::Unknown
    }
}

impl NativeInputDriver for LinuxDriverStub {
    fn dispatch(
        &self,
        _action: &InputAction,
        _displays: &[DisplayInfo],
    ) -> Result<(), DriverError> {
        Err(DriverError::Unsupported(
            "use LinuxDriver / X11Driver / PortalDriver for native Linux input".to_string(),
        ))
    }

    fn accessibility_permission(&self) -> PermissionState {
        PermissionState::Unknown
    }

    fn is_secure_input_active(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_linux_session_classifies_x11_and_wayland_tier1_vs_tier2_gnome() {
        // Pure X11 (even under GNOME-on-X11) -> Tier 1
        assert_eq!(
            detect_linux_session(None, Some(":0"), Some("ubuntu:GNOME"), None, None),
            (
                LinuxDesktopSession::X11,
                LinuxOverlayTier::Tier1FullNativeOverlay
            )
        );

        // KDE Plasma Wayland -> Tier 1 (`zwlr_layer_shell_v1`)
        assert_eq!(
            detect_linux_session(Some("wayland-0"), Some(":0"), Some("KDE"), None, None),
            (
                LinuxDesktopSession::WaylandKde,
                LinuxOverlayTier::Tier1FullNativeOverlay
            )
        );

        // Sway via SWAYSOCK -> Tier 1 (`zwlr_layer_shell_v1`)
        assert_eq!(
            detect_linux_session(
                Some("wayland-1"),
                None,
                Some("sway"),
                None,
                Some("/run/user/1000/sway-ipc.sock")
            ),
            (
                LinuxDesktopSession::WaylandWlroots,
                LinuxOverlayTier::Tier1FullNativeOverlay
            )
        );

        // Hyprland via HYPRLAND_INSTANCE_SIGNATURE -> Tier 1 (`zwlr_layer_shell_v1`)
        assert_eq!(
            detect_linux_session(
                Some("wayland-1"),
                Some(":0"),
                Some("Hyprland"),
                Some("abc123_sig"),
                None
            ),
            (
                LinuxDesktopSession::WaylandWlroots,
                LinuxOverlayTier::Tier1FullNativeOverlay
            )
        );

        // GNOME Wayland -> Tier 2 degraded HUD (NEVER fullscreen overlay!)
        let (gnome_sess, gnome_tier) = detect_linux_session(
            Some("wayland-0"),
            Some(":0"),
            Some("ubuntu:GNOME"),
            None,
            None,
        );
        assert_eq!(gnome_sess, LinuxDesktopSession::WaylandGnome);
        assert_eq!(gnome_tier, LinuxOverlayTier::Tier2GnomeDegradedHud);
        assert!(!gnome_sess.allows_fullscreen_overlay());
        assert!(!gnome_sess.supports_layer_shell());

        // Unknown Wayland compositor -> Unavailable
        assert_eq!(
            detect_linux_session(Some("wayland-0"), None, Some("CustomWM"), None, None),
            (
                LinuxDesktopSession::WaylandOther,
                LinuxOverlayTier::Unavailable
            )
        );

        // Headless (whitespace-only env vars treated as unset) -> Unavailable
        assert_eq!(
            detect_linux_session(Some("  "), Some(""), Some("GNOME"), None, None),
            (LinuxDesktopSession::Headless, LinuxOverlayTier::Unavailable)
        );
    }

    #[test]
    fn linux_driver_routes_headless_and_tracks_tier() {
        let driver = LinuxDriver::with_session_and_flags(
            LinuxDesktopSession::Headless,
            RuntimeFeatureFlags::default(),
        );
        assert_eq!(driver.session(), LinuxDesktopSession::Headless);
        assert_eq!(driver.overlay_tier(), LinuxOverlayTier::Unavailable);
        assert_eq!(driver.screen_capture_permission(), PermissionState::Denied);
        assert!(driver.list_displays().is_err());

        let gnome = LinuxDriver::with_session_and_flags(
            LinuxDesktopSession::WaylandGnome,
            RuntimeFeatureFlags::default(),
        );
        assert_eq!(gnome.overlay_tier(), LinuxOverlayTier::Tier2GnomeDegradedHud);
    }
}
