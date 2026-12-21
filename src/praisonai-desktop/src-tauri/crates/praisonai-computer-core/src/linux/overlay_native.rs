//! Native Linux overlay canvas (`ShapeInput 1.1` / `zwlr_layer_shell_v1` / GNOME Tier-2 Degraded).
//!
//! Implements [`NativeOverlayCanvas`] while honoring `PRAISONAI_NATIVE_OVERLAY=0` and
//! strictly enforcing the Linux Tier-1 vs Tier-2 Wayland compositor matrix:
//! - **X11 (`Tier1FullNativeOverlay`)**: ARGB32 `override_redirect` window with `ShapeInput 1.1`
//!   empty input region (click-through) + paired hide/sync before framebuffer capture.
//! - **KDE Plasma / wlroots (`Tier1FullNativeOverlay`)**: `zwlr_layer_shell_v1` (`Layer::Overlay`,
//!   empty `wl_region` input mask, `wp_fractional_scale_v1` scaling).
//! - **GNOME Wayland (`Tier2GnomeDegradedHud`)**: explicitly NEVER spawns a broken fullscreen
//!   GTK/Wayland window; instead exposes `Tier2GnomeDegradedHud` status and emits structured
//!   non-fullscreen HUD notification state ([`GnomeDegradedHudNotice`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::driver::{
    CanvasColor, CanvasShape, DriverError, NativeOverlayCanvas, RuntimeFeatureFlags,
    TrustBorderState, ENV_NATIVE_OVERLAY,
};
use crate::linux::{detect_linux_session_from_env, LinuxDesktopSession, LinuxOverlayTier};

/// Perimeter trust border thickness in logical pixels (`1.5 px`).
pub const LINUX_TRUST_BORDER_WIDTH_PX: f64 = 1.5;

/// `wp_fractional_scale_v1` protocol denominator (`scale_120 / 120.0`).
pub const WAYLAND_FRACTIONAL_SCALE_DENOM: f64 = 120.0;

/// Wayland `zwlr_layer_shell_v1` target layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerShellLayer {
    Background,
    Bottom,
    Top,
    Overlay,
}

/// Active native overlay rendering backend chosen for the Linux desktop session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinuxOverlayBackendKind {
    /// X11 ARGB32 `override_redirect` window + `ShapeInput 1.1` empty region.
    X11ShapeInput,
    /// KDE / Sway / Hyprland `zwlr_layer_shell_v1` (`Layer::Overlay`) + empty `wl_region`.
    WaylandLayerShell,
    /// GNOME Wayland Tier-2 non-fullscreen HUD notification state (never fullscreen GTK).
    GnomeDegradedHud,
    /// Headless or unsupported Wayland compositor without layer-shell.
    Unavailable,
}

/// Declarative native surface specification verified by unit tests and applied by live Linux code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinuxOverlaySurfaceSpec {
    pub session: LinuxDesktopSession,
    pub tier: LinuxOverlayTier,
    pub backend: LinuxOverlayBackendKind,
    /// Guaranteed `false` on GNOME Wayland (`Tier2GnomeDegradedHud`) and `Unavailable`.
    pub fullscreen_window_spawned: bool,
    pub override_redirect: bool,
    pub argb32_visual: bool,
    pub shape_input_empty_region: bool,
    pub requires_paired_hide_sync_before_capture: bool,
    pub layer_shell_layer: Option<LayerShellLayer>,
    pub empty_wl_input_region: bool,
    pub fractional_scale_enabled: bool,
}

/// Build the exact [`LinuxOverlaySurfaceSpec`] for a detected [`LinuxDesktopSession`].
pub const fn surface_spec_for_session(session: LinuxDesktopSession) -> LinuxOverlaySurfaceSpec {
    match session {
        LinuxDesktopSession::X11 => LinuxOverlaySurfaceSpec {
            session,
            tier: LinuxOverlayTier::Tier1FullNativeOverlay,
            backend: LinuxOverlayBackendKind::X11ShapeInput,
            fullscreen_window_spawned: true,
            override_redirect: true,
            argb32_visual: true,
            shape_input_empty_region: true,
            requires_paired_hide_sync_before_capture: true,
            layer_shell_layer: None,
            empty_wl_input_region: false,
            fractional_scale_enabled: false,
        },
        LinuxDesktopSession::WaylandKde | LinuxDesktopSession::WaylandWlroots => {
            LinuxOverlaySurfaceSpec {
                session,
                tier: LinuxOverlayTier::Tier1FullNativeOverlay,
                backend: LinuxOverlayBackendKind::WaylandLayerShell,
                fullscreen_window_spawned: true,
                override_redirect: false,
                argb32_visual: true,
                shape_input_empty_region: false,
                requires_paired_hide_sync_before_capture: false,
                layer_shell_layer: Some(LayerShellLayer::Overlay),
                empty_wl_input_region: true,
                fractional_scale_enabled: true,
            }
        }
        LinuxDesktopSession::WaylandGnome => LinuxOverlaySurfaceSpec {
            session,
            tier: LinuxOverlayTier::Tier2GnomeDegradedHud,
            backend: LinuxOverlayBackendKind::GnomeDegradedHud,
            fullscreen_window_spawned: false,
            override_redirect: false,
            argb32_visual: false,
            shape_input_empty_region: false,
            requires_paired_hide_sync_before_capture: false,
            layer_shell_layer: None,
            empty_wl_input_region: false,
            fractional_scale_enabled: false,
        },
        LinuxDesktopSession::WaylandOther | LinuxDesktopSession::Headless => {
            LinuxOverlaySurfaceSpec {
                session,
                tier: LinuxOverlayTier::Unavailable,
                backend: LinuxOverlayBackendKind::Unavailable,
                fullscreen_window_spawned: false,
                override_redirect: false,
                argb32_visual: false,
                shape_input_empty_region: false,
                requires_paired_hide_sync_before_capture: false,
                layer_shell_layer: None,
                empty_wl_input_region: false,
                fractional_scale_enabled: false,
            }
        }
    }
}

/// Convert a Wayland `wp_fractional_scale_v1` preferred scale numerator (`scale_120`, where
/// `120 == 1.0x`, `150 == 1.25x`, `180 == 1.5x`, `240 == 2.0x`) into an `f64` scale factor.
pub fn fractional_scale_to_f64(scale_120: u32) -> f64 {
    if scale_120 == 0 {
        1.0
    } else {
        f64::from(scale_120) / WAYLAND_FRACTIONAL_SCALE_DENOM
    }
}

/// Visual styling for the 1.5px 4-state trust perimeter border on Linux Tier-1 surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LinuxBorderStyle {
    pub state: TrustBorderState,
    pub stroke_width_px: f64,
    pub color: CanvasColor,
    pub animated_pulse: bool,
}

/// Resolve the 1.5px border style for a [`TrustBorderState`], honoring reduced motion.
pub const fn linux_border_style_for_state(
    state: TrustBorderState,
    reduced_motion: bool,
) -> LinuxBorderStyle {
    match state {
        TrustBorderState::Idle => LinuxBorderStyle {
            state,
            stroke_width_px: 0.0,
            color: CanvasColor::rgba(0.0, 0.0, 0.0, 0.0),
            animated_pulse: false,
        },
        TrustBorderState::Guide => LinuxBorderStyle {
            state,
            stroke_width_px: LINUX_TRUST_BORDER_WIDTH_PX,
            color: CanvasColor::rgba(0.23, 0.51, 0.96, 0.92),
            animated_pulse: !reduced_motion,
        },
        TrustBorderState::Confirm => LinuxBorderStyle {
            state,
            stroke_width_px: LINUX_TRUST_BORDER_WIDTH_PX,
            color: CanvasColor::rgba(0.96, 0.62, 0.04, 0.95),
            animated_pulse: !reduced_motion,
        },
        TrustBorderState::Drive => LinuxBorderStyle {
            state,
            stroke_width_px: LINUX_TRUST_BORDER_WIDTH_PX,
            color: CanvasColor::rgba(0.06, 0.73, 0.51, 0.95),
            animated_pulse: !reduced_motion,
        },
        TrustBorderState::Paused => LinuxBorderStyle {
            state,
            stroke_width_px: LINUX_TRUST_BORDER_WIDTH_PX,
            color: CanvasColor::rgba(0.58, 0.64, 0.72, 0.85),
            animated_pulse: false,
        },
    }
}

/// Non-fullscreen HUD notification state emitted on GNOME Wayland (`Tier2GnomeDegradedHud`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GnomeDegradedHudNotice {
    pub display_id: String,
    pub tier: LinuxOverlayTier,
    pub border_state: TrustBorderState,
    pub active_shape_count: usize,
    pub fullscreen_window_spawned: bool,
    pub message: String,
}

impl GnomeDegradedHudNotice {
    fn from_state(display_id: &str, state: TrustBorderState, active_shape_count: usize) -> Self {
        let label = match state {
            TrustBorderState::Idle => "Idle",
            TrustBorderState::Guide => "Guiding",
            TrustBorderState::Confirm => "Waiting for confirmation",
            TrustBorderState::Drive => "Driving (GNOME HUD mode)",
            TrustBorderState::Paused => "Paused",
        };
        let message = if active_shape_count > 0 {
            format!("PraisonAI {label} • {active_shape_count} annotation(s)")
        } else {
            format!("PraisonAI {label}")
        };
        Self {
            display_id: display_id.to_string(),
            tier: LinuxOverlayTier::Tier2GnomeDegradedHud,
            border_state: state,
            active_shape_count,
            fullscreen_window_spawned: false,
            message,
        }
    }
}

/// Per-display retained overlay state managed by [`LinuxOverlayCanvas`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinuxDisplayOverlayState {
    pub display_id: String,
    pub border_state: TrustBorderState,
    pub border_style: LinuxBorderStyle,
    pub shapes: Vec<CanvasShape>,
    pub scale_factor: f64,
    pub revision: u64,
}

impl LinuxDisplayOverlayState {
    fn new(display_id: String, reduced_motion: bool) -> Self {
        Self {
            display_id,
            border_state: TrustBorderState::Idle,
            border_style: linux_border_style_for_state(TrustBorderState::Idle, reduced_motion),
            shapes: Vec::new(),
            scale_factor: 1.0,
            revision: 0,
        }
    }
}

/// Native Linux overlay canvas implementing [`NativeOverlayCanvas`].
#[derive(Debug)]
pub struct LinuxOverlayCanvas {
    flags: RuntimeFeatureFlags,
    spec: LinuxOverlaySurfaceSpec,
    reduced_motion: AtomicBool,
    hidden_for_capture: AtomicBool,
    displays: Mutex<HashMap<String, LinuxDisplayOverlayState>>,
    gnome_notices: Mutex<HashMap<String, GnomeDegradedHudNotice>>,
}

impl Default for LinuxOverlayCanvas {
    fn default() -> Self {
        Self::from_env()
    }
}

impl LinuxOverlayCanvas {
    /// Construct from the live Linux environment (`WAYLAND_DISPLAY`, `DISPLAY`,
    /// `XDG_CURRENT_DESKTOP`, `PRAISONAI_NATIVE_OVERLAY`).
    pub fn from_env() -> Self {
        let (session, _tier) = detect_linux_session_from_env();
        Self::with_session_and_flags(session, RuntimeFeatureFlags::from_env())
    }

    /// Deterministic constructor ideal for cross-platform unit tests.
    pub fn with_session_and_flags(
        session: LinuxDesktopSession,
        flags: RuntimeFeatureFlags,
    ) -> Self {
        Self {
            flags,
            spec: surface_spec_for_session(session),
            reduced_motion: AtomicBool::new(false),
            hidden_for_capture: AtomicBool::new(false),
            displays: Mutex::new(HashMap::new()),
            gnome_notices: Mutex::new(HashMap::new()),
        }
    }

    pub const fn session(&self) -> LinuxDesktopSession {
        self.spec.session
    }

    pub const fn overlay_tier(&self) -> LinuxOverlayTier {
        self.spec.tier
    }

    pub const fn surface_spec(&self) -> LinuxOverlaySurfaceSpec {
        self.spec
    }

    /// Update the `wp_fractional_scale_v1` scale factor for a tracked display.
    pub fn set_display_fractional_scale(&self, display_id: &str, scale_120: u32) {
        let reduced = self.reduced_motion.load(Ordering::SeqCst);
        if let Ok(mut map) = self.displays.lock() {
            let entry = map
                .entry(display_id.to_string())
                .or_insert_with(|| LinuxDisplayOverlayState::new(display_id.to_string(), reduced));
            entry.scale_factor = fractional_scale_to_f64(scale_120);
        }
    }

    /// Return the retained display state snapshot, if any.
    pub fn display_state(&self, display_id: &str) -> Option<LinuxDisplayOverlayState> {
        self.displays
            .lock()
            .ok()
            .and_then(|map| map.get(display_id).cloned())
    }

    /// Return the non-fullscreen GNOME Tier-2 degraded HUD notice for `display_id`, if any.
    pub fn gnome_hud_notice(&self, display_id: &str) -> Option<GnomeDegradedHudNotice> {
        self.gnome_notices
            .lock()
            .ok()
            .and_then(|map| map.get(display_id).cloned())
    }

    /// Hide the overlay prior to X11 framebuffer capture (paired with [`Self::restore_after_capture`]).
    /// Returns `Ok(true)` if the session requires paired hide/sync hiding, `Ok(false)` otherwise.
    pub fn hide_for_capture(&self) -> Result<bool, DriverError> {
        if !self.spec.requires_paired_hide_sync_before_capture {
            return Ok(false);
        }
        self.hidden_for_capture.store(true, Ordering::SeqCst);
        Ok(true)
    }

    /// Restore the overlay after X11 framebuffer capture completes.
    pub fn restore_after_capture(&self) -> Result<(), DriverError> {
        self.hidden_for_capture.store(false, Ordering::SeqCst);
        Ok(())
    }

    pub fn is_hidden_for_capture(&self) -> bool {
        self.hidden_for_capture.load(Ordering::SeqCst)
    }

    fn ensure_enabled(&self) -> Result<(), DriverError> {
        if !self.flags.native_overlay {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY));
        }
        if self.spec.tier == LinuxOverlayTier::Unavailable {
            return Err(DriverError::Unsupported(format!(
                "native Linux overlay unavailable on session {:?}",
                self.spec.session
            )));
        }
        Ok(())
    }

    fn sync_gnome_notice(&self, display_id: &str, state: TrustBorderState, shape_count: usize) {
        if self.spec.tier != LinuxOverlayTier::Tier2GnomeDegradedHud {
            return;
        }
        if let Ok(mut notices) = self.gnome_notices.lock() {
            notices.insert(
                display_id.to_string(),
                GnomeDegradedHudNotice::from_state(display_id, state, shape_count),
            );
        }
    }
}

/// Apply `ShapeInput 1.1` empty input region to a live X11 overlay window on Linux so all
/// pointer events pass cleanly through to underlying applications.
#[cfg(target_os = "linux")]
pub fn apply_x11_empty_shape_input_region(
    conn: &x11rb::rust_connection::RustConnection,
    window: x11rb::protocol::xproto::Window,
) -> Result<(), DriverError> {
    use x11rb::connection::Connection;
    use x11rb::protocol::shape::{ConnectionExt as _, SK, SO};
    use x11rb::protocol::xproto::ClipOrdering;

    conn.shape_rectangles(SO::SET, SK::INPUT, ClipOrdering::UNSORTED, window, 0, 0, &[])
        .map_err(|e| DriverError::Backend(format!("ShapeInput 1.1 shape_rectangles failed: {e}")))?;
    conn.flush()
        .map_err(|e| DriverError::Backend(format!("x11rb flush failed: {e}")))?;
    Ok(())
}

impl NativeOverlayCanvas for LinuxOverlayCanvas {
    fn set_trust_border(
        &self,
        display_id: &str,
        state: TrustBorderState,
    ) -> Result<(), DriverError> {
        self.ensure_enabled()?;
        let reduced = self.reduced_motion.load(Ordering::SeqCst);
        let shape_count = {
            let mut map = self
                .displays
                .lock()
                .map_err(|_| DriverError::Backend("overlay state lock poisoned".to_string()))?;
            let entry = map
                .entry(display_id.to_string())
                .or_insert_with(|| LinuxDisplayOverlayState::new(display_id.to_string(), reduced));
            entry.border_state = state;
            entry.border_style = linux_border_style_for_state(state, reduced);
            entry.revision = entry.revision.saturating_add(1);
            entry.shapes.len()
        };
        self.sync_gnome_notice(display_id, state, shape_count);
        Ok(())
    }

    fn set_shapes(&self, display_id: &str, shapes: Vec<CanvasShape>) -> Result<(), DriverError> {
        self.ensure_enabled()?;
        let reduced = self.reduced_motion.load(Ordering::SeqCst);
        let sanitized: Vec<CanvasShape> = shapes
            .into_iter()
            .map(|shape| match shape {
                CanvasShape::Point {
                    id,
                    x,
                    y,
                    radius,
                    color,
                    pulse,
                } => CanvasShape::Point {
                    id,
                    x,
                    y,
                    radius,
                    color,
                    pulse: pulse && !reduced,
                },
                other => other,
            })
            .collect();

        let (state, count) = {
            let mut map = self
                .displays
                .lock()
                .map_err(|_| DriverError::Backend("overlay state lock poisoned".to_string()))?;
            let entry = map
                .entry(display_id.to_string())
                .or_insert_with(|| LinuxDisplayOverlayState::new(display_id.to_string(), reduced));
            entry.shapes = sanitized;
            entry.revision = entry.revision.saturating_add(1);
            (entry.border_state, entry.shapes.len())
        };
        self.sync_gnome_notice(display_id, state, count);
        Ok(())
    }

    fn clear(&self) -> Result<(), DriverError> {
        self.ensure_enabled()?;
        if let Ok(mut map) = self.displays.lock() {
            map.clear();
        }
        if let Ok(mut notices) = self.gnome_notices.lock() {
            notices.clear();
        }
        self.hidden_for_capture.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn set_reduced_motion(&self, reduced: bool) {
        self.reduced_motion.store(reduced, Ordering::SeqCst);
        if let Ok(mut map) = self.displays.lock() {
            for state in map.values_mut() {
                state.border_style = linux_border_style_for_state(state.border_state, reduced);
            }
        }
    }

    fn is_native_enabled(&self) -> bool {
        self.flags.native_overlay && self.spec.tier != LinuxOverlayTier::Unavailable
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x11_overlay_uses_argb32_override_redirect_shape_input_and_paired_hide() {
        let canvas = LinuxOverlayCanvas::with_session_and_flags(
            LinuxDesktopSession::X11,
            RuntimeFeatureFlags::default(),
        );
        let spec = canvas.surface_spec();
        assert_eq!(canvas.overlay_tier(), LinuxOverlayTier::Tier1FullNativeOverlay);
        assert_eq!(spec.backend, LinuxOverlayBackendKind::X11ShapeInput);
        assert!(spec.fullscreen_window_spawned);
        assert!(spec.override_redirect);
        assert!(spec.argb32_visual);
        assert!(spec.shape_input_empty_region);
        assert!(spec.requires_paired_hide_sync_before_capture);
        assert!(canvas.is_native_enabled());

        canvas
            .set_trust_border("x11-1", TrustBorderState::Drive)
            .expect("set border");
        assert!(canvas.hide_for_capture().expect("hide"));
        assert!(canvas.is_hidden_for_capture());
        canvas.restore_after_capture().expect("restore");
        assert!(!canvas.is_hidden_for_capture());
    }

    #[test]
    fn kde_and_wlroots_use_zwlr_layer_shell_overlay_with_empty_region_and_fractional_scale() {
        for session in [
            LinuxDesktopSession::WaylandKde,
            LinuxDesktopSession::WaylandWlroots,
        ] {
            let canvas =
                LinuxOverlayCanvas::with_session_and_flags(session, RuntimeFeatureFlags::default());
            let spec = canvas.surface_spec();
            assert_eq!(spec.tier, LinuxOverlayTier::Tier1FullNativeOverlay);
            assert_eq!(spec.backend, LinuxOverlayBackendKind::WaylandLayerShell);
            assert_eq!(spec.layer_shell_layer, Some(LayerShellLayer::Overlay));
            assert!(spec.empty_wl_input_region);
            assert!(spec.fractional_scale_enabled);
            assert!(!spec.requires_paired_hide_sync_before_capture);

            canvas.set_display_fractional_scale("wl-1", 150);
            canvas
                .set_trust_border("wl-1", TrustBorderState::Guide)
                .expect("set border");
            let st = canvas.display_state("wl-1").expect("state");
            assert!((st.scale_factor - 1.25).abs() < 1e-6);
            assert_eq!(st.border_state, TrustBorderState::Guide);
        }
    }

    #[test]
    fn gnome_wayland_enforces_tier2_degraded_hud_and_never_spawns_fullscreen_window() {
        let canvas = LinuxOverlayCanvas::with_session_and_flags(
            LinuxDesktopSession::WaylandGnome,
            RuntimeFeatureFlags::default(),
        );
        let spec = canvas.surface_spec();
        assert_eq!(canvas.overlay_tier(), LinuxOverlayTier::Tier2GnomeDegradedHud);
        assert_eq!(spec.backend, LinuxOverlayBackendKind::GnomeDegradedHud);
        assert!(
            !spec.fullscreen_window_spawned,
            "GNOME Wayland MUST NEVER spawn a broken fullscreen GTK window"
        );
        assert_eq!(spec.layer_shell_layer, None);

        canvas
            .set_trust_border("gnome-1", TrustBorderState::Drive)
            .expect("emit HUD status");
        canvas
            .set_shapes(
                "gnome-1",
                vec![CanvasShape::Point {
                    id: "p1".to_string(),
                    x: 100.0,
                    y: 200.0,
                    radius: 8.0,
                    color: CanvasColor::rgba(0.1, 0.8, 0.4, 1.0),
                    pulse: true,
                }],
            )
            .expect("update HUD shape count");

        let notice = canvas
            .gnome_hud_notice("gnome-1")
            .expect("GNOME degraded HUD notice emitted");
        assert_eq!(notice.tier, LinuxOverlayTier::Tier2GnomeDegradedHud);
        assert_eq!(notice.border_state, TrustBorderState::Drive);
        assert_eq!(notice.active_shape_count, 1);
        assert!(!notice.fullscreen_window_spawned);
        assert!(notice.message.contains("1 annotation"));
    }

    #[test]
    fn linux_overlay_honors_native_overlay_kill_switch_and_reduced_motion() {
        let disabled = LinuxOverlayCanvas::with_session_and_flags(
            LinuxDesktopSession::X11,
            RuntimeFeatureFlags {
                native_overlay: false,
                ..RuntimeFeatureFlags::default()
            },
        );
        assert!(!disabled.is_native_enabled());
        assert_eq!(
            disabled.set_trust_border("x11-1", TrustBorderState::Guide),
            Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY))
        );

        let canvas = LinuxOverlayCanvas::with_session_and_flags(
            LinuxDesktopSession::WaylandWlroots,
            RuntimeFeatureFlags::default(),
        );
        canvas.set_reduced_motion(true);
        canvas
            .set_trust_border("wl-1", TrustBorderState::Confirm)
            .expect("border");
        canvas
            .set_shapes(
                "wl-1",
                vec![CanvasShape::Point {
                    id: "pt".to_string(),
                    x: 50.0,
                    y: 50.0,
                    radius: 5.0,
                    color: CanvasColor::rgba(1.0, 0.5, 0.0, 1.0),
                    pulse: true,
                }],
            )
            .expect("shapes");
        let st = canvas.display_state("wl-1").expect("state");
        assert!(!st.border_style.animated_pulse);
        assert!(matches!(
            st.shapes.first(),
            Some(CanvasShape::Point { pulse: false, .. })
        ));
    }
}
