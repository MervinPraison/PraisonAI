//! Native macOS `NSPanel` + `CALayer` / `CAShapeLayer` overlay canvas state & renderer spec.
//!
//! Renders the 1.5px 4-state perimeter trust border (`guide` / `confirm` / `drive` / `paused`)
//! and 2D annotations (`Box`, `Circle`, `Ellipse`, `Point`, `Caption`) per display without
//! spinning up a WebView. Respects:
//! - `PRAISONAI_NATIVE_OVERLAY=0` kill-switch (returns `DisabledByFlag` so the shell cleanly
//!   falls back to the Stage 2A WebView canvas).
//! - macOS `prefers_reduced_motion` (`NSWorkspace.accessibilityDisplayShouldReduceMotion`).
//! - Multi-monitor `display_id` tracking.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::driver::{
    CanvasColor, CanvasShape, DriverError, NativeOverlayCanvas, RuntimeFeatureFlags,
    TrustBorderState, ENV_NATIVE_OVERLAY,
};

/// Perimeter trust border thickness in macOS points (`1.5 pt`).
pub const TRUST_BORDER_WIDTH_PT: f64 = 1.5;

/// Default corner radius applied to the perimeter `CALayer` border.
pub const TRUST_BORDER_CORNER_RADIUS_PT: f64 = 10.0;

/// macOS `NSPanel` window level used for click-through native `CALayer` canvases.
pub const NATIVE_CANVAS_PANEL_LEVEL: isize = 1000;

/// Pure visual specification applied to a display's root `CALayer` / `CAShapeLayer`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BorderLayerStyle {
    pub state: TrustBorderState,
    pub stroke_width_pt: f64,
    pub corner_radius_pt: f64,
    pub color: CanvasColor,
    pub opacity: f32,
    pub animated_pulse: bool,
}

/// Resolve the exact 1.5pt border styling for a [`TrustBorderState`], disabling motion/pulse
/// effects whenever `prefers_reduced_motion` is `true`.
pub const fn border_style_for_state(
    state: TrustBorderState,
    prefers_reduced_motion: bool,
) -> BorderLayerStyle {
    match state {
        TrustBorderState::Idle => BorderLayerStyle {
            state,
            stroke_width_pt: 0.0,
            corner_radius_pt: TRUST_BORDER_CORNER_RADIUS_PT,
            color: CanvasColor::rgba(0.0, 0.0, 0.0, 0.0),
            opacity: 0.0,
            animated_pulse: false,
        },
        TrustBorderState::Guide => BorderLayerStyle {
            state,
            stroke_width_pt: TRUST_BORDER_WIDTH_PT,
            corner_radius_pt: TRUST_BORDER_CORNER_RADIUS_PT,
            color: CanvasColor::rgba(0.23, 0.51, 0.96, 0.92), // Blue (#3B82F6)
            opacity: 1.0,
            animated_pulse: !prefers_reduced_motion,
        },
        TrustBorderState::Confirm => BorderLayerStyle {
            state,
            stroke_width_pt: TRUST_BORDER_WIDTH_PT,
            corner_radius_pt: TRUST_BORDER_CORNER_RADIUS_PT,
            color: CanvasColor::rgba(0.96, 0.62, 0.04, 0.95), // Amber (#F59E0B)
            opacity: 1.0,
            animated_pulse: !prefers_reduced_motion,
        },
        TrustBorderState::Drive => BorderLayerStyle {
            state,
            stroke_width_pt: TRUST_BORDER_WIDTH_PT,
            corner_radius_pt: TRUST_BORDER_CORNER_RADIUS_PT,
            color: CanvasColor::rgba(0.06, 0.73, 0.51, 0.95), // Emerald (#10B981)
            opacity: 1.0,
            animated_pulse: !prefers_reduced_motion,
        },
        TrustBorderState::Paused => BorderLayerStyle {
            state,
            stroke_width_pt: TRUST_BORDER_WIDTH_PT,
            corner_radius_pt: TRUST_BORDER_CORNER_RADIUS_PT,
            color: CanvasColor::rgba(0.58, 0.64, 0.72, 0.85), // Slate (#94A3B8)
            opacity: 0.85,
            animated_pulse: false,
        },
    }
}

/// Per-display native `NSPanel` + `CALayer` / `CAShapeLayer` retained rendering state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayCanvasLayerState {
    pub display_id: String,
    pub border_state: TrustBorderState,
    pub border_style: BorderLayerStyle,
    pub shapes: Vec<CanvasShape>,
    pub revision: u64,
}

impl DisplayCanvasLayerState {
    fn new(display_id: String, reduced_motion: bool) -> Self {
        Self {
            display_id,
            border_state: TrustBorderState::Idle,
            border_style: border_style_for_state(TrustBorderState::Idle, reduced_motion),
            shapes: Vec::new(),
            revision: 0,
        }
    }
}

/// Query macOS `NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion`.
#[cfg(target_os = "macos")]
pub fn system_prefers_reduced_motion() -> bool {
    objc2_app_kit::NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion()
}

#[cfg(not(target_os = "macos"))]
pub fn system_prefers_reduced_motion() -> bool {
    false
}

/// Apply a [`BorderLayerStyle`] onto a live Core Animation `CALayer` and `CAShapeLayer`.
#[cfg(target_os = "macos")]
pub fn apply_border_style_to_ca_layers(
    border_layer: &objc2_quartz_core::CALayer,
    shape_layer: Option<&objc2_quartz_core::CAShapeLayer>,
    style: BorderLayerStyle,
) {
    use objc2_core_graphics::CGColor;

    border_layer.setBorderWidth(style.stroke_width_pt);
    border_layer.setCornerRadius(style.corner_radius_pt);
    border_layer.setOpacity(style.opacity);

    let cg_color = CGColor::new_generic_rgb(
        f64::from(style.color.r),
        f64::from(style.color.g),
        f64::from(style.color.b),
        f64::from(style.color.a),
    );
    border_layer.setBorderColor(Some(&cg_color));

    if let Some(shape) = shape_layer {
        shape.setLineWidth(style.stroke_width_pt);
        shape.setStrokeColor(Some(&cg_color));
        shape.setOpacity(style.opacity);
    }
}

/// Create an initialized `(CALayer, CAShapeLayer)` pair configured for the given border style.
#[cfg(target_os = "macos")]
pub fn build_ca_overlay_layer_pair(
    style: BorderLayerStyle,
) -> (
    objc2::rc::Retained<objc2_quartz_core::CALayer>,
    objc2::rc::Retained<objc2_quartz_core::CAShapeLayer>,
) {
    use objc2_quartz_core::{CALayer, CAShapeLayer};

    let root = CALayer::layer();
    let shape = CAShapeLayer::layer();
    apply_border_style_to_ca_layers(&root, Some(&shape), style);
    (root, shape)
}

/// Multi-monitor macOS native `NSPanel` + `CALayer` / `CAShapeLayer` overlay canvas.
pub struct MacOverlayCanvas {
    flags: RuntimeFeatureFlags,
    prefers_reduced_motion: AtomicBool,
    displays: Mutex<HashMap<String, DisplayCanvasLayerState>>,
}

impl Default for MacOverlayCanvas {
    fn default() -> Self {
        Self::new()
    }
}

impl MacOverlayCanvas {
    pub fn new() -> Self {
        Self::with_flags(
            RuntimeFeatureFlags::from_env(),
            system_prefers_reduced_motion(),
        )
    }

    pub fn with_flags(flags: RuntimeFeatureFlags, prefers_reduced_motion: bool) -> Self {
        Self {
            flags,
            prefers_reduced_motion: AtomicBool::new(prefers_reduced_motion),
            displays: Mutex::new(HashMap::new()),
        }
    }

    /// Return whether reduced motion is currently active on this canvas.
    pub fn prefers_reduced_motion(&self) -> bool {
        self.prefers_reduced_motion.load(Ordering::SeqCst)
    }

    /// Snapshot the current layer state for `display_id`, if tracked.
    pub fn display_state(&self, display_id: &str) -> Option<DisplayCanvasLayerState> {
        self.displays.lock().ok()?.get(display_id).cloned()
    }

    /// Return all currently tracked multi-monitor display IDs (sorted deterministically).
    pub fn tracked_display_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .displays
            .lock()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        ids.sort();
        ids
    }
}

impl NativeOverlayCanvas for MacOverlayCanvas {
    fn set_trust_border(
        &self,
        display_id: &str,
        state: TrustBorderState,
    ) -> Result<(), DriverError> {
        if !self.flags.native_overlay {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY));
        }
        if display_id.trim().is_empty() {
            return Err(DriverError::InvalidInput(
                "display_id must not be empty".to_string(),
            ));
        }

        let reduced = self.prefers_reduced_motion();
        let style = border_style_for_state(state, reduced);
        let mut guard = self
            .displays
            .lock()
            .map_err(|_| DriverError::Backend("overlay display map lock poisoned".to_string()))?;
        let entry = guard
            .entry(display_id.to_string())
            .or_insert_with(|| DisplayCanvasLayerState::new(display_id.to_string(), reduced));
        entry.border_state = state;
        entry.border_style = style;
        entry.revision = entry.revision.saturating_add(1);
        Ok(())
    }

    fn set_shapes(&self, display_id: &str, shapes: Vec<CanvasShape>) -> Result<(), DriverError> {
        if !self.flags.native_overlay {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY));
        }
        if display_id.trim().is_empty() {
            return Err(DriverError::InvalidInput(
                "display_id must not be empty".to_string(),
            ));
        }

        let reduced = self.prefers_reduced_motion();
        let sanitized: Vec<CanvasShape> = if reduced {
            shapes
                .into_iter()
                .map(|shape| match shape {
                    CanvasShape::Point {
                        id,
                        x,
                        y,
                        radius,
                        color,
                        ..
                    } => CanvasShape::Point {
                        id,
                        x,
                        y,
                        radius,
                        color,
                        pulse: false,
                    },
                    other => other,
                })
                .collect()
        } else {
            shapes
        };

        let mut guard = self
            .displays
            .lock()
            .map_err(|_| DriverError::Backend("overlay display map lock poisoned".to_string()))?;
        let entry = guard
            .entry(display_id.to_string())
            .or_insert_with(|| DisplayCanvasLayerState::new(display_id.to_string(), reduced));
        entry.shapes = sanitized;
        entry.revision = entry.revision.saturating_add(1);
        Ok(())
    }

    fn clear(&self) -> Result<(), DriverError> {
        let mut guard = self
            .displays
            .lock()
            .map_err(|_| DriverError::Backend("overlay display map lock poisoned".to_string()))?;
        guard.clear();
        Ok(())
    }

    fn set_reduced_motion(&self, reduced: bool) {
        self.prefers_reduced_motion.store(reduced, Ordering::SeqCst);
        if let Ok(mut guard) = self.displays.lock() {
            for entry in guard.values_mut() {
                entry.border_style = border_style_for_state(entry.border_state, reduced);
                if reduced {
                    for shape in &mut entry.shapes {
                        if let CanvasShape::Point { pulse, .. } = shape {
                            *pulse = false;
                        }
                    }
                }
                entry.revision = entry.revision.saturating_add(1);
            }
        }
    }

    fn is_native_enabled(&self) -> bool {
        self.flags.native_overlay
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_state_border_is_1_5pt_and_honors_reduced_motion() {
        for state in [
            TrustBorderState::Guide,
            TrustBorderState::Confirm,
            TrustBorderState::Drive,
            TrustBorderState::Paused,
        ] {
            let normal = border_style_for_state(state, false);
            assert_eq!(normal.stroke_width_pt, 1.5);
            let reduced = border_style_for_state(state, true);
            assert_eq!(reduced.stroke_width_pt, 1.5);
            assert!(!reduced.animated_pulse);
        }

        assert!(border_style_for_state(TrustBorderState::Drive, false).animated_pulse);
        assert!(!border_style_for_state(TrustBorderState::Idle, false).animated_pulse);
        assert_eq!(
            border_style_for_state(TrustBorderState::Idle, false).stroke_width_pt,
            0.0
        );
    }

    #[test]
    fn canvas_tracks_multiple_displays_and_sanitizes_pulse_under_reduced_motion() {
        let canvas = MacOverlayCanvas::with_flags(RuntimeFeatureFlags::default(), false);
        assert!(canvas.is_native_enabled());

        canvas
            .set_trust_border("display-1", TrustBorderState::Drive)
            .unwrap();
        canvas
            .set_trust_border("display-2", TrustBorderState::Confirm)
            .unwrap();
        canvas
            .set_shapes(
                "display-1",
                vec![CanvasShape::Point {
                    id: "pt-1".to_string(),
                    x: 100.0,
                    y: 200.0,
                    radius: 8.0,
                    color: CanvasColor::rgba(0.0, 1.0, 0.5, 1.0),
                    pulse: true,
                }],
            )
            .unwrap();

        assert_eq!(
            canvas.tracked_display_ids(),
            vec!["display-1".to_string(), "display-2".to_string()]
        );
        let d1 = canvas.display_state("display-1").unwrap();
        assert!(d1.border_style.animated_pulse);
        assert_eq!(d1.shapes.len(), 1);

        canvas.set_reduced_motion(true);
        let d1_reduced = canvas.display_state("display-1").unwrap();
        assert!(!d1_reduced.border_style.animated_pulse);
        match &d1_reduced.shapes[0] {
            CanvasShape::Point { pulse, .. } => assert!(!pulse),
            other => panic!("expected Point shape, got {other:?}"),
        }

        canvas.clear().unwrap();
        assert!(canvas.tracked_display_ids().is_empty());
    }

    #[test]
    fn canvas_respects_native_overlay_kill_switch() {
        let flags = RuntimeFeatureFlags {
            native_overlay: false,
            native_driver: true,
            aec_enabled: true,
        };
        let canvas = MacOverlayCanvas::with_flags(flags, false);
        assert!(!canvas.is_native_enabled());
        assert_eq!(
            canvas.set_trust_border("display-1", TrustBorderState::Guide),
            Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY))
        );
        assert_eq!(
            canvas.set_shapes("display-1", vec![]),
            Err(DriverError::DisabledByFlag(ENV_NATIVE_OVERLAY))
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn core_animation_layer_pair_applies_1_5pt_border_on_macos() {
        let style = border_style_for_state(TrustBorderState::Drive, false);
        let (root, shape) = build_ca_overlay_layer_pair(style);
        assert!((root.borderWidth() - 1.5).abs() < 1e-6);
        assert!((shape.lineWidth() - 1.5).abs() < 1e-6);
        assert!((root.opacity() - 1.0).abs() < 1e-6);
    }
}
