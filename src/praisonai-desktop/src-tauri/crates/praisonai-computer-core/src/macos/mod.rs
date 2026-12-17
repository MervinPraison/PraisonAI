//! macOS native hot path: ScreenCaptureKit/CoreGraphics capture, tagged `CGEvent` input,
//! UTF-16 surrogate-safe keyboard chunking, passive `kCGEventTapOptionListenOnly` preemption,
//! 4-state SkyLight TCC permissions, Secure Event Input masking, and `CALayer` overlay canvas.

pub mod canvas_layer;
pub mod capture;
pub mod input;
pub mod keyboard;
pub mod permissions;
pub mod security;
pub mod tap;
