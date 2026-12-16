//! macOS Secure Event Input detection and fail-closed password rectangle redaction.
//!
//! Before encoding any captured display frame to JPEG or dispatching synthetic input:
//! - `is_secure_event_input_enabled()` queries Carbon `IsSecureEventInputEnabled()`.
//! - `mask_rgba_rects()` / `mask_frame_secure_rects()` blacks out all `AXSecureTextField`
//!   and `AXWebArea` password rectangles in-place before JPEG encoding.

use serde::{Deserialize, Serialize};

use crate::driver::CapturedFrame;

/// Pixel rectangle (in framebuffer coordinates) that must be masked before JPEG encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecureRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl SecureRect {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Classification of a sensitive accessibility surface requiring redaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecureFieldKind {
    AxSecureTextField,
    AxWebAreaPassword,
    SecureEventInput,
}

/// Fail-closed Accessibility role classifier for password/credential fields.
///
/// Returns `true` for `AXSecureTextField`, `AXWebArea` password subroles/hints,
/// or any unknown/empty role when `is_password_hint` is set.
pub fn should_redact_accessibility_role(
    role: &str,
    subrole: Option<&str>,
    is_password_hint: bool,
) -> bool {
    if is_password_hint {
        return true;
    }
    let role_trimmed = role.trim();
    if role_trimmed.eq_ignore_ascii_case("AXSecureTextField") {
        return true;
    }
    if let Some(sub) = subrole.map(str::trim) {
        if sub.eq_ignore_ascii_case("AXSecureTextField")
            || sub.eq_ignore_ascii_case("AXPasswordField")
            || (role_trimmed.eq_ignore_ascii_case("AXWebArea")
                && sub.to_ascii_lowercase().contains("password"))
        {
            return true;
        }
    }
    false
}

/// Query macOS Carbon `IsSecureEventInputEnabled()` to detect active OS password fields.
#[cfg(target_os = "macos")]
pub fn is_secure_event_input_enabled() -> bool {
    #[link(name = "Carbon", kind = "framework")]
    extern "C" {
        fn IsSecureEventInputEnabled() -> bool;
    }
    unsafe { IsSecureEventInputEnabled() }
}

#[cfg(not(target_os = "macos"))]
pub fn is_secure_event_input_enabled() -> bool {
    false
}

/// Black out every [`SecureRect`] in an RGBA8 or BGRA8 pixel buffer in-place (`[0, 0, 0, 255]`).
///
/// Clamps rectangles safely to `(width, height)` and skips invalid strides or truncated
/// buffers without panicking. Returns the total number of pixel writes performed.
pub fn mask_rgba_rects(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    stride: usize,
    rects: &[SecureRect],
) -> usize {
    if width == 0 || height == 0 || rects.is_empty() {
        return 0;
    }
    let min_stride = (width as usize).saturating_mul(4);
    if stride < min_stride {
        return 0;
    }
    let required = stride.saturating_mul(height as usize);
    if pixels.len() < required {
        return 0;
    }

    let mut masked_pixels = 0usize;
    for rect in rects {
        if rect.width == 0 || rect.height == 0 {
            continue;
        }
        let x0 = rect.x.min(width) as usize;
        let y0 = rect.y.min(height) as usize;
        let x1 = rect.x.saturating_add(rect.width).min(width) as usize;
        let y1 = rect.y.saturating_add(rect.height).min(height) as usize;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        for y in y0..y1 {
            let row_offset = y * stride;
            for x in x0..x1 {
                let idx = row_offset + x * 4;
                pixels[idx] = 0;
                pixels[idx + 1] = 0;
                pixels[idx + 2] = 0;
                pixels[idx + 3] = 255;
                masked_pixels += 1;
            }
        }
    }
    masked_pixels
}

/// Mask all [`SecureRect`] regions on a [`CapturedFrame`] before JPEG encoding.
pub fn mask_frame_secure_rects(frame: &mut CapturedFrame, rects: &[SecureRect]) -> usize {
    mask_rgba_rects(
        &mut frame.pixels,
        frame.width,
        frame.height,
        frame.stride,
        rects,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::PixelFormat;

    #[test]
    fn redacts_secure_accessibility_roles_fail_closed() {
        assert!(should_redact_accessibility_role(
            "AXSecureTextField",
            None,
            false
        ));
        assert!(should_redact_accessibility_role(
            "AXWebArea",
            Some("AXPasswordInput"),
            false
        ));
        assert!(should_redact_accessibility_role(
            "AXTextField",
            Some("AXSecureTextField"),
            false
        ));
        assert!(should_redact_accessibility_role("AXTextField", None, true));
        assert!(!should_redact_accessibility_role(
            "AXTextField",
            Some("AXSearchField"),
            false
        ));
        assert!(!should_redact_accessibility_role("AXWebArea", None, false));
    }

    #[test]
    fn mask_rgba_rects_blacks_out_exact_region_and_clamps_out_of_bounds() {
        let width = 8u32;
        let height = 6u32;
        let stride = (width * 4 + 8) as usize; // padded stride
        let mut buf = vec![200u8; stride * height as usize];

        let rects = [
            SecureRect::new(2, 1, 3, 2),   // interior 3x2 = 6 pixels
            SecureRect::new(6, 4, 10, 10), // clipped to 2x2 = 4 pixels
            SecureRect::new(20, 20, 5, 5), // completely out of bounds = 0 pixels
        ];
        let count = mask_rgba_rects(&mut buf, width, height, stride, &rects);
        assert_eq!(count, 10);

        // Unmasked pixel stays untouched.
        assert_eq!(&buf[0..4], &[200, 200, 200, 200]);

        // Masked interior pixel is opaque black.
        let masked_idx = stride + 2 * 4;
        assert_eq!(&buf[masked_idx..masked_idx + 4], &[0, 0, 0, 255]);

        // Masked clipped corner pixel is opaque black.
        let corner_idx = 5 * stride + 7 * 4;
        assert_eq!(&buf[corner_idx..corner_idx + 4], &[0, 0, 0, 255]);
    }

    #[test]
    fn mask_frame_secure_rects_masks_before_jpeg_encoding() {
        let mut frame = CapturedFrame {
            display_id: "main".to_string(),
            width: 16,
            height: 16,
            stride: 64,
            format: PixelFormat::Rgba8,
            pixels: vec![255u8; 16 * 16 * 4],
            timestamp_ms: 1,
            scale_factor: 1.0,
        };
        let masked = mask_frame_secure_rects(&mut frame, &[SecureRect::new(0, 0, 16, 16)]);
        assert_eq!(masked, 256);
        assert!(frame
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&px| px == [0, 0, 0, 255]));
        let jpeg = frame.encode_jpeg(72).expect("encode masked frame");
        assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
    }
}
