//! Shared schemas and cross-language contract types for PraisonAI Computer Use.

use serde::{Deserialize, Deserializer, Serialize};

/// Upper-32-bit `"PRAI"` marker used to tag synthetic HID events emitted by PraisonAI.
///
/// Combined with the emitting process ID via [`event_tag_for_pid`] so preemption
/// monitors can ignore our own synthetic input while still detecting real user
/// or third-party input immediately.
pub const PRAISONAI_EVENT_TAG_PREFIX: i64 = 0x5052_4149_0000_0000;

/// Minimum anti-clickjacking grace window (in milliseconds) before ConfirmPill
/// "Allow" becomes interactive.
pub const MIN_CONFIRM_GRACE_MS: u64 = 300;

/// Default confirmation timeout (in seconds) when omitted by a caller.
pub const DEFAULT_CONFIRM_TIMEOUT_S: f64 = 60.0;

/// Build a 64-bit synthetic event tag combining [`PRAISONAI_EVENT_TAG_PREFIX`] with `pid`.
pub const fn event_tag_for_pid(pid: u32) -> i64 {
    PRAISONAI_EVENT_TAG_PREFIX | (pid as i64)
}

/// Return `true` if `tag` carries the [`PRAISONAI_EVENT_TAG_PREFIX`] high-32-bit marker.
pub const fn is_praisonai_event_tag(tag: i64) -> bool {
    (tag & !0xFFFF_FFFF_i64) == PRAISONAI_EVENT_TAG_PREFIX
}

/// Extract the emitting PID from a PraisonAI event tag, or `None` if untagged.
pub const fn pid_from_event_tag(tag: i64) -> Option<u32> {
    if is_praisonai_event_tag(tag) {
        Some((tag & 0xFFFF_FFFF_i64) as u32)
    } else {
        None
    }
}

/// Normalized 2D anchor coordinate (`NORM1000` `[0.0, 1000.0]`).
///
/// Deserializes cleanly from both object form (`{"x": 500.0, "y": 400.0}`) and
/// 2-element array form (`[500.0, 400.0]`), and serializes canonically as an object.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct NormAnchor {
    pub x: f64,
    pub y: f64,
}

impl<'de> Deserialize<'de> for NormAnchor {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Helper {
            Object { x: f64, y: f64 },
            Tuple([f64; 2]),
        }

        match Helper::deserialize(deserializer)? {
            Helper::Object { x, y } => Ok(Self { x, y }),
            Helper::Tuple([x, y]) => Ok(Self { x, y }),
        }
    }
}

fn default_confirm_timeout_s() -> f64 {
    DEFAULT_CONFIRM_TIMEOUT_S
}

fn default_confirm_grace_ms() -> u64 {
    MIN_CONFIRM_GRACE_MS
}

/// Unified `ConfirmPill` payload bridging Python safety requests and Desktop overlay rendering.
///
/// Supports both Python-side fields (`request_id`, `reason`, `app_name`, `anchor_norm`,
/// `timeout_s`, `display_id`) and Overlay-side fields (`action_id`, `summary`, `target_app`,
/// `x`, `y`, `grace_ms`, `locale`, `session_sigil`) in a single contract struct.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfirmPillPayload {
    // Python side fields
    #[serde(default)]
    pub request_id: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub app_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_norm: Option<NormAnchor>,
    #[serde(default = "default_confirm_timeout_s")]
    pub timeout_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_id: Option<String>,

    // Overlay side fields
    #[serde(default)]
    pub action_id: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub target_app: String,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
    #[serde(default = "default_confirm_grace_ms")]
    pub grace_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    #[serde(default)]
    pub session_sigil: String,
}

impl ConfirmPillPayload {
    /// Return the primary identifier (`request_id`, falling back to `action_id`).
    pub fn effective_id(&self) -> &str {
        if !self.request_id.is_empty() {
            &self.request_id
        } else {
            &self.action_id
        }
    }

    /// Return the human-readable prompt (`summary`, falling back to `reason`).
    pub fn effective_summary(&self) -> &str {
        if !self.summary.is_empty() {
            &self.summary
        } else {
            &self.reason
        }
    }

    /// Return the target application name (`target_app`, falling back to `app_name`).
    pub fn effective_app(&self) -> &str {
        if !self.target_app.is_empty() {
            &self.target_app
        } else {
            &self.app_name
        }
    }

    /// Synchronize paired Python/Overlay fields and enforce the 300 ms grace floor.
    pub fn normalized(mut self) -> Self {
        if self.request_id.is_empty() && !self.action_id.is_empty() {
            self.request_id = self.action_id.clone();
        } else if self.action_id.is_empty() && !self.request_id.is_empty() {
            self.action_id = self.request_id.clone();
        }

        if self.summary.is_empty() && !self.reason.is_empty() {
            self.summary = self.reason.clone();
        } else if self.reason.is_empty() && !self.summary.is_empty() {
            self.reason = self.summary.clone();
        }

        if self.target_app.is_empty() && !self.app_name.is_empty() {
            self.target_app = self.app_name.clone();
        } else if self.app_name.is_empty() && !self.target_app.is_empty() {
            self.app_name = self.target_app.clone();
        }

        self.grace_ms = self.grace_ms.max(MIN_CONFIRM_GRACE_MS);
        if !self.timeout_s.is_finite() || self.timeout_s <= 0.0 {
            self.timeout_s = DEFAULT_CONFIRM_TIMEOUT_S;
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn event_tag_encodes_and_decodes_pid() {
        assert_eq!(PRAISONAI_EVENT_TAG_PREFIX, 0x5052_4149_0000_0000);
        let tag = event_tag_for_pid(42_123);
        assert_eq!(tag, 0x5052_4149_0000_a48b);
        assert!(is_praisonai_event_tag(tag));
        assert_eq!(pid_from_event_tag(tag), Some(42_123));

        let max_tag = event_tag_for_pid(u32::MAX);
        assert!(is_praisonai_event_tag(max_tag));
        assert_eq!(pid_from_event_tag(max_tag), Some(u32::MAX));

        assert!(!is_praisonai_event_tag(0));
        assert_eq!(pid_from_event_tag(0x1234), None);
    }

    #[test]
    fn confirm_pill_payload_supports_python_only_and_overlay_only_inputs() {
        let py_json = r#"{
            "request_id": "req-42",
            "reason": "Send email to finance@example.com",
            "app_name": "Mail",
            "anchor_norm": [512.5, 240.0],
            "timeout_s": 45.0,
            "display_id": "display-1"
        }"#;
        let from_py = serde_json::from_str::<ConfirmPillPayload>(py_json)
            .expect("parse Python payload")
            .normalized();
        assert_eq!(from_py.request_id, "req-42");
        assert_eq!(from_py.action_id, "req-42");
        assert_eq!(from_py.summary, "Send email to finance@example.com");
        assert_eq!(from_py.target_app, "Mail");
        assert_eq!(
            from_py.anchor_norm,
            Some(NormAnchor { x: 512.5, y: 240.0 })
        );
        assert_eq!(from_py.timeout_s, 45.0);
        assert_eq!(from_py.display_id.as_deref(), Some("display-1"));
        assert_eq!(from_py.grace_ms, MIN_CONFIRM_GRACE_MS);

        let overlay_json = r#"{
            "action_id": "act-9",
            "summary": "Click Submit",
            "target_app": "Safari",
            "x": 400.0,
            "y": 300.0,
            "grace_ms": 50,
            "locale": "en-US",
            "session_sigil": "A7F2"
        }"#;
        let from_overlay = serde_json::from_str::<ConfirmPillPayload>(overlay_json)
            .expect("parse Overlay payload")
            .normalized();
        assert_eq!(from_overlay.request_id, "act-9");
        assert_eq!(from_overlay.reason, "Click Submit");
        assert_eq!(from_overlay.app_name, "Safari");
        assert_eq!(from_overlay.x, 400.0);
        assert_eq!(from_overlay.y, 300.0);
        assert_eq!(from_overlay.grace_ms, MIN_CONFIRM_GRACE_MS);
        assert_eq!(from_overlay.locale.as_deref(), Some("en-US"));
        assert_eq!(from_overlay.session_sigil, "A7F2");
        assert_eq!(from_overlay.timeout_s, DEFAULT_CONFIRM_TIMEOUT_S);
    }

    #[test]
    fn confirm_pill_golden_fixture_roundtrip() {
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/contracts/confirm_pill_request.json");
        let raw = std::fs::read_to_string(&fixture_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", fixture_path.display()));
        let parsed: ConfirmPillPayload =
            serde_json::from_str(&raw).expect("parse confirm_pill_request.json");
        assert_eq!(parsed.effective_id(), "req-confirm-001");
        assert_eq!(parsed.request_id, parsed.action_id);
        assert_eq!(parsed.reason, parsed.summary);
        assert_eq!(parsed.app_name, parsed.target_app);
        assert!(parsed.grace_ms >= MIN_CONFIRM_GRACE_MS);
        assert_eq!(
            parsed.anchor_norm,
            Some(NormAnchor { x: 500.0, y: 400.0 })
        );
        assert_eq!(parsed.display_id.as_deref(), Some("display-main"));
        assert_eq!(parsed.locale.as_deref(), Some("en-US"));
        assert_eq!(parsed.session_sigil, "A7F2");

        let expected_value: serde_json::Value =
            serde_json::from_str(&raw).expect("parse raw json value");
        let reserialized_value =
            serde_json::to_value(&parsed).expect("serialize ConfirmPillPayload");
        assert_eq!(reserialized_value, expected_value);
    }
}
