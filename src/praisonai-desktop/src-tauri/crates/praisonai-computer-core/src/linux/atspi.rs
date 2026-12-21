//! Pure-Rust `zbus` AT-SPI2 accessibility helpers and fail-closed privacy scrubbing.
//!
//! Features:
//! - [`AtSpiNode`] tree representation with bounding boxes, states, and attributes.
//! - Fail-closed [`scrub_atspi_nodes`] redacting any `ROLE_PASSWORD_TEXT`, `PRIVATE`,
//!   or explicit password/pin/otp/secret attribute node (and all descendants) before leaving
//!   the driver boundary (without falsely redacting `ATSPI_STATE_SENSITIVE`, which in
//!   ATK/GTK/Qt/AT-SPI2 means "widget is enabled / interactive").
//! - Secret bounding-box extraction ([`extract_secret_bounds`]) so captured frames can
//!   mask credential fields in pixels.
//! - Lazy `org.a11y.Status.IsEnabled = true` wake helper on `#[cfg(target_os = "linux")]`
//!   using pure-Rust `zbus` (zero `libatspi` C linkage).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::driver::DriverError;

/// Canonical redaction placeholder written into scrubbed secret fields.
pub const ATSPI_REDACTED_PLACEHOLDER: &str = "[REDACTED]";

/// AT-SPI2 numeric role ID for `ATSPI_ROLE_PASSWORD_TEXT`.
pub const ATSPI_ROLE_PASSWORD_TEXT_ID: u32 = 39;

/// Axis-aligned accessibility node bounding rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtSpiRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl AtSpiRect {
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Normalized AT-SPI2 accessibility tree node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtSpiNode {
    pub id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default)]
    pub states: Vec<String>,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<AtSpiRect>,
    #[serde(default)]
    pub children: Vec<AtSpiNode>,
    #[serde(default)]
    pub redacted: bool,
}

impl AtSpiNode {
    /// Convenience builder for creating a leaf/container AT-SPI2 node.
    pub fn new(id: impl Into<String>, role: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            role: role.into(),
            name: None,
            text: None,
            value: None,
            states: Vec::new(),
            attributes: BTreeMap::new(),
            bounds: None,
            children: Vec::new(),
            redacted: false,
        }
    }
}

/// Normalize a role/state identifier to ASCII lowercase with separators collapsed to `_`.
fn normalize_token(raw: &str) -> String {
    raw.trim()
        .chars()
        .map(|c| {
            if c == '-' || c == ' ' {
                '_'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

/// Fail-closed classifier returning `true` when an [`AtSpiNode`] represents a password
/// or private surface that must be scrubbed before serialization or transmission.
///
/// Matches:
/// - `ROLE_PASSWORD_TEXT` / `password text` / `password_text` / numeric `"39"`
/// - `PRIVATE` / `STATE_PRIVATE` / `ATSPI_STATE_PRIVATE`
/// - Explicit HTML/GTK/ARIA attributes marking password, pin, otp, secret, or private inputs
///
/// NOTE: `ATSPI_STATE_SENSITIVE` (`STATE_SENSITIVE`) in ATK/GTK/Qt/AT-SPI2 means
/// *"widget is enabled / interactive"*, NOT confidential, and is intentionally NOT matched.
pub fn is_secret_atspi_node(node: &AtSpiNode) -> bool {
    let role_norm = normalize_token(&node.role);
    if matches!(
        role_norm.as_str(),
        "role_password_text"
            | "atspi_role_password_text"
            | "password_text"
            | "password"
            | "password_field"
            | "39"
    ) || role_norm.contains("password")
    {
        return true;
    }

    for state in &node.states {
        let state_norm = normalize_token(state);
        if matches!(
            state_norm.as_str(),
            "private" | "state_private" | "atspi_state_private" | "password"
        ) {
            return true;
        }
    }

    for (raw_k, raw_v) in &node.attributes {
        let key = normalize_token(raw_k);
        let val = normalize_token(raw_v);
        if matches!(
            key.as_str(),
            "private" | "state_private" | "password" | "pin" | "otp" | "secret"
        ) && !matches!(val.as_str(), "false" | "0" | "no" | "off")
        {
            return true;
        }
        if matches!(
            key.as_str(),
            "text_input_type" | "purpose" | "html:type" | "type" | "input_purpose"
        ) && matches!(val.as_str(), "password" | "pin" | "otp" | "secret" | "private")
        {
            return true;
        }
    }

    false
}

/// Fail-closed recursive scrubber for a slice of [`AtSpiNode`]s.
///
/// Any node classified as secret (`ROLE_PASSWORD_TEXT`, `PRIVATE`, or explicit
/// password/pin/otp/secret attributes) — as well as all of its descendants — has its `name`,
/// `text`, `value`, and `attributes` redacted so secret contents can never leak into prompts,
/// logs, or IPC payloads. Structural `id`, `role`, `states`, and `bounds` remain intact so
/// callers can still mask the corresponding pixel regions.
pub fn scrub_atspi_nodes(nodes: &[AtSpiNode]) -> Vec<AtSpiNode> {
    nodes
        .iter()
        .map(|node| scrub_atspi_node_recursive(node, false))
        .collect()
}

fn scrub_atspi_node_recursive(node: &AtSpiNode, inherited_secret: bool) -> AtSpiNode {
    let secret = inherited_secret || is_secret_atspi_node(node);
    let children = node
        .children
        .iter()
        .map(|child| scrub_atspi_node_recursive(child, secret))
        .collect();

    if !secret {
        return AtSpiNode {
            id: node.id.clone(),
            role: node.role.clone(),
            name: node.name.clone(),
            text: node.text.clone(),
            value: node.value.clone(),
            states: node.states.clone(),
            attributes: node.attributes.clone(),
            bounds: node.bounds,
            children,
            redacted: node.redacted,
        };
    }

    let mut scrubbed_attrs = BTreeMap::new();
    scrubbed_attrs.insert("redacted".to_string(), "true".to_string());

    AtSpiNode {
        id: node.id.clone(),
        role: node.role.clone(),
        name: node
            .name
            .as_ref()
            .map(|_| ATSPI_REDACTED_PLACEHOLDER.to_string()),
        text: node
            .text
            .as_ref()
            .map(|_| ATSPI_REDACTED_PLACEHOLDER.to_string()),
        value: node
            .value
            .as_ref()
            .map(|_| ATSPI_REDACTED_PLACEHOLDER.to_string()),
        states: node.states.clone(),
        attributes: scrubbed_attrs,
        bounds: node.bounds,
        children,
        redacted: true,
    }
}

/// Extract bounding boxes for every secret node in an AT-SPI2 tree so screenshots can
/// black out credential surfaces before JPEG encoding.
pub fn extract_secret_bounds(nodes: &[AtSpiNode]) -> Vec<AtSpiRect> {
    let mut rects = Vec::new();
    collect_secret_bounds(nodes, false, &mut rects);
    rects
}

fn collect_secret_bounds(nodes: &[AtSpiNode], inherited_secret: bool, out: &mut Vec<AtSpiRect>) {
    for node in nodes {
        let secret = inherited_secret || is_secret_atspi_node(node);
        if secret {
            if let Some(bounds) = node.bounds {
                if bounds.width > 0 && bounds.height > 0 {
                    out.push(bounds);
                }
            }
        }
        collect_secret_bounds(&node.children, secret, out);
    }
}

/// Returns `true` if any node in the tree is a secret/password/private surface.
pub fn contains_secret_atspi_node(nodes: &[AtSpiNode]) -> bool {
    nodes
        .iter()
        .any(|node| is_secret_atspi_node(node) || contains_secret_atspi_node(&node.children))
}

/// Lazy AT-SPI2 bus wake helper (`org.a11y.Status.IsEnabled = true`) using pure-Rust `zbus`.
///
/// On Linux desktops (GNOME, KDE, wlroots), applications often defer exposing their AT-SPI2
/// tree until `org.a11y.Status.IsEnabled` is toggled to `true` on the session bus.
/// Returns `Ok(true)` if AT-SPI2 was already enabled or successfully woken.
#[cfg(target_os = "linux")]
pub async fn ensure_atspi_a11y_enabled() -> Result<bool, DriverError> {
    use zbus::zvariant::{OwnedValue, Value};

    let conn = zbus::Connection::session()
        .await
        .map_err(|e| DriverError::Backend(format!("failed to connect to session D-Bus: {e}")))?;

    let get_reply = conn
        .call_method(
            Some("org.a11y.Bus"),
            "/org/a11y/bus",
            Some("org.freedesktop.DBus.Properties"),
            "Get",
            &("org.a11y.Status", "IsEnabled"),
        )
        .await
        .map_err(|e| {
            DriverError::Backend(format!(
                "failed to query org.a11y.Status.IsEnabled via zbus: {e}"
            ))
        })?;

    let current: OwnedValue = get_reply
        .body()
        .deserialize()
        .map_err(|e| DriverError::Backend(format!("invalid org.a11y.Status reply: {e}")))?;

    if matches!(bool::try_from(current), Ok(true)) {
        return Ok(true);
    }

    conn.call_method(
        Some("org.a11y.Bus"),
        "/org/a11y/bus",
        Some("org.freedesktop.DBus.Properties"),
        "Set",
        &("org.a11y.Status", "IsEnabled", Value::Bool(true)),
    )
    .await
    .map_err(|e| {
        DriverError::Backend(format!(
            "failed to set org.a11y.Status.IsEnabled = true via zbus: {e}"
        ))
    })?;

    Ok(true)
}

/// Non-Linux stub for [`ensure_atspi_a11y_enabled`].
#[cfg(not(target_os = "linux"))]
pub async fn ensure_atspi_a11y_enabled() -> Result<bool, DriverError> {
    Err(DriverError::Unsupported(
        "AT-SPI2 org.a11y.Status wake is only available on Linux".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrub_atspi_nodes_redacts_password_and_private_without_false_redacting_state_sensitive() {
        let mut pwd = AtSpiNode::new("n1", "ROLE_PASSWORD_TEXT");
        pwd.name = Some("Vault Passphrase".to_string());
        pwd.text = Some("correct-horse-battery-staple".to_string());
        pwd.value = Some("correct-horse-battery-staple".to_string());
        pwd.bounds = Some(AtSpiRect::new(100, 200, 300, 36));

        // Normal enabled text field carrying ATSPI_STATE_SENSITIVE (means enabled/interactive).
        let mut enabled_text = AtSpiNode::new("n2", "text");
        enabled_text.states = vec![
            "STATE_SENSITIVE".to_string(),
            "ATSPI_STATE_SENSITIVE".to_string(),
            "sensitive".to_string(),
            "focused".to_string(),
        ];
        enabled_text.text = Some("search query hello".to_string());
        enabled_text.bounds = Some(AtSpiRect::new(100, 260, 300, 36));

        let mut private_parent = AtSpiNode::new("n3", "panel");
        private_parent.states = vec!["PRIVATE".to_string()];
        private_parent.attributes.insert(
            "secret-hint".to_string(),
            "one-time-recovery-code".to_string(),
        );
        let mut private_child = AtSpiNode::new("n3-child", "label");
        private_child.text = Some("482910".to_string());
        private_parent.children.push(private_child);

        // Normal enabled push button carrying STATE_SENSITIVE must NOT be redacted.
        let mut benign = AtSpiNode::new("n4", "push button");
        benign.states = vec!["STATE_SENSITIVE".to_string(), "enabled".to_string()];
        benign.name = Some("Sign In".to_string());
        benign.text = Some("Sign In".to_string());
        benign.bounds = Some(AtSpiRect::new(100, 320, 120, 40));

        // Explicit OTP attribute IS redacted fail-closed.
        let mut otp_input = AtSpiNode::new("n5", "entry");
        otp_input
            .attributes
            .insert("input_purpose".to_string(), "otp".to_string());
        otp_input.text = Some("918273".to_string());
        otp_input.bounds = Some(AtSpiRect::new(100, 380, 160, 36));

        let scrubbed =
            scrub_atspi_nodes(&[pwd, enabled_text, private_parent, benign, otp_input]);
        assert_eq!(scrubbed.len(), 5);

        // Password field redacted
        assert!(scrubbed[0].redacted);
        assert_eq!(scrubbed[0].name.as_deref(), Some(ATSPI_REDACTED_PLACEHOLDER));
        assert_eq!(scrubbed[0].text.as_deref(), Some(ATSPI_REDACTED_PLACEHOLDER));
        assert_eq!(
            scrubbed[0].value.as_deref(),
            Some(ATSPI_REDACTED_PLACEHOLDER)
        );
        assert_eq!(scrubbed[0].bounds, Some(AtSpiRect::new(100, 200, 300, 36)));

        // Normal enabled text field with STATE_SENSITIVE is NOT redacted
        assert!(!scrubbed[1].redacted);
        assert_eq!(scrubbed[1].text.as_deref(), Some("search query hello"));

        // PRIVATE container AND descendant redacted fail-closed
        assert!(scrubbed[2].redacted);
        assert!(!scrubbed[2].attributes.contains_key("secret-hint"));
        assert_eq!(
            scrubbed[2].attributes.get("redacted").map(String::as_str),
            Some("true")
        );
        assert!(scrubbed[2].children[0].redacted);
        assert_eq!(
            scrubbed[2].children[0].text.as_deref(),
            Some(ATSPI_REDACTED_PLACEHOLDER)
        );

        // Benign enabled button with STATE_SENSITIVE untouched
        assert!(!scrubbed[3].redacted);
        assert_eq!(scrubbed[3].name.as_deref(), Some("Sign In"));
        assert_eq!(scrubbed[3].text.as_deref(), Some("Sign In"));

        // Explicit OTP attribute redacted
        assert!(scrubbed[4].redacted);
        assert_eq!(scrubbed[4].text.as_deref(), Some(ATSPI_REDACTED_PLACEHOLDER));

        // Serialized payload must never leak any secret substring
        let json = serde_json::to_string(&scrubbed).expect("serialize scrubbed tree");
        for leaked in [
            "correct-horse-battery-staple",
            "one-time-recovery-code",
            "482910",
            "918273",
        ] {
            assert!(!json.contains(leaked), "leaked secret `{leaked}` in output");
        }
        assert!(json.contains("search query hello"));
        assert!(json.contains("Sign In"));
    }

    #[test]
    fn extract_secret_bounds_and_attribute_detection() {
        let mut web_pwd = AtSpiNode::new("w1", "entry");
        web_pwd
            .attributes
            .insert("html:type".to_string(), "password".to_string());
        web_pwd.bounds = Some(AtSpiRect::new(10, 20, 200, 30));

        let mut normal = AtSpiNode::new("w2", "entry");
        normal
            .attributes
            .insert("html:type".to_string(), "text".to_string());
        normal.bounds = Some(AtSpiRect::new(10, 60, 200, 30));

        assert!(is_secret_atspi_node(&web_pwd));
        assert!(!is_secret_atspi_node(&normal));
        assert!(contains_secret_atspi_node(&[normal.clone(), web_pwd.clone()]));

        let rects = extract_secret_bounds(&[normal, web_pwd]);
        assert_eq!(rects, vec![AtSpiRect::new(10, 20, 200, 30)]);
    }
}
