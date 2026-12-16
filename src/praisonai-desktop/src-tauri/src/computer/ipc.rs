//! Authenticated IPC primitives for PraisonAI Computer Use.
//!
//! Provides:
//! - Platform-specific `0600` Unix Domain Socket / Windows Named Pipe path resolution.
//! - Exact 13-byte Big-Endian binary `MediaFrame` codec (`>BdI`: 1B kind, 8B f64
//!   timestamp, 4B u32 sequence + payload, strictly capped at 16 MiB).
//! - NDJSON JSON-RPC 2.0 request/response types including async `stop`.
//! - 256-bit CSPRNG hex/base64url token generation, constant-time token comparison,
//!   and strict Tauri webview `Origin` validation.

use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::platform::Platform;

/// Exact fixed header length of a binary `MediaFrame` (`>BdI`: 1 + 8 + 4 = 13 bytes).
pub const MEDIA_FRAME_HEADER_LEN: usize = 13;

/// Hard upper bound on a single encoded `MediaFrame` (16 MiB).
pub const MAX_MEDIA_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Strictly allowed Tauri webview `Origin` headers (non-dev production set).
pub const ALLOWED_WEBVIEW_ORIGINS: &[&str] = &[
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];

/// Binary media payload discriminator byte (`B` in `>BdI`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MediaFrameKind {
    /// JPEG-encoded display frame (`0x01`).
    Jpeg = 0x01,
    /// 16 kHz signed 16-bit PCM microphone input (`0x02`, `PCM16_16k_in`).
    Pcm16kIn = 0x02,
    /// 24 kHz signed 16-bit PCM audio output (`0x03`, `PCM16_24k_out`).
    Pcm24kOut = 0x03,
}

impl MediaFrameKind {
    pub fn from_byte(byte: u8) -> Result<Self, FrameError> {
        match byte {
            0x01 => Ok(Self::Jpeg),
            0x02 => Ok(Self::Pcm16kIn),
            0x03 => Ok(Self::Pcm24kOut),
            other => Err(FrameError::InvalidKind(other)),
        }
    }

    pub const fn as_byte(self) -> u8 {
        self as u8
    }
}

/// Errors returned while encoding or decoding a binary `MediaFrame`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    TooShort(usize),
    Oversized { actual: usize, max: usize },
    InvalidKind(u8),
    NonFiniteTimestamp,
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort(n) => write!(
                f,
                "media frame truncated: got {n} bytes, need at least {MEDIA_FRAME_HEADER_LEN}"
            ),
            Self::Oversized { actual, max } => {
                write!(f, "media frame oversized: {actual} bytes exceeds {max} byte cap")
            }
            Self::InvalidKind(b) => write!(f, "unknown media frame kind: 0x{b:02x}"),
            Self::NonFiniteTimestamp => write!(f, "media frame timestamp must be finite"),
        }
    }
}

impl std::error::Error for FrameError {}

/// Wire-level binary media frame (`>BdI` + payload).
#[derive(Debug, Clone, PartialEq)]
pub struct MediaFrame {
    pub kind: MediaFrameKind,
    pub timestamp: f64,
    pub seq: u32,
    pub payload: Vec<u8>,
}

impl MediaFrame {
    /// Encode to exact 13-byte Big-Endian header (`>BdI`) followed by payload bytes.
    pub fn encode(&self) -> Result<Vec<u8>, FrameError> {
        if !self.timestamp.is_finite() {
            return Err(FrameError::NonFiniteTimestamp);
        }
        let total = MEDIA_FRAME_HEADER_LEN.saturating_add(self.payload.len());
        if total > MAX_MEDIA_FRAME_BYTES {
            return Err(FrameError::Oversized {
                actual: total,
                max: MAX_MEDIA_FRAME_BYTES,
            });
        }
        let mut out = Vec::with_capacity(total);
        out.push(self.kind.as_byte());
        out.extend_from_slice(&self.timestamp.to_be_bytes());
        out.extend_from_slice(&self.seq.to_be_bytes());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Decode from an exact 13-byte Big-Endian header (`>BdI`) + payload slice.
    pub fn decode(bytes: &[u8]) -> Result<Self, FrameError> {
        if bytes.len() < MEDIA_FRAME_HEADER_LEN {
            return Err(FrameError::TooShort(bytes.len()));
        }
        if bytes.len() > MAX_MEDIA_FRAME_BYTES {
            return Err(FrameError::Oversized {
                actual: bytes.len(),
                max: MAX_MEDIA_FRAME_BYTES,
            });
        }
        let kind = MediaFrameKind::from_byte(bytes[0])?;
        let mut ts_bytes = [0u8; 8];
        ts_bytes.copy_from_slice(&bytes[1..9]);
        let timestamp = f64::from_be_bytes(ts_bytes);
        if !timestamp.is_finite() {
            return Err(FrameError::NonFiniteTimestamp);
        }
        let mut seq_bytes = [0u8; 4];
        seq_bytes.copy_from_slice(&bytes[9..13]);
        let seq = u32::from_be_bytes(seq_bytes);
        Ok(Self {
            kind,
            timestamp,
            seq,
            payload: bytes[MEDIA_FRAME_HEADER_LEN..].to_vec(),
        })
    }
}

/// NDJSON JSON-RPC 2.0 request/notification message (including async `stop`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<serde_json::Value>,
    pub method: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

impl JsonRpcRequest {
    pub fn new(
        id: Option<serde_json::Value>,
        method: impl Into<String>,
        params: serde_json::Value,
    ) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            method: method.into(),
            params,
        }
    }

    /// Build an asynchronous `stop` cancellation notification for a running session.
    pub fn stop(session_id: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(
            None,
            "stop",
            serde_json::json!({
                "session_id": session_id.into(),
                "reason": reason.into(),
            }),
        )
    }

    pub fn is_stop(&self) -> bool {
        self.method == "stop"
    }

    pub fn encode_ndjson(&self) -> Result<String, serde_json::Error> {
        let mut line = serde_json::to_string(self)?;
        line.push('\n');
        Ok(line)
    }

    pub fn decode_ndjson(line: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(line.trim())
    }
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// NDJSON JSON-RPC 2.0 response message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    pub fn ok(id: Option<serde_json::Value>, result: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: Option<serde_json::Value>, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }

    pub fn encode_ndjson(&self) -> Result<String, serde_json::Error> {
        let mut line = serde_json::to_string(self)?;
        line.push('\n');
        Ok(line)
    }

    pub fn decode_ndjson(line: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(line.trim())
    }
}

/// Resolved platform-specific local IPC endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcEndpoint {
    UnixSocket(PathBuf),
    WindowsNamedPipe(String),
}

/// Sanitize a username so it is safe in a Windows Named Pipe or temp filename.
fn sanitize_user(user: Option<&str>) -> String {
    let cleaned: String = user
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "default".to_string()
    } else {
        cleaned
    }
}

/// Resolve the computer-use IPC endpoint for the requested platform.
///
/// - macOS: `~/Library/Application Support/PraisonAI/computer.sock`
/// - Linux: `$XDG_RUNTIME_DIR/praisonai-computer.sock` (fallback `/tmp/praisonai-computer-<user>.sock`)
/// - Windows: `\\.\pipe\praisonai-computer-<user>`
pub fn resolve_ipc_endpoint(
    platform: Platform,
    home: Option<&Path>,
    xdg_runtime_dir: Option<&Path>,
    user: Option<&str>,
) -> IpcEndpoint {
    match platform {
        Platform::Mac => {
            let base = home
                .map(|h| h.join("Library/Application Support/PraisonAI"))
                .unwrap_or_else(|| PathBuf::from("/tmp/praisonai"));
            IpcEndpoint::UnixSocket(base.join("computer.sock"))
        }
        Platform::Linux => {
            if let Some(runtime_dir) = xdg_runtime_dir.filter(|p| !p.as_os_str().is_empty()) {
                IpcEndpoint::UnixSocket(runtime_dir.join("praisonai-computer.sock"))
            } else {
                let u = sanitize_user(user);
                IpcEndpoint::UnixSocket(PathBuf::from(format!("/tmp/praisonai-computer-{u}.sock")))
            }
        }
        Platform::Windows => {
            let u = sanitize_user(user);
            IpcEndpoint::WindowsNamedPipe(format!(r"\\.\pipe\praisonai-computer-{u}"))
        }
    }
}

/// Resolve the computer-use IPC endpoint for the current host environment.
pub fn current_ipc_endpoint() -> IpcEndpoint {
    let platform = Platform::current();
    let home = std::env::var_os(platform.home_var())
        .or_else(|| std::env::var_os("HOME"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let xdg = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .ok();
    resolve_ipc_endpoint(platform, home.as_deref(), xdg.as_deref(), user.as_deref())
}

/// Bind a Unix Domain Socket with strict `0600` file permissions (and `0700` parent dir).
#[cfg(unix)]
pub fn bind_secure_unix_listener(path: &Path) -> std::io::Result<std::os::unix::net::UnixListener> {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
        let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
    }
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    let listener = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(listener)
}

/// Generate a 256-bit CSPRNG session token encoded as 64 lowercase hex characters.
pub fn generate_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("OS CSPRNG unavailable for session token generation");
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Generate a 256-bit CSPRNG session token encoded as unpadded RFC 4648 base64url (43 chars).
pub fn generate_token_base64url() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("OS CSPRNG unavailable for session token generation");
    encode_base64url_nopad(&bytes)
}

fn encode_base64url_nopad(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        }
    }
    out
}

/// Constant-time token comparison. Rejects empty expected tokens.
pub fn token_matches(expected: &str, provided: &str) -> bool {
    let a = expected.as_bytes();
    let b = provided.as_bytes();
    if a.is_empty() {
        return false;
    }
    let max_len = a.len().max(b.len());
    let mut diff = a.len() ^ b.len();
    for i in 0..max_len {
        let x = *a.get(i).unwrap_or(&0);
        let y = *b.get(i).unwrap_or(&0);
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

/// Strict `Origin` allowlist validator for WebSocket / IPC handshakes.
///
/// Accepts ONLY `tauri://localhost`, `http://tauri.localhost`, and `https://tauri.localhost`.
pub fn is_allowed_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    ALLOWED_WEBVIEW_ORIGINS
        .iter()
        .any(|&allowed| trimmed.eq_ignore_ascii_case(allowed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_frame_binary_roundtrip_for_all_kinds() {
        let samples = [
            (MediaFrameKind::Jpeg, 0x01u8, 1_734_359_812.25_f64, 42u32, vec![0xff, 0xd8, 0xff, 0xd9]),
            (MediaFrameKind::Pcm16kIn, 0x02u8, 12.5_f64, 1u32, vec![0x00, 0x80, 0x7f, 0xff]),
            (MediaFrameKind::Pcm24kOut, 0x03u8, 0.0_f64, u32::MAX, vec![1, 2, 3, 4, 5, 6]),
        ];
        for (kind, expected_byte, ts, seq, payload) in samples {
            let frame = MediaFrame {
                kind,
                timestamp: ts,
                seq,
                payload: payload.clone(),
            };
            let wire = frame.encode().expect("encode must succeed");
            assert_eq!(wire.len(), MEDIA_FRAME_HEADER_LEN + payload.len());
            assert_eq!(wire[0], expected_byte);
            assert_eq!(&wire[1..9], &ts.to_be_bytes());
            assert_eq!(&wire[9..13], &seq.to_be_bytes());
            assert_eq!(&wire[13..], payload.as_slice());

            let decoded = MediaFrame::decode(&wire).expect("decode must succeed");
            assert_eq!(decoded, frame);
        }
    }

    #[test]
    fn media_frame_rejects_short_invalid_nonfinite_and_oversized() {
        assert_eq!(
            MediaFrame::decode(&[0x01; 12]),
            Err(FrameError::TooShort(12))
        );
        let mut bad_kind = vec![0x99u8];
        bad_kind.extend_from_slice(&1.0_f64.to_be_bytes());
        bad_kind.extend_from_slice(&0u32.to_be_bytes());
        assert_eq!(MediaFrame::decode(&bad_kind), Err(FrameError::InvalidKind(0x99)));

        let nan_frame = MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: f64::NAN,
            seq: 1,
            payload: vec![],
        };
        assert_eq!(nan_frame.encode(), Err(FrameError::NonFiniteTimestamp));

        let oversized = MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: 1.0,
            seq: 1,
            payload: vec![0u8; MAX_MEDIA_FRAME_BYTES],
        };
        assert!(matches!(
            oversized.encode(),
            Err(FrameError::Oversized { .. })
        ));

        let oversized_wire = vec![0x01u8; MAX_MEDIA_FRAME_BYTES + 1];
        assert!(matches!(
            MediaFrame::decode(&oversized_wire),
            Err(FrameError::Oversized { .. })
        ));
    }

    #[test]
    fn ndjson_async_stop_roundtrip() {
        let stop = JsonRpcRequest::stop("sess-99", "user_escape");
        assert!(stop.is_stop());
        let line = stop.encode_ndjson().expect("serialize stop");
        assert!(line.ends_with('\n'));
        assert!(!line[..line.len() - 1].contains('\n'));
        let parsed = JsonRpcRequest::decode_ndjson(&line).expect("parse stop");
        assert_eq!(parsed, stop);

        let resp = JsonRpcResponse::ok(Some(serde_json::json!(7)), serde_json::json!({"stopped": true}));
        let resp_line = resp.encode_ndjson().expect("serialize response");
        let parsed_resp = JsonRpcResponse::decode_ndjson(&resp_line).expect("parse response");
        assert_eq!(parsed_resp, resp);
    }

    #[test]
    fn origin_allowlist_accepts_only_tauri_origins_and_rejects_localhost_3000() {
        for ok in [
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ] {
            assert!(is_allowed_origin(ok), "expected allowed: {ok}");
        }
        for denied in [
            "http://localhost:3000",
            "http://localhost:1420",
            "http://127.0.0.1:8765",
            "http://[::1]:3000",
            "https://evil.example",
            "http://tauri.localhost:9999",
            "http://tauri.localhost.evil.com",
            "null",
            "",
        ] {
            assert!(!is_allowed_origin(denied), "expected rejected: {denied}");
        }
    }

    #[test]
    fn token_generation_and_constant_time_matching() {
        let t1 = generate_token();
        let t2 = generate_token();
        assert_eq!(t1.len(), 64);
        assert!(t1.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(t1, t2);

        let b64 = generate_token_base64url();
        assert_eq!(b64.len(), 43);
        assert!(b64
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')));

        assert!(token_matches(&t1, &t1));
        assert!(!token_matches(&t1, &t2));
        assert!(!token_matches(&t1, &t1[..63]));
        assert!(!token_matches("", ""));
        assert!(!token_matches(&t1, ""));
    }

    #[test]
    fn socket_paths_follow_platform_conventions() {
        let mac = resolve_ipc_endpoint(
            Platform::Mac,
            Some(Path::new("/Users/alice")),
            None,
            Some("alice"),
        );
        assert_eq!(
            mac,
            IpcEndpoint::UnixSocket(PathBuf::from(
                "/Users/alice/Library/Application Support/PraisonAI/computer.sock"
            ))
        );

        let linux_xdg = resolve_ipc_endpoint(
            Platform::Linux,
            Some(Path::new("/home/alice")),
            Some(Path::new("/run/user/1000")),
            Some("alice"),
        );
        assert_eq!(
            linux_xdg,
            IpcEndpoint::UnixSocket(PathBuf::from("/run/user/1000/praisonai-computer.sock"))
        );

        let win = resolve_ipc_endpoint(Platform::Windows, None, None, Some("alice_1"));
        assert_eq!(
            win,
            IpcEndpoint::WindowsNamedPipe(r"\\.\pipe\praisonai-computer-alice_1".to_string())
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_binds_with_0600_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "praison-ipc-perm-test-{}",
            std::process::id()
        ));
        let sock_path = dir.join("computer.sock");
        let _listener = bind_secure_unix_listener(&sock_path).expect("bind socket");
        let mode = std::fs::metadata(&sock_path)
            .expect("socket metadata")
            .permissions()
            .mode()
            & 0o777;
        let _ = std::fs::remove_file(&sock_path);
        let _ = std::fs::remove_dir(&dir);
        assert_eq!(mode, 0o600, "socket permissions must be 0600, got {mode:o}");
    }
}
