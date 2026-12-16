//! Authenticated IPC wire framing, codecs, and security primitives.
//!
//! Provides:
//! - Exact 13-byte Big-Endian binary `MediaFrame` codec (`>BdI`: 1B kind, 8B f64
//!   timestamp, 4B u32 sequence + payload, capped at 16 MiB; 4 MiB for JPEG video).
//! - Multiplexed 5-byte `[1B channel][4B BE length]` `WireFrame` codec plus
//!   async Tokio `read_wire_frame` / `write_wire_frame`.
//! - NDJSON JSON-RPC 2.0 request/response types including async `stop`.
//! - 256-bit CSPRNG hex/base64url token generation, constant-time token comparison,
//!   strict Tauri webview `Origin` validation, and Windows user-SID SDDL builder.

use std::fmt;

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Exact fixed header length of a binary `MediaFrame` (`>BdI`: 1 + 8 + 4 = 13 bytes).
pub const MEDIA_FRAME_HEADER_LEN: usize = 13;

/// Hard upper bound on a single encoded `MediaFrame` or wire body (16 MiB).
pub const MAX_MEDIA_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Hard upper bound on a single JPEG video frame (4 MiB).
pub const MAX_VIDEO_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Exact fixed header length of a multiplexed `WireFrame` (`[1B ch][4B BE len]` = 5 bytes).
pub const WIRE_FRAME_HEADER_LEN: usize = 5;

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
                write!(
                    f,
                    "media frame oversized: {actual} bytes exceeds {max} byte cap"
                )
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

/// Multiplexed wire channel discriminator byte (`[1B ch][4B BE len]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WireChannel {
    /// NDJSON JSON-RPC 2.0 control plane (`0x00`).
    Rpc = 0x00,
    /// Binary `MediaFrame` payload (`0x01`).
    Media = 0x01,
}

impl WireChannel {
    pub fn from_byte(byte: u8) -> Result<Self, WireError> {
        match byte {
            0x00 => Ok(Self::Rpc),
            0x01 => Ok(Self::Media),
            other => Err(WireError::InvalidChannel(other)),
        }
    }

    pub const fn as_byte(self) -> u8 {
        self as u8
    }
}

/// Errors returned while framing, reading, or writing a multiplexed `WireFrame`.
#[derive(Debug)]
pub enum WireError {
    Eof,
    TooShort(usize),
    InvalidChannel(u8),
    LengthMismatch { expected: usize, actual: usize },
    Oversized { actual: usize, max: usize },
    Frame(FrameError),
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Eof => write!(f, "clean EOF before next wire frame"),
            Self::TooShort(n) => write!(
                f,
                "wire frame truncated: got {n} bytes, need at least {WIRE_FRAME_HEADER_LEN}"
            ),
            Self::InvalidChannel(b) => write!(f, "unknown wire channel: 0x{b:02x}"),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "wire frame length mismatch: header declared {expected} bytes, got {actual}"
            ),
            Self::Oversized { actual, max } => {
                write!(
                    f,
                    "wire frame oversized: {actual} bytes exceeds {max} byte cap"
                )
            }
            Self::Frame(e) => write!(f, "media frame error: {e}"),
            Self::Json(e) => write!(f, "json-rpc serialization error: {e}"),
            Self::Io(e) => write!(f, "wire I/O error: {e}"),
        }
    }
}

impl std::error::Error for WireError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Frame(e) => Some(e),
            Self::Json(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for WireError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<FrameError> for WireError {
    fn from(value: FrameError) -> Self {
        Self::Frame(value)
    }
}

impl From<serde_json::Error> for WireError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

/// Multiplexed wire frame with exact 5-byte `[1B channel][4B BE len]` prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireFrame {
    pub channel: WireChannel,
    pub body: Vec<u8>,
}

impl WireFrame {
    pub fn rpc(body: Vec<u8>) -> Self {
        Self {
            channel: WireChannel::Rpc,
            body,
        }
    }

    pub fn rpc_request(req: &JsonRpcRequest) -> Result<Self, WireError> {
        let line = req.encode_ndjson()?;
        Ok(Self::rpc(line.into_bytes()))
    }

    pub fn rpc_response(resp: &JsonRpcResponse) -> Result<Self, WireError> {
        let line = resp.encode_ndjson()?;
        Ok(Self::rpc(line.into_bytes()))
    }

    pub fn media(frame: &MediaFrame) -> Result<Self, WireError> {
        let body = frame.encode()?;
        Ok(Self {
            channel: WireChannel::Media,
            body,
        })
    }

    /// Encode to exact 5-byte `[1B ch][4B BE len]` header followed by `body`.
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        if self.body.len() > MAX_MEDIA_FRAME_BYTES {
            return Err(WireError::Oversized {
                actual: self.body.len(),
                max: MAX_MEDIA_FRAME_BYTES,
            });
        }
        let body_len = u32::try_from(self.body.len()).map_err(|_| WireError::Oversized {
            actual: self.body.len(),
            max: MAX_MEDIA_FRAME_BYTES,
        })?;
        let mut out = Vec::with_capacity(WIRE_FRAME_HEADER_LEN + self.body.len());
        out.push(self.channel.as_byte());
        out.extend_from_slice(&body_len.to_be_bytes());
        out.extend_from_slice(&self.body);
        Ok(out)
    }

    /// Decode a complete wire frame from an exact slice (`5 + declared_len` bytes).
    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < WIRE_FRAME_HEADER_LEN {
            return Err(WireError::TooShort(bytes.len()));
        }
        let channel = WireChannel::from_byte(bytes[0])?;
        let mut len_bytes = [0u8; 4];
        len_bytes.copy_from_slice(&bytes[1..5]);
        let declared_len = u32::from_be_bytes(len_bytes) as usize;
        if declared_len > MAX_MEDIA_FRAME_BYTES {
            return Err(WireError::Oversized {
                actual: declared_len,
                max: MAX_MEDIA_FRAME_BYTES,
            });
        }
        let actual_body_len = bytes.len() - WIRE_FRAME_HEADER_LEN;
        if actual_body_len != declared_len {
            return Err(WireError::LengthMismatch {
                expected: declared_len,
                actual: actual_body_len,
            });
        }
        Ok(Self {
            channel,
            body: bytes[WIRE_FRAME_HEADER_LEN..].to_vec(),
        })
    }
}

/// Asynchronously read one `[1B ch][4B BE len]` multiplexed [`WireFrame`] from `reader`.
///
/// Returns `Err(WireError::Eof)` on a clean EOF at a frame boundary.
pub async fn read_wire_frame<R: AsyncRead + Unpin>(reader: &mut R) -> Result<WireFrame, WireError> {
    let mut ch_buf = [0u8; 1];
    let n = reader.read(&mut ch_buf).await?;
    if n == 0 {
        return Err(WireError::Eof);
    }
    let channel = WireChannel::from_byte(ch_buf[0])?;

    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let declared_len = u32::from_be_bytes(len_buf) as usize;
    if declared_len > MAX_MEDIA_FRAME_BYTES {
        return Err(WireError::Oversized {
            actual: declared_len,
            max: MAX_MEDIA_FRAME_BYTES,
        });
    }

    let mut body = vec![0u8; declared_len];
    reader.read_exact(&mut body).await?;
    Ok(WireFrame { channel, body })
}

/// Asynchronously write one `[1B ch][4B BE len]` multiplexed [`WireFrame`] to `writer` and flush.
pub async fn write_wire_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    frame: &WireFrame,
) -> Result<(), WireError> {
    if frame.body.len() > MAX_MEDIA_FRAME_BYTES {
        return Err(WireError::Oversized {
            actual: frame.body.len(),
            max: MAX_MEDIA_FRAME_BYTES,
        });
    }
    let body_len = u32::try_from(frame.body.len()).map_err(|_| WireError::Oversized {
        actual: frame.body.len(),
        max: MAX_MEDIA_FRAME_BYTES,
    })?;
    let mut header = [0u8; WIRE_FRAME_HEADER_LEN];
    header[0] = frame.channel.as_byte();
    header[1..5].copy_from_slice(&body_len.to_be_bytes());
    writer.write_all(&header).await?;
    writer.write_all(&frame.body).await?;
    writer.flush().await?;
    Ok(())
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

    /// Build an authentication handshake request (`method == "auth"`).
    pub fn auth(id: serde_json::Value, token: impl Into<String>) -> Self {
        Self::new(
            Some(id),
            "auth",
            serde_json::json!({ "token": token.into() }),
        )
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

/// Validate a Windows SID (`S-1-...`, digits and hyphens only) and build a
/// protected DACL SDDL granting full access exclusively to `SYSTEM` and `user_sid`.
pub fn build_user_sid_sddl(user_sid: &str) -> Result<String, String> {
    if !user_sid.starts_with("S-1-") {
        return Err(format!("invalid Windows SID prefix: {user_sid:?}"));
    }
    let rest = &user_sid[4..];
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
        return Err(format!(
            "invalid Windows SID characters (only digits and hyphens allowed): {user_sid:?}"
        ));
    }
    let segments: Vec<&str> = rest.split('-').collect();
    // Need identifier authority + at least one sub-authority (e.g. S-1-5-18 or S-1-5-21-...).
    if segments.len() < 2 || segments.iter().any(|s| s.is_empty()) {
        return Err(format!("malformed Windows SID segments: {user_sid:?}"));
    }
    // Identifier authority fits in u64; sub-authorities fit in u32.
    if segments[0].parse::<u64>().is_err() {
        return Err(format!("invalid SID identifier authority: {user_sid:?}"));
    }
    for sub in &segments[1..] {
        if sub.parse::<u32>().is_err() {
            return Err(format!("invalid SID sub-authority `{sub}` in {user_sid:?}"));
        }
    }
    Ok(format!("D:P(A;;GA;;;SY)(A;;GA;;;{user_sid})"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn contracts_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../tests/contracts")
    }

    #[test]
    fn media_frame_binary_roundtrip_for_all_kinds() {
        let samples = [
            (
                MediaFrameKind::Jpeg,
                0x01u8,
                1_734_359_812.25_f64,
                42u32,
                vec![0xff, 0xd8, 0xff, 0xd9],
            ),
            (
                MediaFrameKind::Pcm16kIn,
                0x02u8,
                12.5_f64,
                7u32,
                vec![0x00, 0x80, 0x7f, 0xff],
            ),
            (
                MediaFrameKind::Pcm24kOut,
                0x03u8,
                0.0_f64,
                u32::MAX,
                vec![1, 2, 3, 4, 5, 6],
            ),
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
    fn wire_frame_sync_and_async_roundtrip() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("build runtime");
        rt.block_on(async {
            let rpc = WireFrame::rpc_request(&JsonRpcRequest::stop("sess-1", "user"))
                .expect("encode rpc");
            let encoded = rpc.encode().expect("encode wire");
            assert_eq!(encoded[0], WireChannel::Rpc.as_byte());
            let decoded = WireFrame::decode(&encoded).expect("decode wire");
            assert_eq!(decoded, rpc);

            let media = WireFrame::media(&MediaFrame {
                kind: MediaFrameKind::Jpeg,
                timestamp: 1_734_359_812.25,
                seq: 42,
                payload: vec![0xff, 0xd8, 0xff, 0xd9],
            })
            .expect("encode media");

            let mut buf = Vec::new();
            write_wire_frame(&mut buf, &rpc).await.expect("write rpc");
            write_wire_frame(&mut buf, &media)
                .await
                .expect("write media");

            let mut cursor = std::io::Cursor::new(buf);
            let got_rpc = read_wire_frame(&mut cursor).await.expect("read rpc");
            let got_media = read_wire_frame(&mut cursor).await.expect("read media");
            assert_eq!(got_rpc, rpc);
            assert_eq!(got_media, media);
            assert!(matches!(
                read_wire_frame(&mut cursor).await,
                Err(WireError::Eof)
            ));
        });
    }

    #[test]
    fn golden_contract_fixtures_match_byte_for_byte() {
        let dir = contracts_dir();

        // 1. media_frame_jpeg.bin
        let jpeg_fixture = std::fs::read(dir.join("media_frame_jpeg.bin"))
            .expect("read media_frame_jpeg.bin");
        let jpeg = MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: 1_734_359_812.25,
            seq: 42,
            payload: vec![0xff, 0xd8, 0xff, 0xd9],
        };
        assert_eq!(jpeg.encode().expect("encode jpeg"), jpeg_fixture);
        assert_eq!(MediaFrame::decode(&jpeg_fixture).expect("decode jpeg"), jpeg);

        // 2. media_frame_pcm16k.bin
        let pcm_fixture = std::fs::read(dir.join("media_frame_pcm16k.bin"))
            .expect("read media_frame_pcm16k.bin");
        let pcm = MediaFrame {
            kind: MediaFrameKind::Pcm16kIn,
            timestamp: 12.5,
            seq: 7,
            payload: vec![0x00, 0x80, 0x7f, 0xff],
        };
        assert_eq!(pcm.encode().expect("encode pcm"), pcm_fixture);
        assert_eq!(MediaFrame::decode(&pcm_fixture).expect("decode pcm"), pcm);

        // 3. wire_rpc_stop.bin
        let stop_fixture =
            std::fs::read(dir.join("wire_rpc_stop.bin")).expect("read wire_rpc_stop.bin");
        let stop_req = JsonRpcRequest::stop("sess-1", "user");
        let stop_wire = WireFrame::rpc_request(&stop_req).expect("build wire stop");
        assert_eq!(stop_wire.encode().expect("encode wire stop"), stop_fixture);
        let decoded_wire = WireFrame::decode(&stop_fixture).expect("decode wire stop");
        assert_eq!(decoded_wire.channel, WireChannel::Rpc);
        let body_str = std::str::from_utf8(&decoded_wire.body).expect("utf-8 body");
        assert_eq!(
            body_str,
            "{\"jsonrpc\":\"2.0\",\"method\":\"stop\",\"params\":{\"reason\":\"user\",\"session_id\":\"sess-1\"}}\n"
        );
        assert_eq!(
            JsonRpcRequest::decode_ndjson(body_str).expect("decode stop"),
            stop_req
        );
    }

    #[test]
    fn user_sid_sddl_validates_strictly() {
        let sddl = build_user_sid_sddl("S-1-5-21-3623811015-3361044348-30300820-1013")
            .expect("valid domain user SID");
        assert_eq!(
            sddl,
            "D:P(A;;GA;;;SY)(A;;GA;;;S-1-5-21-3623811015-3361044348-30300820-1013)"
        );

        let sys_sddl = build_user_sid_sddl("S-1-5-18").expect("valid short SID");
        assert_eq!(sys_sddl, "D:P(A;;GA;;;SY)(A;;GA;;;S-1-5-18)");

        for bad in [
            "",
            "S-1-",
            "S-1-5",
            "S-2-5-18",
            "S-1-5--18",
            "S-1-5-18)(A;;GA;;;WD",
            "S-1-5-18;evil",
            "S-1-5-abc",
            " S-1-5-18",
            "S-1-5-18 ",
            "WD",
        ] {
            assert!(
                build_user_sid_sddl(bad).is_err(),
                "expected SID rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn origin_and_token_validation() {
        for ok in ALLOWED_WEBVIEW_ORIGINS {
            assert!(is_allowed_origin(ok));
        }
        assert!(!is_allowed_origin("http://localhost:3000"));
        assert!(!is_allowed_origin("https://evil.example"));

        let t1 = generate_token();
        let t2 = generate_token();
        assert_eq!(t1.len(), 64);
        assert_ne!(t1, t2);
        assert!(token_matches(&t1, &t1));
        assert!(!token_matches(&t1, &t2));
        assert!(!token_matches("", ""));

        let b64 = generate_token_base64url();
        assert_eq!(b64.len(), 43);
    }
}
