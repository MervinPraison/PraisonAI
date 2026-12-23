//! A minimal Server-Sent Events parser.

use std::time::Duration;

use super::jsonrpc::MAX_MESSAGE_BYTES;
use crate::error::{Error, Result};

/// Turns response chunks into event payloads. Works on bytes, so a character
/// split across two chunks survives.
#[derive(Debug, Default)]
pub(super) struct SseParser {
    line: Vec<u8>,
    data: Vec<u8>,
    event: Vec<u8>,
    /// The previous chunk ended in CR, so a leading LF belongs to that line.
    after_cr: bool,
    /// Position for `Last-Event-ID`.
    pub last_id: Option<String>,
    /// Wait before reconnecting, when the server set one.
    pub retry: Option<Duration>,
}

impl SseParser {
    /// Feed a chunk and get the payloads of the `message` events it completes.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<Vec<u8>>> {
        let mut events = Vec::new();
        for &byte in chunk {
            let after_cr = std::mem::take(&mut self.after_cr);
            match byte {
                b'\n' if after_cr => {}
                b'\n' | b'\r' => {
                    self.after_cr = byte == b'\r';
                    events.extend(self.end_line());
                }
                _ => self.line.push(byte),
            }
            if self.line.len() + self.data.len() > MAX_MESSAGE_BYTES {
                return Err(Error::tool(format!(
                    "event larger than {MAX_MESSAGE_BYTES} bytes"
                )));
            }
        }
        Ok(events)
    }

    fn end_line(&mut self) -> Option<Vec<u8>> {
        let line = std::mem::take(&mut self.line);
        let line = line.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&line);
        if line.is_empty() {
            let event = std::mem::take(&mut self.event);
            let mut data = std::mem::take(&mut self.data);
            data.pop(); // the newline after the last data line
            let is_message = event.is_empty() || event == b"message";
            return (is_message && !data.is_empty()).then_some(data);
        }
        let mut parts = line.splitn(2, |b| *b == b':');
        let field = parts.next().unwrap_or_default();
        let value = parts.next().unwrap_or_default();
        let value = value.strip_prefix(b" ").unwrap_or(value);
        match field {
            b"data" => {
                self.data.extend_from_slice(value);
                self.data.push(b'\n');
            }
            b"event" => self.event = value.to_vec(),
            b"id" => self.last_id = String::from_utf8(value.to_vec()).ok(),
            b"retry" => {
                self.retry = std::str::from_utf8(value)
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .map(Duration::from_millis);
            }
            _ => {} // a comment (empty field name) or an unknown field
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_events_for_any_chunking_and_line_ending() {
        let text = ": hi\nid: 7\nretry: 50\ndata:\n\nevent: message\ndata: {\"a\":\ndata: \"é\"}\n\nevent: other\ndata: no\n\ndata: last\n\n";
        for ending in ["\n", "\r\n", "\r"] {
            let bytes = text.replace('\n', ending).into_bytes();
            for size in [1, 2, 3, bytes.len()] {
                let mut parser = SseParser::default();
                let events: Vec<_> = bytes
                    .chunks(size)
                    .flat_map(|c| parser.push(c).unwrap())
                    .map(|e| String::from_utf8(e).unwrap())
                    .collect();
                assert_eq!(events, ["{\"a\":\n\"é\"}", "last"], "{ending:?} by {size}");
                assert_eq!(parser.last_id.as_deref(), Some("7"));
                assert_eq!(parser.retry, Some(Duration::from_millis(50)));
            }
        }
    }
}
