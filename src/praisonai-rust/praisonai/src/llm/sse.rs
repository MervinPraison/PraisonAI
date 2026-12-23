//! Server-sent events framing: bytes in, events out.

use std::collections::VecDeque;

use super::http::{reply_too_large, MAX_REPLY_BYTES};
use crate::error::LlmFailure;

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct SseEvent {
    /// The `event:` field, empty when absent.
    pub name: String,
    /// All `data:` lines, joined by newlines.
    pub data: String,
}

/// Works on bytes and decodes whole lines only, so a chunk may end anywhere,
/// also inside a UTF-8 character or between CR and LF.
#[derive(Default)]
pub(super) struct SseDecoder {
    line: Vec<u8>,
    after_cr: bool,
    seen_line: bool,
    name: String,
    data: Option<String>,
    ready: VecDeque<SseEvent>,
    received: usize,
}

impl SseDecoder {
    /// Take the next chunk. Fails when the stream as a whole is too large.
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), LlmFailure> {
        self.received = self.received.saturating_add(chunk.len());
        if self.received > MAX_REPLY_BYTES {
            return Err(reply_too_large());
        }
        for &byte in chunk {
            let after_cr = std::mem::replace(&mut self.after_cr, byte == b'\r');
            match byte {
                b'\n' if after_cr => {} // second half of CRLF
                b'\n' | b'\r' => self.end_line(),
                _ => self.line.push(byte),
            }
        }
        Ok(())
    }

    /// The next complete event.
    pub fn next_event(&mut self) -> Option<SseEvent> {
        self.ready.pop_front()
    }

    /// End of input: the last event, if the server left out its blank line.
    /// It may also be half an event, so the caller has to check the data.
    pub fn finish(&mut self) -> Option<SseEvent> {
        self.end_line();
        self.end_event();
        self.next_event()
    }

    fn end_line(&mut self) {
        let bytes = std::mem::take(&mut self.line);
        let line = String::from_utf8_lossy(&bytes);
        let mut line = line.as_ref();
        if !std::mem::replace(&mut self.seen_line, true) {
            line = line.strip_prefix('\u{feff}').unwrap_or(line);
        }
        if line.is_empty() {
            return self.end_event();
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "data" => match &mut self.data {
                Some(data) => {
                    data.push('\n');
                    data.push_str(value);
                }
                None => self.data = Some(value.to_string()),
            },
            "event" => self.name = value.to_string(),
            // A comment (empty field name, often a keep-alive), `id` or `retry`.
            _ => {}
        }
    }

    fn end_event(&mut self) {
        let name = std::mem::take(&mut self.name);
        if let Some(data) = self.data.take() {
            self.ready.push_back(SseEvent { name, data });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(chunks: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Vec<(String, String)> {
        let mut decoder = SseDecoder::default();
        let mut events = Vec::new();
        for chunk in chunks {
            decoder.push(chunk.as_ref()).unwrap();
            events.extend(std::iter::from_fn(|| decoder.next_event()));
        }
        events.extend(decoder.finish());
        events.into_iter().map(|e| (e.name, e.data)).collect()
    }

    #[test]
    fn every_split_and_line_ending_gives_the_same_events() {
        let text = "\u{feff}: hello\n\ndata: {\"a\":\ndata: \"né😀\"}\n\nevent: error\nid: 1\ndata:x\n\ndata: [DONE]";
        let expected = [("", "{\"a\":\n\"né😀\"}"), ("error", "x"), ("", "[DONE]")]
            .map(|(name, data)| (name.to_string(), data.to_string()));

        for ending in ["\n", "\r\n", "\r"] {
            let bytes = text.replace('\n', ending).into_bytes();
            assert_eq!(decode([&bytes]), expected);
            assert_eq!(decode(bytes.chunks(1)), expected);
            for at in 0..bytes.len() {
                let (left, right) = bytes.split_at(at);
                assert_eq!(decode([left, right]), expected, "{ending:?} at {at}");
            }
        }
    }

    #[test]
    fn stream_size_is_bounded() {
        let mut decoder = SseDecoder::default();
        let chunk = vec![b'x'; MAX_REPLY_BYTES];
        assert!(decoder.push(&chunk).is_ok());
        assert!(decoder.push(b"x").is_err());
    }
}
