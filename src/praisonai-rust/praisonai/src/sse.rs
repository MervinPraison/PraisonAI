//! Server-sent events framing, for the model streams and the MCP client:
//! bytes in, events out.

use std::collections::VecDeque;
use std::time::Duration;

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct SseEvent {
    /// The `event:` field, empty when absent.
    pub name: String,
    /// All `data:` lines, joined by newlines.
    pub data: String,
}

/// One event was larger than the decoder's limit, given here in bytes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct EventTooLarge(pub usize);

/// Works on bytes and decodes whole lines only, so a chunk may end anywhere,
/// also inside a UTF-8 character or between CR and LF.
#[derive(Debug)]
pub(crate) struct SseDecoder {
    max_event_bytes: usize,
    line: Vec<u8>,
    after_cr: bool,
    seen_line: bool,
    name: String,
    data: Option<String>,
    /// The `id:` of the event being read. It counts only once that event is
    /// complete: resuming after an event that was cut would lose it.
    id: Option<String>,
    last_id: Option<String>,
    retry: Option<Duration>,
    ready: VecDeque<SseEvent>,
}

impl SseDecoder {
    /// A decoder that refuses events larger than `max_event_bytes`.
    pub fn new(max_event_bytes: usize) -> Self {
        Self {
            max_event_bytes,
            line: Vec::new(),
            after_cr: false,
            seen_line: false,
            name: String::new(),
            data: None,
            id: None,
            last_id: None,
            retry: None,
            ready: VecDeque::new(),
        }
    }

    /// Take the next chunk.
    pub fn push(&mut self, mut chunk: &[u8]) -> Result<(), EventTooLarge> {
        while !chunk.is_empty() {
            let end = chunk.iter().position(|byte| matches!(byte, b'\n' | b'\r'));
            let (text, rest) = chunk.split_at(end.unwrap_or(chunk.len()));
            self.after_cr &= text.is_empty();
            self.line.extend_from_slice(text);
            let held = self.line.len() + self.data.as_ref().map_or(0, String::len);
            if held > self.max_event_bytes {
                return Err(EventTooLarge(self.max_event_bytes));
            }
            let Some((&byte, rest)) = rest.split_first() else {
                break;
            };
            let after_cr = std::mem::replace(&mut self.after_cr, byte == b'\r');
            // Else it is the second half of CRLF.
            if byte == b'\r' || !after_cr {
                self.end_line();
            }
            chunk = rest;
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

    /// Where to resume: the ID of the last complete event that had one. Empty
    /// when the server took it back, `None` when no event had an ID.
    pub fn last_id(&self) -> Option<&str> {
        self.last_id.as_deref()
    }

    /// How long the server wants clients to wait before they reconnect.
    pub fn retry(&self) -> Option<Duration> {
        self.retry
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
            "id" => self.id = Some(value.to_string()),
            "retry" => {
                if let Ok(millis) = value.parse() {
                    self.retry = Some(Duration::from_millis(millis));
                }
            }
            // A comment (empty field name, often a keep-alive) or unknown.
            _ => {}
        }
    }

    fn end_event(&mut self) {
        if let Some(id) = self.id.take() {
            self.last_id = Some(id);
        }
        let name = std::mem::take(&mut self.name);
        if let Some(data) = self.data.take() {
            self.ready.push_back(SseEvent { name, data });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_with(decoder: &mut SseDecoder, bytes: &[u8]) -> Vec<(String, String)> {
        decoder.push(bytes).unwrap();
        std::iter::from_fn(|| decoder.next_event())
            .map(|e| (e.name, e.data))
            .collect()
    }

    fn decode(chunks: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Vec<(String, String)> {
        let mut decoder = SseDecoder::new(1000);
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(decode_with(&mut decoder, chunk.as_ref()));
        }
        events.extend(decoder.finish().map(|e| (e.name, e.data)));
        events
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
    fn id_and_retry_are_read_for_any_chunking_and_line_ending() {
        let text = ": hi\nid: 7\nretry: 50\ndata:\n\nevent: message\ndata: {\"a\":\ndata: \"é\"}\n\nevent: other\nretry: soon\ndata: no\n\ndata: last\n\n";
        for ending in ["\n", "\r\n", "\r"] {
            let bytes = text.replace('\n', ending).into_bytes();
            for size in [1, 2, 3, bytes.len()] {
                let mut decoder = SseDecoder::new(1000);
                let events: Vec<_> = bytes
                    .chunks(size)
                    .flat_map(|chunk| decode_with(&mut decoder, chunk))
                    .map(|(_, data)| data)
                    .collect();
                let expected = ["", "{\"a\":\n\"é\"}", "no", "last"];
                assert_eq!(events, expected, "{ending:?} by {size}");
                assert_eq!(decoder.last_id(), Some("7"));
                assert_eq!(decoder.retry(), Some(Duration::from_millis(50)));
            }
        }
    }

    #[test]
    fn the_id_of_a_cut_event_is_not_a_place_to_resume_from() {
        let mut decoder = SseDecoder::new(1000);
        assert_eq!(decoder.last_id(), None);
        decoder.push(b"id: 1\ndata: a\n\nid: 2\ndata: b").unwrap();
        assert_eq!(decoder.last_id(), Some("1"));
        decoder.push(b"\n\nid:\n\n").unwrap();
        assert_eq!(decoder.last_id(), Some(""), "an empty id resets it");
    }

    #[test]
    fn event_size_is_bounded() {
        // In one line, and spread over many.
        for piece in ["xxxxxxxx", "data: xxxxxxxx\n"] {
            let mut decoder = SseDecoder::new(100);
            let result: Result<Vec<_>, _> =
                (0..20).map(|_| decoder.push(piece.as_bytes())).collect();
            assert_eq!(result.unwrap_err(), EventTooLarge(100));
        }
        // Complete events do not add up.
        let mut decoder = SseDecoder::new(100);
        for _ in 0..20 {
            assert!(decoder.push(b"data: xxxxxxxx\n\n").is_ok());
        }
    }
}
