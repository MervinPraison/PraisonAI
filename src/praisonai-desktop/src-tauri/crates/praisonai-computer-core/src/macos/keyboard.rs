//! macOS UTF-16 surrogate-safe `CGEvent` text chunker and AZERTY/CJK keycode table helpers.
//!
//! `CGEventKeyboardSetUnicodeString` truncates or corrupts strings exceeding 20 UTF-16
//! `UniChar` code units per event, and splitting naively at byte/unit 20 corrupts any
//! non-BMP Unicode scalar (emoji, CJK Extension B/C/D) encoded as a surrogate pair.

use serde::{Deserialize, Serialize};

/// Safe per-event UTF-16 `UniChar` budget for `CGEventKeyboardSetUnicodeString`.
pub const DEFAULT_CGEVENT_MAX_UTF16_UNITS: usize = 20;

/// Supported macOS hardware/software keyboard layouts for `UCKeyTranslate`-compatible
/// virtual keycode lookup and dead-key safety.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum KeyLayout {
    #[default]
    AnsiUs,
    IsoAzertyFr,
    JisCjk,
}

/// Virtual keycode resolution result (`kVK_*` hardware scan code + shift/dead-key flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyLookupResult {
    pub keycode: u16,
    pub needs_shift: bool,
    pub is_dead_key: bool,
}

/// Split `text` into UTF-16 code-unit chunks of at most `max_units` (default 20),
/// **never** splitting a UTF-16 surrogate pair (`0xD800..=0xDBFF` + `0xDC00..=0xDFFF`)
/// across chunk boundaries.
///
/// - If `text` is empty or `max_units == 0`, returns an empty `Vec`.
/// - If `max_units == 1` and a non-BMP character (2 UTF-16 units) is encountered,
///   the full 2-unit surrogate pair is emitted intact in its own chunk rather than
///   splitting or dropping the character.
pub fn chunk_utf16_for_cgevent(text: &str, max_units: usize) -> Vec<Vec<u16>> {
    if text.is_empty() || max_units == 0 {
        return Vec::new();
    }

    let mut chunks: Vec<Vec<u16>> = Vec::new();
    let mut current: Vec<u16> = Vec::with_capacity(max_units.min(DEFAULT_CGEVENT_MAX_UTF16_UNITS));
    let mut buf = [0u16; 2];

    for ch in text.chars() {
        let encoded = ch.encode_utf16(&mut buf);
        let needed = encoded.len();

        if !current.is_empty() && current.len() + needed > max_units {
            chunks.push(std::mem::take(&mut current));
        }

        current.extend_from_slice(encoded);

        if current.len() >= max_units {
            chunks.push(std::mem::take(&mut current));
        }
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

/// Return `true` if `units` contains no lone/unpaired UTF-16 surrogates.
pub fn is_valid_utf16_chunk(units: &[u16]) -> bool {
    std::char::decode_utf16(units.iter().copied()).all(|res| res.is_ok())
}

/// Return `true` if `ch` is a dead-key accent on `layout` and should bypass raw keycode
/// simulation in favor of `CGEventKeyboardSetUnicodeString`.
pub const fn is_dead_key_for_layout(ch: char, layout: KeyLayout) -> bool {
    match layout {
        KeyLayout::IsoAzertyFr => matches!(ch, '^' | '¨' | '`' | '~'),
        KeyLayout::AnsiUs => false,
        KeyLayout::JisCjk => matches!(ch, '゛' | '゜'),
    }
}

/// Return `true` if typing `ch` on `layout` should use `CGEventKeyboardSetUnicodeString`
/// rather than a layout-dependent hardware keycode (true for dead keys and non-ASCII/CJK).
pub const fn should_use_unicode_fallback(ch: char, layout: KeyLayout) -> bool {
    !ch.is_ascii() || is_dead_key_for_layout(ch, layout)
}

/// Look up a macOS virtual keycode (`kVK_*`) for a named key or single ASCII letter,
/// accounting for ANSI US, French ISO AZERTY (`a`/`q`, `z`/`w`, `m`/`;`), and JIS CJK
/// special keys (`yen`, `eisu`, `kana`).
pub fn lookup_virtual_keycode(key: &str, layout: KeyLayout) -> Option<KeyLookupResult> {
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();

    // Layout-independent control, navigation, and function keys (`kVK_*` Carbon HIToolbox).
    let special = match lower.as_str() {
        "return" | "enter" => Some(0x24),
        "tab" => Some(0x30),
        "space" => Some(0x31),
        "delete" | "backspace" => Some(0x33),
        "escape" | "esc" => Some(0x35),
        "forwarddelete" | "del" => Some(0x75),
        "home" => Some(0x73),
        "end" => Some(0x77),
        "pageup" | "page_up" => Some(0x74),
        "pagedown" | "page_down" => Some(0x79),
        "left" | "arrowleft" => Some(0x7B),
        "right" | "arrowright" => Some(0x7C),
        "down" | "arrowdown" => Some(0x7D),
        "up" | "arrowup" => Some(0x7E),
        "f1" => Some(0x7A),
        "f2" => Some(0x78),
        "f3" => Some(0x63),
        "f4" => Some(0x76),
        "f5" => Some(0x60),
        "f6" => Some(0x61),
        "f7" => Some(0x62),
        "f8" => Some(0x64),
        "f9" => Some(0x65),
        "f10" => Some(0x6D),
        "f11" => Some(0x67),
        "f12" => Some(0x6F),
        "eisu" | "jis_eisu" => Some(0x66),
        "kana" | "jis_kana" => Some(0x68),
        "yen" | "jis_yen" => Some(0x5D),
        _ => None,
    };
    if let Some(keycode) = special {
        return Some(KeyLookupResult {
            keycode,
            needs_shift: false,
            is_dead_key: false,
        });
    }

    // Named punctuation / symbol aliases (including shifted ANSI US symbols).
    let named_punct = match lower.as_str() {
        "plus" | "+" => Some((0x18, true)),
        "minus" | "-" => Some((0x1B, false)),
        "equal" | "=" => Some((0x18, false)),
        "underscore" | "_" => Some((0x1B, true)),
        "colon" | ":" => Some((0x29, true)),
        "question" | "?" => Some((0x2C, true)),
        "exclam" | "!" => Some((0x12, true)),
        "at" | "@" => Some((0x13, true)),
        "hash" | "#" => Some((0x14, true)),
        "slash" | "/" => Some((0x2C, false)),
        "backslash" | "\\" => Some((0x2A, false)),
        _ => None,
    };
    if let Some((keycode, needs_shift)) = named_punct {
        return Some(KeyLookupResult {
            keycode,
            needs_shift,
            is_dead_key: false,
        });
    }

    let mut chars = trimmed.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }

    if is_dead_key_for_layout(ch, layout) {
        let keycode = match (layout, ch) {
            (KeyLayout::IsoAzertyFr, '^' | '¨') => 0x21, // kVK_ANSI_LeftBracket physical key on FR ISO
            (KeyLayout::IsoAzertyFr, '`') => 0x2A,       // kVK_ANSI_Backslash physical key
            _ => return None,
        };
        return Some(KeyLookupResult {
            keycode,
            needs_shift: ch == '¨',
            is_dead_key: true,
        });
    }

    let is_upper = ch.is_ascii_uppercase();
    let lc = ch.to_ascii_lowercase();

    // AZERTY letter swaps relative to ANSI QWERTY (`a<->q`, `z<->w`, `m` sits on ANSI `;`).
    if layout == KeyLayout::IsoAzertyFr {
        let azerty = match lc {
            'a' => Some((0x0C, is_upper)), // physical Q
            'q' => Some((0x00, is_upper)), // physical A
            'z' => Some((0x0D, is_upper)), // physical W
            'w' => Some((0x06, is_upper)), // physical Z
            'm' => Some((0x29, is_upper)), // physical Semicolon
            '0'..='9' => {
                // On French AZERTY, top-row digits require Shift.
                let code = ansi_digit_keycode(lc)?;
                Some((code, true))
            }
            _ => None,
        };
        if let Some((keycode, needs_shift)) = azerty {
            return Some(KeyLookupResult {
                keycode,
                needs_shift,
                is_dead_key: false,
            });
        }
    }

    if let Some(keycode) = ansi_letter_or_digit_keycode(lc) {
        return Some(KeyLookupResult {
            keycode,
            needs_shift: is_upper,
            is_dead_key: false,
        });
    }

    // Common ANSI/JIS punctuation.
    let punct = match ch {
        '-' => Some((0x1B, false)),
        '=' => Some((0x18, false)),
        '[' => Some((0x21, false)),
        ']' => Some((0x1E, false)),
        ';' => Some((0x29, false)),
        '\'' => Some((0x27, false)),
        ',' => Some((0x2B, false)),
        '.' => Some((0x2F, false)),
        '/' => Some((0x2C, false)),
        '\\' => Some((0x2A, false)),
        '`' => Some((0x32, false)),
        _ => None,
    };
    punct.map(|(keycode, needs_shift)| KeyLookupResult {
        keycode,
        needs_shift,
        is_dead_key: false,
    })
}

const fn ansi_digit_keycode(ch: char) -> Option<u16> {
    match ch {
        '0' => Some(0x1D),
        '1' => Some(0x12),
        '2' => Some(0x13),
        '3' => Some(0x14),
        '4' => Some(0x15),
        '5' => Some(0x17),
        '6' => Some(0x16),
        '7' => Some(0x1A),
        '8' => Some(0x1C),
        '9' => Some(0x19),
        _ => None,
    }
}

const fn ansi_letter_or_digit_keycode(ch: char) -> Option<u16> {
    match ch {
        'a' => Some(0x00),
        's' => Some(0x01),
        'd' => Some(0x02),
        'f' => Some(0x03),
        'h' => Some(0x04),
        'g' => Some(0x05),
        'z' => Some(0x06),
        'x' => Some(0x07),
        'c' => Some(0x08),
        'v' => Some(0x09),
        'b' => Some(0x0B),
        'q' => Some(0x0C),
        'w' => Some(0x0D),
        'e' => Some(0x0E),
        'r' => Some(0x0F),
        'y' => Some(0x10),
        't' => Some(0x11),
        'o' => Some(0x1F),
        'u' => Some(0x20),
        'i' => Some(0x22),
        'p' => Some(0x23),
        'l' => Some(0x25),
        'j' => Some(0x26),
        'k' => Some(0x28),
        'n' => Some(0x2D),
        'm' => Some(0x2E),
        '0'..='9' => ansi_digit_keycode(ch),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reassemble(chunks: &[Vec<u16>]) -> String {
        let mut all = Vec::new();
        for c in chunks {
            assert!(
                is_valid_utf16_chunk(c),
                "chunk contained a split surrogate pair: {c:?}"
            );
            all.extend_from_slice(c);
        }
        String::from_utf16(&all).expect("valid UTF-16 roundtrip")
    }

    #[test]
    fn chunker_never_splits_surrogate_pair_at_boundary_19_plus_2() {
        // 19 ASCII units + 1 emoji (2 UTF-16 units) = 21 units total.
        // Naive chunking at 20 would slice the surrogate pair in half!
        let text = format!("{}🚀after", "a".repeat(19));
        let chunks = chunk_utf16_for_cgevent(&text, DEFAULT_CGEVENT_MAX_UTF16_UNITS);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 19);
        assert_eq!(chunks[1].len(), 2 + 5);
        assert_eq!(reassemble(&chunks), text);
    }

    #[test]
    fn chunker_handles_emoji_zwj_and_cjk_extension_b_surrogates() {
        // Mix of BMP CJK, CJK Extension B (U+20000, surrogate pair), flags, and ZWJ family emoji.
        let text = "日本語𠀀𠀁𠀂👨‍👩‍👧‍👦🚀✨🔥🎉こんにちは世界𪛖";
        for max_units in [1, 2, 3, 5, 19, 20] {
            let chunks = chunk_utf16_for_cgevent(text, max_units);
            for chunk in &chunks {
                assert!(is_valid_utf16_chunk(chunk));
                if max_units >= 2 {
                    assert!(
                        chunk.len() <= max_units,
                        "chunk len {} exceeded limit {max_units}",
                        chunk.len()
                    );
                } else {
                    assert!(chunk.len() <= 2);
                }
            }
            assert_eq!(reassemble(&chunks), text);
        }
    }

    #[test]
    fn chunker_handles_empty_and_zero_max_units() {
        assert!(chunk_utf16_for_cgevent("", 20).is_empty());
        assert!(chunk_utf16_for_cgevent("hello", 0).is_empty());
    }

    #[test]
    fn azerty_and_cjk_layout_lookup_and_dead_key_safety() {
        // ANSI US vs French AZERTY swaps.
        let us_a = lookup_virtual_keycode("a", KeyLayout::AnsiUs).unwrap();
        let fr_a = lookup_virtual_keycode("a", KeyLayout::IsoAzertyFr).unwrap();
        let fr_q = lookup_virtual_keycode("q", KeyLayout::IsoAzertyFr).unwrap();
        assert_eq!(us_a.keycode, 0x00);
        assert_eq!(fr_a.keycode, 0x0C);
        assert_eq!(fr_q.keycode, 0x00);

        // French AZERTY digits require Shift; circumflex is flagged as a dead key.
        let fr_5 = lookup_virtual_keycode("5", KeyLayout::IsoAzertyFr).unwrap();
        assert!(fr_5.needs_shift);
        let fr_caret = lookup_virtual_keycode("^", KeyLayout::IsoAzertyFr).unwrap();
        assert!(fr_caret.is_dead_key);
        assert!(should_use_unicode_fallback('^', KeyLayout::IsoAzertyFr));

        // JIS CJK special keys + non-ASCII fallback.
        assert_eq!(
            lookup_virtual_keycode("kana", KeyLayout::JisCjk)
                .unwrap()
                .keycode,
            0x68
        );
        assert_eq!(
            lookup_virtual_keycode("eisu", KeyLayout::JisCjk)
                .unwrap()
                .keycode,
            0x66
        );
        assert!(should_use_unicode_fallback('漢', KeyLayout::JisCjk));
        assert!(should_use_unicode_fallback('゛', KeyLayout::JisCjk));
    }

    #[test]
    fn extended_navigation_and_punctuation_key_aliases_resolve() {
        let cases = [
            ("page_up", 0x74, false),
            ("pageup", 0x74, false),
            ("page_down", 0x79, false),
            ("pagedown", 0x79, false),
            ("plus", 0x18, true),
            ("+", 0x18, true),
            ("minus", 0x1B, false),
            ("-", 0x1B, false),
            ("equal", 0x18, false),
            ("=", 0x18, false),
            ("underscore", 0x1B, true),
            ("_", 0x1B, true),
            ("colon", 0x29, true),
            (":", 0x29, true),
            ("question", 0x2C, true),
            ("?", 0x2C, true),
            ("exclam", 0x12, true),
            ("!", 0x12, true),
            ("at", 0x13, true),
            ("@", 0x13, true),
            ("hash", 0x14, true),
            ("#", 0x14, true),
            ("slash", 0x2C, false),
            ("/", 0x2C, false),
            ("backslash", 0x2A, false),
            ("\\", 0x2A, false),
        ];

        for (name, expected_code, expected_shift) in cases {
            let res = lookup_virtual_keycode(name, KeyLayout::AnsiUs)
                .unwrap_or_else(|| panic!("expected keycode for `{name}`"));
            assert_eq!(res.keycode, expected_code, "keycode mismatch for `{name}`");
            assert_eq!(
                res.needs_shift, expected_shift,
                "needs_shift mismatch for `{name}`"
            );
        }
    }
}
