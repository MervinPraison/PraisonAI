//! A breadcrumb written before anything can silently exit.
//!
//! The Windows first-run report was "double-click, nothing happens, no window,
//! no folder, no logs". The single-instance plugin exits a *secondary* launch
//! with code 0 after raising the window the first launch put in the tray, so a
//! bare `Start-Process -PassThru` handle can read `ExitCode=0` while the real
//! shell is alive and hidden -- indistinguishable, from the outside, from a
//! shell that started and died. The only way to tell those two apart after the
//! fact is a line on disk that says which launch this was, written *before* the
//! guard runs and before the window is built.
//!
//! Everything here is pure over its inputs so the path rule and the line format
//! are tested without a real filesystem, a real clock, or a real Windows.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::platform::Platform;

/// Window (in seconds) within which a crash after launch counts toward
/// crash-loop detection for Startup Safe Mode.
pub const CRASH_LOOP_WINDOW_SECS: u64 = 15;

/// Number of consecutive fast crashes required to trigger Startup Safe Mode.
pub const SAFE_MODE_CRASH_THRESHOLD: u32 = 2;

/// Persistent crash-loop detector state for Startup Safe Mode.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchHealthState {
    /// Consecutive launches that crashed within `< 15 s` without reaching ready.
    #[serde(default)]
    pub consecutive_crashes: u32,
    /// Unix timestamp (seconds) of the most recent launch attempt.
    #[serde(default)]
    pub last_launch_ts: Option<u64>,
    /// Whether the most recent launch reached clean engine readiness.
    #[serde(default)]
    pub last_reached_ready: bool,
    /// Unix timestamp (seconds) of the last recorded crash, if any.
    #[serde(default)]
    pub last_crash_ts: Option<u64>,
    /// Whether the most recent launch was already accounted for by `record_crash`
    /// or `record_clean_exit`, preventing double-counting on next launch.
    #[serde(default)]
    pub last_attempt_counted: bool,
}

/// Path to the persistent launch-health state file inside the data directory.
pub fn launch_health_path(data_dir: &Path) -> PathBuf {
    data_dir.join(".launch-health.json")
}

/// Load persisted launch-health state, falling back to default on missing/corrupt file.
pub fn load_launch_health(path: &Path) -> LaunchHealthState {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Persist launch-health state to disk.
pub fn save_launch_health(path: &Path, state: &LaunchHealthState) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(state)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

/// Record a new shell launch attempt at `now_secs` (Unix seconds).
///
/// If the previous launch never reached clean ready and was not already counted
/// via `record_crash` / `record_clean_exit`:
/// - an interval `< CRASH_LOOP_WINDOW_SECS` (15 s) indicates a rapid crash and
///   increments `consecutive_crashes`;
/// - a longer interval clears `consecutive_crashes`.
pub fn record_launch_attempt(state: &mut LaunchHealthState, now_secs: u64) {
    if let Some(prev_ts) = state.last_launch_ts {
        if !state.last_reached_ready && !state.last_attempt_counted {
            if now_secs.saturating_sub(prev_ts) < CRASH_LOOP_WINDOW_SECS {
                state.consecutive_crashes = state.consecutive_crashes.saturating_add(1);
                state.last_crash_ts = Some(now_secs);
            } else {
                state.consecutive_crashes = 0;
            }
        }
    }
    state.last_launch_ts = Some(now_secs);
    state.last_reached_ready = false;
    state.last_attempt_counted = false;
}

/// Record an explicit crash at `now_secs`. Counts toward Safe Mode only when
/// the crash happened within `< 15 s` of launch and before reaching clean ready.
pub fn record_crash(state: &mut LaunchHealthState, now_secs: u64) {
    if state.last_reached_ready || state.last_attempt_counted {
        return;
    }
    if let Some(launch_ts) = state.last_launch_ts {
        if now_secs.saturating_sub(launch_ts) < CRASH_LOOP_WINDOW_SECS {
            state.consecutive_crashes = state.consecutive_crashes.saturating_add(1);
            state.last_crash_ts = Some(now_secs);
            state.last_attempt_counted = true;
        }
    }
}

/// Reset the crash-loop counter once the engine reaches clean readiness.
pub fn record_ready(state: &mut LaunchHealthState) {
    state.consecutive_crashes = 0;
    state.last_reached_ready = true;
    state.last_attempt_counted = false;
    state.last_crash_ts = None;
}

/// Mark an orderly user-initiated shutdown before engine readiness so quitting
/// quickly (e.g. from the first-run setup screen) does not trigger Safe Mode.
pub fn record_clean_exit(state: &mut LaunchHealthState) {
    if !state.last_reached_ready {
        state.last_attempt_counted = true;
    }
}

/// Whether the shell should start in Safe Mode (2+ consecutive fast crashes
/// without reaching clean ready).
pub fn should_enter_safe_mode(state: &LaunchHealthState) -> bool {
    state.consecutive_crashes >= SAFE_MODE_CRASH_THRESHOLD
}

/// Return the last `max_lines` lines of `content`, preserving order.
pub fn tail_lines(content: &str, max_lines: usize) -> Vec<String> {
    if max_lines == 0 {
        return Vec::new();
    }
    let lines: Vec<&str> = content.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].iter().map(|s| (*s).to_string()).collect()
}

fn is_secret_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'/' | b'=')
}

/// Scrub home directory paths and common secret patterns (`sk-...`, `Bearer ...`,
/// `token=...`, `api_key=...`, JSON secret fields) from diagnostic text.
pub fn scrub_diagnostics(input: &str, home_dir: Option<&str>) -> String {
    let mut out = input.to_string();

    // 1. Replace user home directory path(s) with `~`.
    if let Some(home) = home_dir.map(str::trim).filter(|h| h.len() > 1) {
        let trimmed = home.trim_end_matches(['/', '\\']);
        if trimmed.len() > 1 {
            out = out.replace(trimmed, "~");
            // Also scrub JSON-escaped Windows backslashes (`C:\\Users\\alice`).
            if trimmed.contains('\\') {
                let escaped = trimmed.replace('\\', "\\\\");
                out = out.replace(&escaped, "~");
                let slashed = trimmed.replace('\\', "/");
                out = out.replace(&slashed, "~");
            }
        }
    }

    // 2. Scrub `Bearer <token>` (case-insensitive).
    out = redact_after_prefix_ci(&out, "bearer ", "[REDACTED]");

    // 3. Scrub `token=<val>` and `api_key=<val>` (case-insensitive).
    out = redact_after_prefix_ci(&out, "token=", "[REDACTED]");
    out = redact_after_prefix_ci(&out, "api_key=", "[REDACTED]");

    // 4. Scrub JSON `"token": "..."`, `"engine_token": "..."`, `"computer_token": "..."`,
    //    `"api_key": "..."`.
    for key in [
        "\"token\"",
        "\"engine_token\"",
        "\"computer_token\"",
        "\"api_key\"",
    ] {
        out = redact_json_string_field(&out, key, "[REDACTED]");
    }

    // 5. Scrub `sk-...` API keys (8+ token chars after `sk-`).
    out = redact_sk_keys(&out);

    out
}

fn redact_after_prefix_ci(input: &str, prefix_lower: &str, replacement: &str) -> String {
    let bytes = input.as_bytes();
    let lower = input.to_ascii_lowercase();
    let p_len = prefix_lower.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while i < bytes.len() {
        if i + p_len <= bytes.len() && &lower[i..i + p_len] == prefix_lower {
            // Preserve the original casing of the prefix.
            out.push_str(&input[i..i + p_len]);
            let mut j = i + p_len;
            // Allow optional leading quote in query/header logs? No, stop at whitespace/quotes/delims.
            while j < bytes.len() && is_secret_char(bytes[j]) {
                j += 1;
            }
            if j > i + p_len {
                out.push_str(replacement);
                i = j;
            } else {
                i += p_len;
            }
        } else {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn redact_json_string_field(input: &str, quoted_key: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find(quoted_key) {
        let after_key = pos + quoted_key.len();
        out.push_str(&rest[..after_key]);
        let tail = &rest[after_key..];
        let trimmed_ws = tail.trim_start();
        let ws_len = tail.len() - trimmed_ws.len();
        if let Some(after_colon) = trimmed_ws.strip_prefix(':') {
            let after_colon_ws = after_colon.trim_start();
            let ws2_len = after_colon.len() - after_colon_ws.len();
            if let Some(after_open_quote) = after_colon_ws.strip_prefix('"') {
                // Find closing unescaped quote.
                let mut escaped = false;
                let mut end_idx = None;
                for (idx, ch) in after_open_quote.char_indices() {
                    if escaped {
                        escaped = false;
                        continue;
                    }
                    if ch == '\\' {
                        escaped = true;
                        continue;
                    }
                    if ch == '"' {
                        end_idx = Some(idx);
                        break;
                    }
                }
                if let Some(close_pos) = end_idx {
                    out.push_str(&tail[..ws_len]);
                    out.push(':');
                    out.push_str(&after_colon[..ws2_len]);
                    out.push('"');
                    out.push_str(replacement);
                    out.push('"');
                    rest = &after_open_quote[close_pos + 1..];
                    continue;
                }
            }
        }
        rest = tail;
    }
    out.push_str(rest);
    out
}

fn redact_sk_keys(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while i < bytes.len() {
        let boundary_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if boundary_ok && i + 3 <= bytes.len() && &bytes[i..i + 3] == b"sk-" {
            let mut j = i + 3;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_'))
            {
                j += 1;
            }
            if j - (i + 3) >= 8 {
                out.push_str("sk-[REDACTED]");
                i = j;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Where the breadcrumb goes, chosen so it exists before `%APPDATA%\PraisonAI`
/// does: the whole point is to have a log when the data directory is absent.
///
/// The temp directory is passed in rather than read here so the choice is
/// testable; production passes `std::env::temp_dir()`, which honours `TEMP`
/// on Windows and `TMPDIR` elsewhere and always resolves to a writable place.
pub fn log_path(temp_dir: &Path) -> PathBuf {
    temp_dir.join("PraisonAI-startup.log")
}

/// One line describing a launch: the timestamp, whether this process is the
/// primary shell or a secondary that will be told to exit, and its pid.
///
/// `primary` is the fact the report was missing -- a secondary exiting 0 looks
/// like a crash unless the log says it was a secondary.
pub fn line(unix_secs: u64, platform: Platform, primary: bool, pid: u32) -> String {
    let role = if primary { "primary" } else { "secondary" };
    format!("{unix_secs}\t{}\t{role}\tpid={pid}\n", platform_tag(platform))
}

fn platform_tag(platform: Platform) -> &'static str {
    match platform {
        Platform::Windows => "windows",
        Platform::Mac => "macos",
        Platform::Linux => "linux",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_sits_in_temp_where_it_exists_before_appdata_does() {
        let got = log_path(Path::new(r"C:\Users\me\AppData\Local\Temp"));
        assert!(got.ends_with("PraisonAI-startup.log"), "{got:?}");
        assert!(
            got.to_string_lossy().contains("Temp"),
            "the breadcrumb must land somewhere writable without a data dir: {got:?}"
        );
    }

    #[test]
    fn a_secondary_launch_is_named_as_one() {
        // The exact confounder in the report: a secondary that exits 0 must be
        // distinguishable on disk from a shell that died.
        let l = line(1_700_000_000, Platform::Windows, false, 4242);
        assert!(l.contains("secondary"), "{l}");
        assert!(l.contains("pid=4242"), "{l}");
        assert!(l.contains("windows"), "{l}");
        assert!(l.ends_with('\n'), "each launch is its own line: {l:?}");
    }

    #[test]
    fn the_primary_launch_says_so() {
        let l = line(1_700_000_000, Platform::Mac, true, 7);
        assert!(l.contains("\tprimary\t"), "{l}");
        assert!(l.contains("macos"), "{l}");
    }

    #[test]
    fn the_timestamp_leads_so_the_lines_sort() {
        let l = line(1_700_000_123, Platform::Linux, true, 1);
        assert!(l.starts_with("1700000123\t"), "{l}");
    }

    #[test]
    fn two_consecutive_fast_crashes_trigger_safe_mode_and_ready_resets_it() {
        let mut st = LaunchHealthState::default();
        assert!(!should_enter_safe_mode(&st));

        // Launch 1 crashes after 5s (< 15s).
        record_launch_attempt(&mut st, 1_000);
        record_crash(&mut st, 1_005);
        assert_eq!(st.consecutive_crashes, 1);
        assert!(!should_enter_safe_mode(&st));

        // Launch 2 crashes after 8s (< 15s).
        record_launch_attempt(&mut st, 1_020);
        assert_eq!(st.consecutive_crashes, 1, "must not double-count Launch 1");
        record_crash(&mut st, 1_028);
        assert_eq!(st.consecutive_crashes, 2);
        assert!(should_enter_safe_mode(&st));

        // Launch 3 enters Safe Mode on boot.
        record_launch_attempt(&mut st, 1_100);
        assert!(should_enter_safe_mode(&st));

        // Reaching clean ready resets the counter.
        record_ready(&mut st);
        assert_eq!(st.consecutive_crashes, 0);
        assert!(!should_enter_safe_mode(&st));
    }

    #[test]
    fn two_abrupt_unrecorded_crashes_within_15s_trigger_safe_mode() {
        let mut st = LaunchHealthState::default();

        // Launch 1 dies hard at t+4s (never called record_crash or record_ready).
        record_launch_attempt(&mut st, 2_000);
        // Launch 2 starts at t+6s (< 15s).
        record_launch_attempt(&mut st, 2_006);
        assert_eq!(st.consecutive_crashes, 1);
        assert!(!should_enter_safe_mode(&st));

        // Launch 2 also dies hard; Launch 3 starts at t+14s (< 15s).
        record_launch_attempt(&mut st, 2_014);
        assert_eq!(st.consecutive_crashes, 2);
        assert!(should_enter_safe_mode(&st));
    }

    #[test]
    fn slow_crashes_or_clean_exits_do_not_trigger_safe_mode() {
        let mut st = LaunchHealthState::default();

        // Crash after 20s (>= 15s) does not count.
        record_launch_attempt(&mut st, 3_000);
        record_crash(&mut st, 3_020);
        assert_eq!(st.consecutive_crashes, 0);

        // Quick clean exit from setup screen does not count.
        record_launch_attempt(&mut st, 3_100);
        record_clean_exit(&mut st);
        record_launch_attempt(&mut st, 3_104);
        record_clean_exit(&mut st);
        record_launch_attempt(&mut st, 3_108);
        assert_eq!(st.consecutive_crashes, 0);
        assert!(!should_enter_safe_mode(&st));
    }

    #[test]
    fn tail_lines_returns_at_most_last_n_lines_in_order() {
        let text = "l1\nl2\nl3\nl4\nl5\n";
        assert_eq!(tail_lines(text, 2), vec!["l4", "l5"]);
        assert_eq!(tail_lines(text, 10), vec!["l1", "l2", "l3", "l4", "l5"]);
        assert!(tail_lines(text, 0).is_empty());
    }

    #[test]
    fn scrub_diagnostics_redacts_home_paths_and_secrets() {
        let raw = r#"{"path": "/Users/alice/Library/PraisonAI", "auth": "Bearer abc123XYZ_token", "url": "http://127.0.0.1/?token=secret999&x=1", "key": "sk-proj-1234567890abcdef", "computer_token": "deadbeefcafe"}"#;
        let scrubbed = scrub_diagnostics(raw, Some("/Users/alice"));
        assert!(!scrubbed.contains("/Users/alice"), "{scrubbed}");
        assert!(scrubbed.contains("~/Library/PraisonAI"), "{scrubbed}");
        assert!(!scrubbed.contains("abc123XYZ_token"), "{scrubbed}");
        assert!(scrubbed.contains("Bearer [REDACTED]"), "{scrubbed}");
        assert!(!scrubbed.contains("secret999"), "{scrubbed}");
        assert!(scrubbed.contains("token=[REDACTED]"), "{scrubbed}");
        assert!(!scrubbed.contains("1234567890abcdef"), "{scrubbed}");
        assert!(scrubbed.contains("sk-[REDACTED]"), "{scrubbed}");
        assert!(!scrubbed.contains("deadbeefcafe"), "{scrubbed}");
        assert!(scrubbed.contains("\"computer_token\": \"[REDACTED]\""), "{scrubbed}");
    }
}
