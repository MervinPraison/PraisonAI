//! Terminal output: answers on stdout, everything else on stderr.
//!
//! `println!` and `eprintln!` panic when the reader has gone away, as in
//! `praisonai-rust "..." | head -1`, so the CLI does not use them.

use std::io::{self, Write};

/// Nobody reads stdout any more. That is not a failure of the command.
///
/// A type of its own, so that a broken *network* connection, which is also an
/// `io::Error`, is never taken for it.
#[derive(Debug)]
pub struct StdoutClosed;

impl std::fmt::Display for StdoutClosed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stdout was closed")
    }
}

impl std::error::Error for StdoutClosed {}

/// Tell a closed stdout apart from one that cannot be written, such as a full disk.
pub fn stdout_error(error: io::Error) -> anyhow::Error {
    if error.kind() == io::ErrorKind::BrokenPipe {
        StdoutClosed.into()
    } else {
        anyhow::Error::new(error).context("cannot write to stdout")
    }
}

/// Write part of an answer and show it at once.
pub fn answer(text: &str) -> anyhow::Result<()> {
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(stdout_error)
}

/// Write a whole line of an answer.
pub fn answer_line(text: &str) -> anyhow::Result<()> {
    answer(&format!("{text}\n"))
}

/// Write to stderr. Failing to do so is ignored: there is nowhere to report it.
pub fn note(text: &str) {
    let mut stderr = io::stderr().lock();
    let _ = stderr
        .write_all(text.as_bytes())
        .and_then(|()| stderr.flush());
}

/// Write a line to stderr.
pub fn note_line(text: &str) {
    note(&format!("{text}\n"));
}
