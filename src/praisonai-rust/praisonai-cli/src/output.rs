//! Terminal output: answers on stdout, everything else on stderr.
//!
//! `println!` and `eprintln!` panic when the reader has gone away, as in
//! `praisonai-rust "..." | head -1`, so the CLI does not use them.
//!
//! A write also waits for as long as a reader pauses. It happens on a thread of
//! its own, so that waiting for it can be cancelled, for example by Ctrl-C.

use std::io::{self, Write};
use std::sync::{mpsc, OnceLock};

use tokio::sync::oneshot;

/// Text to write, and where to report that it was written.
type Job = (String, oneshot::Sender<io::Result<()>>);

/// Writes to one stream, in the order of the calls.
struct Writer(OnceLock<mpsc::Sender<Job>>);

static STDOUT: Writer = Writer(OnceLock::new());
static STDERR: Writer = Writer(OnceLock::new());

impl Writer {
    /// Returns when the text is written and flushed, so nothing is lost at exit.
    async fn write(&self, stream: impl Write + Send + 'static, text: String) -> io::Result<()> {
        let jobs = self.0.get_or_init(|| Self::start(stream));
        let (done, written) = oneshot::channel();
        let stopped = || io::Error::other("the writer thread has stopped");
        jobs.send((text, done)).map_err(|_| stopped())?;
        written.await.map_err(|_| stopped())?
    }

    /// Not on Tokio's blocking pool: a stuck write there keeps the runtime, and
    /// so the process, from ending.
    fn start(mut stream: impl Write + Send + 'static) -> mpsc::Sender<Job> {
        let (sender, jobs) = mpsc::channel::<Job>();
        std::thread::spawn(move || {
            for (text, done) in jobs {
                let result = stream
                    .write_all(text.as_bytes())
                    .and_then(|()| stream.flush());
                // Nobody waits any more if the caller was cancelled.
                let _ = done.send(result);
            }
        });
        sender
    }
}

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
pub async fn answer(text: impl Into<String>) -> anyhow::Result<()> {
    STDOUT
        .write(io::stdout(), text.into())
        .await
        .map_err(stdout_error)
}

/// Write a whole line of an answer.
pub async fn answer_line(text: &str) -> anyhow::Result<()> {
    answer(format!("{text}\n")).await
}

/// Write to stderr. Failing to do so is ignored: there is nowhere to report it.
pub async fn note(text: impl Into<String>) {
    let _ = STDERR.write(io::stderr(), text.into()).await;
}

/// Write a line to stderr.
pub async fn note_line(text: &str) {
    note(format!("{text}\n")).await;
}
