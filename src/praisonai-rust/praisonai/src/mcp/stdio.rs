//! Client transport over a child process: one JSON-RPC message per line.

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, Notify};
use tokio::task::JoinHandle;

use super::config::MCPConfig;
use super::jsonrpc::{self, Incoming, RpcError};
use super::session::{CallError, CallResult, Connection};
use crate::error::{Error, Result};

/// Variables a program needs to start at all. Everything else in our own
/// environment stays here unless `SecurityConfig::allow_env` is set.
#[cfg(not(windows))]
const BASE_ENV: &[&str] = &[
    "HOME", "LANG", "LC_ALL", "LOGNAME", "PATH", "SHELL", "TERM", "TMPDIR", "USER",
];
#[cfg(windows)]
const BASE_ENV: &[&str] = &[
    "APPDATA",
    "COMSPEC",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "PATH",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROGRAMFILES",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERNAME",
    "USERPROFILE",
    "WINDIR",
];

/// Messages waiting to be written. A server that stops reading slows callers
/// down instead of filling memory.
const OUTBOX: usize = 64;
/// Time for the last output and the exit status to arrive once a server ends.
const EXIT_GRACE: Duration = Duration::from_millis(500);
/// Time for a server to exit by itself after its stdin closes.
const CLOSE_GRACE: Duration = Duration::from_secs(2);

type Reply = std::result::Result<Value, RpcError>;

enum State {
    Open(HashMap<u64, oneshot::Sender<Reply>>),
    Closed(String),
}

/// Request bookkeeping shared by callers and the I/O task.
#[derive(Clone)]
struct Pending(Arc<Mutex<State>>);

impl Pending {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn closed(&self) -> Option<String> {
        match &*self.lock() {
            State::Open(_) => None,
            State::Closed(reason) => Some(reason.clone()),
        }
    }

    /// Dropping the reply channels wakes every waiting caller.
    fn close(&self, reason: String) {
        let mut state = self.lock();
        if matches!(*state, State::Open(_)) {
            *state = State::Closed(reason);
        }
    }

    fn remove(&self, id: u64) -> Option<oneshot::Sender<Reply>> {
        match &mut *self.lock() {
            State::Open(waiting) => waiting.remove(&id),
            State::Closed(_) => None,
        }
    }
}

/// Forgets a request when its caller stops waiting.
struct Forget<'a>(&'a Pending, u64);

impl Drop for Forget<'_> {
    fn drop(&mut self) {
        self.0.remove(self.1);
    }
}

pub(super) struct StdioConnection {
    pending: Pending,
    outbox: mpsc::Sender<Value>,
    shutdown: Arc<Notify>,
    /// Owns the child, so ending this task ends the process.
    io: Mutex<Option<JoinHandle<()>>>,
}

impl StdioConnection {
    pub fn spawn(config: &MCPConfig) -> Result<Self> {
        let program = config.transport.command.as_deref().unwrap_or_default();
        if program.trim().is_empty() {
            return Err(Error::config("stdio transport needs a command"));
        }
        config.security.check_child_process()?;

        let mut command = Command::new(program);
        command.args(&config.transport.args);
        if !config.security.allow_env {
            command.env_clear();
            for name in BASE_ENV {
                if let Some(value) = std::env::var_os(name) {
                    command.env(name, value);
                }
            }
        }
        let mut child = command
            .envs(&config.transport.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| Error::tool(format!("could not start {program:?}: {e}")))?;

        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(Error::tool("the server process has no pipes"));
        };
        tokio::spawn(log_stderr(
            stderr,
            config.name.clone(),
            config.debug,
            config.transport.env.values().cloned().collect(),
        ));
        Ok(Self::start(stdout, stdin, Some(child)))
    }

    /// Run the protocol over any byte streams.
    pub fn start(
        reader: impl AsyncRead + Send + Unpin + 'static,
        writer: impl AsyncWrite + Send + Unpin + 'static,
        child: Option<Child>,
    ) -> Self {
        let pending = Pending(Arc::new(Mutex::new(State::Open(HashMap::new()))));
        let (outbox, messages) = mpsc::channel(OUTBOX);
        let shutdown = Arc::new(Notify::new());
        let io = tokio::spawn(run_io(
            BufReader::new(reader),
            writer,
            messages,
            // Weak: the I/O task must not keep its own outbox open.
            outbox.downgrade(),
            child,
            pending.clone(),
            shutdown.clone(),
        ));
        Self {
            pending,
            outbox,
            shutdown,
            io: Mutex::new(Some(io)),
        }
    }

    fn closed_error(&self) -> String {
        self.pending
            .closed()
            .unwrap_or_else(|| "the connection is closed".to_string())
    }
}

#[async_trait]
impl Connection for StdioConnection {
    async fn request(&self, id: u64, method: &str, message: Value) -> CallResult<Value> {
        let (reply, answer) = oneshot::channel();
        match &mut *self.pending.lock() {
            State::Open(waiting) => waiting.insert(id, reply),
            State::Closed(reason) => return Err(CallError::not_processed(reason.clone())),
        };
        let _forget = Forget(&self.pending, id);
        if self.outbox.send(message).await.is_err() {
            return Err(CallError::not_processed(self.closed_error()));
        }
        match answer.await {
            Ok(outcome) => outcome.map_err(|e| CallError::reported(e, method)),
            Err(_) => {
                let reason = self.closed_error();
                Err(Error::tool(format!("{method} got no answer: {reason}")).into())
            }
        }
    }

    async fn notify(&self, message: Value) -> Result<()> {
        self.outbox
            .send(message)
            .await
            .map_err(|_| Error::tool(self.closed_error()))
    }

    fn notify_detached(&self, message: Value) {
        let _ = self.outbox.try_send(message);
    }

    fn closed(&self) -> Option<String> {
        self.pending.closed()
    }

    async fn close(&self) {
        self.shutdown.notify_one();
        let io = self
            .io
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(io) = io {
            let _ = io.await;
        }
    }
}

impl Drop for StdioConnection {
    fn drop(&mut self) {
        let io = self.io.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Some(io) = io {
            io.abort();
        }
    }
}

/// Moves messages until either side ends, then fails every waiting request.
async fn run_io(
    mut reader: impl AsyncBufRead + Unpin,
    mut writer: impl AsyncWrite + Unpin,
    mut messages: mpsc::Receiver<Value>,
    outbox: mpsc::WeakSender<Value>,
    mut child: Option<Child>,
    pending: Pending,
    shutdown: Arc<Notify>,
) {
    let (mut reason, wanted) = {
        let read = read_messages(&mut reader, &pending, &outbox);
        tokio::pin!(read);
        tokio::select! {
            ended = &mut read => (ended, false),
            ended = write_messages(&mut writer, &mut messages) => (ended, false),
            _ = exit_status(&mut child) => {
                // Its last answers may still be in the pipe. Bounded, because a
                // grandchild can hold the pipe open.
                let _ = tokio::time::timeout(EXIT_GRACE, &mut read).await;
                (String::new(), false)
            }
            _ = shutdown.notified() => ("the connection was closed".to_string(), true),
        }
    };
    if child.is_some() {
        // A server ends when its stdin closes.
        drop(writer);
        let grace = if wanted { CLOSE_GRACE } else { EXIT_GRACE };
        match tokio::time::timeout(grace, exit_status(&mut child)).await {
            Ok(status) if !wanted => reason = format!("the server process ended ({status})"),
            Ok(_) => {}
            Err(_) => {
                if let Some(child) = &mut child {
                    let _ = child.kill().await;
                }
            }
        }
    }
    tracing::debug!("MCP connection ended: {reason}");
    pending.close(reason);
}

/// Never resolves when there is no process to wait for.
async fn exit_status(child: &mut Option<Child>) -> String {
    match child {
        Some(child) => match child.wait().await {
            Ok(status) => status.to_string(),
            Err(e) => e.to_string(),
        },
        None => std::future::pending().await,
    }
}

async fn write_messages(
    writer: &mut (impl AsyncWrite + Unpin),
    messages: &mut mpsc::Receiver<Value>,
) -> String {
    while let Some(message) = messages.recv().await {
        let sent = async {
            writer.write_all(&jsonrpc::to_line(&message)).await?;
            writer.flush().await
        };
        if let Err(e) = sent.await {
            return format!("could not write to the server: {e}");
        }
    }
    "the connection was closed".to_string()
}

async fn read_messages(
    reader: &mut (impl AsyncBufRead + Unpin),
    pending: &Pending,
    outbox: &mpsc::WeakSender<Value>,
) -> String {
    loop {
        let line = match jsonrpc::read_line(reader).await {
            Ok(Some(line)) => line,
            Ok(None) => return "the server closed its output".to_string(),
            Err(e) => return format!("could not read from the server: {e}"),
        };
        let Some(messages) = Incoming::parse(&line) else {
            // Many servers print a banner. Its text is not logged: it can hold secrets.
            tracing::debug!("skipped a {}-byte line that is not JSON-RPC", line.len());
            continue;
        };
        for message in messages {
            match message {
                Incoming::Response { id, outcome } => {
                    match id.as_u64().and_then(|id| pending.remove(id)) {
                        Some(caller) => drop(caller.send(outcome)),
                        None => tracing::debug!("answer to unknown request {id}"),
                    }
                }
                Incoming::Request { id, method, .. } => {
                    // Not awaited: waiting here while the server waits for us to
                    // read would block both sides.
                    if let Some(outbox) = outbox.upgrade() {
                        let answer = jsonrpc::answer_server_request(id, &method);
                        if outbox.try_send(answer).is_err() {
                            tracing::warn!(
                                "dropped the answer to {method}: the server is not reading"
                            );
                        }
                    }
                }
                Incoming::Notification { method, .. } => tracing::trace!("notification {method}"),
            }
        }
    }
}

/// Keep stderr empty, so that a chatty server cannot block on it.
async fn log_stderr(
    stderr: impl AsyncRead + Unpin,
    name: String,
    debug: bool,
    secrets: Vec<String>,
) {
    let mut reader = BufReader::new(stderr);
    loop {
        let line = match jsonrpc::read_line(&mut reader).await {
            Ok(Some(line)) => line,
            Ok(None) | Err(Error::Io(_)) => return,
            Err(_) => continue, // an endless line: drop what was read and go on
        };
        let line = redact(&String::from_utf8_lossy(&line), &secrets);
        if debug {
            tracing::info!("[{name}] {line}");
        } else {
            tracing::debug!("[{name}] {line}");
        }
    }
}

/// Hide configured environment values. Very short ones ("1", "true") are not
/// secrets, and replacing them would garble the text.
pub(super) fn redact(line: &str, secrets: &[String]) -> String {
    secrets
        .iter()
        .filter(|s| s.len() >= 6)
        .fold(line.to_string(), |line, s| {
            line.replace(s.as_str(), "[redacted]")
        })
}
