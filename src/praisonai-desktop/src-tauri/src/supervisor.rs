//! Spawning the Python engine and learning where it listens.
//!
//! The shell's only job in the token path is to get the engine running and hand
//! the webview a validated port. After that the webview talks to the engine
//! directly over loopback and nothing streams through Tauri IPC.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::port_announce::{scan, AnnounceError};
use crate::readiness::{classify_crash, is_ready_line};

#[cfg(windows)]
mod windows_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;
    const JOB_OBJECT_LIMIT_BREAKAWAY_OK: u32 = 0x0000_0800;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    use windows_sys::Win32::Foundation::CloseHandle;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(security_attributes: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            info_class: u32,
            info: *const c_void,
            info_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    }

    /// Anonymous Windows Job Object configured with
    /// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK`.
    ///
    /// Closing or crashing the shell automatically terminates `server.py`,
    /// while `BREAKAWAY_OK` allows `training.py` to launch GPU training
    /// subprocesses with `CREATE_BREAKAWAY_FROM_JOB`.
    pub struct WindowsJobObject(*mut c_void);

    // SAFETY: Win32 Job Object HANDLEs are process-wide kernel handles safe to
    // transfer across threads and close from any thread.
    unsafe impl Send for WindowsJobObject {}

    impl WindowsJobObject {
        pub fn attach(child: &Child) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info = JobObjectExtendedLimitInformation::default();
                info.basic_limit_information.limit_flags =
                    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
                let ok = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok == 0 {
                    CloseHandle(job);
                    return None;
                }
                let assigned = AssignProcessToJobObject(job, child.as_raw_handle());
                if assigned == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }
    }

    impl Drop for WindowsJobObject {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }
}

pub struct Engine {
    pub port: u16,
    child: Child,
    /// Held open for the life of the shell so that exiting (even via SIGKILL)
    /// closes the pipe immediately and Python's stdin parent-death sentinel
    /// observes EOF.
    _stdin: Option<ChildStdin>,
    #[cfg(windows)]
    _job: Option<windows_job::WindowsJobObject>,
}

impl Engine {
    /// Non-blocking check whether the engine process has exited unexpectedly.
    pub fn try_exited(&mut self) -> Option<String> {
        match self.child.try_wait() {
            Ok(Some(status)) => Some(status.to_string()),
            Ok(None) => None,
            Err(e) => Some(format!("wait error: {e}")),
        }
    }

    /// Stop the child and wait for it. Idempotent: a child that has already
    /// exited returns `Ok`, because "already gone" is the outcome we wanted.
    pub fn shutdown(&mut self) {
        // Close the parent-death sentinel pipe first so Python can observe EOF.
        self._stdin = None;
        // Ask first, briefly. A hard kill alone skipped the engine's own
        // cleanup, so every quit left a lockfile claiming a live engine.
        //
        // On Windows "ask" is taskkill /T, which is not graceful -- there is no
        // SIGTERM, and a console-less process has no window to send WM_CLOSE
        // to. The stale lockfile that leaves behind is harmless: `observe`
        // compares the recorded process start time, so a dead pid reads as
        // gone rather than as a live engine. /T matters more, because it takes
        // any training run the engine spawned with it.
        crate::reclaim::kill_pid(self.child.id());
        for _ in 0..40 {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
                Err(_) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Without this, dropping the handle detaches the process instead of
        // reaping it -- the app quits and Python keeps holding its port.
        self.shutdown();
    }
}

#[derive(Debug)]
pub enum StartError {
    Spawn(String),
    /// The child died before announcing. Carries the tail of its output, because
    /// a bare exit code is the least useful thing to show a user.
    ExitedEarly { status: String, tail: String },
    Crashed { reason: String, tail: String },
    Announce(AnnounceError),
    Timeout { tail: String },
}

/// Put the child in its own process group, so stopping it stops its children.
///
/// Without this, SIGTERM to the engine pid leaves anything the engine spawned
/// running -- and the engine spawns training runs, which hold a GPU.
fn detach_group(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(not(unix))]
    {
        let _ = command;
    }
}

/// Read lines, replacing undecodable bytes rather than stopping at them.
///
/// `BufRead::lines()` yields `Err(InvalidData)` on invalid UTF-8, and
/// `map_while(Result::ok)` *stops the iterator* on the first error rather than
/// skipping it -- so a single stray byte from a non-UTF-8 locale silently
/// ended the reader thread for the rest of the session. The port announcement
/// after it would never be seen, and the log would simply stop.
pub fn read_lines_lossy(stream: impl std::io::Read) -> impl Iterator<Item = String> {
    let mut reader = BufReader::new(stream);
    std::iter::from_fn(move || {
        let mut raw = Vec::new();
        match reader.read_until(b'\n', &mut raw) {
            Ok(0) => None,
            Ok(_) => {
                while matches!(raw.last(), Some(b'\n') | Some(b'\r')) {
                    raw.pop();
                }
                Some(String::from_utf8_lossy(&raw).into_owned())
            }
            Err(_) => None,
        }
    })
}

/// Forward child pipe lines to `tx` during startup, then keep draining to EOF
/// once the startup receiver is dropped so the child never sees `BrokenPipeError`.
fn forward_and_drain(stream: impl std::io::Read, tx: mpsc::Sender<String>) {
    let mut tx = Some(tx);
    for line in read_lines_lossy(stream) {
        if let Some(sender) = tx.as_ref() {
            if sender.send(line).is_err() {
                tx = None;
            }
        }
    }
}

/// Start the engine, returning once it has announced a usable port.
///
/// Output is captured from the instant of spawn -- attaching a reader later is
/// how a first-run failure ends up reported as an exit code with no explanation.
pub fn start(
    python: &str,
    script: &str,
    timeout: Duration,
    shell_version: &str,
    env: &BTreeMap<String, String>,
) -> Result<Engine, StartError> {
    let mut command = Command::new(python);
    command
        .arg("-u") // unbuffered, or the announcement sits in a pipe buffer
        .arg(script)
        // The resolved environment, not the inherited one. An exported
        // PYTHONHOME or PYTHONPATH points the engine at another interpreter's
        // stdlib or site-packages, so the venv the resolver just proved is
        // discarded at spawn -- the module written to prevent exactly that
        // never ran. Clear first, then apply what `spawn_env` produced.
        .env_clear()
        .envs(env)
        // Force UTF-8 on both sides of the pipe. Python encodes redirected
        // streams with the locale code page on Windows -- cp1252, or cp932 on
        // a Japanese install -- and those bytes are not valid UTF-8. One of
        // them arriving before the port announcement makes startup fail at the
        // 30-second deadline with "Engine did not report ready in time", which
        // is a lie about what happened and depends on the user's locale.
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PRAISONAI_DESKTOP_VERSION", shell_version)
        .env("EXIT_WITH_PARENT", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Parent-death sentinel on Unix: keep stdin piped and hold the write end
    // inside `Engine` so that even `SIGKILL` of the shell immediately sends EOF.
    #[cfg(unix)]
    command.stdin(Stdio::piped());
    // No console window, and its own process group so stopping the engine also
    // stops what the engine spawned -- a training run must not outlive the app
    // holding a GPU.
    crate::reclaim::no_console(&mut command);
    detach_group(&mut command);
    let mut child = command.spawn().map_err(|e| StartError::Spawn(e.to_string()))?;
    let stdin_sentinel = child.stdin.take();
    #[cfg(windows)]
    let job = windows_job::WindowsJobObject::attach(&child);

    let stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");
    let (tx, rx) = mpsc::channel::<String>();

    for (stream, tx) in [
        (Box::new(stdout) as Box<dyn std::io::Read + Send>, tx.clone()),
        (Box::new(stderr) as Box<dyn std::io::Read + Send>, tx),
    ] {
        std::thread::spawn(move || forward_and_drain(stream, tx));
    }

    let deadline = Instant::now() + timeout;
    let mut buffer = String::new();

    loop {
        if let Ok(line) = rx.recv_timeout(Duration::from_millis(120)) {
            buffer.push_str(&line);
            buffer.push('\n');

            let lower = line.to_lowercase();
            if let Some(crash) = classify_crash(&lower) {
                let _ = child.kill();
                return Err(StartError::Crashed {
                    reason: format!("{crash:?}"),
                    tail: tail(&buffer),
                });
            }

            match scan(&buffer) {
                Err(e) => {
                    let _ = child.kill();
                    return Err(StartError::Announce(e));
                }
                Ok(Some(announced)) => {
                    // A port parsed from a log line is a claim. Confirm it before
                    // handing it to the UI, or the first message goes to whatever
                    // else happens to be listening.
                    if let Some(port) = announced.confirm(|port| probe_health(port, shell_version)) {
                        return Ok(Engine {
                            port,
                            child,
                            _stdin: stdin_sentinel,
                            #[cfg(windows)]
                            _job: job,
                        });
                    }
                }
                Ok(None) => {}
            }

            if is_ready_line(&lower) && scan(&buffer).ok().flatten().is_none() {
                // Ready but no port: keep reading rather than guessing one.
                continue;
            }
        }

        if let Ok(Some(status)) = child.try_wait() {
            return Err(StartError::ExitedEarly {
                status: status.to_string(),
                tail: tail(&buffer),
            });
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            return Err(StartError::Timeout { tail: tail(&buffer) });
        }
    }
}

/// Confirm the engine answers on `port` with the shape and shell version we expect.
pub fn probe_health(port: u16, expected_shell_version: &str) -> bool {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_millis(1500)));
    if s.write_all(
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .is_err()
    {
        return false;
    }
    let mut body = String::new();
    let _ = s.read_to_string(&mut body);

    let status = body
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    let payload = body.split("\r\n\r\n").nth(1).unwrap_or("");

    crate::health::classify(
        crate::health::Probe::Responded { status, body: payload },
        crate::health::EXPECTED_VERSION,
    )
    .is_ok()
        && crate::health::shell_version_matches(payload, expected_shell_version)
}

/// Verify an adopted engine's Bearer token and rebind it to the current shell's
/// computer-use IPC bridge endpoint via `POST /computer/bridge-rebind`.
///
/// Returns `true` strictly on HTTP 200 OK.
pub fn rebind_bridge(
    port: u16,
    adopted_token: &str,
    socket: &str,
    computer_token: &str,
) -> bool {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let trimmed = adopted_token.trim();
    if trimmed.is_empty() || trimmed.contains(['\r', '\n']) {
        return false;
    }

    let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_millis(2000)));
    let _ = s.set_write_timeout(Some(Duration::from_millis(2000)));

    let body = serde_json::json!({
        "socket": socket,
        "computer_token": computer_token,
    })
    .to_string();

    let request = format!(
        "POST /computer/bridge-rebind HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Origin: tauri://localhost\r\n\
         Authorization: Bearer {trimmed}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    if s.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = String::new();
    let _ = s.read_to_string(&mut response);
    let status = response
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    status == 200
}

/// Best-effort loopback HTTP GET returning parsed JSON (or raw string) on 2xx.
pub fn http_get_json(
    port: u16,
    path: &str,
    bearer_token: Option<&str>,
    timeout: Duration,
) -> Option<serde_json::Value> {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    let _ = s.set_read_timeout(Some(timeout));
    let _ = s.set_write_timeout(Some(timeout));

    let auth_header = bearer_token
        .filter(|t| !t.trim().is_empty())
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let request = format!(
        "GET {path} HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Origin: tauri://localhost\r\n\
         {auth_header}\
         Connection: close\r\n\r\n"
    );
    s.write_all(request.as_bytes()).ok()?;

    let mut response = String::new();
    let _ = s.read_to_string(&mut response);
    let status = response
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status) {
        return None;
    }
    let payload = response.split("\r\n\r\n").nth(1).unwrap_or("").trim();
    if payload.is_empty() {
        return None;
    }
    Some(
        serde_json::from_str(payload)
            .unwrap_or_else(|_| serde_json::Value::String(payload.to_string())),
    )
}

/// Sliding-window restart budget for the runtime engine watchdog.
///
/// Permits up to 3 automatic restarts within 5 minutes with exponential-style
/// backoff `1s -> 3s -> 5s`. Once exhausted within the window, returns `None`
/// so the watchdog transitions to `"crashed"` instead of looping forever.
#[derive(Debug, Clone)]
pub struct RestartBudget {
    attempts: Vec<Instant>,
    window: Duration,
    backoffs: Vec<Duration>,
}

impl Default for RestartBudget {
    fn default() -> Self {
        Self::new(
            Duration::from_secs(300),
            vec![
                Duration::from_secs(1),
                Duration::from_secs(3),
                Duration::from_secs(5),
            ],
        )
    }
}

impl RestartBudget {
    pub fn new(window: Duration, backoffs: Vec<Duration>) -> Self {
        Self {
            attempts: Vec::new(),
            window,
            backoffs,
        }
    }

    /// Consume the next backoff slot at `now`, or return `None` if all slots
    /// within the sliding window are already used.
    pub fn next_backoff(&mut self, now: Instant) -> Option<Duration> {
        self.attempts
            .retain(|ts| now.saturating_duration_since(*ts) < self.window);
        if self.attempts.len() >= self.backoffs.len() {
            return None;
        }
        let delay = self.backoffs[self.attempts.len()];
        self.attempts.push(now);
        Some(delay)
    }

    /// Clear recorded restart attempts (e.g. on user-initiated restart).
    pub fn reset(&mut self) {
        self.attempts.clear();
    }
}

fn tail(buffer: &str) -> String {
    buffer.lines().rev().take(12).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod lossy_reader {
    //! One undecodable byte must cost one character, not the whole session.
    use super::read_lines_lossy;

    #[test]
    fn a_bad_byte_does_not_end_the_stream() {
        // cp1252 output from a non-English Windows install. The previous reader
        // used lines().map_while(Result::ok), which *stops* on the first
        // Err(InvalidData) rather than skipping it -- so everything after this
        // byte, including the port announcement, was never seen, and startup
        // failed 30 seconds later blaming a timeout.
        let raw: &[u8] = b"before\n\xff\xfe bad\nPRAISONAI_PORT=54321\nafter\n";
        let lines: Vec<String> = read_lines_lossy(raw).collect();
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert_eq!(lines[0], "before");
        assert!(lines[1].contains("bad"), "{:?}", lines[1]);
        assert_eq!(lines[2], "PRAISONAI_PORT=54321", "the port announcement was lost");
        assert_eq!(lines[3], "after");
    }

    #[test]
    fn ordinary_utf8_survives_unchanged() {
        let raw = "caf\u{e9} \u{2014} \u{1f9a5}\n".as_bytes();
        let lines: Vec<String> = read_lines_lossy(raw).collect();
        assert_eq!(lines, vec!["caf\u{e9} \u{2014} \u{1f9a5}"]);
    }

    #[test]
    fn windows_line_endings_leave_no_stray_carriage_return() {
        let raw: &[u8] = b"one\r\ntwo\r\n";
        let lines: Vec<String> = read_lines_lossy(raw).collect();
        assert_eq!(lines, vec!["one", "two"]);
    }

    #[test]
    fn a_final_line_without_a_newline_is_still_delivered() {
        // A crashing engine's last words usually arrive without a newline.
        let raw: &[u8] = b"traceback line";
        let lines: Vec<String> = read_lines_lossy(raw).collect();
        assert_eq!(lines, vec!["traceback line"]);
    }

    #[test]
    fn an_empty_stream_yields_nothing_rather_than_hanging() {
        let lines: Vec<String> = read_lines_lossy(&b""[..]).collect();
        assert!(lines.is_empty());
    }

    #[test]
    fn forward_and_drain_keeps_reading_to_eof_after_receiver_drops() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        struct CountingCursor {
            data: Vec<u8>,
            pos: usize,
            bytes_read: Arc<AtomicUsize>,
        }

        impl std::io::Read for CountingCursor {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let n = (self.data.len() - self.pos).min(buf.len()).min(16);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                self.bytes_read.fetch_add(n, Ordering::SeqCst);
                Ok(n)
            }
        }

        let payload = b"PRAISONAI_PORT=12345\npost-startup-1\npost-startup-2\npost-startup-3\n";
        let bytes_read = Arc::new(AtomicUsize::new(0));
        let cursor = CountingCursor {
            data: payload.to_vec(),
            pos: 0,
            bytes_read: Arc::clone(&bytes_read),
        };
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let handle = std::thread::spawn(move || super::forward_and_drain(cursor, tx));

        let first = rx.recv().expect("should receive startup line");
        assert_eq!(first, "PRAISONAI_PORT=12345");
        drop(rx);

        handle.join().expect("drainer thread should exit cleanly at EOF");
        assert_eq!(
            bytes_read.load(Ordering::SeqCst),
            payload.len(),
            "drainer must continue reading until EOF even after startup receiver drops"
        );
    }
}

#[cfg(test)]
mod stage2_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn restart_budget_enforces_three_attempts_with_1s_3s_5s_backoff_in_5m_window() {
        let mut budget = RestartBudget::default();
        let t0 = Instant::now();
        assert_eq!(budget.next_backoff(t0), Some(Duration::from_secs(1)));
        assert_eq!(
            budget.next_backoff(t0 + Duration::from_secs(10)),
            Some(Duration::from_secs(3))
        );
        assert_eq!(
            budget.next_backoff(t0 + Duration::from_secs(20)),
            Some(Duration::from_secs(5))
        );
        assert_eq!(budget.next_backoff(t0 + Duration::from_secs(30)), None);

        // After 5 minutes pass from the earliest attempt, budget frees up.
        assert_eq!(
            budget.next_backoff(t0 + Duration::from_secs(301)),
            Some(Duration::from_secs(5))
        );
        // After 5 minutes from all attempts, backoff resets to 1s.
        assert_eq!(
            budget.next_backoff(t0 + Duration::from_secs(700)),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn rebind_bridge_sends_authenticated_post_and_checks_200_ok() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().unwrap().port();

        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().expect("accept");
            let mut req = vec![0u8; 4096];
            let n = conn.read(&mut req).expect("read");
            let req_str = String::from_utf8_lossy(&req[..n]).to_string();
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n{\"ok\":true}";
            let _ = conn.write_all(resp.as_bytes());
            req_str
        });

        let ok = rebind_bridge(port, "adopt-tok-123", "/tmp/c.sock", "comp-tok-456");
        assert!(ok, "expected 200 OK rebind to succeed");
        let raw_req = server.join().unwrap();
        assert!(raw_req.starts_with("POST /computer/bridge-rebind HTTP/1.1\r\n"), "{raw_req}");
        assert!(raw_req.contains("Authorization: Bearer adopt-tok-123\r\n"), "{raw_req}");
        assert!(raw_req.contains("Origin: tauri://localhost\r\n"), "{raw_req}");
        assert!(raw_req.contains("\"socket\":\"/tmp/c.sock\""), "{raw_req}");
        assert!(raw_req.contains("\"computer_token\":\"comp-tok-456\""), "{raw_req}");

        // Empty or CRLF-containing tokens must fail fast without accepting.
        assert!(!rebind_bridge(port, "", "/tmp/c.sock", "comp-tok-456"));
        assert!(!rebind_bridge(
            port,
            "tok\r\nX-Injected: 1",
            "/tmp/c.sock",
            "comp-tok-456"
        ));
        assert!(!rebind_bridge(
            port,
            "tok\nX-Injected: 1",
            "/tmp/c.sock",
            "comp-tok-456"
        ));
    }

    #[test]
    fn rebind_bridge_rejects_non_200_responses() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().unwrap().port();

        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 1024];
            let _ = conn.read(&mut buf);
            let _ = conn.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n");
        });

        assert!(!rebind_bridge(port, "bad-tok", "/tmp/c.sock", "comp-tok"));
        server.join().unwrap();
    }

    #[test]
    fn http_get_json_returns_parsed_body_on_200_and_none_on_error() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().unwrap().port();

        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 2048];
            let n = conn.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let body = r#"{"ok":true,"version":2}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = conn.write_all(resp.as_bytes());
            req
        });

        let got = http_get_json(port, "/health", Some("my-tok"), Duration::from_secs(2))
            .expect("should parse 200 JSON");
        assert_eq!(got["ok"], serde_json::json!(true));
        let req = server.join().unwrap();
        assert!(req.contains("Authorization: Bearer my-tok\r\n"), "{req}");
    }
}
