//! Reclaiming an engine left behind by a previous run.
//!
//! `Engine::drop` and the reap on `RunEvent::Exit` handle an orderly quit, but
//! neither runs when the shell is killed by a signal or crashes -- and that was
//! observed, not theorised: `kill -TERM` on the app left the Python child
//! running and the lockfile claiming it was live. On the next launch a second
//! engine started alongside the first.
//!
//! So the lockfile is read at startup and acted on. This is what `lockfile.rs`
//! and `adopt.rs` were written for; until now nothing called either of them.

use std::path::{Path, PathBuf};

use crate::adopt::{decide, Decision, Expected, Observed, Rejected};
use crate::lockfile::{parse, LockState};
use crate::platform::Platform;

/// The command that stops a process, per platform.
///
/// Returned as data so the choice is testable. `/bin/kill` was spawned
/// unconditionally, and the call site discards the result -- so on Windows,
/// where there is no such binary, deciding to kill an orphan killed nothing
/// at all, which is the exact bug this module exists to prevent.
pub fn terminate_command(pid: u32, platform: Platform) -> (String, Vec<String>) {
    match platform {
        // No SIGTERM on Windows. /T takes the process tree with it, so a
        // trainer the engine spawned does not outlive the engine. The engine's
        // atexit cleanup does not get to run, which leaves a stale lockfile --
        // harmless, because `observe` compares the recorded start time and
        // reports a dead pid as gone.
        Platform::Windows => (
            "taskkill".into(),
            vec!["/PID".into(), pid.to_string(), "/T".into(), "/F".into()],
        ),
        // `kill(1)` rather than a libc dependency for one signal.
        _ => ("/bin/kill".into(), vec!["-TERM".into(), pid.to_string()]),
    }
}

/// Ask a process to stop, so the engine's own cleanup runs where it can.
pub fn kill_pid(pid: u32) {
    let (program, args) = terminate_command(pid, Platform::current());
    let mut command = std::process::Command::new(program);
    command.args(args);
    no_console(&mut command);
    let _ = command.status();
}

/// Keep a console window from flashing when a GUI app spawns a helper.
pub fn no_console(command: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}

/// The string whose hash identifies one run of one pid.
///
/// The engine computes the identical string in `_windows_start_time`. If the
/// two ever disagree the shell decides every live engine is a recycled pid and
/// starts a second one beside it -- silently, on every launch. That is why
/// this is a named function with a test on both sides rather than an inline
/// `format!`.
pub fn windows_start_key(pid: u32, creation_stamp: u64) -> String {
    format!("{pid}:{creation_stamp}")
}

pub fn lock_path(data_dir: &Path) -> PathBuf {
    data_dir.join("engine.lock")
}

pub fn token_path(data_dir: &Path) -> PathBuf {
    data_dir.join("engine.token")
}

/// Read the active engine Bearer token beside `engine.lock`, if present and non-empty.
pub fn read_engine_token(data_dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(token_path(data_dir)).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Atomically persist the active engine Bearer token with strict `0600` mode on Unix.
pub fn write_engine_token(data_dir: &Path, token: &str) -> std::io::Result<PathBuf> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "engine token must not be empty",
        ));
    }
    std::fs::create_dir_all(data_dir)?;
    let target = token_path(data_dir);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = data_dir.join(format!(".engine.token.{}.{seq}.tmp", std::process::id()));

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(err) = file.set_permissions(std::fs::Permissions::from_mode(0o600)) {
            drop(file);
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
    }
    if let Err(err) = file
        .write_all(trimmed.as_bytes())
        .and_then(|()| file.sync_all())
    {
        drop(file);
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    drop(file);
    if let Err(err) = std::fs::rename(&tmp, &target) {
        // On Windows, `rename` fails if the destination already exists.
        let _ = std::fs::remove_file(&target);
        if let Err(err2) = std::fs::rename(&tmp, &target) {
            let _ = std::fs::remove_file(&tmp);
            return Err(if err2.kind() == std::io::ErrorKind::NotFound {
                err
            } else {
                err2
            });
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600));
    }
    Ok(target)
}

/// Remove `engine.token` cleanly if present.
pub fn remove_engine_token(data_dir: &Path) {
    let _ = std::fs::remove_file(token_path(data_dir));
}

/// Confirm an adopted engine accepts `token` on an authenticated loopback route.
///
/// `/health` is intentionally unauthenticated for supervisor probes, so an
/// adopted engine whose `engine.token` is missing or stale would otherwise
/// pass `probe_health` and then reject every webview request with `401`.
pub fn probe_authenticated(port: u16, token: &str) -> bool {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let trimmed = token.trim();
    if trimmed.is_empty() || trimmed.contains(['\r', '\n']) {
        return false;
    }
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(1500)));
    let request = format!(
        "GET /computer/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {trimmed}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    let status = response
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    status == 200
}

/// Validate an adopted engine's persisted Bearer token, or reap it if unadoptable.
///
/// If `<data_dir>/engine.token` exists and `verify(port, token)` returns `true`,
/// returns `Some(token)` without disturbing the running engine. Otherwise kills
/// the lockfile PID and clears both `engine.lock` and `engine.token` so the
/// caller can cleanly respawn with a fresh session token.
pub fn adopt_engine_token(
    data_dir: &Path,
    port: u16,
    verify: impl FnOnce(u16, &str) -> bool,
    kill: impl FnOnce(u32),
) -> Option<String> {
    if let Some(token) = read_engine_token(data_dir) {
        if verify(port, &token) {
            return Some(token);
        }
    }
    let path = lock_path(data_dir);
    let contents = std::fs::read_to_string(&path).ok();
    if let LockState::Present(lock) = parse(contents.as_deref()) {
        kill(lock.pid);
    }
    let _ = std::fs::remove_file(&path);
    remove_engine_token(data_dir);
    None
}
/// FNV-1a over the raw `ps -o lstart=` line.
///
/// Not a parsed timestamp. `ps` prints a locale-dependent date -- on this
/// machine "Tue 25 Aug 15:26:04 2026", day before month -- which neither
/// `strptime` nor `date -j -f "%a %b %e %T %Y"` accepts. Both sides fell back
/// to a different default, never agreed, and every live engine looked like a
/// recycled pid. Hashing the string sidesteps the format entirely; the engine
/// computes the identical hash from the identical bytes.
pub fn fnv1a64(text: &str) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for b in text.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Ask the OS when a pid started, so a recycled pid is not mistaken for ours.
pub fn observe(pid: u32) -> Observed {
    #[cfg(windows)]
    {
        observe_windows(pid)
    }
    #[cfg(not(windows))]
    {
        observe_posix(pid)
    }
}

/// The Windows creation stamp, straight from kernel32.
///
/// There is no `ps`, so the POSIX path returned "no such process" for every
/// live engine -- and that decides Spawn, so a second engine started beside
/// the first on every launch.
#[cfg(windows)]
fn observe_windows(pid: u32) -> Observed {
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    use windows_sys::Win32::Foundation::CloseHandle;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> isize;
        fn GetProcessTimes(
            handle: isize,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle == 0 {
            return Observed::NoSuchProcess;
        }
        let (mut created, mut spare) = (FileTime::default(), FileTime::default());
        let ok = GetProcessTimes(
            handle,
            &mut created,
            &mut spare,
            &mut spare,
            &mut spare,
        );
        CloseHandle(handle as *mut std::ffi::c_void);
        if ok == 0 {
            return Observed::NoSuchProcess;
        }
        let stamp = ((created.high as u64) << 32) | created.low as u64;
        Observed::Running { start_time: fnv1a64(&windows_start_key(pid, stamp)) }
    }
}

#[cfg(not(windows))]
fn observe_posix(pid: u32) -> Observed {
    let out = std::process::Command::new("/bin/ps")
        .args(["-o", "lstart=", "-p", &pid.to_string()])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let line = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if line.is_empty() {
                Observed::NoSuchProcess
            } else {
                Observed::Running { start_time: fnv1a64(&line) }
            }
        }
        _ => Observed::NoSuchProcess,
    }
}

/// What to do about whatever the last run left behind.
/// `kill` is injected: a test that passed the real killer and its own pid
/// SIGTERM'd the test runner. Production passes [`kill_pid`].
pub fn reclaim(
    data_dir: &Path,
    interpreter: &str,
    venv_root: &str,
    health_ok: impl FnOnce(u16) -> bool,
    kill: impl FnOnce(u32),
) -> Decision {
    let path = lock_path(data_dir);
    let contents = std::fs::read_to_string(&path).ok();
    let state = parse(contents.as_deref());
    let lock = match &state {
        LockState::Present(l) => Some(l),
        // Corrupt or version-mismatched: a process may still be holding the
        // port and we cannot ask it anything, so respawning without clearing up
        // is how the orphan survives. Treat it as "nothing adoptable".
        _ => None,
    };
    let expected = Expected {
        interpreter,
        venv_root,
        // The engine hashes its settings; the shell does not read settings, so
        // it cannot compare. Pass the lock's own value: config drift is the
        // engine's business, and asserting on it here would reject every run.
        config_hash: lock.map(|l| l.config_hash.as_str()).unwrap_or(""),
    };
    let observed = lock.map(|l| observe(l.pid)).unwrap_or(Observed::NoSuchProcess);
    let decision = decide(lock, observed, expected, |l| health_ok(l.port));

    match (&decision, lock) {
        (Decision::KillAndRespawn(_), Some(l)) => {
            kill(l.pid);
            let _ = std::fs::remove_file(&path);
            remove_engine_token(data_dir);
        }
        (Decision::Spawn(Rejected::NoLock), _) => {}
        (Decision::Spawn(_), _) => {
            let _ = std::fs::remove_file(&path);
            remove_engine_token(data_dir);
        }
        _ => {}
    }
    decision
}

#[cfg(test)]
mod contract {
    //! The engine and the shell must hash a process identically.
    //!
    //! These fixtures were produced by `engine/server.py::_fnv1a64` and are
    //! asserted here. If either side's hashing changes, this fails rather than
    //! the two silently disagreeing -- which would make every live engine look
    //! like a recycled pid and start a second one beside it on every launch.
    //! `engine/test_portability.py` asserts the identical table.
    use super::{fnv1a64, terminate_command, windows_start_key};
    use crate::platform::Platform;

    const FIXTURES: &[(u32, u64, u64)] = &[
        (1234, 133_000_000_000_000_000, 8_396_559_443_335_285_342),
        (1, 0, 4_995_674_065_236_331_046),
        (65535, 9_223_372_036_854_775_815, 742_000_315_636_326_002),
    ];

    #[test]
    fn the_windows_start_key_hashes_the_way_the_engine_hashes_it() {
        for (pid, stamp, expected) in FIXTURES {
            assert_eq!(
                fnv1a64(&windows_start_key(*pid, *stamp)),
                *expected,
                "pid {pid} stamp {stamp}: the shell and the engine disagree"
            );
        }
    }

    #[test]
    fn the_start_key_is_the_shape_both_sides_agreed_on() {
        assert_eq!(windows_start_key(42, 7), "42:7");
    }

    #[test]
    fn windows_is_not_asked_to_run_a_binary_it_does_not_have() {
        let (program, args) = terminate_command(4242, Platform::Windows);
        assert!(!program.starts_with('/'), "{program} is a POSIX path");
        assert!(program.contains("taskkill"), "{program}");
        // /T so a trainer the engine spawned does not outlive the engine.
        assert!(args.iter().any(|a| a == "/T"), "{args:?}");
        assert!(args.iter().any(|a| a == "4242"), "{args:?}");
    }

    #[test]
    fn posix_still_asks_politely_first() {
        for platform in [Platform::Mac, Platform::Linux] {
            let (program, args) = terminate_command(99, platform);
            assert_eq!(program, "/bin/kill");
            assert_eq!(args[0], "-TERM", "a hard kill skips the engine's cleanup");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adopt::Lock;
    use crate::lockfile::render;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("reclaim-test-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write(dir: &Path, pid: u32, start_time: u64, port: u16) {
        std::fs::write(
            lock_path(dir),
            render(&Lock {
                pid,
                start_time,
                port,
                interpreter: "/py".into(),
                venv_root: "/venv".into(),
                config_hash: "abc".into(),
            }),
        )
        .unwrap();
    }

    #[test]
    fn no_lockfile_means_spawn_and_nothing_to_clean() {
        let d = tmp("nolock");
        assert_eq!(reclaim(&d, "/py", "/venv", |_| true, |_| {}), Decision::Spawn(Rejected::NoLock));
    }

    #[test]
    fn a_lock_for_a_dead_process_is_removed_rather_than_left_to_rot() {
        let d = tmp("dead");
        // pid 1 is alive but its start time will not match, and a pid that has
        // certainly never existed keeps this deterministic.
        write(&d, 4_000_000, 1, 51089);
        let decision = reclaim(&d, "/py", "/venv", |_| true, |_| {});
        assert_eq!(decision, Decision::Spawn(Rejected::ProcessGone));
        assert!(!lock_path(&d).exists(), "the stale lock survived");
    }

    #[test]
    fn a_corrupt_lock_does_not_crash_and_still_spawns() {
        let d = tmp("corrupt");
        std::fs::write(lock_path(&d), "").unwrap();
        assert!(matches!(reclaim(&d, "/py", "/venv", |_| true, |_| {}), Decision::Spawn(_)));
    }

    #[test]
    fn an_unhealthy_engine_is_killed_not_adopted() {
        let d = tmp("unhealthy");
        let me = std::process::id();
        let start = match observe(me) {
            Observed::Running { start_time } => start_time,
            Observed::NoSuchProcess => panic!("this process should be observable"),
        };
        write(&d, me, start, 51089);
        // health_ok says no, so adopting would hand the user a dead port.
        let killed = std::cell::Cell::new(None);
        let decision = reclaim(&d, "/py", "/venv", |_| false, |p| killed.set(Some(p)));
        assert!(matches!(decision, Decision::KillAndRespawn(_)), "{decision:?}");
        assert_eq!(killed.get(), Some(me), "decided to kill, then killed nothing");
        assert!(!lock_path(&d).exists(), "the lock outlived the process it named");
    }

    #[test]
    fn a_healthy_engine_from_the_same_venv_is_adopted() {
        let d = tmp("adopt");
        let me = std::process::id();
        let start = match observe(me) {
            Observed::Running { start_time } => start_time,
            Observed::NoSuchProcess => panic!("this process should be observable"),
        };
        write(&d, me, start, 51089);
        assert_eq!(reclaim(&d, "/py", "/venv", |_| true, |_| {}), Decision::Adopt { port: 51089 });
        assert!(lock_path(&d).exists(), "an adopted engine's lock must stay");
    }

    #[test]
    fn a_different_venv_is_never_adopted() {
        let d = tmp("othervenv");
        let me = std::process::id();
        let start = match observe(me) {
            Observed::Running { start_time } => start_time,
            Observed::NoSuchProcess => panic!("observable"),
        };
        write(&d, me, start, 51089);
        let killed = std::cell::Cell::new(None);
        let decision = reclaim(&d, "/py", "/somewhere-else", |_| true, |p| killed.set(Some(p)));
        assert!(matches!(decision, Decision::KillAndRespawn(_)), "{decision:?}");
        assert_eq!(killed.get(), Some(me));
    }
    #[test]
    fn write_read_remove_engine_token_enforces_0600_on_unix() {
        let d = tmp("token-io");
        let tok = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2";
        let path = write_engine_token(&d, tok).expect("write_engine_token failed");
        assert_eq!(path, token_path(&d));
        assert_eq!(read_engine_token(&d).as_deref(), Some(tok));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "engine.token must be 0600, got {mode:o}");
        }

        // Overwrite atomically.
        write_engine_token(&d, "tok-rotated-456").expect("overwrite token");
        assert_eq!(read_engine_token(&d).as_deref(), Some("tok-rotated-456"));

        remove_engine_token(&d);
        assert!(!path.exists());
        assert_eq!(read_engine_token(&d), None);
    }

    #[test]
    fn adopt_engine_token_returns_valid_token_without_killing() {
        let d = tmp("adopt-token-ok");
        write(&d, 4242, 99, 51089);
        write_engine_token(&d, "good-token").unwrap();
        let killed = std::cell::Cell::new(None);
        let adopted = adopt_engine_token(
            &d,
            51089,
            |port, tok| port == 51089 && tok == "good-token",
            |pid| killed.set(Some(pid)),
        );
        assert_eq!(adopted.as_deref(), Some("good-token"));
        assert_eq!(killed.get(), None, "a valid adopted engine must not be killed");
        assert!(lock_path(&d).exists());
        assert!(token_path(&d).exists());
    }

    #[test]
    fn adopt_engine_token_kills_and_cleans_when_token_missing() {
        let d = tmp("adopt-token-missing");
        write(&d, 4242, 99, 51089);
        let killed = std::cell::Cell::new(None);
        let adopted = adopt_engine_token(&d, 51089, |_, _| true, |pid| killed.set(Some(pid)));
        assert_eq!(adopted, None);
        assert_eq!(killed.get(), Some(4242));
        assert!(!lock_path(&d).exists(), "stale lock must be cleared before respawn");
        assert!(!token_path(&d).exists());
    }

    #[test]
    fn adopt_engine_token_kills_and_cleans_when_probe_returns_401() {
        let d = tmp("adopt-token-401");
        write(&d, 7777, 123, 51090);
        write_engine_token(&d, "stale-token").unwrap();
        let killed = std::cell::Cell::new(None);
        let adopted = adopt_engine_token(&d, 51090, |_, _| false, |pid| killed.set(Some(pid)));
        assert_eq!(adopted, None);
        assert_eq!(killed.get(), Some(7777));
        assert!(!lock_path(&d).exists(), "stale lock must be cleared on 401");
        assert!(!token_path(&d).exists(), "stale token must be cleared on 401");
    }

    #[test]
    fn probe_authenticated_checks_bearer_token_against_loopback_http() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let expected = "valid-session-token-1234";
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let ok = req.starts_with("GET /computer/status HTTP/1.1\r\n")
                    && req.contains(&format!("Authorization: Bearer {expected}"));
                let resp = if ok {
                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                } else {
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                };
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        assert!(probe_authenticated(port, expected));
        assert!(!probe_authenticated(port, "wrong-token"));
        assert!(!probe_authenticated(port, "bad\r\nInjected: 1"));
        server.join().unwrap();
    }
}

#[cfg(test)]
mod hash_agreement {
    use super::fnv1a64;

    /// Values produced by the engine's `_fnv1a64` for the same inputs. If these
    /// ever disagree, a live engine is misread as a recycled pid and the app
    /// starts a second one beside it -- which is exactly what happened.
    #[test]
    fn matches_the_engines_fnv1a() {
        assert_eq!(fnv1a64(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64("Tue 25 Aug 15:26:04 2026"), 0x1442_a707_ebec_e155);
    }
}

#[cfg(test)]
mod spawn_hygiene {
    //! A lint, not a behaviour test -- and labelled as one deliberately.
    //!
    //! Whether a child gets a console window is decided by a Windows creation
    //! flag that has no observable effect on macOS or Linux, so there is
    //! nothing to assert by running it here. What *can* be checked is that
    //! every place we start a process goes through `no_console`, which is the
    //! property that actually regressed: the helper existed, with a docstring
    //! naming the exact symptom, and two of the six call sites did not use it
    //! -- including the engine itself, which left a console window open beside
    //! the app for the entire session.

    use std::path::{Path, PathBuf};

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn workspace_sources() -> Vec<(String, String)> {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let roots = [
            manifest_dir.join("src"),
            manifest_dir.join("crates/praisonai-computer-core/src"),
        ];
        let mut files = Vec::new();
        for root in &roots {
            assert!(
                root.is_dir(),
                "expected workspace source directory to exist: {}",
                root.display()
            );
            collect_rs_files(root, &mut files);
        }
        files
            .into_iter()
            .map(|p| {
                let rel = p
                    .strip_prefix(&manifest_dir)
                    .unwrap_or(&p)
                    .display()
                    .to_string();
                let content = std::fs::read_to_string(&p)
                    .unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()));
                (rel, content)
            })
            .collect()
    }

    /// Lines that start a process, excluding tests and Unix-only paths.
    fn spawn_sites(source: &str) -> Vec<(usize, String)> {
        let mut sites = Vec::new();
        let mut in_test = false;
        for (index, line) in source.lines().enumerate() {
            if line.trim_start().starts_with("#[cfg(test)]") {
                in_test = true;
            }
            if in_test || line.trim_start().starts_with("//") {
                continue;
            }
            if line.contains("Command::new") {
                sites.push((index + 1, line.trim().to_string()));
            }
        }
        sites
    }

    #[test]
    fn every_process_we_start_suppresses_the_console_window() {
        let sources = workspace_sources();
        let mut missing = Vec::new();
        for (name, source) in &sources {
            for (line_no, line) in spawn_sites(source) {
                // The one exception: a command only ever built on Unix cannot
                // open a Windows console, and is guarded by cfg already.
                if line.contains("/bin/ps") || line.contains("\"curl\"") {
                    continue;
                }
                // `no_console` must appear before the command is spawned.
                // Scanned to the end of the statement rather than a fixed
                // number of lines: a 12-line window failed on a call that was
                // correctly guarded 16 lines down, past a comment.
                let window: String = source
                    .lines()
                    .skip(line_no.saturating_sub(1))
                    .take_while(|l| !l.contains("Command::new") || l.contains(&line[..8.min(line.len())]))
                    .take(40)
                    .collect::<Vec<_>>()
                    .join("\n");
                if !window.contains("no_console") {
                    missing.push(format!("{name}:{line_no}  {line}"));
                }
            }
        }
        assert!(
            missing.is_empty(),
            "these spawn a process without suppressing the console window:\n  {}",
            missing.join("\n  ")
        );
    }

    #[test]
    fn the_lint_can_actually_fail() {
        // A positive control: without it, a change that stops finding any
        // spawn site at all would make the test above vacuously pass.
        let sources = workspace_sources();
        assert!(
            sources.len() >= 10,
            "expected workspace walker to scan both crates, found only {} files",
            sources.len()
        );
        let sites: usize = sources.iter().map(|(_, s)| spawn_sites(s).len()).sum();
        assert!(sites >= 4, "the spawn-site scanner found almost nothing ({sites})");
        let unguarded = "fn x() { std::process::Command::new(\"uv\").spawn(); }";
        assert_eq!(spawn_sites(unguarded).len(), 1, "the scanner missed a plain spawn");
    }
}
