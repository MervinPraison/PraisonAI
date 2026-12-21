//! Authenticated IPC primitives and OS endpoint resolution for PraisonAI Computer Use.
//!
//! Re-exports all wire protocol codecs, token helpers, SDDL builder, and schemas
//! from `praisonai-computer-core`, and adds platform-aware endpoint resolution
//! plus hardened Unix socket directory/listener binding.

use std::path::{Path, PathBuf};

pub use praisonai_computer_core::ipc::*;
pub use praisonai_computer_core::schema::*;

use crate::platform::Platform;

/// Maximum byte length allowed for a Unix Domain Socket path before falling back
/// to a short `/tmp/praisonai-<id>/c.sock` path (macOS `sockaddr_un.sun_path` is 104 bytes).
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 100;

/// Shared system temporary directories that must never be `chmod`'d or used
/// directly as a private socket parent directory.
pub const SHARED_TMP_DIRS: &[&str] = &["/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"];

/// Resolved platform-specific local IPC endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcEndpoint {
    UnixSocket(PathBuf),
    WindowsNamedPipe(String),
}

/// Sanitize a username so it is safe in a Windows Named Pipe or temp directory name.
fn sanitize_user(user: Option<&str>) -> String {
    let cleaned: String = user
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "default".to_string()
    } else {
        cleaned
    }
}

fn unix_fallback_id(user: Option<&str>, uid: Option<u32>) -> String {
    if let Some(u) = uid {
        return u.to_string();
    }
    if let Some(name) = user.filter(|s| !s.trim().is_empty()) {
        return sanitize_user(Some(name));
    }
    #[cfg(unix)]
    {
        // SAFETY: `geteuid` has no preconditions and always succeeds on POSIX.
        unsafe { libc::geteuid() }.to_string()
    }
    #[cfg(not(unix))]
    {
        "default".to_string()
    }
}

fn path_byte_len(path: &Path) -> usize {
    path.as_os_str().as_encoded_bytes().len()
}

/// Resolve the computer-use IPC endpoint with an explicit optional numeric UID.
pub fn resolve_ipc_endpoint_with_uid(
    platform: Platform,
    home: Option<&Path>,
    xdg_runtime_dir: Option<&Path>,
    user: Option<&str>,
    uid: Option<u32>,
) -> IpcEndpoint {
    match platform {
        Platform::Mac => {
            if let Some(h) = home.filter(|p| !p.as_os_str().is_empty()) {
                let candidate = h
                    .join("Library/Application Support/PraisonAI")
                    .join("computer.sock");
                if path_byte_len(&candidate) < MAX_UNIX_SOCKET_PATH_BYTES {
                    return IpcEndpoint::UnixSocket(candidate);
                }
            }
            let id = unix_fallback_id(user, uid);
            IpcEndpoint::UnixSocket(PathBuf::from(format!("/tmp/praisonai-{id}/c.sock")))
        }
        Platform::Linux => {
            if let Some(runtime_dir) = xdg_runtime_dir.filter(|p| !p.as_os_str().is_empty()) {
                let candidate = runtime_dir.join("praisonai-computer.sock");
                if path_byte_len(&candidate) < MAX_UNIX_SOCKET_PATH_BYTES {
                    return IpcEndpoint::UnixSocket(candidate);
                }
                let id = unix_fallback_id(user, uid);
                return IpcEndpoint::UnixSocket(PathBuf::from(format!(
                    "/tmp/praisonai-{id}/c.sock"
                )));
            }
            let id = unix_fallback_id(user, uid);
            let candidate = PathBuf::from(format!("/tmp/praisonai-{id}/praisonai-computer.sock"));
            if path_byte_len(&candidate) < MAX_UNIX_SOCKET_PATH_BYTES {
                IpcEndpoint::UnixSocket(candidate)
            } else {
                IpcEndpoint::UnixSocket(PathBuf::from(format!("/tmp/praisonai-{id}/c.sock")))
            }
        }
        Platform::Windows => {
            let u = sanitize_user(user);
            IpcEndpoint::WindowsNamedPipe(format!(r"\\.\pipe\praisonai-computer-{u}"))
        }
    }
}

/// Resolve the computer-use IPC endpoint for the requested platform.
///
/// - macOS: `~/Library/Application Support/PraisonAI/computer.sock` (falls back to
///   `/tmp/praisonai-{uid_or_user}/c.sock` when the path reaches 100 bytes for `SUN_LEN`).
/// - Linux: `$XDG_RUNTIME_DIR/praisonai-computer.sock` (fallback
///   `/tmp/praisonai-{uid_or_user}/praisonai-computer.sock`, aligned with Python `bridge.py`).
/// - Windows: `\\.\pipe\praisonai-computer-<user>`
pub fn resolve_ipc_endpoint(
    platform: Platform,
    home: Option<&Path>,
    xdg_runtime_dir: Option<&Path>,
    user: Option<&str>,
) -> IpcEndpoint {
    resolve_ipc_endpoint_with_uid(platform, home, xdg_runtime_dir, user, None)
}

/// Resolve the computer-use IPC endpoint for the current host environment.
pub fn current_ipc_endpoint() -> IpcEndpoint {
    let platform = Platform::current();
    let home = std::env::var_os(platform.home_var())
        .or_else(|| std::env::var_os("HOME"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let xdg = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .ok();
    #[cfg(unix)]
    let uid = Some(unsafe { libc::geteuid() });
    #[cfg(not(unix))]
    let uid = None;
    resolve_ipc_endpoint_with_uid(platform, home.as_deref(), xdg.as_deref(), user.as_deref(), uid)
}

/// Return `true` if `dir` matches a shared system temporary root (`/tmp`, `/private/tmp`, etc.).
pub fn is_shared_tmp_dir(dir: &Path) -> bool {
    let raw = dir.to_string_lossy();
    let trimmed = raw.trim_end_matches('/');
    if SHARED_TMP_DIRS.contains(&trimmed) {
        return true;
    }
    if let Ok(canon) = std::fs::canonicalize(dir) {
        let canon_str = canon.to_string_lossy();
        let canon_trimmed = canon_str.trim_end_matches('/');
        if SHARED_TMP_DIRS.contains(&canon_trimmed) {
            return true;
        }
    }
    false
}

/// Verify that `dir` is an existing, non-symlink, user-owned `0700` directory
/// (`is_dir && !is_symlink && uid == geteuid() && (mode & 0o077) == 0`).
#[cfg(unix)]
pub fn verify_private_socket_dir(dir: &Path) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    use std::os::unix::fs::MetadataExt;

    if is_shared_tmp_dir(dir) {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!(
                "refusing to use shared temp directory as private socket dir: {}",
                dir.display()
            ),
        ));
    }

    let meta = std::fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!("socket directory must not be a symlink: {}", dir.display()),
        ));
    }
    if !meta.is_dir() {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!("socket parent path is not a directory: {}", dir.display()),
        ));
    }

    // SAFETY: `geteuid` has no preconditions and always succeeds on POSIX.
    let expected_uid = unsafe { libc::geteuid() };
    if meta.uid() != expected_uid {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!(
                "socket directory {} owned by uid {}, expected {expected_uid}",
                dir.display(),
                meta.uid()
            ),
        ));
    }

    let mode = meta.mode() & 0o777;
    if (mode & 0o077) != 0 {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!(
                "socket directory {} has overly permissive mode {mode:04o} (must mask 0o077)",
                dir.display()
            ),
        ));
    }

    Ok(())
}

/// Ensure `dir` exists as a private user-owned `0700` directory without ever calling
/// `chmod` on shared `/tmp` or mutating process-global `umask`.
#[cfg(unix)]
fn prepare_private_socket_dir(dir: &Path) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};

    if is_shared_tmp_dir(dir) {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!(
                "refusing to create or chmod socket directly inside shared tmp dir: {}",
                dir.display()
            ),
        ));
    }

    match std::fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(Error::new(
                    ErrorKind::PermissionDenied,
                    format!("socket directory must not be a symlink: {}", dir.display()),
                ));
            }
            if !meta.is_dir() {
                return Err(Error::new(
                    ErrorKind::PermissionDenied,
                    format!("socket parent path is not a directory: {}", dir.display()),
                ));
            }
            // SAFETY: `geteuid` has no preconditions and always succeeds on POSIX.
            let expected_uid = unsafe { libc::geteuid() };
            if meta.uid() != expected_uid {
                return Err(Error::new(
                    ErrorKind::PermissionDenied,
                    format!(
                        "socket directory {} owned by uid {}, expected {expected_uid}",
                        dir.display(),
                        meta.uid()
                    ),
                ));
            }
            if (meta.mode() & 0o077) != 0 {
                std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)?;
            // Tighten the leaf directory explicitly in case process umask masked bits.
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
        }
        Err(err) => return Err(err),
    }

    verify_private_socket_dir(dir)
}

/// Bind a Unix Domain Socket with hardened parent verification (`0700`, non-symlink,
/// current UID), live-peer probe before unlinking stale files, no process-global
/// `umask()`, and strict `0600` socket file permissions.
#[cfg(unix)]
pub fn bind_secure_unix_listener(path: &Path) -> std::io::Result<std::os::unix::net::UnixListener> {
    use std::io::{Error, ErrorKind};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};

    if path_byte_len(path) >= MAX_UNIX_SOCKET_PATH_BYTES + 4 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            format!(
                "unix socket path too long ({} bytes): {}",
                path_byte_len(path),
                path.display()
            ),
        ));
    }

    let parent = path.parent().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidInput,
            format!("socket path has no parent directory: {}", path.display()),
        )
    })?;
    prepare_private_socket_dir(parent)?;

    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(Error::new(
                    ErrorKind::PermissionDenied,
                    format!("refusing to unlink symlink at socket path: {}", path.display()),
                ));
            }
            // Live-peer connect check: never steal a socket with an active listener.
            match UnixStream::connect(path) {
                Ok(_live) => {
                    return Err(Error::new(
                        ErrorKind::AddrInUse,
                        format!("socket already has an active listener: {}", path.display()),
                    ));
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        ErrorKind::ConnectionRefused | ErrorKind::NotFound
                    ) =>
                {
                    std::fs::remove_file(path)?;
                }
                Err(err) => return Err(err),
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }

    let listener = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(listener)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_frame_binary_roundtrip_for_all_kinds() {
        let samples = [
            (
                MediaFrameKind::Jpeg,
                0x01u8,
                1_734_359_812.25_f64,
                42u32,
                vec![0xff, 0xd8, 0xff, 0xd9],
            ),
            (
                MediaFrameKind::Pcm16kIn,
                0x02u8,
                12.5_f64,
                1u32,
                vec![0x00, 0x80, 0x7f, 0xff],
            ),
            (
                MediaFrameKind::Pcm24kOut,
                0x03u8,
                0.0_f64,
                u32::MAX,
                vec![1, 2, 3, 4, 5, 6],
            ),
        ];
        for (kind, expected_byte, ts, seq, payload) in samples {
            let frame = MediaFrame {
                kind,
                timestamp: ts,
                seq,
                payload: payload.clone(),
            };
            let wire = frame.encode().expect("encode must succeed");
            assert_eq!(wire.len(), MEDIA_FRAME_HEADER_LEN + payload.len());
            assert_eq!(wire[0], expected_byte);
            assert_eq!(&wire[1..9], &ts.to_be_bytes());
            assert_eq!(&wire[9..13], &seq.to_be_bytes());
            assert_eq!(&wire[13..], payload.as_slice());

            let decoded = MediaFrame::decode(&wire).expect("decode must succeed");
            assert_eq!(decoded, frame);
        }
    }

    #[test]
    fn media_frame_rejects_short_invalid_nonfinite_and_oversized() {
        assert_eq!(
            MediaFrame::decode(&[0x01; 12]),
            Err(FrameError::TooShort(12))
        );
        let mut bad_kind = vec![0x99u8];
        bad_kind.extend_from_slice(&1.0_f64.to_be_bytes());
        bad_kind.extend_from_slice(&0u32.to_be_bytes());
        assert_eq!(
            MediaFrame::decode(&bad_kind),
            Err(FrameError::InvalidKind(0x99))
        );

        let nan_frame = MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: f64::NAN,
            seq: 1,
            payload: vec![],
        };
        assert_eq!(nan_frame.encode(), Err(FrameError::NonFiniteTimestamp));

        let oversized = MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: 1.0,
            seq: 1,
            payload: vec![0u8; MAX_MEDIA_FRAME_BYTES],
        };
        assert!(matches!(
            oversized.encode(),
            Err(FrameError::Oversized { .. })
        ));

        let oversized_wire = vec![0x01u8; MAX_MEDIA_FRAME_BYTES + 1];
        assert!(matches!(
            MediaFrame::decode(&oversized_wire),
            Err(FrameError::Oversized { .. })
        ));
    }

    #[test]
    fn ndjson_async_stop_roundtrip() {
        let stop = JsonRpcRequest::stop("sess-99", "user_escape");
        assert!(stop.is_stop());
        let line = stop.encode_ndjson().expect("serialize stop");
        assert!(line.ends_with('\n'));
        assert!(!line[..line.len() - 1].contains('\n'));
        let parsed = JsonRpcRequest::decode_ndjson(&line).expect("parse stop");
        assert_eq!(parsed, stop);

        let resp = JsonRpcResponse::ok(
            Some(serde_json::json!(7)),
            serde_json::json!({"stopped": true}),
        );
        let resp_line = resp.encode_ndjson().expect("serialize response");
        let parsed_resp = JsonRpcResponse::decode_ndjson(&resp_line).expect("parse response");
        assert_eq!(parsed_resp, resp);
    }

    #[test]
    fn origin_allowlist_accepts_only_tauri_origins_and_rejects_localhost_3000() {
        for ok in [
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ] {
            assert!(is_allowed_origin(ok), "expected allowed: {ok}");
        }
        for denied in [
            "http://localhost:3000",
            "http://localhost:1420",
            "http://127.0.0.1:8765",
            "http://[::1]:3000",
            "https://evil.example",
            "http://tauri.localhost:9999",
            "http://tauri.localhost.evil.com",
            "null",
            "",
        ] {
            assert!(!is_allowed_origin(denied), "expected rejected: {denied}");
        }
    }

    #[test]
    fn token_generation_and_constant_time_matching() {
        let t1 = generate_token();
        let t2 = generate_token();
        assert_eq!(t1.len(), 64);
        assert!(t1.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(t1, t2);

        let b64 = generate_token_base64url();
        assert_eq!(b64.len(), 43);
        assert!(b64
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')));

        assert!(token_matches(&t1, &t1));
        assert!(!token_matches(&t1, &t2));
        assert!(!token_matches(&t1, &t1[..63]));
        assert!(!token_matches("", ""));
        assert!(!token_matches(&t1, ""));
    }

    #[test]
    fn socket_paths_follow_platform_conventions_and_sun_len_fallback() {
        let mac = resolve_ipc_endpoint(
            Platform::Mac,
            Some(Path::new("/Users/alice")),
            None,
            Some("alice"),
        );
        assert_eq!(
            mac,
            IpcEndpoint::UnixSocket(PathBuf::from(
                "/Users/alice/Library/Application Support/PraisonAI/computer.sock"
            ))
        );

        // macOS SUN_LEN fallback when home path pushes socket path >= 100 bytes.
        let long_home = PathBuf::from(format!("/Users/{}", "a".repeat(60)));
        let mac_long =
            resolve_ipc_endpoint_with_uid(Platform::Mac, Some(&long_home), None, Some("alice"), Some(501));
        assert_eq!(
            mac_long,
            IpcEndpoint::UnixSocket(PathBuf::from("/tmp/praisonai-501/c.sock"))
        );

        let linux_xdg = resolve_ipc_endpoint(
            Platform::Linux,
            Some(Path::new("/home/alice")),
            Some(Path::new("/run/user/1000")),
            Some("alice"),
        );
        assert_eq!(
            linux_xdg,
            IpcEndpoint::UnixSocket(PathBuf::from("/run/user/1000/praisonai-computer.sock"))
        );

        // Linux fallback without XDG_RUNTIME_DIR aligns with Python bridge.py.
        let linux_fallback = resolve_ipc_endpoint_with_uid(
            Platform::Linux,
            Some(Path::new("/home/alice")),
            None,
            Some("alice"),
            Some(1000),
        );
        assert_eq!(
            linux_fallback,
            IpcEndpoint::UnixSocket(PathBuf::from(
                "/tmp/praisonai-1000/praisonai-computer.sock"
            ))
        );

        let linux_fallback_user = resolve_ipc_endpoint(
            Platform::Linux,
            Some(Path::new("/home/alice")),
            None,
            Some("alice"),
        );
        assert_eq!(
            linux_fallback_user,
            IpcEndpoint::UnixSocket(PathBuf::from(
                "/tmp/praisonai-alice/praisonai-computer.sock"
            ))
        );

        let win = resolve_ipc_endpoint(Platform::Windows, None, None, Some("alice_1"));
        assert_eq!(
            win,
            IpcEndpoint::WindowsNamedPipe(r"\\.\pipe\praisonai-computer-alice_1".to_string())
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_binds_with_0600_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = PathBuf::from(format!("/tmp/praison-ipc-perm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sock_path = dir.join("computer.sock");
        let _listener = bind_secure_unix_listener(&sock_path).expect("bind socket");
        let mode = std::fs::metadata(&sock_path)
            .expect("socket metadata")
            .permissions()
            .mode()
            & 0o777;
        let dir_mode = std::fs::symlink_metadata(&dir)
            .expect("dir metadata")
            .permissions()
            .mode()
            & 0o777;
        let _ = std::fs::remove_file(&sock_path);
        let _ = std::fs::remove_dir(&dir);
        assert_eq!(mode, 0o600, "socket permissions must be 0600, got {mode:o}");
        assert_eq!(
            dir_mode, 0o700,
            "socket directory permissions must be 0700, got {dir_mode:o}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_rejects_symlink_dir_shared_tmp_and_live_listener() {
        use std::os::unix::fs::symlink;

        // 1. Rejects shared /tmp directly.
        let shared_err = bind_secure_unix_listener(Path::new("/tmp/praison-direct.sock"))
            .expect_err("must refuse binding directly in /tmp");
        assert_eq!(shared_err.kind(), std::io::ErrorKind::PermissionDenied);

        // 2. Rejects symlink directory.
        let base = PathBuf::from(format!("/tmp/praison-sym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let real_dir = base.join("real");
        let link_dir = base.join("link");
        std::fs::create_dir_all(&real_dir).expect("create real dir");
        symlink(&real_dir, &link_dir).expect("create symlink");

        let sym_err = verify_private_socket_dir(&link_dir).expect_err("must reject symlink dir");
        assert_eq!(sym_err.kind(), std::io::ErrorKind::PermissionDenied);
        let bind_sym_err = bind_secure_unix_listener(&link_dir.join("c.sock"))
            .expect_err("must refuse binding inside symlink dir");
        assert_eq!(bind_sym_err.kind(), std::io::ErrorKind::PermissionDenied);

        // 3. Rejects stealing a live listener socket.
        let live_sock = real_dir.join("live.sock");
        let live_listener = bind_secure_unix_listener(&live_sock).expect("first bind");
        let second_err = bind_secure_unix_listener(&live_sock)
            .expect_err("must refuse overwriting live listener");
        assert_eq!(second_err.kind(), std::io::ErrorKind::AddrInUse);

        // 4. After dropping the listener, stale socket file IS safely replaced.
        drop(live_listener);
        let _rebound = bind_secure_unix_listener(&live_sock).expect("rebind stale socket");
        let _ = std::fs::remove_dir_all(&base);
    }
}
