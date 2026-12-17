//! Authenticated, multiplexed Tokio IPC server for PraisonAI Computer Use.
//!
//! Security & real-time guarantees:
//! - Unix Domain Socket: hardened `0700` non-symlink parent dir, `0600` socket,
//!   and `peer_cred().uid() == geteuid()` enforcement on every accepted stream.
//! - Windows Named Pipe: dynamic `<USER_SID>` DACL (`D:P(A;;GA;;;SY)(A;;GA;;;<USER_SID>)`),
//!   `reject_remote_clients(true)`, `first_pipe_instance(true)` on initial bind only,
//!   and `GetNamedPipeClientProcessId` + `ProcessIdToSessionId` session check.
//! - Mandatory first-frame `auth` handshake within `auth_timeout` using constant-time
//!   `token_matches`.
//! - Prioritized outbound writer (`tokio::select! { biased; }`):
//!   `ctrl_rx > audio_rx > video_watch` with latest-wins non-blocking `watch` video
//!   backpressure so `stop`/`preempt` never stall behind video bursts.
//! - Off-loop non-blocking `stop` dispatch (`spawn_blocking`) and regular RPC workers
//!   so blocking teardown never stalls the Tokio reader loop, plus 4 MiB cap on incoming JPEG video frames.

use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{mpsc, watch};

use crate::computer::ipc::{
    read_wire_frame, token_matches, write_wire_frame, IpcEndpoint, JsonRpcRequest, JsonRpcResponse,
    MediaFrame, MediaFrameKind, WireChannel, WireError, WireFrame, MAX_VIDEO_FRAME_BYTES,
};

/// Default deadline for a newly connected peer to complete the `auth` handshake.
pub const DEFAULT_AUTH_TIMEOUT: Duration = Duration::from_secs(2);

const CTRL_CHANNEL_CAPACITY: usize = 256;
const AUDIO_CHANNEL_CAPACITY: usize = 64;

/// Application callbacks invoked by [`BridgeServer`] for authenticated IPC traffic.
pub trait BridgeHandler: Send + Sync + 'static {
    /// Handle a regular (non-`stop`) JSON-RPC 2.0 request.
    fn on_rpc(&self, req: JsonRpcRequest) -> JsonRpcResponse;

    /// Ultra-low-latency synchronous hook invoked inline on the reader loop the instant
    /// a `"stop"` frame is decoded — before reading any subsequent frame or spawning
    /// blocking teardown in [`Self::on_stop_with_token`].
    ///
    /// Implementations MUST NOT block (e.g. only latch an `AtomicBool` and bump a
    /// monotonic session epoch). Returning a non-zero stop token allows
    /// [`Self::on_stop_with_token`] to detect whether a newer session took ownership
    /// before the blocking teardown worker acquired the lifecycle lock.
    fn on_stop_immediate(&self, _session_id: &str, _reason: &str) -> u64 {
        0
    }

    /// Handle an asynchronous `stop` cancellation teardown on the blocking thread pool.
    fn on_stop(&self, session_id: &str, reason: &str);

    /// Handle an asynchronous `stop` cancellation teardown carrying the `stop_token`
    /// returned synchronously by [`Self::on_stop_immediate`].
    fn on_stop_with_token(&self, session_id: &str, reason: &str, _stop_token: u64) {
        self.on_stop(session_id, reason);
    }

    /// Handle an incoming binary [`MediaFrame`].
    fn on_media(&self, frame: MediaFrame);
}

/// Configuration for starting a [`BridgeServer`].
#[derive(Debug, Clone)]
pub struct BridgeServerConfig {
    pub endpoint: IpcEndpoint,
    pub token: String,
    pub auth_timeout: Duration,
}

impl BridgeServerConfig {
    pub fn new(endpoint: IpcEndpoint, token: impl Into<String>) -> Self {
        Self {
            endpoint,
            token: token.into(),
            auth_timeout: DEFAULT_AUTH_TIMEOUT,
        }
    }
}

struct ConnOutbound {
    ctrl_tx: mpsc::Sender<WireFrame>,
    audio_tx: mpsc::Sender<WireFrame>,
}

type ConnRegistry = Arc<Mutex<HashMap<u64, ConnOutbound>>>;

struct SharedServerState {
    token: String,
    auth_timeout: Duration,
    handler: Arc<dyn BridgeHandler>,
    conns: ConnRegistry,
    next_conn_id: AtomicU64,
    video_tx: watch::Sender<Option<Arc<MediaFrame>>>,
    shutdown_rx: watch::Receiver<bool>,
}

/// Running Tokio IPC bridge server namespace.
pub struct BridgeServer;

/// Handle to a live [`BridgeServer`]. Dropping the handle shuts down the server
/// and unlinks its Unix Domain Socket (if applicable).
pub struct BridgeServerHandle {
    endpoint: IpcEndpoint,
    token: String,
    conns: ConnRegistry,
    video_tx: watch::Sender<Option<Arc<MediaFrame>>>,
    shutdown_tx: watch::Sender<bool>,
    cleaned_up: AtomicBool,
    unix_socket_path: Option<PathBuf>,
}

impl BridgeServer {
    /// Bind the configured IPC endpoint and spawn the Tokio accept loop.
    pub fn start(
        config: BridgeServerConfig,
        handler: Arc<dyn BridgeHandler>,
    ) -> io::Result<BridgeServerHandle> {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (video_tx, _video_rx) = watch::channel::<Option<Arc<MediaFrame>>>(None);
        let conns: ConnRegistry = Arc::new(Mutex::new(HashMap::new()));

        let shared = Arc::new(SharedServerState {
            token: config.token.clone(),
            auth_timeout: config.auth_timeout,
            handler,
            conns: Arc::clone(&conns),
            next_conn_id: AtomicU64::new(1),
            video_tx: video_tx.clone(),
            shutdown_rx,
        });

        let unix_socket_path = Self::spawn_listener(&config.endpoint, shared)?;

        Ok(BridgeServerHandle {
            endpoint: config.endpoint,
            token: config.token,
            conns,
            video_tx,
            shutdown_tx,
            cleaned_up: AtomicBool::new(false),
            unix_socket_path,
        })
    }

    #[cfg(unix)]
    fn spawn_listener(
        endpoint: &IpcEndpoint,
        shared: Arc<SharedServerState>,
    ) -> io::Result<Option<PathBuf>> {
        use crate::computer::ipc::bind_secure_unix_listener;

        let path = match endpoint {
            IpcEndpoint::UnixSocket(p) => p.clone(),
            IpcEndpoint::WindowsNamedPipe(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Windows named pipe endpoint is not supported on Unix",
                ));
            }
        };

        let std_listener = bind_secure_unix_listener(&path)?;
        std_listener.set_nonblocking(true)?;
        let listener = tokio::net::UnixListener::from_std(std_listener)?;

        tokio::spawn(async move {
            let mut shutdown_rx = shared.shutdown_rx.clone();
            if *shutdown_rx.borrow_and_update() {
                return;
            }
            // SAFETY: `geteuid` has no preconditions and always succeeds on POSIX.
            let expected_uid = unsafe { libc::geteuid() };

            loop {
                let accept_res = tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => break,
                    res = listener.accept() => res,
                };

                let (stream, _addr) = match accept_res {
                    Ok(pair) => pair,
                    Err(_) => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(10)).await;
                        continue;
                    }
                };

                // Enforce strict same-UID peer credential check before reading any bytes.
                let peer_uid = match stream.peer_cred() {
                    Ok(cred) => cred.uid(),
                    Err(_) => continue,
                };
                if peer_uid != expected_uid {
                    drop(stream);
                    continue;
                }

                let state = Arc::clone(&shared);
                tokio::spawn(async move {
                    handle_connection(stream, state).await;
                });
            }
        });

        Ok(Some(path))
    }

    #[cfg(windows)]
    fn spawn_listener(
        endpoint: &IpcEndpoint,
        shared: Arc<SharedServerState>,
    ) -> io::Result<Option<PathBuf>> {
        let pipe_name = match endpoint {
            IpcEndpoint::WindowsNamedPipe(name) => name.clone(),
            IpcEndpoint::UnixSocket(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Unix socket endpoint is not supported on Windows",
                ));
            }
        };

        let user_sid = windows_pipe::current_user_sid()?;
        let sddl = crate::computer::ipc::build_user_sid_sddl(&user_sid)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let my_session_id = windows_pipe::current_session_id()?;

        // `first_pipe_instance(true)` ONLY on the initial bind so a pre-existing
        // squatter pipe fails fast, while subsequent accept instances pass `false`.
        let mut server = windows_pipe::create_pipe_instance(&pipe_name, &sddl, true)?;

        tokio::spawn(async move {
            let mut shutdown_rx = shared.shutdown_rx.clone();
            if *shutdown_rx.borrow_and_update() {
                return;
            }
            loop {
                let connect_res = tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => break,
                    res = server.connect() => res,
                };

                if connect_res.is_err() {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    continue;
                }

                // Immediately create the next listening instance with `first = false`.
                let next_server = loop {
                    match windows_pipe::create_pipe_instance(&pipe_name, &sddl, false) {
                        Ok(s) => break Some(s),
                        Err(err) => {
                            eprintln!(
                                "[praisonai] transient Windows named pipe create_pipe_instance error: {err}"
                            );
                            if *shutdown_rx.borrow() {
                                break None;
                            }
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            if *shutdown_rx.borrow() {
                                break None;
                            }
                            continue;
                        }
                    }
                };
                let Some(next_server) = next_server else {
                    break;
                };
                let connected = std::mem::replace(&mut server, next_server);

                // Verify client belongs to the exact same Windows Terminal Services session.
                if !windows_pipe::client_matches_session(&connected, my_session_id) {
                    drop(connected);
                    continue;
                }

                let state = Arc::clone(&shared);
                tokio::spawn(async move {
                    handle_connection(connected, state).await;
                });
            }
        });

        Ok(None)
    }
}

impl BridgeServerHandle {
    pub fn endpoint(&self) -> &IpcEndpoint {
        &self.endpoint
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    /// Send a high-priority control-plane JSON-RPC notification to all authenticated peers.
    pub fn send_notification(&self, req: JsonRpcRequest) -> Result<(), WireError> {
        let frame = WireFrame::rpc_request(&req)?;
        let mut guard = self.conns.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, outbound| !outbound.ctrl_tx.is_closed());
        for outbound in guard.values() {
            let _ = outbound.ctrl_tx.try_send(frame.clone());
        }
        Ok(())
    }

    /// Send a medium-priority PCM audio frame to all authenticated peers.
    pub fn send_audio(&self, frame: MediaFrame) -> Result<(), WireError> {
        let wire = WireFrame::media(&frame)?;
        let mut guard = self.conns.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, outbound| !outbound.audio_tx.is_closed());
        for outbound in guard.values() {
            let _ = outbound.audio_tx.try_send(wire.clone());
        }
        Ok(())
    }

    /// Publish the latest video frame via non-blocking latest-wins `watch`.
    ///
    /// Stale unconsumed video frames are overwritten immediately under backpressure
    /// so control (`stop`/`preempt`) and audio traffic never block.
    pub fn publish_video(&self, frame: MediaFrame) {
        let _ = self.video_tx.send(Some(Arc::new(frame)));
    }

    /// Stop the accept loop, disconnect active peers, and unlink the Unix socket file.
    pub fn shutdown(&self) {
        if self.cleaned_up.swap(true, Ordering::SeqCst) {
            return;
        }
        let _ = self.shutdown_tx.send(true);
        if let Ok(mut guard) = self.conns.lock() {
            guard.clear();
        }
        if let Some(ref path) = self.unix_socket_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Drop for BridgeServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

async fn handle_connection<S>(mut stream: S, state: Arc<SharedServerState>)
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    // 1. Mandatory first-frame authentication handshake within `auth_timeout`.
    let first_frame = match tokio::time::timeout(state.auth_timeout, read_wire_frame(&mut stream))
        .await
    {
        Ok(Ok(frame)) => frame,
        Ok(Err(_)) | Err(_) => return,
    };

    let (auth_ok, auth_id) = validate_auth_frame(&first_frame, &state.token);
    if !auth_ok {
        let err_resp = JsonRpcResponse::err(auth_id, -32001, "unauthorized");
        if let Ok(wire) = WireFrame::rpc_response(&err_resp) {
            let _ = write_wire_frame(&mut stream, &wire).await;
        }
        return;
    }

    let ok_resp = JsonRpcResponse::ok(auth_id, serde_json::json!({ "ok": true }));
    if let Ok(wire) = WireFrame::rpc_response(&ok_resp) {
        if write_wire_frame(&mut stream, &wire).await.is_err() {
            return;
        }
    } else {
        return;
    }

    // 2. Split into independent reader & prioritized writer tasks.
    let (mut reader, mut writer) = tokio::io::split(stream);
    let (ctrl_tx, mut ctrl_rx) = mpsc::channel::<WireFrame>(CTRL_CHANNEL_CAPACITY);
    let (audio_tx, mut audio_rx) = mpsc::channel::<WireFrame>(AUDIO_CHANNEL_CAPACITY);
    let mut video_rx = state.video_tx.subscribe();
    // Mark any pre-existing video snapshot seen so only fresh frames push after auth.
    let _ = video_rx.borrow_and_update();

    let conn_id = state.next_conn_id.fetch_add(1, Ordering::Relaxed);
    {
        let mut guard = state.conns.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(
            conn_id,
            ConnOutbound {
                ctrl_tx: ctrl_tx.clone(),
                audio_tx,
            },
        );
    }

    let (conn_stop_tx, mut conn_stop_rx) = watch::channel(false);
    let mut writer_server_shutdown = state.shutdown_rx.clone();

    let writer_task = tokio::spawn(async move {
        if *conn_stop_rx.borrow_and_update() || *writer_server_shutdown.borrow_and_update() {
            return;
        }
        loop {
            tokio::select! {
                biased;
                _ = conn_stop_rx.changed() => break,
                _ = writer_server_shutdown.changed() => break,
                maybe_ctrl = ctrl_rx.recv() => {
                    let Some(frame) = maybe_ctrl else { break; };
                    if write_wire_frame(&mut writer, &frame).await.is_err() {
                        break;
                    }
                }
                maybe_audio = audio_rx.recv() => {
                    let Some(frame) = maybe_audio else { break; };
                    if write_wire_frame(&mut writer, &frame).await.is_err() {
                        break;
                    }
                }
                changed = video_rx.changed() => {
                    if changed.is_err() {
                        break;
                    }
                    let maybe_frame = video_rx.borrow_and_update().clone();
                    if let Some(video_frame) = maybe_frame {
                        if let Ok(wire) = WireFrame::media(&video_frame) {
                            if write_wire_frame(&mut writer, &wire).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            }
        }
    });

    // 3. Reader loop: inline `stop` fast-path + off-loop RPC dispatch + media cap enforcement.
    let mut reader_shutdown = state.shutdown_rx.clone();
    if !*reader_shutdown.borrow_and_update() {
        loop {
            let frame = tokio::select! {
                biased;
                _ = reader_shutdown.changed() => break,
                res = read_wire_frame(&mut reader) => match res {
                    Ok(f) => f,
                    Err(_) => break,
                },
            };

            match frame.channel {
                WireChannel::Rpc => {
                    let Ok(text) = std::str::from_utf8(&frame.body) else {
                        send_error_nonblocking(&ctrl_tx, None, -32700, "invalid utf-8");
                        continue;
                    };
                    let req = match JsonRpcRequest::decode_ndjson(text) {
                        Ok(r) => r,
                        Err(_) => {
                            send_error_nonblocking(&ctrl_tx, None, -32700, "parse error");
                            continue;
                        }
                    };

                    if req.is_stop() {
                        // Latch stop state synchronously inline BEFORE reading the next frame or
                        // spawning blocking teardown so any pipelined `execute_action` frame
                        // observes the stop immediately (< 100 us) with zero race window, while
                        // blocking teardown runs on the blocking thread pool and never stalls
                        // the Tokio reader loop.
                        let session_id = req
                            .params
                            .get("session_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let reason = req
                            .params
                            .get("reason")
                            .and_then(|v| v.as_str())
                            .unwrap_or("user")
                            .to_string();
                        let stop_token = state.handler.on_stop_immediate(&session_id, &reason);
                        let handler = Arc::clone(&state.handler);
                        let tx = ctrl_tx.clone();
                        let req_id = req.id;
                        tokio::task::spawn_blocking(move || {
                            handler.on_stop_with_token(&session_id, &reason, stop_token);
                            if req_id.is_some() {
                                let resp = JsonRpcResponse::ok(
                                    req_id,
                                    serde_json::json!({ "stopped": true }),
                                );
                                if let Ok(wire) = WireFrame::rpc_response(&resp) {
                                    let _ = tx.try_send(wire);
                                }
                            }
                        });
                    } else {
                        let handler = Arc::clone(&state.handler);
                        let tx = ctrl_tx.clone();
                        let has_id = req.id.is_some();
                        tokio::task::spawn_blocking(move || {
                            let resp = handler.on_rpc(req);
                            if has_id || resp.error.is_some() {
                                if let Ok(wire) = WireFrame::rpc_response(&resp) {
                                    let _ = tx.try_send(wire);
                                }
                            }
                        });
                    }
                }
                WireChannel::Media => match MediaFrame::decode(&frame.body) {
                    Ok(media) => {
                        if media.kind == MediaFrameKind::Jpeg
                            && frame.body.len() > MAX_VIDEO_FRAME_BYTES
                        {
                            send_error_nonblocking(
                                &ctrl_tx,
                                None,
                                -32002,
                                format!(
                                    "video frame oversized: {} exceeds {} byte cap",
                                    frame.body.len(),
                                    MAX_VIDEO_FRAME_BYTES
                                ),
                            );
                            continue;
                        }
                        state.handler.on_media(media);
                    }
                    Err(err) => {
                        send_error_nonblocking(
                            &ctrl_tx,
                            None,
                            -32002,
                            format!("invalid media frame: {err}"),
                        );
                    }
                },
            }
        }
    }

    // 4. Clean up connection registry and stop writer task.
    {
        let mut guard = state.conns.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&conn_id);
    }
    let _ = conn_stop_tx.send(true);
    let _ = writer_task.await;
}

fn validate_auth_frame(frame: &WireFrame, expected_token: &str) -> (bool, Option<serde_json::Value>) {
    if frame.channel != WireChannel::Rpc {
        return (false, None);
    }
    let Ok(text) = std::str::from_utf8(&frame.body) else {
        return (false, None);
    };
    let Ok(req) = JsonRpcRequest::decode_ndjson(text) else {
        return (false, None);
    };
    let id = req.id.clone();
    if req.method != "auth" {
        return (false, id);
    }
    let provided = req
        .params
        .get("token")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    (token_matches(expected_token, provided), id)
}

fn send_error_nonblocking(
    ctrl_tx: &mpsc::Sender<WireFrame>,
    id: Option<serde_json::Value>,
    code: i32,
    message: impl Into<String>,
) {
    let resp = JsonRpcResponse::err(id, code, message);
    if let Ok(wire) = WireFrame::rpc_response(&resp) {
        let _ = ctrl_tx.try_send(wire);
    }
}

#[cfg(windows)]
mod windows_pipe {
    use std::ffi::c_void;
    use std::io;
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use std::ptr;

    use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree, HANDLE, HLOCAL};
    use windows_sys::Win32::Security::Authorization::{
        ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
        SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenUser, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY,
        TOKEN_USER,
    };
    use windows_sys::Win32::System::Pipes::GetNamedPipeClientProcessId;
    use windows_sys::Win32::System::RemoteDesktop::ProcessIdToSessionId;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessId, OpenProcessToken,
    };

    struct LocalFreeGuard(*mut c_void);

    impl Drop for LocalFreeGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    LocalFree(self.0 as HLOCAL);
                }
            }
        }
    }

    struct HandleGuard(HANDLE);

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    pub fn current_user_sid() -> io::Result<String> {
        let mut token: HANDLE = ptr::null_mut();
        let ok = unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        let _token_guard = HandleGuard(token);

        let mut needed: u32 = 0;
        unsafe {
            GetTokenInformation(token, TokenUser, ptr::null_mut(), 0, &mut needed);
        }
        if needed == 0 {
            return Err(io::Error::last_os_error());
        }

        let mut buf = vec![0u8; needed as usize];
        let ok = unsafe {
            GetTokenInformation(
                token,
                TokenUser,
                buf.as_mut_ptr() as *mut c_void,
                needed,
                &mut needed,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }

        let token_user = unsafe { &*(buf.as_ptr() as *const TOKEN_USER) };
        let mut wide_sid: *mut u16 = ptr::null_mut();
        let ok = unsafe { ConvertSidToStringSidW(token_user.User.Sid, &mut wide_sid) };
        if ok == 0 || wide_sid.is_null() {
            return Err(io::Error::last_os_error());
        }
        let _sid_guard = LocalFreeGuard(wide_sid as *mut c_void);

        let mut len = 0usize;
        unsafe {
            while *wide_sid.add(len) != 0 {
                len += 1;
            }
        }
        let slice = unsafe { std::slice::from_raw_parts(wide_sid, len) };
        String::from_utf16(slice).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn current_session_id() -> io::Result<u32> {
        let mut session_id: u32 = 0;
        let ok = unsafe { ProcessIdToSessionId(GetCurrentProcessId(), &mut session_id) };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(session_id)
    }

    pub fn create_pipe_instance(
        pipe_name: &str,
        sddl: &str,
        first_instance: bool,
    ) -> io::Result<NamedPipeServer> {
        let wide_sddl: Vec<u16> = sddl.encode_utf16().chain(std::iter::once(0)).collect();
        let mut sd: PSECURITY_DESCRIPTOR = ptr::null_mut();
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide_sddl.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                ptr::null_mut(),
            )
        };
        if ok == 0 || sd.is_null() {
            return Err(io::Error::last_os_error());
        }
        let _sd_guard = LocalFreeGuard(sd);

        let mut sa = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd,
            bInheritHandle: 0,
        };

        let mut opts = ServerOptions::new();
        opts.first_pipe_instance(first_instance)
            .reject_remote_clients(true);

        unsafe {
            opts.create_with_security_attributes_raw(pipe_name, &mut sa as *mut _ as *mut c_void)
        }
    }

    pub fn client_matches_session(pipe: &NamedPipeServer, expected_session_id: u32) -> bool {
        let mut client_pid: u32 = 0;
        let ok =
            unsafe { GetNamedPipeClientProcessId(pipe.as_raw_handle() as HANDLE, &mut client_pid) };
        if ok == 0 || client_pid == 0 {
            return false;
        }
        let mut client_session_id: u32 = 0;
        let ok = unsafe { ProcessIdToSessionId(client_pid, &mut client_session_id) };
        ok != 0 && client_session_id == expected_session_id
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;

    use tokio::net::UnixStream;
    use tokio::sync::Notify;

    use crate::computer::ipc::generate_token;

    struct TestHandler {
        slow_rpc_delay: Duration,
        rpc_count: AtomicUsize,
        media_count: AtomicUsize,
        stop_events: Mutex<Vec<(String, String, Instant)>>,
        stop_notify: Notify,
    }

    impl TestHandler {
        fn new(slow_rpc_delay: Duration) -> Self {
            Self {
                slow_rpc_delay,
                rpc_count: AtomicUsize::new(0),
                media_count: AtomicUsize::new(0),
                stop_events: Mutex::new(Vec::new()),
                stop_notify: Notify::new(),
            }
        }
    }

    impl BridgeHandler for TestHandler {
        fn on_rpc(&self, req: JsonRpcRequest) -> JsonRpcResponse {
            self.rpc_count.fetch_add(1, Ordering::SeqCst);
            if req.method == "slow_op" {
                std::thread::sleep(self.slow_rpc_delay);
                return JsonRpcResponse::ok(req.id, serde_json::json!({ "done": true }));
            }
            JsonRpcResponse::ok(req.id, serde_json::json!({ "echo": req.method }))
        }

        fn on_stop(&self, session_id: &str, reason: &str) {
            let mut guard = self.stop_events.lock().unwrap();
            guard.push((session_id.to_string(), reason.to_string(), Instant::now()));
            self.stop_notify.notify_waiters();
        }

        fn on_media(&self, _frame: MediaFrame) {
            self.media_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn temp_sock_path(tag: &str) -> PathBuf {
        let dir = PathBuf::from(format!("/tmp/praison-bs-{}-{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("c.sock")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn bridge_server_auth_reject_timeout_and_accept() {
        let sock = temp_sock_path("auth");
        let dir = sock.parent().unwrap().to_path_buf();
        let token = generate_token();
        let handler = Arc::new(TestHandler::new(Duration::ZERO));

        let mut cfg = BridgeServerConfig::new(IpcEndpoint::UnixSocket(sock.clone()), token.clone());
        cfg.auth_timeout = Duration::from_millis(120);
        let handle = BridgeServer::start(cfg, handler).expect("start bridge server");

        // 1. Wrong token -> -32001 error and immediate close.
        {
            let mut client = UnixStream::connect(&sock).await.expect("connect bad auth");
            let bad = WireFrame::rpc_request(&JsonRpcRequest::auth(
                serde_json::json!(1),
                "wrong-token",
            ))
            .unwrap();
            write_wire_frame(&mut client, &bad).await.unwrap();
            let reply = read_wire_frame(&mut client).await.expect("read -32001");
            assert_eq!(reply.channel, WireChannel::Rpc);
            let resp =
                JsonRpcResponse::decode_ndjson(std::str::from_utf8(&reply.body).unwrap()).unwrap();
            assert_eq!(resp.id, Some(serde_json::json!(1)));
            assert_eq!(resp.error.as_ref().map(|e| e.code), Some(-32001));
            assert!(matches!(read_wire_frame(&mut client).await, Err(WireError::Eof)));
        }

        // 2. Auth timeout -> server closes silent peer after auth_timeout.
        {
            let mut silent = UnixStream::connect(&sock).await.expect("connect silent");
            let res = tokio::time::timeout(Duration::from_secs(1), read_wire_frame(&mut silent))
                .await
                .expect("server must close silent client before 1s");
            assert!(matches!(res, Err(WireError::Eof)));
        }

        // 3. Valid auth -> {"ok": true}.
        {
            let mut client = UnixStream::connect(&sock).await.expect("connect valid");
            let ok_req =
                WireFrame::rpc_request(&JsonRpcRequest::auth(serde_json::json!(2), &token))
                    .unwrap();
            write_wire_frame(&mut client, &ok_req).await.unwrap();
            let reply = read_wire_frame(&mut client).await.expect("read auth ok");
            let resp =
                JsonRpcResponse::decode_ndjson(std::str::from_utf8(&reply.body).unwrap()).unwrap();
            assert_eq!(resp.id, Some(serde_json::json!(2)));
            assert_eq!(resp.result, Some(serde_json::json!({ "ok": true })));
            assert!(resp.error.is_none());
        }

        handle.shutdown();
        assert!(!sock.exists(), "shutdown must unlink unix socket");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn bridge_server_concurrent_rpc_video_burst_and_fast_inline_stop() {
        let sock = temp_sock_path("burst");
        let dir = sock.parent().unwrap().to_path_buf();
        let token = generate_token();
        let handler = Arc::new(TestHandler::new(Duration::from_millis(200)));

        let cfg = BridgeServerConfig::new(IpcEndpoint::UnixSocket(sock.clone()), token.clone());
        let handle = BridgeServer::start(cfg, Arc::clone(&handler) as Arc<dyn BridgeHandler>)
            .expect("start bridge server");

        let mut client = UnixStream::connect(&sock).await.expect("connect");
        write_wire_frame(
            &mut client,
            &WireFrame::rpc_request(&JsonRpcRequest::auth(serde_json::json!(1), &token)).unwrap(),
        )
        .await
        .unwrap();
        let _auth_reply = read_wire_frame(&mut client).await.unwrap();

        // Fire a slow 200ms RPC followed by 60 JPEG video frames.
        let slow_rpc = WireFrame::rpc_request(&JsonRpcRequest::new(
            Some(serde_json::json!(10)),
            "slow_op",
            serde_json::json!({}),
        ))
        .unwrap();
        write_wire_frame(&mut client, &slow_rpc).await.unwrap();

        for seq in 0u32..60 {
            let video = WireFrame::media(&MediaFrame {
                kind: MediaFrameKind::Jpeg,
                timestamp: 100.0 + f64::from(seq),
                seq,
                payload: vec![0xff, 0xd8, 0x01, 0x02, 0xff, 0xd9],
            })
            .unwrap();
            write_wire_frame(&mut client, &video).await.unwrap();
        }

        // Send the exact golden `wire_rpc_stop.bin` fixture and verify inline <10 ms dispatch!
        let fixture_bytes = std::fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/contracts/wire_rpc_stop.bin"),
        )
        .expect("read wire_rpc_stop.bin");
        let stop_wire = WireFrame::decode(&fixture_bytes).expect("decode golden stop fixture");

        let notified = handler.stop_notify.notified();
        let t0 = Instant::now();
        write_wire_frame(&mut client, &stop_wire).await.unwrap();
        tokio::time::timeout(Duration::from_millis(50), notified)
            .await
            .expect("inline stop must fire without waiting on 200ms slow_op");

        let (sid, reason, fired_at) = {
            let guard = handler.stop_events.lock().unwrap();
            assert_eq!(guard.len(), 1);
            guard[0].clone()
        };
        let elapsed = fired_at.saturating_duration_since(t0);
        assert_eq!(sid, "sess-1");
        assert_eq!(reason, "user");
        assert!(
            elapsed < Duration::from_millis(10),
            "inline stop took {:?}, expected < 10 ms",
            elapsed
        );
        assert_eq!(handler.media_count.load(Ordering::SeqCst), 60);

        // Also verify oversized JPEG (> 4 MiB) is rejected and not forwarded to handler.
        let oversized_jpeg = WireFrame::media(&MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: 200.0,
            seq: 99,
            payload: vec![0xaa; MAX_VIDEO_FRAME_BYTES],
        })
        .unwrap();
        write_wire_frame(&mut client, &oversized_jpeg)
            .await
            .unwrap();

        // Drain responses: we expect both the -32002 video error and the slow_op ok response.
        let mut saw_video_err = false;
        let mut saw_slow_ok = false;
        for _ in 0..2 {
            let reply = tokio::time::timeout(Duration::from_secs(2), read_wire_frame(&mut client))
                .await
                .expect("read response timeout")
                .expect("read response");
            let resp =
                JsonRpcResponse::decode_ndjson(std::str::from_utf8(&reply.body).unwrap()).unwrap();
            if resp.error.as_ref().map(|e| e.code) == Some(-32002) {
                saw_video_err = true;
            }
            if resp.id == Some(serde_json::json!(10))
                && resp.result == Some(serde_json::json!({ "done": true }))
            {
                saw_slow_ok = true;
            }
        }
        assert!(saw_video_err, "expected -32002 error for >4 MiB JPEG frame");
        assert!(saw_slow_ok, "expected slow_op RPC completion response");
        assert_eq!(
            handler.media_count.load(Ordering::SeqCst),
            60,
            "oversized JPEG must not reach on_media"
        );

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn bridge_server_latest_wins_video_backpressure_and_control_priority() {
        let sock = temp_sock_path("backpressure");
        let dir = sock.parent().unwrap().to_path_buf();
        let token = generate_token();
        let handler = Arc::new(TestHandler::new(Duration::ZERO));

        let cfg = BridgeServerConfig::new(IpcEndpoint::UnixSocket(sock.clone()), token.clone());
        let handle = BridgeServer::start(cfg, handler).expect("start bridge server");

        let mut client = UnixStream::connect(&sock).await.expect("connect");
        write_wire_frame(
            &mut client,
            &WireFrame::rpc_request(&JsonRpcRequest::auth(serde_json::json!(1), &token)).unwrap(),
        )
        .await
        .unwrap();
        let _auth_reply = read_wire_frame(&mut client).await.unwrap();

        // Give the writer task a tick to subscribe to the watch channel and register outbound tx.
        tokio::time::sleep(Duration::from_millis(20)).await;

        // Saturate the Unix socket kernel buffer while the reader is stalled so the
        // writer task is genuinely backpressured when we queue video, audio, and stop.
        for pad_seq in 1000u32..1024 {
            handle
                .send_audio(MediaFrame {
                    kind: MediaFrameKind::Pcm24kOut,
                    timestamp: 0.0,
                    seq: pad_seq,
                    payload: vec![0x55; 64 * 1024],
                })
                .expect("queue backpressure padding frame");
        }
        tokio::time::sleep(Duration::from_millis(25)).await;

        // While stalled under backpressure, flood 500 video frames (32 KiB each = 16 MiB)
        // plus medium-priority audio seq 77 and high-priority control stop.
        let t0 = Instant::now();
        for seq in 0u32..500 {
            handle.publish_video(MediaFrame {
                kind: MediaFrameKind::Jpeg,
                timestamp: f64::from(seq),
                seq,
                payload: vec![0xab; 32 * 1024],
            });
        }
        let publish_elapsed = t0.elapsed();
        assert!(
            publish_elapsed < Duration::from_millis(100),
            "latest-wins publish_video must never block; took {:?}",
            publish_elapsed
        );

        // Queue audio then control stop while stalled; `biased;` must deliver
        // `stop` strictly before `audio` seq 77 and strictly before latest video seq 499.
        handle
            .send_audio(MediaFrame {
                kind: MediaFrameKind::Pcm24kOut,
                timestamp: 1.0,
                seq: 77,
                payload: vec![0x01, 0x02, 0x03, 0x04],
            })
            .expect("send audio");
        handle
            .send_notification(JsonRpcRequest::stop("sess-bp", "preempt"))
            .expect("send control notification");

        // Now drain client until we see control stop, audio seq 77, and latest video seq 499,
        // recording exact arrival indices to verify strict priority ordering.
        let mut frame_idx: usize = 0;
        let mut stop_idx: Option<usize> = None;
        let mut audio_idx: Option<usize> = None;
        let mut latest_video_idx: Option<usize> = None;
        let mut video_seqs = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(3);

        while Instant::now() < deadline
            && !(stop_idx.is_some() && audio_idx.is_some() && latest_video_idx.is_some())
        {
            let frame = tokio::time::timeout(Duration::from_secs(1), read_wire_frame(&mut client))
                .await
                .expect("timed out draining frames")
                .expect("read frame");
            let idx = frame_idx;
            frame_idx += 1;
            match frame.channel {
                WireChannel::Rpc => {
                    let req =
                        JsonRpcRequest::decode_ndjson(std::str::from_utf8(&frame.body).unwrap())
                            .unwrap();
                    if req.is_stop() && stop_idx.is_none() {
                        stop_idx = Some(idx);
                    }
                }
                WireChannel::Media => {
                    let m = MediaFrame::decode(&frame.body).unwrap();
                    match m.kind {
                        MediaFrameKind::Pcm24kOut if m.seq == 77 && audio_idx.is_none() => {
                            audio_idx = Some(idx);
                        }
                        MediaFrameKind::Jpeg => {
                            if m.seq == 499 && latest_video_idx.is_none() {
                                latest_video_idx = Some(idx);
                            }
                            video_seqs.push(m.seq);
                        }
                        _ => {}
                    }
                }
            }
        }

        let stop_pos = stop_idx.expect("expected control stop notification");
        let audio_pos = audio_idx.expect("expected audio frame seq 77");
        let video_pos = latest_video_idx.expect("expected latest video frame seq 499");
        assert!(
            stop_pos < audio_pos,
            "control stop (idx {stop_pos}) must arrive strictly before audio seq 77 (idx {audio_pos})"
        );
        assert!(
            stop_pos < video_pos,
            "control stop (idx {stop_pos}) must arrive strictly before latest video seq 499 (idx {video_pos})"
        );
        assert!(
            audio_pos < video_pos,
            "audio seq 77 (idx {audio_pos}) must arrive strictly before latest video seq 499 (idx {video_pos})"
        );
        assert_eq!(
            video_seqs.last(),
            Some(&499),
            "expected latest video frame seq 499, got {:?}",
            video_seqs
        );
        assert!(
            video_seqs.len() < 50,
            "expected stale video frames to be dropped under backpressure, received {} frames",
            video_seqs.len()
        );

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn bridge_server_rejects_symlink_socket_directory() {
        use std::os::unix::fs::symlink;

        let base = PathBuf::from(format!("/tmp/praison-bs-sym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let real_dir = base.join("real");
        let link_dir = base.join("link");
        std::fs::create_dir_all(&real_dir).unwrap();
        symlink(&real_dir, &link_dir).unwrap();

        let cfg = BridgeServerConfig::new(
            IpcEndpoint::UnixSocket(link_dir.join("c.sock")),
            generate_token(),
        );
        let handler = Arc::new(TestHandler::new(Duration::ZERO));
        let err = match BridgeServer::start(cfg, handler) {
            Ok(_) => panic!("must reject symlink socket dir"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn confirm_request_does_not_head_of_line_block_dismiss_confirm_or_stop() {
        struct ConfirmTestHandler {
            pending: Mutex<Option<std::sync::mpsc::Sender<String>>>,
        }

        impl BridgeHandler for ConfirmTestHandler {
            fn on_rpc(&self, req: JsonRpcRequest) -> JsonRpcResponse {
                match req.method.as_str() {
                    "confirm_request" => {
                        let (tx, rx) = std::sync::mpsc::channel::<String>();
                        *self.pending.lock().unwrap() = Some(tx);
                        let reason = rx
                            .recv_timeout(Duration::from_secs(5))
                            .unwrap_or_else(|_| "timeout".to_string());
                        JsonRpcResponse::ok(
                            req.id,
                            serde_json::json!({ "approved": false, "reason": reason }),
                        )
                    }
                    "dismiss_confirm" => {
                        if let Some(tx) = self.pending.lock().unwrap().take() {
                            let _ = tx.send("dismissed".to_string());
                        }
                        JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true, "dismissed": true }))
                    }
                    _ => JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true })),
                }
            }

            fn on_stop(&self, _session_id: &str, reason: &str) {
                if let Some(tx) = self.pending.lock().unwrap().take() {
                    let _ = tx.send(reason.to_string());
                }
            }

            fn on_media(&self, _frame: MediaFrame) {}
        }

        let sock = temp_sock_path("confirm-hol");
        let dir = sock.parent().unwrap().to_path_buf();
        let token = generate_token();
        let handler = Arc::new(ConfirmTestHandler {
            pending: Mutex::new(None),
        });
        let handle = BridgeServer::start(
            BridgeServerConfig::new(IpcEndpoint::UnixSocket(sock.clone()), token.clone()),
            handler,
        )
        .expect("start bridge server");

        let mut client = UnixStream::connect(&sock).await.expect("connect");
        let auth = WireFrame::rpc_request(&JsonRpcRequest::auth(serde_json::json!(1), &token))
            .unwrap();
        write_wire_frame(&mut client, &auth).await.unwrap();
        let _auth_resp = read_wire_frame(&mut client).await.unwrap();

        // Send blocking confirm_request, then immediately send dismiss_confirm on the same socket.
        let confirm_req = WireFrame::rpc_request(&JsonRpcRequest::new(
            Some(serde_json::json!(2)),
            "confirm_request",
            serde_json::json!({}),
        ))
        .unwrap();
        write_wire_frame(&mut client, &confirm_req).await.unwrap();

        // Brief yield so confirm_request enters spawn_blocking, then send dismiss_confirm.
        tokio::time::sleep(Duration::from_millis(30)).await;
        let dismiss_req = WireFrame::rpc_request(&JsonRpcRequest::new(
            Some(serde_json::json!(3)),
            "dismiss_confirm",
            serde_json::json!({}),
        ))
        .unwrap();
        write_wire_frame(&mut client, &dismiss_req).await.unwrap();

        // Both responses must arrive promptly (< 1s, proving zero head-of-line blocking).
        let mut responses = Vec::new();
        for _ in 0..2 {
            let f = tokio::time::timeout(Duration::from_secs(1), read_wire_frame(&mut client))
                .await
                .expect("confirm_request must not block dismiss_confirm")
                .unwrap();
            let text = std::str::from_utf8(&f.body).unwrap();
            responses.push(JsonRpcResponse::decode_ndjson(text).unwrap());
        }

        let confirm_resp = responses
            .iter()
            .find(|r| r.id == Some(serde_json::json!(2)))
            .expect("confirm_request response");
        assert_eq!(confirm_resp.result.as_ref().unwrap()["reason"], "dismissed");

        let dismiss_resp = responses
            .iter()
            .find(|r| r.id == Some(serde_json::json!(3)))
            .expect("dismiss_confirm response");
        assert_eq!(dismiss_resp.result.as_ref().unwrap()["dismissed"], true);

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_on_stop_does_not_stall_reader_loop_for_subsequent_rpcs() {
        struct SlowStopHandler {
            stop_delay: Duration,
            stop_done: Notify,
        }

        impl BridgeHandler for SlowStopHandler {
            fn on_rpc(&self, req: JsonRpcRequest) -> JsonRpcResponse {
                JsonRpcResponse::ok(req.id, serde_json::json!({ "echo": req.method }))
            }

            fn on_stop(&self, _session_id: &str, _reason: &str) {
                std::thread::sleep(self.stop_delay);
                self.stop_done.notify_waiters();
            }

            fn on_media(&self, _frame: MediaFrame) {}
        }

        let sock = temp_sock_path("slow-stop");
        let dir = sock.parent().unwrap().to_path_buf();
        let token = generate_token();
        let handler = Arc::new(SlowStopHandler {
            stop_delay: Duration::from_millis(200),
            stop_done: Notify::new(),
        });
        let handle = BridgeServer::start(
            BridgeServerConfig::new(IpcEndpoint::UnixSocket(sock.clone()), token.clone()),
            Arc::clone(&handler) as Arc<dyn BridgeHandler>,
        )
        .expect("start bridge server");

        let mut client = UnixStream::connect(&sock).await.expect("connect");
        let auth = WireFrame::rpc_request(&JsonRpcRequest::auth(serde_json::json!(1), &token))
            .unwrap();
        write_wire_frame(&mut client, &auth).await.unwrap();
        let _auth_resp = read_wire_frame(&mut client).await.unwrap();

        // Send a stop request (with id) that sleeps 200ms in `on_stop`, followed immediately
        // by a fast `ping` RPC on the same connection.
        let stop_req = WireFrame::rpc_request(&JsonRpcRequest::new(
            Some(serde_json::json!(2)),
            "stop",
            serde_json::json!({ "session_id": "s1", "reason": "user" }),
        ))
        .unwrap();
        let ping_req = WireFrame::rpc_request(&JsonRpcRequest::new(
            Some(serde_json::json!(3)),
            "ping",
            serde_json::json!({}),
        ))
        .unwrap();

        let t0 = Instant::now();
        write_wire_frame(&mut client, &stop_req).await.unwrap();
        write_wire_frame(&mut client, &ping_req).await.unwrap();

        // `ping` must return well before the 200ms `on_stop` completes.
        let first = tokio::time::timeout(Duration::from_millis(120), read_wire_frame(&mut client))
            .await
            .expect("ping must not be blocked by slow on_stop")
            .expect("read ping frame");
        let first_resp =
            JsonRpcResponse::decode_ndjson(std::str::from_utf8(&first.body).unwrap()).unwrap();
        assert_eq!(first_resp.id, Some(serde_json::json!(3)));
        assert_eq!(first_resp.result, Some(serde_json::json!({ "echo": "ping" })));
        assert!(
            t0.elapsed() < Duration::from_millis(150),
            "ping took {:?}, expected it to bypass 200ms blocking on_stop",
            t0.elapsed()
        );

        // And the `stop` response itself still arrives once `on_stop` finishes.
        let second = tokio::time::timeout(Duration::from_secs(1), read_wire_frame(&mut client))
            .await
            .expect("stop response must arrive after on_stop finishes")
            .expect("read stop frame");
        let second_resp =
            JsonRpcResponse::decode_ndjson(std::str::from_utf8(&second.body).unwrap()).unwrap();
        assert_eq!(second_resp.id, Some(serde_json::json!(2)));
        assert_eq!(second_resp.result, Some(serde_json::json!({ "stopped": true })));

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn on_stop_immediate_latches_synchronously_before_pipelined_rpc() {
        struct LatchStopHandler {
            latched: AtomicBool,
            stop_delay: Duration,
        }

        impl BridgeHandler for LatchStopHandler {
            fn on_rpc(&self, req: JsonRpcRequest) -> JsonRpcResponse {
                let is_latched = self.latched.load(Ordering::SeqCst);
                JsonRpcResponse::ok(
                    req.id,
                    serde_json::json!({ "method": req.method, "latched": is_latched }),
                )
            }

            fn on_stop_immediate(&self, _session_id: &str, reason: &str) -> u64 {
                if reason == "emergency_stop" {
                    self.latched.store(true, Ordering::SeqCst);
                }
                1
            }

            fn on_stop(&self, _session_id: &str, _reason: &str) {
                std::thread::sleep(self.stop_delay);
            }

            fn on_media(&self, _frame: MediaFrame) {}
        }

        let sock = temp_sock_path("immediate-latch");
        let dir = sock.parent().unwrap().to_path_buf();
        let token = generate_token();
        let handler = Arc::new(LatchStopHandler {
            latched: AtomicBool::new(false),
            stop_delay: Duration::from_millis(200),
        });
        let handle = BridgeServer::start(
            BridgeServerConfig::new(IpcEndpoint::UnixSocket(sock.clone()), token.clone()),
            Arc::clone(&handler) as Arc<dyn BridgeHandler>,
        )
        .expect("start bridge server");

        let mut client = UnixStream::connect(&sock).await.expect("connect");
        let auth = WireFrame::rpc_request(&JsonRpcRequest::auth(serde_json::json!(1), &token))
            .unwrap();
        write_wire_frame(&mut client, &auth).await.unwrap();
        let _auth_resp = read_wire_frame(&mut client).await.unwrap();

        // Pipeline an emergency stop immediately followed by an action RPC without waiting.
        let stop_req = WireFrame::rpc_request(&JsonRpcRequest::new(
            Some(serde_json::json!(2)),
            "stop",
            serde_json::json!({ "session_id": "s1", "reason": "emergency_stop" }),
        ))
        .unwrap();
        let action_req = WireFrame::rpc_request(&JsonRpcRequest::new(
            Some(serde_json::json!(3)),
            "execute_action",
            serde_json::json!({}),
        ))
        .unwrap();
        write_wire_frame(&mut client, &stop_req).await.unwrap();
        write_wire_frame(&mut client, &action_req).await.unwrap();

        let first = tokio::time::timeout(Duration::from_millis(120), read_wire_frame(&mut client))
            .await
            .expect("pipelined execute_action must not wait on 200ms on_stop")
            .expect("read execute_action frame");
        let first_resp =
            JsonRpcResponse::decode_ndjson(std::str::from_utf8(&first.body).unwrap()).unwrap();
        assert_eq!(first_resp.id, Some(serde_json::json!(3)));
        assert_eq!(
            first_resp.result,
            Some(serde_json::json!({ "method": "execute_action", "latched": true })),
            "on_stop_immediate must latch synchronously BEFORE pipelined execute_action runs"
        );

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stop_token_from_on_stop_immediate_is_forwarded_to_on_stop_with_token() {
        struct TokenStopHandler {
            epoch: AtomicU64,
            seen_tokens: Mutex<Vec<u64>>,
            stop_done: Notify,
        }

        impl BridgeHandler for TokenStopHandler {
            fn on_rpc(&self, req: JsonRpcRequest) -> JsonRpcResponse {
                JsonRpcResponse::ok(req.id, serde_json::json!({ "ok": true }))
            }

            fn on_stop_immediate(&self, _session_id: &str, _reason: &str) -> u64 {
                self.epoch.fetch_add(1, Ordering::SeqCst) + 1
            }

            fn on_stop(&self, _session_id: &str, _reason: &str) {
                panic!("on_stop_with_token should be called directly");
            }

            fn on_stop_with_token(&self, _session_id: &str, _reason: &str, stop_token: u64) {
                self.seen_tokens.lock().unwrap().push(stop_token);
                self.stop_done.notify_waiters();
            }

            fn on_media(&self, _frame: MediaFrame) {}
        }

        let sock = temp_sock_path("stop-token");
        let dir = sock.parent().unwrap().to_path_buf();
        let token = generate_token();
        let handler = Arc::new(TokenStopHandler {
            epoch: AtomicU64::new(41),
            seen_tokens: Mutex::new(Vec::new()),
            stop_done: Notify::new(),
        });
        let handle = BridgeServer::start(
            BridgeServerConfig::new(IpcEndpoint::UnixSocket(sock.clone()), token.clone()),
            Arc::clone(&handler) as Arc<dyn BridgeHandler>,
        )
        .expect("start bridge server");

        let mut client = UnixStream::connect(&sock).await.expect("connect");
        let auth = WireFrame::rpc_request(&JsonRpcRequest::auth(serde_json::json!(1), &token))
            .unwrap();
        write_wire_frame(&mut client, &auth).await.unwrap();
        let _auth_resp = read_wire_frame(&mut client).await.unwrap();

        let notified = handler.stop_done.notified();
        let stop_req = WireFrame::rpc_request(&JsonRpcRequest::new(
            Some(serde_json::json!(2)),
            "stop",
            serde_json::json!({ "session_id": "s1", "reason": "user" }),
        ))
        .unwrap();
        write_wire_frame(&mut client, &stop_req).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), notified)
            .await
            .expect("on_stop_with_token must run");

        assert_eq!(handler.seen_tokens.lock().unwrap().as_slice(), &[42]);

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
