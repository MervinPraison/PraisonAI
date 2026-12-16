//! Linux `xdg-desktop-portal` (`ashpd` + `reis`) driver and GNOME `Mutter.IdleMonitor`
//! synthetic-input timestamp correlation.
//!
//! Features:
//! - [`PortalSessionConfig`] defaulting to `persist_mode = 2` (`ExplicitlyRevoked`) and
//!   `cursor_mode = 4` (`Metadata`).
//! - [`RestoreTokenStore`] providing atomic rotating `restore_token` persistence with
//!   strict `0600` file permissions and explicit re-consent state transitions on monitor
//!   hotplug or portal restart.
//! - [`GnomeIdleTakeoverTracker`] correlating `org.gnome.Mutter.IdleMonitor.GetIdletime()`
//!   (40 ms poll) against our last-sent synthetic input timestamp with a configurable
//!   tolerance window (`synthetic_grace_ms = 120`) so portal `RemoteDesktop` input never
//!   causes false human preemption.
//! - [`PortalDriver`] implementing [`NativeCaptureDriver`] & [`NativeInputDriver`] with
//!   `#[cfg(target_os = "linux")]` `ashpd` (`ScreenCast` + `RemoteDesktop` + `ConnectToEIS`
//!   via `reis`) and `zbus` `Mutter.IdleMonitor` helpers.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::driver::{
    CaptureError, CapturedFrame, DisplayInfo, DriverError, InputAction, NativeCaptureDriver,
    NativeInputDriver, PermissionState, PreemptionEvent, RuntimeFeatureFlags, ENV_NATIVE_DRIVER,
};

/// `org.freedesktop.portal.ScreenCast` / `RemoteDesktop` `persist_mode = 2`
/// (`PersistMode::ExplicitlyRevoked`).
pub const PORTAL_PERSIST_MODE_EXPLICITLY_REVOKED: u32 = 2;

/// `org.freedesktop.portal.ScreenCast` `cursor_mode = 4` (`CursorMode::Metadata`).
pub const PORTAL_CURSOR_MODE_METADATA: u32 = 4;

/// Recommended GNOME `org.gnome.Mutter.IdleMonitor.GetIdletime()` polling interval (40 ms).
pub const GNOME_IDLE_POLL_INTERVAL_MS: u64 = 40;

/// Default grace window (ms) around our own last-sent synthetic portal input timestamp
/// during which `Mutter.IdleMonitor` idle resets are attributed to our own automation.
pub const DEFAULT_SYNTHETIC_GRACE_MS: u64 = 120;

/// Configuration for [`PortalDriver`] (`ScreenCast` + `RemoteDesktop` + `ConnectToEIS`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortalSessionConfig {
    /// Portal persistence mode (`2` = persist until explicitly revoked).
    pub persist_mode: u32,
    /// Portal cursor mode (`4` = cursor metadata separate from framebuffer pixels).
    pub cursor_mode: u32,
    /// Allow selecting multiple monitors/windows in a single session.
    pub multiple_sources: bool,
    /// Filesystem path where the rotating `restore_token` is persisted (`0600` perms).
    pub restore_token_path: PathBuf,
    /// Polling cadence for `org.gnome.Mutter.IdleMonitor.GetIdletime()` in milliseconds.
    pub idle_poll_interval_ms: u64,
    /// Tolerance window (ms) suppressing false preemption right after synthetic input.
    pub synthetic_grace_ms: u64,
}

impl Default for PortalSessionConfig {
    fn default() -> Self {
        Self {
            persist_mode: PORTAL_PERSIST_MODE_EXPLICITLY_REVOKED,
            cursor_mode: PORTAL_CURSOR_MODE_METADATA,
            multiple_sources: false,
            restore_token_path: default_restore_token_path(),
            idle_poll_interval_ms: GNOME_IDLE_POLL_INTERVAL_MS,
            synthetic_grace_ms: DEFAULT_SYNTHETIC_GRACE_MS,
        }
    }
}

/// Resolve the default per-user `restore_token` path under `$XDG_STATE_HOME` or `$HOME`.
pub fn default_restore_token_path() -> PathBuf {
    if let Ok(state_home) = std::env::var("XDG_STATE_HOME") {
        let trimmed = state_home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("praisonai")
                .join("portal_restore_token");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".local")
                .join("state")
                .join("praisonai")
                .join("portal_restore_token");
        }
    }
    PathBuf::from("portal_restore_token")
}

/// Reason a portal session must transition back to interactive user re-consent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortalReconsentReason {
    MonitorHotplug,
    PortalRestarted,
    TokenRejected,
    SessionClosedByUser,
}

/// Negotiated metadata for a single PipeWire ScreenCast stream returned by `xdg-desktop-portal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PortalStreamInfo {
    pub node_id: u32,
    pub width: u32,
    pub height: u32,
    pub x: i32,
    pub y: i32,
}

/// Lifecycle state of a combined `ScreenCast` + `RemoteDesktop` portal session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum PortalSessionState {
    #[default]
    Disconnected,
    Active {
        restore_token: Option<String>,
        pipewire_node_id: Option<u32>,
        #[serde(default)]
        streams: Vec<PortalStreamInfo>,
        eis_connected: bool,
    },
    NeedsReconsent {
        reason: PortalReconsentReason,
    },
}

impl PortalSessionState {
    /// Returns `true` when the portal session needs a fresh consent prompt before resuming.
    pub const fn needs_reconsent(&self) -> bool {
        matches!(self, Self::NeedsReconsent { .. })
    }
}

/// Atomic, `0600`-permissioned rotating file store for XDG Desktop Portal `restore_token`s.
#[derive(Debug, Clone)]
pub struct RestoreTokenStore {
    path: PathBuf,
}

impl RestoreTokenStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load the currently persisted `restore_token`, returning `Ok(None)` if no token exists.
    pub fn load(&self) -> Result<Option<String>, DriverError> {
        match fs::read_to_string(&self.path) {
            Ok(contents) => {
                let token = contents.trim().to_string();
                if token.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(token))
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(DriverError::Backend(format!(
                "failed to read portal restore_token at {}: {err}",
                self.path.display()
            ))),
        }
    }

    /// Atomically persist a rotated `restore_token` with strict `0600` Unix permissions.
    ///
    /// Writes to a sibling temporary file, fsyncs, sets mode `0600`, and atomically renames
    /// over the destination path so readers never observe a partial token.
    pub fn rotate(&self, new_token: &str) -> Result<(), DriverError> {
        let token = new_token.trim();
        if token.is_empty() {
            return Err(DriverError::InvalidInput(
                "portal restore_token must not be empty".to_string(),
            ));
        }

        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                #[cfg(unix)]
                let parent_existed = parent.exists();
                fs::create_dir_all(parent).map_err(|e| {
                    DriverError::Backend(format!(
                        "failed to create restore_token dir {}: {e}",
                        parent.display()
                    ))
                })?;
                #[cfg(unix)]
                if !parent_existed {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
                }
            }
        }

        let mut rand_bytes = [0u8; 8];
        getrandom::fill(&mut rand_bytes).map_err(|e| {
            DriverError::Backend(format!("failed to generate temp suffix entropy: {e}"))
        })?;
        let suffix = u64::from_le_bytes(rand_bytes);
        let file_name = self
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("restore_token");
        let tmp_path = self.path.with_file_name(format!(".{file_name}.{suffix:016x}.tmp"));

        let mut file = open_private_temp_file(&tmp_path)?;
        file.write_all(token.as_bytes()).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            DriverError::Backend(format!("failed to write portal restore_token: {e}"))
        })?;
        file.write_all(b"\n").map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            DriverError::Backend(format!("failed to write portal restore_token newline: {e}"))
        })?;
        file.sync_all().map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            DriverError::Backend(format!("failed to fsync portal restore_token: {e}"))
        })?;
        drop(file);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600)).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                DriverError::Backend(format!("failed to chmod 0600 restore_token: {e}"))
            })?;
        }

        fs::rename(&tmp_path, &self.path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            DriverError::Backend(format!(
                "failed to atomically replace portal restore_token at {}: {e}",
                self.path.display()
            ))
        })?;

        Ok(())
    }

    /// Delete any stored `restore_token` (e.g. after rejection or explicit revocation).
    pub fn clear(&self) -> Result<(), DriverError> {
        match fs::remove_file(&self.path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(DriverError::Backend(format!(
                "failed to remove portal restore_token at {}: {err}",
                self.path.display()
            ))),
        }
    }
}

fn open_private_temp_file(path: &Path) -> Result<fs::File, DriverError> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path).map_err(|e| {
        DriverError::Backend(format!(
            "failed to create private temp file {}: {e}",
            path.display()
        ))
    })
}

/// Classification produced for each 40 ms `org.gnome.Mutter.IdleMonitor.GetIdletime()` sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum IdlePollOutcome {
    /// No new input activity observed since the previous poll.
    Idle,
    /// Idle counter reset matched our own recent synthetic portal input within `synthetic_grace_ms`.
    SyntheticSuppressed { delta_ms: u64 },
    /// Idle counter reset occurred outside the synthetic grace window → physical human input!
    HumanTakeover {
        idle_ms: u64,
        since_synthetic_ms: Option<u64>,
    },
}

/// Correlates GNOME `org.gnome.Mutter.IdleMonitor.GetIdletime()` samples (40 ms poll) against
/// our last-sent synthetic portal input timestamp so synthetic `RemoteDesktop` events do NOT
/// trigger false human preemption.
#[derive(Debug, Clone)]
pub struct GnomeIdleTakeoverTracker {
    poll_interval_ms: u64,
    synthetic_grace_ms: u64,
    last_synthetic_input_ms: Option<u64>,
    last_poll_ms: Option<u64>,
    last_idle_ms: Option<u64>,
}

impl Default for GnomeIdleTakeoverTracker {
    fn default() -> Self {
        Self::new(GNOME_IDLE_POLL_INTERVAL_MS, DEFAULT_SYNTHETIC_GRACE_MS)
    }
}

impl GnomeIdleTakeoverTracker {
    pub const fn new(poll_interval_ms: u64, synthetic_grace_ms: u64) -> Self {
        Self {
            poll_interval_ms,
            synthetic_grace_ms,
            last_synthetic_input_ms: None,
            last_poll_ms: None,
            last_idle_ms: None,
        }
    }

    pub const fn poll_interval_ms(&self) -> u64 {
        self.poll_interval_ms
    }

    pub const fn synthetic_grace_ms(&self) -> u64 {
        self.synthetic_grace_ms
    }

    pub const fn last_synthetic_input_ms(&self) -> Option<u64> {
        self.last_synthetic_input_ms
    }

    /// Record the monotonic timestamp (ms) immediately before/when we dispatch a synthetic
    /// portal `RemoteDesktop` / `libei` event.
    pub fn record_synthetic_input(&mut self, timestamp_ms: u64) {
        self.last_synthetic_input_ms = Some(timestamp_ms);
    }

    /// Reset transient poll baselines (e.g. when a new automation run begins).
    pub fn reset(&mut self) {
        self.last_synthetic_input_ms = None;
        self.last_poll_ms = None;
        self.last_idle_ms = None;
    }

    /// Evaluate one `org.gnome.Mutter.IdleMonitor.GetIdletime()` reading sampled at `now_ms`.
    pub fn observe_idle_sample(&mut self, now_ms: u64, idle_ms: u64) -> IdlePollOutcome {
        let Some(prev_idle_ms) = self.last_idle_ms else {
            self.last_poll_ms = Some(now_ms);
            self.last_idle_ms = Some(idle_ms);
            return IdlePollOutcome::Idle;
        };

        let prev_poll_ms = self.last_poll_ms.unwrap_or(now_ms);
        let elapsed_since_poll = now_ms.saturating_sub(prev_poll_ms);

        // Mutter's idle timer increases monotonically when no input arrives.
        // An activity reset occurred if `idle_ms` dropped below `prev_idle_ms`, OR if
        // `idle_ms` is strictly smaller than the time elapsed since the last poll (meaning
        // an input reset happened between `prev_poll_ms` and `now_ms`).
        let reset_detected = idle_ms < prev_idle_ms
            || (elapsed_since_poll > 0 && idle_ms < elapsed_since_poll);

        self.last_poll_ms = Some(now_ms);
        self.last_idle_ms = Some(idle_ms);

        if !reset_detected {
            return IdlePollOutcome::Idle;
        }

        let approx_input_ms = now_ms.saturating_sub(idle_ms);

        if let Some(last_synth_ms) = self.last_synthetic_input_ms {
            let delta = approx_input_ms.abs_diff(last_synth_ms);
            if delta <= self.synthetic_grace_ms {
                return IdlePollOutcome::SyntheticSuppressed { delta_ms: delta };
            }
            return IdlePollOutcome::HumanTakeover {
                idle_ms,
                since_synthetic_ms: Some(approx_input_ms.saturating_sub(last_synth_ms)),
            };
        }

        IdlePollOutcome::HumanTakeover {
            idle_ms,
            since_synthetic_ms: None,
        }
    }

    /// Convenience helper converting a [`GnomeIdleTakeoverTracker::observe_idle_sample`]
    /// result directly into a [`PreemptionEvent`] when human activity is detected.
    pub fn observe_preemption_event(
        &mut self,
        now_ms: u64,
        idle_ms: u64,
    ) -> Option<PreemptionEvent> {
        match self.observe_idle_sample(now_ms, idle_ms) {
            IdlePollOutcome::HumanTakeover { .. } => {
                // GNOME IdleMonitor reports aggregate HID activity without cursor coordinates;
                // emit a physical takeover signal so the session pauses immediately.
                Some(PreemptionEvent::PhysicalMouseTakeover { distance_pt: 30.0 })
            }
            IdlePollOutcome::Idle | IdlePollOutcome::SyntheticSuppressed { .. } => None,
        }
    }
}

/// Live handles established on Linux once `ashpd` + `reis` handshake completes.
#[cfg(target_os = "linux")]
pub struct PortalLiveSession {
    pub pipewire_node_id: Option<u32>,
    pub streams: Vec<PortalStreamInfo>,
    pub restore_token: Option<String>,
    pub ei_context: reis::ei::Context,
}

/// Linux Wayland `xdg-desktop-portal` (`ScreenCast` + `RemoteDesktop` + `ConnectToEIS`) driver.
#[derive(Debug)]
pub struct PortalDriver {
    flags: RuntimeFeatureFlags,
    config: PortalSessionConfig,
    token_store: RestoreTokenStore,
    state: Mutex<PortalSessionState>,
    idle_tracker: Mutex<GnomeIdleTakeoverTracker>,
    secure_input_active: AtomicBool,
}

impl Default for PortalDriver {
    fn default() -> Self {
        Self::from_env()
    }
}

impl PortalDriver {
    pub fn from_env() -> Self {
        Self::with_config_and_flags(PortalSessionConfig::default(), RuntimeFeatureFlags::from_env())
    }

    pub fn with_config_and_flags(config: PortalSessionConfig, flags: RuntimeFeatureFlags) -> Self {
        let token_store = RestoreTokenStore::new(config.restore_token_path.clone());
        let idle_tracker =
            GnomeIdleTakeoverTracker::new(config.idle_poll_interval_ms, config.synthetic_grace_ms);
        Self {
            flags,
            config,
            token_store,
            state: Mutex::new(PortalSessionState::Disconnected),
            idle_tracker: Mutex::new(idle_tracker),
            secure_input_active: AtomicBool::new(false),
        }
    }

    pub fn config(&self) -> &PortalSessionConfig {
        &self.config
    }

    pub fn token_store(&self) -> &RestoreTokenStore {
        &self.token_store
    }

    pub fn session_state(&self) -> PortalSessionState {
        self.state
            .lock()
            .map(|s| s.clone())
            .unwrap_or(PortalSessionState::Disconnected)
    }

    /// Record a freshly started portal session and atomically rotate its `restore_token`
    /// onto disk (`0600` perms) if one was issued by the compositor.
    pub fn activate_session(
        &self,
        new_restore_token: Option<&str>,
        pipewire_node_id: Option<u32>,
        eis_connected: bool,
    ) -> Result<(), DriverError> {
        let streams = pipewire_node_id
            .map(|node_id| {
                vec![PortalStreamInfo {
                    node_id,
                    width: 0,
                    height: 0,
                    x: 0,
                    y: 0,
                }]
            })
            .unwrap_or_default();
        self.activate_session_with_streams(new_restore_token, streams, eis_connected)
    }

    /// Record a freshly started multi-stream portal session with negotiated PipeWire stream
    /// geometries and atomically rotate its `restore_token` onto disk (`0600` perms).
    pub fn activate_session_with_streams(
        &self,
        new_restore_token: Option<&str>,
        streams: Vec<PortalStreamInfo>,
        eis_connected: bool,
    ) -> Result<(), DriverError> {
        let stored_token = if let Some(tok) = new_restore_token {
            self.token_store.rotate(tok)?;
            Some(tok.trim().to_string())
        } else {
            self.token_store.load()?
        };
        let pipewire_node_id = streams.first().map(|s| s.node_id);

        if let Ok(mut guard) = self.state.lock() {
            *guard = PortalSessionState::Active {
                restore_token: stored_token,
                pipewire_node_id,
                streams,
                eis_connected,
            };
        }
        Ok(())
    }

    /// Transition the session into `NeedsReconsent` when a monitor hotplug, portal daemon
    /// restart, or rejected token invalidates the active PipeWire/EIS grant.
    pub fn handle_reconsent_trigger(&self, reason: PortalReconsentReason) -> Result<(), DriverError> {
        // Always record the invalidation before attempting disk cleanup so a read-only
        // token directory cannot leave the cached permission state reporting Granted.
        if let Ok(mut guard) = self.state.lock() {
            *guard = PortalSessionState::NeedsReconsent { reason };
        }
        if matches!(
            reason,
            PortalReconsentReason::TokenRejected | PortalReconsentReason::SessionClosedByUser
        ) {
            self.token_store.clear()?;
        }
        Ok(())
    }

    /// Record a synthetic input dispatch timestamp on the embedded [`GnomeIdleTakeoverTracker`].
    pub fn record_synthetic_input_timestamp(&self, timestamp_ms: u64) {
        if let Ok(mut tracker) = self.idle_tracker.lock() {
            tracker.record_synthetic_input(timestamp_ms);
        }
    }

    /// Observe one GNOME `Mutter.IdleMonitor.GetIdletime()` sample through the embedded tracker.
    pub fn observe_gnome_idle_sample(&self, now_ms: u64, idle_ms: u64) -> IdlePollOutcome {
        self.idle_tracker
            .lock()
            .map(|mut t| t.observe_idle_sample(now_ms, idle_ms))
            .unwrap_or(IdlePollOutcome::Idle)
    }

    /// Update AT-SPI2-derived password/private focus protection state.
    pub fn set_secure_input_active(&self, active: bool) {
        self.secure_input_active.store(active, Ordering::SeqCst);
    }

    /// Start a live `xdg-desktop-portal` `RemoteDesktop` + `ScreenCast` + `ConnectToEIS`
    /// session on Linux using `ashpd` and `reis`, rotating the `restore_token` on disk.
    #[cfg(target_os = "linux")]
    pub async fn start_live_portal_session(&self) -> Result<PortalLiveSession, DriverError> {
        use std::os::unix::net::UnixStream;

        use ashpd::desktop::remote_desktop::{DeviceType, RemoteDesktop, SelectDevicesOptions};
        use ashpd::desktop::screencast::{CursorMode, Screencast, SelectSourcesOptions, SourceType};
        use ashpd::desktop::PersistMode;

        if !self.flags.native_driver {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_DRIVER));
        }

        let existing_token = self.token_store.load()?;
        let persist_mode = match self.config.persist_mode {
            0 => PersistMode::DoNot,
            1 => PersistMode::Application,
            _ => PersistMode::ExplicitlyRevoked,
        };
        let cursor_mode = match self.config.cursor_mode {
            1 => CursorMode::Hidden,
            2 => CursorMode::Embedded,
            _ => CursorMode::Metadata,
        };

        let remote_desktop = RemoteDesktop::new().await.map_err(|e| {
            DriverError::Backend(format!("failed to connect to RemoteDesktop portal: {e}"))
        })?;
        let screencast = Screencast::new().await.map_err(|e| {
            DriverError::Backend(format!("failed to connect to ScreenCast portal: {e}"))
        })?;

        let session = remote_desktop
            .create_session(Default::default())
            .await
            .map_err(|e| {
                DriverError::Backend(format!("failed to create RemoteDesktop session: {e}"))
            })?;

        let mut device_opts = SelectDevicesOptions::default()
            .set_devices(DeviceType::Keyboard | DeviceType::Pointer)
            .set_persist_mode(persist_mode);
        if let Some(ref tok) = existing_token {
            device_opts = device_opts.set_restore_token(Some(tok.as_str()));
        }

        remote_desktop
            .select_devices(&session, device_opts)
            .await
            .map_err(|e| {
                DriverError::Backend(format!("RemoteDesktop.SelectDevices failed: {e}"))
            })?;

        let mut source_opts = SelectSourcesOptions::default()
            .set_sources(ashpd::enumflags2::BitFlags::from(SourceType::Monitor))
            .set_multiple(self.config.multiple_sources)
            .set_cursor_mode(cursor_mode)
            .set_persist_mode(persist_mode);
        if let Some(ref tok) = existing_token {
            source_opts = source_opts.set_restore_token(Some(tok.as_str()));
        }

        screencast
            .select_sources(&session, source_opts)
            .await
            .map_err(|e| DriverError::Backend(format!("ScreenCast.SelectSources failed: {e}")))?;

        let started = remote_desktop
            .start(&session, None, Default::default())
            .await
            .map_err(|e| DriverError::Backend(format!("RemoteDesktop.Start failed: {e}")))?
            .response()
            .map_err(|e| {
                let _ = self.handle_reconsent_trigger(PortalReconsentReason::SessionClosedByUser);
                DriverError::PermissionDenied(format!("portal consent declined: {e}"))
            })?;

        let streams: Vec<PortalStreamInfo> = started
            .streams()
            .iter()
            .map(|s| {
                let (w, h) = s.size().unwrap_or((0, 0));
                let (x, y) = s.position().unwrap_or((0, 0));
                PortalStreamInfo {
                    node_id: s.pipe_wire_node_id(),
                    width: u32::try_from(w).unwrap_or(0),
                    height: u32::try_from(h).unwrap_or(0),
                    x,
                    y,
                }
            })
            .collect();
        let pipewire_node_id = streams.first().map(|s| s.node_id);
        let rotated_token = started.restore_token().map(str::to_string);

        let eis_fd = match remote_desktop
            .connect_to_eis(&session, Default::default())
            .await
        {
            Ok(fd) => fd,
            Err(e) => {
                let _ = session.close().await;
                return Err(DriverError::Backend(format!(
                    "RemoteDesktop.ConnectToEIS failed: {e}"
                )));
            }
        };

        let stream = UnixStream::from(eis_fd);
        if let Err(e) = stream.set_nonblocking(true) {
            let _ = session.close().await;
            return Err(DriverError::Backend(format!(
                "failed to set EIS UnixStream nonblocking: {e}"
            )));
        }
        let ei_context = match reis::ei::Context::new(stream) {
            Ok(ctx) => ctx,
            Err(e) => {
                let _ = session.close().await;
                return Err(DriverError::Backend(format!(
                    "failed to initialize reis::ei::Context: {e}"
                )));
            }
        };

        if let Err(e) =
            self.activate_session_with_streams(rotated_token.as_deref(), streams.clone(), true)
        {
            let _ = session.close().await;
            return Err(e);
        }

        Ok(PortalLiveSession {
            pipewire_node_id,
            streams,
            restore_token: rotated_token,
            ei_context,
        })
    }
}

/// Query GNOME `org.gnome.Mutter.IdleMonitor.GetIdletime()` (in milliseconds) over D-Bus
/// using pure-Rust `zbus`.
#[cfg(target_os = "linux")]
pub async fn query_gnome_mutter_idle_time_ms() -> Result<u64, DriverError> {
    let conn = zbus::Connection::session()
        .await
        .map_err(|e| DriverError::Backend(format!("failed to connect to session D-Bus: {e}")))?;
    let reply = conn
        .call_method(
            Some("org.gnome.Mutter.IdleMonitor"),
            "/org/gnome/Mutter/IdleMonitor/Core",
            Some("org.gnome.Mutter.IdleMonitor"),
            "GetIdletime",
            &(),
        )
        .await
        .map_err(|e| {
            DriverError::Backend(format!(
                "org.gnome.Mutter.IdleMonitor.GetIdletime failed: {e}"
            ))
        })?;
    let idle_ms: u64 = reply
        .body()
        .deserialize()
        .map_err(|e| DriverError::Backend(format!("invalid GetIdletime response: {e}")))?;
    Ok(idle_ms)
}

#[cfg(not(target_os = "linux"))]
pub async fn query_gnome_mutter_idle_time_ms() -> Result<u64, DriverError> {
    Err(DriverError::Unsupported(
        "org.gnome.Mutter.IdleMonitor is only available on Linux GNOME Wayland".to_string(),
    ))
}

impl NativeCaptureDriver for PortalDriver {
    fn list_displays(&self) -> Result<Vec<DisplayInfo>, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }
        match self.session_state() {
            PortalSessionState::NeedsReconsent { reason } => Err(CaptureError::Backend(format!(
                "portal session requires re-consent ({reason:?})"
            ))),
            PortalSessionState::Active {
                pipewire_node_id,
                streams,
                ..
            } => {
                if !streams.is_empty() {
                    let primary_idx = streams
                        .iter()
                        .position(|s| s.x == 0 && s.y == 0)
                        .unwrap_or(0);
                    Ok(streams
                        .iter()
                        .enumerate()
                        .map(|(idx, s)| DisplayInfo {
                            id: format!("pipewire-{}", s.node_id),
                            numeric_id: s.node_id,
                            name: format!("Portal ScreenCast {}", s.node_id),
                            origin_x: f64::from(s.x),
                            origin_y: f64::from(s.y),
                            width_pt: f64::from(s.width),
                            height_pt: f64::from(s.height),
                            pixel_width: s.width,
                            pixel_height: s.height,
                            scale_factor: 1.0,
                            is_primary: idx == primary_idx,
                        })
                        .collect())
                } else if let Some(node_id) = pipewire_node_id {
                    Ok(vec![DisplayInfo {
                        id: format!("pipewire-{node_id}"),
                        numeric_id: node_id,
                        name: format!("Portal ScreenCast {node_id}"),
                        origin_x: 0.0,
                        origin_y: 0.0,
                        width_pt: 0.0,
                        height_pt: 0.0,
                        pixel_width: 0,
                        pixel_height: 0,
                        scale_factor: 1.0,
                        is_primary: true,
                    }])
                } else {
                    Err(CaptureError::Unsupported(
                        "xdg-desktop-portal ScreenCast session has no active streams".to_string(),
                    ))
                }
            }
            _ => Err(CaptureError::Unsupported(
                "xdg-desktop-portal ScreenCast session not started".to_string(),
            )),
        }
    }

    fn capture_display(&self, _display_id: Option<&str>) -> Result<CapturedFrame, CaptureError> {
        if !self.flags.native_driver {
            return Err(CaptureError::Unsupported(format!(
                "disabled by runtime flag {ENV_NATIVE_DRIVER}=0"
            )));
        }
        match self.session_state() {
            PortalSessionState::NeedsReconsent { reason } => Err(CaptureError::Backend(format!(
                "portal session requires re-consent ({reason:?})"
            ))),
            _ => Err(CaptureError::Unsupported(
                "PipeWire frame capture requires an active Linux portal stream".to_string(),
            )),
        }
    }

    fn stop_idle_stream(&self) -> Result<(), CaptureError> {
        if let Ok(mut guard) = self.state.lock() {
            if matches!(*guard, PortalSessionState::Active { .. }) {
                *guard = PortalSessionState::Disconnected;
            }
        }
        Ok(())
    }

    fn screen_capture_permission(&self) -> PermissionState {
        match self.session_state() {
            PortalSessionState::Active { .. } => PermissionState::Granted,
            PortalSessionState::NeedsReconsent { .. } => PermissionState::RevokedButCached,
            PortalSessionState::Disconnected => PermissionState::Unknown,
        }
    }
}

impl NativeInputDriver for PortalDriver {
    fn dispatch(&self, _action: &InputAction, _displays: &[DisplayInfo]) -> Result<(), DriverError> {
        if !self.flags.native_driver {
            return Err(DriverError::DisabledByFlag(ENV_NATIVE_DRIVER));
        }
        if self.is_secure_input_active() {
            return Err(DriverError::SecureInputActive);
        }
        match self.session_state() {
            PortalSessionState::NeedsReconsent { reason } => Err(DriverError::PermissionDenied(
                format!("portal RemoteDesktop requires re-consent ({reason:?})"),
            )),
            PortalSessionState::Disconnected => Err(DriverError::Unsupported(
                "portal RemoteDesktop/EIS session not connected".to_string(),
            )),
            PortalSessionState::Active {
                eis_connected: false,
                ..
            } => Err(DriverError::Backend(
                "portal session active without EIS input channel".to_string(),
            )),
            PortalSessionState::Active {
                eis_connected: true,
                ..
            } => Err(DriverError::Unsupported(
                "live EIS event injection requires Linux portal runtime".to_string(),
            )),
        }
    }

    fn accessibility_permission(&self) -> PermissionState {
        match self.session_state() {
            PortalSessionState::Active {
                eis_connected: true,
                ..
            } => PermissionState::Granted,
            PortalSessionState::NeedsReconsent { .. } => PermissionState::RevokedButCached,
            _ => PermissionState::Unknown,
        }
    }

    fn is_secure_input_active(&self) -> bool {
        self.secure_input_active.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_token_path(label: &str) -> PathBuf {
        let mut r = [0u8; 8];
        getrandom::fill(&mut r).expect("entropy");
        let id = u64::from_le_bytes(r);
        std::env::temp_dir()
            .join(format!("praisonai-portal-test-{label}-{id:016x}"))
            .join("restore_token")
    }

    #[test]
    fn portal_config_defaults_and_atomic_restore_token_rotation_with_0600_perms() {
        let cfg = PortalSessionConfig::default();
        assert_eq!(cfg.persist_mode, 2);
        assert_eq!(cfg.cursor_mode, 4);
        assert_eq!(cfg.idle_poll_interval_ms, 40);
        assert_eq!(cfg.synthetic_grace_ms, 120);

        let token_path = unique_temp_token_path("rotate");
        let store = RestoreTokenStore::new(&token_path);

        assert_eq!(store.load().expect("missing file is None"), None);

        store.rotate("token-v1-alpha").expect("rotate v1");
        assert_eq!(
            store.load().expect("load v1"),
            Some("token-v1-alpha".to_string())
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&token_path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "restore_token file must be 0600");
        }

        // Atomic rotation replaces token cleanly
        store.rotate("token-v2-beta").expect("rotate v2");
        assert_eq!(
            store.load().expect("load v2"),
            Some("token-v2-beta".to_string())
        );

        // Empty token rejected without corrupting existing token
        assert!(store.rotate("   ").is_err());
        assert_eq!(
            store.load().expect("v2 still intact"),
            Some("token-v2-beta".to_string())
        );

        store.clear().expect("clear");
        assert_eq!(store.load().expect("cleared"), None);
        if let Some(dir) = token_path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn portal_driver_transitions_to_reconsent_on_hotplug_and_portal_restart() {
        let token_path = unique_temp_token_path("reconsent");
        let cfg = PortalSessionConfig {
            restore_token_path: token_path.clone(),
            ..PortalSessionConfig::default()
        };
        let driver = PortalDriver::with_config_and_flags(cfg, RuntimeFeatureFlags::default());

        driver
            .activate_session(Some("tok-1"), Some(42), true)
            .expect("activate");
        assert_eq!(driver.screen_capture_permission(), PermissionState::Granted);
        assert_eq!(driver.accessibility_permission(), PermissionState::Granted);

        // Monitor hotplug transitions to NeedsReconsent while keeping token for silent restore attempt
        driver
            .handle_reconsent_trigger(PortalReconsentReason::MonitorHotplug)
            .expect("hotplug");
        assert_eq!(
            driver.session_state(),
            PortalSessionState::NeedsReconsent {
                reason: PortalReconsentReason::MonitorHotplug
            }
        );
        assert_eq!(
            driver.token_store().load().expect("token kept on hotplug"),
            Some("tok-1".to_string())
        );

        // Portal restart transitions to NeedsReconsent
        driver
            .handle_reconsent_trigger(PortalReconsentReason::PortalRestarted)
            .expect("portal restart");
        assert!(driver.session_state().needs_reconsent());
        assert_eq!(
            driver.screen_capture_permission(),
            PermissionState::RevokedButCached
        );

        // Rejected token clears the persisted token file
        driver
            .handle_reconsent_trigger(PortalReconsentReason::TokenRejected)
            .expect("token rejected");
        assert_eq!(driver.token_store().load().expect("cleared"), None);

        if let Some(dir) = token_path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn gnome_idle_takeover_tracker_suppresses_synthetic_and_catches_physical_input() {
        let mut tracker = GnomeIdleTakeoverTracker::default();
        assert_eq!(tracker.poll_interval_ms(), 40);
        assert_eq!(tracker.synthetic_grace_ms(), 120);

        // Baseline sample establishes idle counter without false trigger
        assert_eq!(tracker.observe_idle_sample(1_000, 5_000), IdlePollOutcome::Idle);
        // Idle keeps growing while nobody touches anything
        assert_eq!(tracker.observe_idle_sample(1_040, 5_040), IdlePollOutcome::Idle);

        // We dispatch synthetic RemoteDesktop input at t=1_060; next 40ms poll at t=1_080 sees idle=20ms
        tracker.record_synthetic_input(1_060);
        assert_eq!(
            tracker.observe_idle_sample(1_080, 20),
            IdlePollOutcome::SyntheticSuppressed { delta_ms: 0 }
        );

        // Slight clock jitter within 120ms grace window is still suppressed
        tracker.record_synthetic_input(1_100);
        assert_eq!(
            tracker.observe_idle_sample(1_160, 10),
            IdlePollOutcome::SyntheticSuppressed { delta_ms: 50 }
        );

        // Idle grows normally after automation finishes
        assert_eq!(tracker.observe_idle_sample(1_200, 50), IdlePollOutcome::Idle);
        assert_eq!(tracker.observe_idle_sample(1_240, 90), IdlePollOutcome::Idle);
        assert_eq!(tracker.observe_idle_sample(1_280, 130), IdlePollOutcome::Idle);
        assert_eq!(tracker.observe_idle_sample(1_320, 170), IdlePollOutcome::Idle);

        // Physical human moves mouse at t=1_350 (250 ms after last synthetic input > 120 ms grace)
        let outcome = tracker.observe_idle_sample(1_360, 10);
        assert_eq!(
            outcome,
            IdlePollOutcome::HumanTakeover {
                idle_ms: 10,
                since_synthetic_ms: Some(250),
            }
        );

        // Helper emits PreemptionEvent on physical input outside grace window
        tracker.reset();
        assert_eq!(tracker.observe_preemption_event(2_000, 3_000), None);
        let ev = tracker.observe_preemption_event(2_040, 5);
        assert!(matches!(ev, Some(PreemptionEvent::PhysicalMouseTakeover { .. })));
    }

    #[test]
    fn portal_driver_list_displays_enumerates_multi_monitor_streams_with_real_geometry() {
        let token_path = unique_temp_token_path("multimon");
        let cfg = PortalSessionConfig {
            multiple_sources: true,
            restore_token_path: token_path.clone(),
            ..PortalSessionConfig::default()
        };
        let driver = PortalDriver::with_config_and_flags(cfg, RuntimeFeatureFlags::default());

        let streams = vec![
            PortalStreamInfo {
                node_id: 101,
                width: 1920,
                height: 1080,
                x: -1920,
                y: 0,
            },
            PortalStreamInfo {
                node_id: 102,
                width: 2560,
                height: 1440,
                x: 0,
                y: 0,
            },
            PortalStreamInfo {
                node_id: 103,
                width: 1920,
                height: 1200,
                x: 2560,
                y: 120,
            },
        ];
        driver
            .activate_session_with_streams(Some("tok-multi"), streams.clone(), true)
            .expect("activate multi-stream session");

        // Backward-compat pipewire_node_id keeps first stream node_id while streams retains all.
        match driver.session_state() {
            PortalSessionState::Active {
                pipewire_node_id,
                streams: active_streams,
                eis_connected,
                ..
            } => {
                assert_eq!(pipewire_node_id, Some(101));
                assert_eq!(active_streams, streams);
                assert!(eis_connected);
            }
            other => panic!("expected Active portal state, got {other:?}"),
        }

        let displays = driver.list_displays().expect("list multi-monitor displays");
        assert_eq!(displays.len(), 3);

        assert_eq!(displays[0].id, "pipewire-101");
        assert_eq!(displays[0].numeric_id, 101);
        assert_eq!(displays[0].origin_x, -1920.0);
        assert_eq!(displays[0].origin_y, 0.0);
        assert_eq!(displays[0].width_pt, 1920.0);
        assert_eq!(displays[0].height_pt, 1080.0);
        assert_eq!(displays[0].pixel_width, 1920);
        assert_eq!(displays[0].pixel_height, 1080);
        assert!(!displays[0].is_primary);

        assert_eq!(displays[1].id, "pipewire-102");
        assert_eq!(displays[1].origin_x, 0.0);
        assert_eq!(displays[1].origin_y, 0.0);
        assert_eq!(displays[1].width_pt, 2560.0);
        assert_eq!(displays[1].height_pt, 1440.0);
        assert_eq!(displays[1].pixel_width, 2560);
        assert_eq!(displays[1].pixel_height, 1440);
        assert!(displays[1].is_primary);

        assert_eq!(displays[2].id, "pipewire-103");
        assert_eq!(displays[2].origin_x, 2560.0);
        assert_eq!(displays[2].origin_y, 120.0);
        assert_eq!(displays[2].width_pt, 1920.0);
        assert_eq!(displays[2].height_pt, 1200.0);
        assert_eq!(displays[2].pixel_width, 1920);
        assert_eq!(displays[2].pixel_height, 1200);
        assert!(!displays[2].is_primary);

        // Empty active stream list fails cleanly rather than returning bogus 0x0 monitors.
        driver
            .activate_session_with_streams(None, Vec::new(), true)
            .expect("activate empty");
        assert!(matches!(
            driver.list_displays(),
            Err(CaptureError::Unsupported(_))
        ));

        if let Some(dir) = token_path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}
