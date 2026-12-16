//! The PraisonAI desktop shell.
//!
//! Deliberately thin. Every decision worth testing lives in the pure modules of
//! `praisonai_desktop_core`, which have no I/O and no Tauri dependency; this file
//! only supplies the real filesystem and the window.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::{Path, PathBuf};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use praisonai_desktop_core::adopt::{Decision, Observed};
use tauri_plugin_window_state::{AppHandleExt, StateFlags};
use praisonai_desktop_core::platform::Platform;
use praisonai_desktop_core::lockfile::{parse, LockState};
use praisonai_desktop_core::reclaim::{
    adopt_engine_token, kill_pid, lock_path, no_console, observe, probe_authenticated, reclaim,
    remove_engine_token, write_engine_token,
};
use praisonai_desktop_core::computer::ipc::generate_token;
use praisonai_desktop_core::computer::overlay::{
    self, ConfirmPillRequest, OverlayState, OverlayStatus, CANVAS_LABEL, CONFIRM_LABEL, HUD_LABEL,
};
use praisonai_desktop_core::engine_paths::{
    app_bundle, data_dir, python_candidates, resolve_engine, RealFs as PathFs,
};
use praisonai_desktop_core::supervisor::{self, Engine, StartError};
use praisonai_desktop_core::venv_resolve::{spawn_env, venv_root_for_python, RealFs};
use serde::Serialize;
use tauri::{Emitter, Manager};

#[derive(Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum EngineStatus {
    /// Confirmed listening. The webview streams from this port directly.
    Ready {
        port: u16,
        python: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        token: Option<String>,
    },
    /// Distinguishable failures, each with the child's own output attached --
    /// a bare exit code is the least useful thing to show a user.
    Failed { reason: String, detail: String, tail: String },
}

struct AppState {
    /// The child is *held*, not forgotten. `std::mem::forget` left one orphaned
    /// Python per launch: quitting the app dropped every handle to it without
    /// ever waiting on it, so `pgrep python` grew by one each time.
    engine: Mutex<Option<Engine>>,
    /// Per-session 256-bit Bearer token passed to the Python engine via env
    /// (`PRAISONAI_ENGINE_TOKEN`) and exposed only to the trusted `main` webview.
    /// Guarded by a Mutex so adopting an existing engine updates the active token.
    engine_token: Mutex<String>,
    /// Tracks dynamically spawned computer overlay windows and ConfirmPill state.
    overlay: OverlayState,
}

/// The checkout this binary was built in -- development fallback only, and
/// only when it still exists. `resolve_engine` consults it last.
fn checkout_root() -> Option<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3)?.to_path_buf();
    root.is_dir().then_some(root)
}

/// Say what happened to the previous run's engine. Silence here is how an
/// orphan goes unnoticed for weeks.
fn log_decision(d: &Decision) {
    eprintln!("[praisonai] previous engine: {d:?}");
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Pick the interpreter, and prove it owns its own site-packages before using it.
fn resolve_python(user_data: Option<&Path>) -> Result<PathBuf, String> {
    let candidates =
        python_candidates(env_path("PRAISONAI_PYTHON").as_deref(), user_data,
                          checkout_root().as_deref(), Platform::current());
    let mut tried = Vec::new();
    for candidate in candidates {
        if !candidate.is_file() {
            tried.push(candidate.display().to_string());
            continue;
        }
        // Keep looking. Returning on the first bad candidate let a
        // half-built user-space venv permanently mask a working checkout one.
        match venv_root_for_python(&candidate, &RealFs, Platform::current()) {
            Ok(layout) if layout.site_packages.starts_with(&layout.root) => return Ok(candidate),
            Ok(layout) => tried.push(format!(
                "{} (site-packages outside its venv: {})",
                candidate.display(),
                layout.site_packages.display()
            )),
            Err(e) => tried.push(format!("{} ({:?})", candidate.display(), e)),
        }
    }
    Err(format!("no usable Python found. Tried: {}", tried.join("; ")))
}

/// Bring an existing venv up to the current `ENGINE_PACKAGES` if it drifted.
///
/// The venv is built once, on first run, and then left alone -- so a fix
/// shipped in `praisonaiagents` after that never reaches the user, and raising
/// the pin in `ENGINE_PACKAGES` changes only what *new* installs get. This
/// compares a stamp written beside the venv against the current requirement
/// and, when they differ, re-runs the single install step (uv is near-instant
/// when nothing changed) and rewrites the stamp.
///
/// Returns whether an install was attempted, so the caller can label the tray.
/// Best effort throughout: a failure here must not block starting the engine,
/// because a stale-but-working engine is better than no engine, and the UI
/// reports the truth of what version is actually running.
///
/// `python` is the interpreter startup resolved. Reconciliation only touches
/// the venv that interpreter belongs to: `python_candidates` may resolve a
/// `PRAISONAI_PYTHON` override or a checkout venv ahead of `data/venv`, and
/// installing into `data/venv` in that case would modify an environment the
/// engine is not running from -- or fail every launch against a `data/venv`
/// that was never provisioned. The stamp lives beside that same venv, so a
/// non-`data/venv` interpreter is left untouched: its owner manages its
/// packages.
/// Returns whether packages were actually installed. A `true` means the venv's
/// code changed underneath any engine still running from it, so the caller must
/// not adopt that stale process: it is still executing the old package code and
/// only a restart picks up the new one.
fn reconcile_engine_packages(data: &Path, python: &Path, app: &tauri::AppHandle) -> bool {
    use praisonai_desktop_core::provision::{
        deps_step, locate_uv, needs_reprovision, stamp_contents, stamp_path, uv_candidates,
        venv_python, Uv, ENGINE_PACKAGES,
    };
    // Only reconcile the venv we own and provisioned. If startup picked some
    // other interpreter, its packages are not ours to rewrite.
    if python != venv_python(data, Platform::current()) {
        return false;
    }
    let stamp = std::fs::read_to_string(stamp_path(data)).ok();
    if !needs_reprovision(stamp.as_deref(), ENGINE_PACKAGES) {
        return false;
    }
    let Some(home) = home_dir() else { return false };
    let platform = Platform::current();
    let uv = match locate_uv(&uv_candidates(&home, data, platform), |p| p.is_file()) {
        Uv::Found(p) => p,
        // No uv means no first-run provision has completed; there is nothing to
        // reconcile, and fetching one here would turn a normal launch into a
        // download.
        Uv::Fetch => return false,
    };
    let step = deps_step(&uv, data, ENGINE_PACKAGES, platform);
    let mut command = std::process::Command::new(&step.program);
    no_console(&mut command);
    // "updating…" is shown only around the install that is actually running,
    // and "starting…" restored before returning -- so no path out of here
    // leaves the tray claiming an update that has finished or never ran.
    praisonai_desktop_core::tray::set_engine_label(app, "Engine: updating\u{2026}");
    let installed = match command.args(&step.args).output() {
        Ok(out) if out.status.success() => {
            // Only stamp on success: a failed install must be retried next
            // launch, not silently recorded as done.
            let _ = std::fs::write(stamp_path(data), stamp_contents(ENGINE_PACKAGES));
            true
        }
        Ok(out) => {
            eprintln!(
                "[praisonai] package update failed, starting with what is installed: {}",
                String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("")
            );
            false
        }
        Err(e) => {
            eprintln!("[praisonai] could not run package update: {e}");
            false
        }
    };
    praisonai_desktop_core::tray::set_engine_label(app, "Engine: starting\u{2026}");
    installed
}

/// Build the engine's Python environment, reporting each step as it starts.
///
/// Emits `provision` events rather than returning a lump at the end: the whole
/// run takes minutes on a cold machine, and a window that says nothing for
/// three minutes is indistinguishable from one that has hung.
/// The user's home directory, under whichever variable this platform uses.
///
/// `HOME` is normally unset on Windows -- it is `USERPROFILE` -- so a lookup
/// that only knows the one name failed at the first step: no home, no data
/// directory, no engine, and the orphan-reclaim path never ran at all.
fn home_dir() -> Option<PathBuf> {
    let platform = Platform::current();
    // Empty is unset. The engine treats it that way (`if override:`), and for
    // XDG the spec requires it -- so without this filter the two sides pick
    // different directories from the same environment: `XDG_DATA_HOME=""`
    // makes Rust join onto an empty path and produce the *relative* path
    // "PraisonAI", so the shell looks for the lockfile in the working
    // directory while the engine writes it under the home directory. The
    // shell then decides "no lock, spawn" on every single launch.
    non_empty(platform.home_var()).or_else(|| non_empty("HOME"))
}

/// An environment variable as a path, treating empty exactly like unset.
fn non_empty(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// %APPDATA% on Windows, $XDG_DATA_HOME on Linux, neither on macOS.
fn app_data_root() -> Option<PathBuf> {
    match Platform::current() {
        Platform::Windows => non_empty("APPDATA"),
        Platform::Linux => non_empty("XDG_DATA_HOME"),
        Platform::Mac => None,
    }
}

fn user_data_dir() -> Option<PathBuf> {
    data_dir(
        env_path("PRAISONAI_DESKTOP_HOME").as_deref(),
        home_dir().as_deref(),
        Platform::current(),
        app_data_root().as_deref(),
    )
}

#[tauri::command]
async fn provision_engine(app: tauri::AppHandle) -> Result<String, String> {
    use praisonai_desktop_core::provision::{
        locate_uv, plan, uv_candidates, uv_installer, venv_python, Uv, ENGINE_PACKAGES,
    };

    let platform = Platform::current();
    let home = home_dir().ok_or_else(|| "no home directory".to_string())?;
    let data = user_data_dir().ok_or_else(|| "no data directory".to_string())?;
    std::fs::create_dir_all(&data).map_err(|e| format!("cannot create {}: {e}", data.display()))?;

    let say = |id: &str, label: &str, state: &str, detail: &str| {
        let _ = app.emit("provision", serde_json::json!({
            "id": id, "label": label, "state": state, "detail": detail,
        }));
    };

    let uv = match locate_uv(&uv_candidates(&home, &data, platform), |p| p.is_file()) {
        Uv::Found(p) => p,
        Uv::Fetch => {
            // The official installer, run with an explicit target so it cannot
            // land somewhere outside the directory we control.
            say("uv", "Fetching the installer", "running", "");
            let installer = uv_installer(platform, &data.join(platform.venv_bin_rel()));
            let mut command = std::process::Command::new(&installer.program);
            command.args(&installer.args);
            for (key, value) in &installer.env {
                command.env(key, value);
            }
            no_console(&mut command);
            command
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped());

            let out = if let Some(url) = &installer.script_on_stdin {
                // Downloaded separately and piped in, so "could not reach
                // astral.sh" is distinguishable from "the installer failed".
                // `curl` by name, not /usr/bin/curl: it lives in /bin on some
                // distributions and is absent from minimal images entirely.
                let mut fetch = std::process::Command::new("curl");
                fetch.args(["-fsSL", url]);
                no_console(&mut fetch);
                let script = fetch
                    .output()
                    .map_err(|e| format!("could not reach astral.sh: {e}"))?;
                if !script.status.success() {
                    return Err("could not download the installer".into());
                }
                let mut child = command
                    .stdin(std::process::Stdio::piped())
                    .spawn()
                    .map_err(|e| format!("could not run the installer: {e}"))?;
                use std::io::Write;
                child.stdin.take().unwrap().write_all(&script.stdout)
                    .map_err(|e| format!("installer refused input: {e}"))?;
                child.wait_with_output().map_err(|e| e.to_string())?
            } else {
                command.output().map_err(|e| format!("could not run the installer: {e}"))?
            };
            if !out.status.success() {
                return Err(format!("installer failed: {}",
                    String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("")));
            }
            say("uv", "Fetching the installer", "done", "");
            let installed = data.join(platform.venv_bin_rel()).join(platform.uv_exe());
            // An exit code is not evidence. `powershell -Command "irm … | iex"`
            // can exit 0 having installed nothing -- a non-terminating error
            // does not set the exit status -- and the user then meets a
            // confusing failure at "Installing Python" rather than being told
            // the uv install is what went wrong.
            if !installed.is_file() {
                return Err(format!(
                    "the uv installer reported success but left nothing at {}",
                    installed.display()));
            }
            installed
        }
    };

    for step in plan(&uv, &data, ENGINE_PACKAGES, platform) {
        say(step.id, step.label, "running", "");
        let mut step_command = std::process::Command::new(&step.program);
        no_console(&mut step_command);
        let out = step_command
            .args(&step.args)
            .output()
            .map_err(|e| format!("{}: {e}", step.label))?;
        if !out.status.success() {
            // The last stderr line is what a user can act on; the rest is noise.
            let why = String::from_utf8_lossy(&out.stderr)
                .lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").to_string();
            say(step.id, step.label, "failed", &why);
            return Err(format!("{} failed. {why}", step.label));
        }
        say(step.id, step.label, "done", "");
    }

    let py = venv_python(&data, platform);
    if !py.is_file() {
        return Err(format!("finished, but {} is not there", py.display()));
    }
    // Record what was installed, so a later launch can tell whether the venv is
    // still current or predates a raised requirement and needs re-applying.
    // Best effort: a venv that provisioned correctly must not be reported as a
    // failure because a note beside it could not be written.
    let _ = std::fs::write(
        praisonai_desktop_core::provision::stamp_path(&data),
        praisonai_desktop_core::provision::stamp_contents(ENGINE_PACKAGES),
    );
    Ok(py.display().to_string())
}

/// Return the per-session engine Bearer token to the trusted `main` webview only.
#[tauri::command]
fn engine_auth_token(
    window: tauri::WebviewWindow,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    if window.label() != "main" {
        return Err("engine_auth_token is restricted to the main window".into());
    }
    Ok(state.engine_token.lock().unwrap().clone())
}

/// Dynamically open the two-window computer-use overlay split (`computer-canvas` + `computer-hud`).
#[tauri::command]
fn computer_overlay_open(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<OverlayStatus, String> {
    if window.label() != "main" {
        return Err("computer_overlay_open is restricted to the main window".into());
    }
    overlay::open_overlay(&app, &state.overlay)
}

/// Close all computer-use overlay windows and clear atomic state flags.
#[tauri::command]
fn computer_overlay_close(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<OverlayStatus, String> {
    if !matches!(window.label(), "main" | HUD_LABEL | CONFIRM_LABEL) {
        return Err("computer_overlay_close is not permitted from this window".into());
    }
    overlay::close_overlay(&app, &state.overlay)
}

/// Report current overlay window and ConfirmPill status.
#[tauri::command]
fn computer_overlay_status(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> OverlayStatus {
    overlay::status(&app, &state.overlay)
}

/// Show or reposition the target-anchored `ConfirmPill` (`computer-confirm`).
#[tauri::command]
fn computer_confirm_show(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    request: ConfirmPillRequest,
) -> Result<OverlayStatus, String> {
    if window.label() != "main" {
        return Err("computer_confirm_show is restricted to the main window".into());
    }
    overlay::show_confirm(&app, &state.overlay, request)
}

/// Stop the shell-held engine and any adopted lockfile process, then spawn fresh.
#[tauri::command]
fn restart_engine(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> EngineStatus {
    if let Some(mut engine) = state.engine.lock().unwrap().take() {
        engine.shutdown();
    }
    if let Some(dir) = user_data_dir() {
        let lock = lock_path(&dir);
        let contents = std::fs::read_to_string(&lock).ok();
        if let LockState::Present(parsed) = parse(contents.as_deref()) {
            kill_pid(parsed.pid);
        }
        let _ = std::fs::remove_file(lock);
        remove_engine_token(&dir);
    }
    *state.engine_token.lock().unwrap() = generate_token();
    engine_status(window, app, state)
}

#[tauri::command]
fn engine_status(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> EngineStatus {
    let is_main = window.label() == "main";
    if let Some(engine) = state.engine.lock().unwrap().as_ref() {
        let token = is_main.then(|| state.engine_token.lock().unwrap().clone());
        return EngineStatus::Ready {
            port: engine.port,
            python: "already running".into(),
            token,
        };
    }

    // Not `app.path().app_data_dir()` -- that is the bundle identifier's
    // directory, which is not where the engine writes.
    let user_data = user_data_dir();
    let resource_dir = app.path().resource_dir().ok();

    praisonai_desktop_core::tray::set_engine_label(&app, "Engine: starting\u{2026}");
    let python = match resolve_python(user_data.as_deref()) {
        Ok(p) => p,
        Err(e) => {
            praisonai_desktop_core::tray::set_engine_label(&app, "Engine: no Python found");
            return EngineStatus::Failed {
                reason: "No usable Python".into(),
                detail: e,
                tail: String::new(),
            }
        }
    };
    // The engine exposes this beside its own package version in /health. Read
    // from Tauri package metadata, which the release workflow derives from the
    // tag, rather than from Cargo.toml's development-only package version.
    let shell_version = app.package_info().version.to_string();
    // A resolved Python means a venv exists. Before starting the engine from
    // it, bring it up to the current package requirement if it drifted -- the
    // venv is provisioned once and otherwise never revisited, so a library fix
    // shipped after first run would never reach this user. On failure the
    // engine still starts, reporting whatever version is actually installed.
    // `reconcile_engine_packages` shows "updating…" itself only while an
    // install actually runs, and always restores "starting…" on return -- so a
    // no-drift launch, a non-owned interpreter, or a subsequent `resolve_engine`
    // failure never strands the tray on "updating…" reporting an update that is
    // not running. It returns whether it actually installed: a fresh install
    // means any engine still running from this venv is executing the old code,
    // so that process must be reaped and restarted rather than adopted.
    let reinstalled = match user_data.as_deref() {
        Some(dir) => reconcile_engine_packages(dir, &python, &app),
        None => false,
    };
    // Reap or adopt whatever the last run left. Neither `Drop` nor the reap on
    // exit runs when the shell is killed by a signal, and that was observed:
    // `kill -TERM` on the app left the Python child alive with a lockfile still
    // claiming it, and the next launch started a second engine beside it.
    //
    // When packages were just reinstalled, adoption is suppressed: the survivor
    // imported the old code at its own start and cannot see the new files, so
    // it is killed and its lock cleared, and the fresh `start` below launches
    // one that loads what was installed. Nothing is adopted stale.
    if let Some(dir) = user_data.as_deref() {
        let venv = venv_root_for_python(&python, &RealFs, Platform::current())
            .map(|l| l.root.display().to_string())
            .unwrap_or_default();
        // A fresh install forces the survivor to be treated as unhealthy: the
        // probe closure returns `false`, so a matching engine is killed and its
        // lock cleared (`KillAndRespawn`) rather than adopted, and the PID-reuse
        // guard in `reclaim` still protects an unrelated process on the same
        // PID. Otherwise probe for real and adopt a healthy survivor.
        let decision = reclaim(
            dir,
            &python.display().to_string(),
            &venv,
            |port| !reinstalled && supervisor::probe_health(port, &shell_version),
            kill_pid,
        );
        match decision {
            Decision::Adopt { port } => {
                let expected_proc = std::fs::read_to_string(lock_path(dir))
                    .ok()
                    .and_then(|c| match parse(Some(&c)) {
                        LockState::Present(l) => Some((l.pid, l.start_time)),
                        _ => None,
                    });
                if let Some(adopted_token) =
                    adopt_engine_token(dir, port, probe_authenticated, |pid| {
                        kill_pid(pid);
                        if let Some((expected_pid, start_time)) = expected_proc {
                            if expected_pid == pid {
                                for _ in 0..20 {
                                    if !matches!(
                                        observe(pid),
                                        Observed::Running { start_time: s } if s == start_time
                                    ) {
                                        break;
                                    }
                                    std::thread::sleep(Duration::from_millis(50));
                                }
                            }
                        }
                    })
                {
                    log_decision(&Decision::Adopt { port });
                    *state.engine_token.lock().unwrap() = adopted_token.clone();
                    praisonai_desktop_core::tray::set_engine_label(
                        &app,
                        &format!("Engine: adopted on :{port}"),
                    );
                    *state.engine.lock().unwrap() = None;
                    return EngineStatus::Ready {
                        port,
                        python: python.display().to_string(),
                        token: is_main.then_some(adopted_token),
                    };
                }
                // Missing or rejected `engine.token`: the unadoptable engine was
                // killed and stale lock/token cleared. Rotate token and fall
                // through to spawn a fresh authenticated engine.
                eprintln!(
                    "[praisonai] previous engine on :{port} failed authenticated adoption; respawning"
                );
                *state.engine_token.lock().unwrap() = generate_token();
            }
            other => log_decision(&other),
        }
    }

    let layout = match resolve_engine(
        env_path("PRAISONAI_ENGINE").as_deref(),
        resource_dir.as_deref(),
        checkout_root().as_deref(),
        &PathFs,
    ) {
        Ok(l) => l,
        Err(e) => {
            return EngineStatus::Failed {
                reason: "Engine not found".into(),
                detail: e,
                tail: String::new(),
            }
        }
    };

    // The engine writes the login item, and can only do so against a real
    // bundle -- so tell it whether there is one instead of letting it guess.
    match std::env::current_exe().ok().as_deref().and_then(app_bundle) {
        Some(b) => std::env::set_var("PRAISONAI_APP_BUNDLE", b),
        None => std::env::remove_var("PRAISONAI_APP_BUNDLE"),
    }
    // Resolve the environment the engine actually spawns with, rather than
    // inheriting the shell's. An exported PYTHONHOME or PYTHONPATH would
    // otherwise redirect the engine's stdlib or site-packages away from the
    // venv the resolver just proved. Collect *after* setting
    // PRAISONAI_APP_BUNDLE above so it survives the `env_clear` in `start`.
    //
    // `vars_os`, not `vars`: `vars` panics on any non-Unicode key or value,
    // and with `panic = "abort"` in release that would take the whole app down
    // before the engine ever started -- a single stray byte in the inherited
    // environment (a locale-encoded value, a foreign tool's export) would abort
    // startup. `spawn_env` only handles `String` anyway, so drop undecodable
    // entries rather than aborting; a variable Python could not have received
    // as UTF-8 is no loss.
    let inherited: std::collections::BTreeMap<String, String> = std::env::vars_os()
        .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
        .collect();
    let mut spawn = venv_root_for_python(&python, &RealFs, Platform::current())
        .map(|layout| spawn_env(&layout, &inherited, Platform::current()))
        .unwrap_or(inherited);
    // Persist the per-session 256-bit Bearer token (0600) beside `engine.lock`
    // and inject it via child process environment (never CLI args, visible via `ps`).
    let active_token = state.engine_token.lock().unwrap().clone();
    if let Some(dir) = user_data.as_deref() {
        if let Err(err) = write_engine_token(dir, &active_token) {
            eprintln!("[praisonai] could not write engine.token: {err}");
        }
    }
    spawn.insert("PRAISONAI_ENGINE_TOKEN".into(), active_token.clone());
    match supervisor::start(
        &python.display().to_string(),
        &layout.script.display().to_string(),
        Duration::from_secs(30),
        &shell_version,
        &spawn,
    ) {
        Ok(engine) => {
            let port = engine.port;
            *state.engine.lock().unwrap() = Some(engine);
            // The menubar read "Engine: starting..." forever: this function
            // existed and had no callers.
            praisonai_desktop_core::tray::set_engine_label(
                &app, &format!("Engine: ready on :{port}"));
            EngineStatus::Ready {
                port,
                python: python.display().to_string(),
                token: is_main.then_some(active_token),
            }
        }
        Err(e) => {
            if let Some(dir) = user_data.as_deref() {
                remove_engine_token(dir);
            }
            let (reason, detail, tail) = match e {
                StartError::Spawn(m) => ("Could not start Python".into(), m, String::new()),
                StartError::ExitedEarly { status, tail } => {
                    ("Engine exited before it was ready".into(), status, tail)
                }
                StartError::Crashed { reason, tail } => ("Engine crashed".into(), reason, tail),
                StartError::Announce(a) => ("Bad port announcement".into(), format!("{a:?}"), String::new()),
                StartError::Timeout { tail } => {
                    ("Engine did not report ready in time".into(), "30s".into(), tail)
                }
            };
            praisonai_desktop_core::tray::set_engine_label(
                &app, &format!("Engine: {reason}"));
            EngineStatus::Failed { reason, detail, tail }
        }
    }
}

/// Debounce flag for geometry saves; see the window event handler.
static SAVE_PENDING: AtomicBool = AtomicBool::new(false);

/// Leave a line on disk saying this launch happened, before anything can exit.
///
/// The Windows first-run report was a launch that left "no window, no folder,
/// no logs" -- and with the single-instance guard exiting a secondary with
/// code 0, there was no way after the fact to tell a shell that died from one
/// that simply handed off to the primary and quit. This writes that fact
/// somewhere that exists whether or not `%APPDATA%\PraisonAI` does. Best
/// effort: a shell must never fail to start because it could not write a log.
fn breadcrumb(primary: bool) {
    use praisonai_desktop_core::startup_log::{line, log_path};
    use std::io::Write;
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let entry = line(secs, Platform::current(), primary, std::process::id());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path(&std::env::temp_dir()))
    {
        let _ = f.write_all(entry.as_bytes());
    }
}

/// Create the user data directory on the primary launch, before any window.
///
/// The first-run report was a clean machine where the window opened, the setup
/// screen appeared, and yet `%APPDATA%\PraisonAI` never came into existence:
/// the only code that made the directory was `provision_engine`, which runs
/// only after the user clicks "Get started". So a fresh install that a user
/// merely opened -- or a machine whose data folder was deleted to repair a
/// corrupt state -- left no Roaming directory at all, indistinguishable to a
/// clean-start check from a shell that never started. Making it here, on the
/// primary path (a secondary never reaches `setup()`), means the directory
/// exists the moment the app is running, whether or not provisioning has begun.
/// Best effort: a shell must never fail to start because it could not create
/// its data directory -- `engine_status` and `provision_engine` still create
/// it later if this could not.
fn ensure_data_dir() {
    if let Some(dir) = user_data_dir() {
        if let Err(e) = std::fs::create_dir_all(&dir) {
            eprintln!("[praisonai] could not create {}: {e}", dir.display());
        }
    }
}

fn main() {
    // Before the single-instance guard can quit this process: a launch that
    // hands off to the primary and exits 0 must still leave a trace, or it is
    // indistinguishable from one that crashed on the way up. Every launch
    // records itself as `secondary` here -- honest, because this process does
    // not yet know it is the first, and the pid is its own. The true primary
    // upgrades its own line from `setup()` below, which the single-instance
    // plugin runs only in the first instance. That keeps each line's pid and
    // role telling the truth about the *same* process: a secondary that exits 0
    // leaves `secondary pid=<its own>`, and the primary leaves `primary
    // pid=<its own>`. Writing `primary` here and `secondary` in the guard
    // callback (which runs in the primary, not the secondary) reversed both.
    breadcrumb(false);
    // First, before anything can open an X connection. GTK will not do this
    // for us and the failure without it is a silent exit(1) with no message.
    praisonai_desktop_core::x11_threads::init();
    tauri::Builder::default()
        // Must be registered first: the guard has to run before anything else
        // touches the lockfile or the engine.
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            // Runs in the *primary* when a secondary launches. The secondary has
            // already recorded its own `secondary` line and is exiting 0; the
            // primary already recorded its own `primary` line in `setup()`. Do
            // not write here: this process is the primary, and its pid is not
            // the secondary's, so any line written here would mislabel one of
            // them.
            //
            // A second launch raises the window that already exists rather than
            // starting a rival shell.
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.show();
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
        }))
        .plugin(
            tauri_plugin_window_state::Builder::default()
                .with_denylist(&[CANVAS_LABEL, HUD_LABEL, CONFIRM_LABEL])
                .build(),
        )
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            // Only the first instance reaches `setup()`; a secondary is told to
            // exit by the guard before it gets here. So this is where the
            // primary honestly upgrades its own breadcrumb, with its own pid.
            breadcrumb(true);
            // And where the primary makes its data directory exist, so a clean
            // machine that is merely opened -- not yet provisioned -- has the
            // Roaming folder it was reported to be missing.
            ensure_data_dir();
            app.manage(AppState {
                engine: Mutex::new(None),
                engine_token: Mutex::new(generate_token()),
                overlay: OverlayState::default(),
            });
            // Deliberately not `?`. On Linux the tray goes through
            // libappindicator, which is dlopen'd at first use and *panics* if
            // neither the ayatana nor the classic library is present -- and
            // with panic=abort that is not catchable. A missing tray would
            // take the whole app down before a window ever existed: the
            // package would install cleanly and then do nothing when clicked.
            // The same applies to a Wayland compositor with no tray protocol.
            // An app with no tray icon is a small loss; an app that will not
            // open is a total one.
            if let Err(e) = praisonai_desktop_core::tray::build(app.handle()) {
                eprintln!("tray unavailable, continuing without it: {e}");
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() == CONFIRM_LABEL
                && matches!(event, tauri::WindowEvent::Destroyed | tauri::WindowEvent::CloseRequested { .. })
            {
                if let Some(state) = window.app_handle().try_state::<AppState>() {
                    state.overlay.set_confirm_pill_active(false);
                }
                return;
            }
            if window.label() != "main" {
                return;
            }
            // With a menubar item present, closing the window means "put it
            // away", not "quit" -- tearing down an engine that takes seconds to
            // start because someone hit the red button is the wrong trade.
            // Persist geometry as it changes, not only at exit. Saving on
            // close and exit alone means a crash or a signal kill loses
            // whatever size the user chose -- and neither handler runs on
            // SIGTERM, which is how this went unverified in the first place.
            if matches!(event, tauri::WindowEvent::Moved(_) | tauri::WindowEvent::Resized(_)) {
                let app = window.app_handle().clone();
                // Coalesced: a drag emits these continuously, and each save is
                // a file write.
                if !SAVE_PENDING.swap(true, Ordering::SeqCst) {
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(400));
                        SAVE_PENDING.store(false, Ordering::SeqCst);
                        let _ = app.save_window_state(StateFlags::all());
                    });
                }
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                // Save before hiding. The plugin persists on a real close, and
                // this window never has one -- so without this the geometry a
                // user chose is only ever written if the process happens to
                // exit cleanly, which a signal kill does not.
                let _ = window.app_handle().save_window_state(StateFlags::all());
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .invoke_handler(tauri::generate_handler![
            engine_status,
            engine_auth_token,
            restart_engine,
            provision_engine,
            computer_overlay_open,
            computer_overlay_close,
            computer_overlay_status,
            computer_confirm_show,
        ])
        .build(tauri::generate_context!())
        .expect("error while building the PraisonAI desktop shell")
        .run(|app, event| {
            // macOS reports a Dock-icon reopen through this native event, not
            // the single-instance callback. The close handler hides `main`,
            // so restore it when the user reopens the app without a visible
            // window.
            #[cfg(target_os = "macos")]
            if let tauri::RunEvent::Reopen {
                has_visible_windows,
                ..
            } = &event
            {
                if !*has_visible_windows {
                    if let Some(window) = app.get_webview_window("main") {
                        if let Err(error) = window.show() {
                            eprintln!("[praisonai] failed to show main window on reopen: {error}");
                        }
                        if let Err(error) = window.unminimize() {
                            eprintln!(
                                "[praisonai] failed to unminimize main window on reopen: {error}"
                            );
                        }
                        if let Err(error) = window.set_focus() {
                            eprintln!("[praisonai] failed to focus main window on reopen: {error}");
                        }
                    }
                }
            }

            // Dropping managed state on exit is not guaranteed, so reap here
            // explicitly. Verified by `pgrep -f server.py` after quit.
            if matches!(event, tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit) {
                let _ = app.save_window_state(StateFlags::all());
                if let Some(state) = app.try_state::<AppState>() {
                    let _ = overlay::close_overlay(app, &state.overlay);
                    if let Some(mut engine) = state.engine.lock().unwrap().take() {
                        engine.shutdown();
                        if let Some(dir) = user_data_dir() {
                            remove_engine_token(&dir);
                        }
                    }
                }
            }
        });
}
