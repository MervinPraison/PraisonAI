//! Building the engine's Python environment on a machine that has none.
//!
//! A notarized `.app` cannot write inside itself, and it cannot assume a
//! checkout exists -- so on a clean machine the shell finds its bundled engine
//! and then finds no interpreter to run it with. Until now that produced
//! "No usable Python", which is true and useless.
//!
//! The plan here mirrors what the reference apps do: locate or fetch `uv`,
//! have it install a managed CPython, create a venv in the user's data
//! directory, and install the engine's dependencies into it. Everything that
//! decides *what* to run is pure and tested; the process spawning lives in
//! `main.rs` where the real filesystem is.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::platform::Platform;

/// One step, as the user sees it. The copy is deliberately about outcomes
/// rather than commands: "Installing Python" means something to someone who
/// does not know what a venv is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub id: &'static str,
    pub label: &'static str,
    pub program: String,
    pub args: Vec<String>,
}

/// Where `uv` will be found or put.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Uv {
    /// Already on this machine; use it as-is.
    Found(PathBuf),
    /// Not present. Fetch the official installer into the app's data directory.
    Fetch,
}

/// Prefer an installed `uv` over downloading one. `candidates` is the PATH-like
/// list to check, in order.
pub fn locate_uv(candidates: &[PathBuf], exists: impl Fn(&Path) -> bool) -> Uv {
    for c in candidates {
        if exists(c) {
            return Uv::Found(c.clone());
        }
    }
    Uv::Fetch
}

/// The standard places `uv` lands, in the order they should be tried.
pub fn uv_candidates(home: &Path, data_dir: &Path, platform: Platform) -> Vec<PathBuf> {
    uv_candidates_with_path(home, data_dir, platform, None)
}

/// Same as [`uv_candidates`], plus every directory on `PATH`.
///
/// Upgrade reconcile used to skip PATH, so a `uv` the user installed with
/// pip/winget was invisible after the desktop app launched from a Start Menu
/// shortcut. That made `reconcile_engine_packages` return early and left the
/// engine venv on the previous release's wheels.
pub fn uv_candidates_with_path(
    home: &Path,
    data_dir: &Path,
    platform: Platform,
    path_var: Option<&std::ffi::OsStr>,
) -> Vec<PathBuf> {
    let exe = platform.uv_exe();
    let bin = platform.venv_bin_rel();
    let mut out = vec![
        data_dir.join(bin).join(exe),     // ours, from a previous provision
        home.join(".local/bin").join(exe), // the official installer's default
    ];
    match platform {
        Platform::Windows => {
            // Where uv's own installer and winget put it. The Homebrew paths
            // below do not exist on Windows and only slow the search down.
            out.push(home.join("AppData/Local/uv/bin").join(exe));
            out.push(home.join("AppData/Roaming/uv/bin").join(exe));
        }
        Platform::Mac => {
            out.push(PathBuf::from("/opt/homebrew/bin/uv"));
            out.push(PathBuf::from("/usr/local/bin/uv"));
        }
        Platform::Linux => {
            out.push(PathBuf::from("/usr/local/bin/uv"));
            out.push(PathBuf::from("/usr/bin/uv"));
        }
    }
    if let Some(path_var) = path_var {
        for dir in std::env::split_paths(path_var) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            out.push(dir.join(exe));
        }
    }
    out
}

/// How to fetch `uv` when it is not already installed, per platform.
///
/// Astral publish two installers -- a shell script and a PowerShell script --
/// and there is no `/bin/sh` on Windows to run the first one with. The command
/// is returned as data rather than run here so the choice can be tested.
///
/// The PowerShell flags are deliberate. `-ExecutionPolicy RemoteSigned` rather
/// than `Bypass`, and no `-WindowStyle Hidden`: that pair is a known malware
/// detection signature and gets installers flagged. The console is suppressed
/// with a creation flag instead, which is not a behavioural signal.
pub fn uv_installer(platform: Platform, install_dir: &Path) -> UvInstaller {
    match platform {
        Platform::Windows => UvInstaller {
            program: "powershell.exe".into(),
            args: vec![
                "-NoLogo".into(),
                "-NoProfile".into(),
                "-NonInteractive".into(),
                "-ExecutionPolicy".into(),
                "RemoteSigned".into(),
                "-Command".into(),
                "irm https://astral.sh/uv/install.ps1 | iex".into(),
            ],
            env: uv_installer_env(install_dir),
            script_on_stdin: None,
        },
        _ => UvInstaller {
            program: "sh".into(),
            args: vec!["-s".into()],
            env: uv_installer_env(install_dir),
            // Downloaded separately and piped in, so the download failing is
            // distinguishable from the install failing.
            script_on_stdin: Some("https://astral.sh/uv/install.sh".into()),
        },
    }
}

fn uv_installer_env(install_dir: &Path) -> Vec<(String, String)> {
    vec![
        ("UV_INSTALL_DIR".into(), install_dir.display().to_string()),
        ("UV_UNMANAGED_INSTALL".into(), install_dir.display().to_string()),
        // Otherwise the installer edits the user's shell profiles, which is
        // not something an app should do to get its own dependency.
        ("UV_NO_MODIFY_PATH".into(), "1".into()),
        // Honour OS trust stores behind corporate TLS proxies.
        ("UV_NATIVE_TLS".into(), "true".into()),
    ]
}

/// Persistent uv download cache inside the user's data directory so an
/// interrupted setup resumes from cached wheels rather than redownloading.
pub fn uv_cache_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("uv-cache")
}

/// Environment variables passed to EVERY `uv` invocation.
///
/// - `UV_NATIVE_TLS=true`: trusts the OS certificate store (corporate proxies).
/// - `UV_CACHE_DIR=<data_dir>/uv-cache`: keeps partial downloads resumable.
pub fn uv_env(data_dir: &Path) -> Vec<(String, String)> {
    vec![
        ("UV_NATIVE_TLS".into(), "true".into()),
        ("UV_CACHE_DIR".into(), uv_cache_dir(data_dir).display().to_string()),
    ]
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvInstaller {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    /// A URL to download and feed to the program on stdin, if it needs one.
    pub script_on_stdin: Option<String>,
}

/// Python version to provision.
///
/// Pinned rather than "latest": 3.13.8 shipped a torch import bug that the
/// reference installers work around by pinning too, and a first run is the
/// worst moment to discover a bad interpreter.
pub const PYTHON_VERSION: &str = "3.12";

/// The venv the engine will run from. Inside the user's data directory,
/// because a signed bundle is read-only and a checkout may not exist.
pub fn venv_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("venv")
}

/// The interpreter that venv will contain, once built.
pub fn venv_python(data_dir: &Path, platform: Platform) -> PathBuf {
    venv_dir(data_dir).join(platform.venv_python_rel())
}

/// The whole plan, in order. `uv` is the resolved binary path.
pub fn plan(uv: &Path, data_dir: &Path, packages: &[&str], platform: Platform) -> Vec<Step> {
    plan_with_clear(uv, data_dir, packages, platform, false)
}

/// The whole plan, optionally passing `--clear` to `uv venv` when the
/// `.praisonai-packages` stamp is missing or corrupt.
pub fn plan_with_clear(
    uv: &Path,
    data_dir: &Path,
    packages: &[&str],
    platform: Platform,
    clear_venv: bool,
) -> Vec<Step> {
    let venv = venv_dir(data_dir);
    let s = |id, label, args: Vec<String>| Step {
        id,
        label,
        program: uv.display().to_string(),
        args,
    };
    let mut venv_args = vec!["venv".into()];
    if clear_venv {
        venv_args.push("--clear".into());
    }
    venv_args.extend([
        "--python".into(),
        PYTHON_VERSION.into(),
        venv.display().to_string(),
    ]);
    let mut steps = vec![
        s(
            "python",
            "Installing Python",
            vec!["python".into(), "install".into(), PYTHON_VERSION.into()],
        ),
        s("venv", "Creating the environment", venv_args),
    ];
    // One install invocation, not one per package: uv resolves the whole set
    // together, and N invocations can resolve to a conflicting closure.
    // Pass `--upgrade` so re-provisioning and repairs pull newer patch releases
    // rather than staying pinned to an older version that still matches the floor.
    let mut install: Vec<String> = vec![
        "pip".into(),
        "install".into(),
        "--upgrade".into(),
        "--python".into(),
        venv_python(data_dir, platform).display().to_string(),
    ];
    install.extend(packages.iter().map(|p| p.to_string()));
    steps.push(s("deps", "Installing PraisonAI", install));
    steps
}

/// Whether `uv venv` should receive `--clear` because `.praisonai-packages` is
/// missing, empty, or corrupt/mismatched.
pub fn should_clear_venv(existing_stamp: Option<&str>, packages: &[&str]) -> bool {
    needs_reprovision(existing_stamp, packages)
}

/// Persisted checkpoint written to `<data_dir>/.provision-checkpoint.json` so
/// relaunching after an interrupted setup skips completed steps cleanly.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvisionCheckpoint {
    #[serde(default)]
    pub uv_done: bool,
    #[serde(default)]
    pub python_done: bool,
    #[serde(default)]
    pub venv_done: bool,
}

pub fn checkpoint_path(data_dir: &Path) -> PathBuf {
    data_dir.join(".provision-checkpoint.json")
}

pub fn load_checkpoint(data_dir: &Path) -> ProvisionCheckpoint {
    std::fs::read_to_string(checkpoint_path(data_dir))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_checkpoint(data_dir: &Path, cp: &ProvisionCheckpoint) -> std::io::Result<()> {
    std::fs::create_dir_all(data_dir)?;
    let json = serde_json::to_string_pretty(cp)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(checkpoint_path(data_dir), json)
}

/// Minimum free disk space (MB) recommended for Python + PraisonAI + uv cache.
pub const MIN_FREE_DISK_MB: u64 = 512;

/// Fast `<400 ms` first-run preflight snapshot returned by `provision_preflight`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightResult {
    pub disk_ok: bool,
    pub free_mb: u64,
    pub network_status: String,
    pub has_uv: bool,
    pub has_python: bool,
}

/// Classify a network/TLS error string into `"tls_error"` vs `"offline"`.
pub fn classify_network_error(err: &str) -> &'static str {
    let lower = err.to_ascii_lowercase();
    if lower.contains("tls")
        || lower.contains("ssl")
        || lower.contains("certificate")
        || lower.contains("cert")
        || lower.contains("x509")
        || lower.contains("handshake")
    {
        "tls_error"
    } else {
        "offline"
    }
}

/// Fast, bounded network reachability probe (`< 400 ms` guaranteed even when
/// DNS stalls). Returns `"ok"`, `"offline"`, or `"tls_error"`.
pub fn probe_network_status(timeout: Duration) -> &'static str {
    // Detect broken custom CA bundle env vars immediately (common behind
    // misconfigured corporate proxies).
    for var in ["SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"] {
        if let Some(val) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            if !Path::new(&val).is_file() {
                return "tls_error";
            }
        }
    }

    let target = proxy_host_port().unwrap_or_else(|| "pypi.org:443".to_string());
    let (tx, rx) = std::sync::mpsc::channel();
    let connect_budget = timeout.min(Duration::from_millis(300));
    std::thread::spawn(move || {
        use std::net::{TcpStream, ToSocketAddrs};
        let ok = target
            .to_socket_addrs()
            .ok()
            .and_then(|mut addrs| addrs.next())
            .map(|addr| TcpStream::connect_timeout(&addr, connect_budget).is_ok())
            .unwrap_or(false);
        let _ = tx.send(ok);
    });

    match rx.recv_timeout(timeout) {
        Ok(true) => "ok",
        _ => "offline",
    }
}

fn proxy_host_port() -> Option<String> {
    let raw = std::env::var("HTTPS_PROXY")
        .or_else(|_| std::env::var("https_proxy"))
        .ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let authority = without_scheme.split('/').next()?;
    let host_port = authority.rsplit('@').next()?;
    if host_port.contains(':') {
        Some(host_port.to_string())
    } else {
        Some(format!("{host_port}:443"))
    }
}

/// Available free disk space in MiB on the filesystem hosting `path` (or its
/// nearest existing ancestor).
pub fn free_disk_mb(path: &Path) -> Option<u64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            break;
        }
    }
    if !probe.exists() {
        probe = std::env::temp_dir();
    }

    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let c_path = CString::new(probe.as_os_str().as_bytes()).ok()?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
        if rc != 0 {
            return None;
        }
        #[allow(clippy::unnecessary_cast)]
        let avail_bytes = (stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64);
        Some(avail_bytes / (1024 * 1024))
    }

    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn GetDiskFreeSpaceExW(
                directory_name: *const u16,
                free_bytes_available_to_caller: *mut u64,
                total_number_of_bytes: *mut u64,
                total_number_of_free_bytes: *mut u64,
            ) -> i32;
        }
        let wide: Vec<u16> = probe
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut avail: u64 = 0;
        let mut total: u64 = 0;
        let mut free: u64 = 0;
        let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
        if ok == 0 {
            return None;
        }
        Some(avail / (1024 * 1024))
    }
}

/// Parsed progress snapshot from a streamed provisioning stdout/stderr line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressUpdate {
    pub pct: u8,
    pub detail: String,
}

/// Default `(start_pct, done_pct)` band for each provisioning step.
pub fn step_pct_band(step_id: &str) -> (u8, u8) {
    match step_id {
        "uv" => (5, 15),
        "python" => (18, 40),
        "venv" => (42, 55),
        "deps" => (58, 100),
        _ => (0, 100),
    }
}

/// Strip ANSI escape sequences and trim control characters from a log line.
fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                let _ = chars.next();
                for ch in chars.by_ref() {
                    if ch.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        if !c.is_control() || c == ' ' {
            out.push(c);
        }
    }
    out.trim().to_string()
}

/// Extract an explicit `NN%` percentage from a line, if present.
fn extract_inline_pct(line: &str) -> Option<u8> {
    let bytes = line.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'%' && idx > 0 {
            let mut start = idx;
            while start > 0 && bytes[start - 1].is_ascii_digit() {
                start -= 1;
            }
            if start < idx {
                if let Ok(v) = line[start..idx].parse::<u16>() {
                    if v <= 100 {
                        return Some(v as u8);
                    }
                }
            }
        }
    }
    None
}

/// Parse one streamed stdout/stderr line from a provisioning step into a
/// monotonic percentage within that step's band plus concise user-readable detail.
pub fn parse_progress_line(step_id: &str, raw_line: &str, current_pct: u8) -> Option<ProgressUpdate> {
    let clean = strip_ansi(raw_line);
    if clean.is_empty() {
        return None;
    }
    let (start, end) = step_pct_band(step_id);
    let span = end.saturating_sub(start).max(1);
    let lower = clean.to_ascii_lowercase();

    let raw_pct = if let Some(inline) = extract_inline_pct(&clean) {
        start.saturating_add(((inline as u16 * span as u16) / 100) as u8)
    } else if step_id == "deps" {
        if lower.starts_with("installed ") {
            95
        } else if lower.starts_with("prepared ") || lower.starts_with("downloading ") {
            (current_pct.max(66) + 2).min(90)
        } else if lower.starts_with("resolved ") {
            64
        } else {
            (current_pct.max(start) + 1).min(end.saturating_sub(2))
        }
    } else if lower.contains("download") || lower.contains("extract") || lower.contains("install") {
        (current_pct.max(start) + 2).min(end.saturating_sub(2))
    } else {
        current_pct.max(start)
    };

    let pct = raw_pct.max(current_pct).min(end);
    let detail: String = clean.chars().take(120).collect();
    Some(ProgressUpdate { pct, detail })
}

/// Just the dependency-install step, for re-applying a changed package set into
/// a venv that already exists. This is the last step of `plan`, reused so the
/// re-provision path and the first-run path cannot disagree about how packages
/// are installed (one resolution, targeting this venv's interpreter).
pub fn deps_step(uv: &Path, data_dir: &Path, packages: &[&str], platform: Platform) -> Step {
    plan(uv, data_dir, packages, platform)
        .into_iter()
        .find(|s| s.id == "deps")
        .expect("plan always contains a deps step")
}

/// The stamp recording which packages were last installed into the venv.
///
/// Kept beside the venv, not in the data directory, so deleting the venv to
/// repair it also clears the record -- a stamp that outlived its venv would
/// claim packages that are no longer installed.
pub fn stamp_path(data_dir: &Path) -> PathBuf {
    venv_dir(data_dir).join(".praisonai-packages")
}

/// The stamp's contents for a given package set: one requirement per line.
///
/// Order-independent, so a reordering of `ENGINE_PACKAGES` alone does not force
/// a reinstall, but any added, removed, or changed requirement does.
pub fn stamp_contents(packages: &[&str]) -> String {
    let mut lines: Vec<&str> = packages.to_vec();
    lines.sort_unstable();
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

/// Whether the venv must be brought up to `packages`, given whatever stamp was
/// found (or `None` if there is no stamp yet).
///
/// A missing stamp means an install that predates stamping: treat it as drift
/// so those users get the current package set once, rather than never.
pub fn needs_reprovision(existing_stamp: Option<&str>, packages: &[&str]) -> bool {
    match existing_stamp {
        Some(found) => found != stamp_contents(packages),
        None => true,
    }
}

/// What the engine needs to import. Kept here so the provisioning plan and the
/// failure message cannot disagree about it.
// Pinned to a floor, not left open.
//
// The desktop app installs this once, on first run, and never again -- so an
// unpinned name resolves to whatever was on PyPI that day and stays there
// forever. 1.7.1 ends a tool-using turn without ever asking the model for its
// answer: the stream yields nothing, the engine reports "the engine produced
// no output", and the user sees a failure for a turn whose tools all ran. The
// fix is in 1.7.2. Yir artifact downloads require safe_stream, available in
// praisonaiagents 1.8.8.
//
// A floor rather than an exact pin, so a user who already has something newer
// is not downgraded.
//
// `praisonai` is the wrapper that owns the documented YAML CLI
// (`praisonai agents.yaml`, `praisonai run <file>`) and the multi-agent /
// workflow surface (AgentsGenerator, AgentTeam, AgentFlow). Without it the
// app's venv has no `praisonai` binary, so that entire surface is unreachable
// from inside the bundle even though the docs point users straight at it.
// Computer-use live voice, multimodal tool results, VLM planner, and image
// processing ship in praisonaiagents>=1.9.9, praisonai>=4.9.9, and pillow>=10.0.0.
pub const ENGINE_PACKAGES: &[&str] = &[
    "praisonaiagents>=1.9.9",
    "praisonai>=4.9.9",
    "pillow>=10.0.0",
];

/// Fallback installer used when `uv` cannot be located after an app upgrade.
///
/// The engine venv already exists at this point, so `python -m pip install
/// --upgrade` is enough to pull the current floors without downloading `uv`.
pub fn pip_install_step(python: &Path, packages: &[&str]) -> Step {
    let mut args = vec![
        "-m".to_string(),
        "pip".to_string(),
        "install".to_string(),
        "--upgrade".to_string(),
    ];
    args.extend(packages.iter().map(|p| (*p).to_string()));
    Step {
        id: "deps",
        label: "Updating engine packages",
        program: python.to_string_lossy().into_owned(),
        args,
    }
}

/// True when installed package versions are strictly below `ENGINE_PACKAGES`.
pub fn installed_below_engine_floors(praisonai: Option<&str>, agents: Option<&str>) -> bool {
    fn below(installed: Option<&str>, spec: &str) -> bool {
        let Some(floor) = spec.split_once(">=").map(|(_, v)| v) else {
            return false;
        };
        match installed {
            Some(ver) => version_is_below(ver, floor),
            None => true,
        }
    }
    below(praisonai, "praisonai>=4.9.9") || below(agents, "praisonaiagents>=1.9.9")
}

fn version_is_below(installed: &str, floor: &str) -> bool {
    let parse = |s: &str| -> Vec<u64> {
        s.split(|c: char| !c.is_ascii_digit())
            .filter(|p| !p.is_empty())
            .filter_map(|p| p.parse().ok())
            .collect()
    };
    let a = parse(installed);
    let b = parse(floor);
    let n = a.len().max(b.len());
    for i in 0..n {
        let av = *a.get(i).unwrap_or(&0);
        let bv = *b.get(i).unwrap_or(&0);
        if av < bv {
            return true;
        }
        if av > bv {
            return false;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn present(paths: &[&str]) -> impl Fn(&Path) -> bool {
        let set: HashSet<PathBuf> = paths.iter().map(PathBuf::from).collect();
        move |p: &Path| set.contains(p)
    }

    #[test]
    fn an_installed_uv_is_preferred_over_downloading_one() {
        let c = uv_candidates(Path::new("/Users/me"), Path::new("/data"), Platform::Mac);
        let got = locate_uv(&c, present(&["/opt/homebrew/bin/uv"]));
        assert_eq!(got, Uv::Found(PathBuf::from("/opt/homebrew/bin/uv")));
    }

    #[test]
    fn our_own_copy_wins_over_the_systems() {
        // A provision that already ran should not depend on a system uv that
        // might be upgraded or removed underneath it.
        let c = uv_candidates(Path::new("/Users/me"), Path::new("/data"), Platform::Mac);
        let got = locate_uv(&c, present(&["/data/bin/uv", "/opt/homebrew/bin/uv"]));
        assert_eq!(got, Uv::Found(PathBuf::from("/data/bin/uv")));
    }

    #[test]
    fn no_uv_anywhere_means_fetch() {
        let c = uv_candidates(Path::new("/Users/me"), Path::new("/data"), Platform::Mac);
        assert_eq!(locate_uv(&c, present(&[])), Uv::Fetch);
    }

    #[test]
    fn a_windows_venv_interpreter_is_scripts_python_exe() {
        // venv_python returned bin/python3 unconditionally, so after a
        // *successful* uv venv the app reported the interpreter "is not there".
        let p = venv_python(Path::new(r"C:\data"), Platform::Windows);
        let shown = p.to_string_lossy().to_string();
        assert!(shown.contains("Scripts"), "{shown}");
        assert!(shown.ends_with("python.exe"), "{shown}");
    }

    #[test]
    fn windows_looks_for_uv_where_windows_puts_it() {
        let c = uv_candidates(Path::new(r"C:\Users\me"), Path::new(r"C:\data"), Platform::Windows);
        let shown: Vec<String> = c.iter().map(|p| p.to_string_lossy().to_string()).collect();
        assert!(shown.iter().all(|p| p.ends_with("uv.exe")), "{shown:?}");
        assert!(shown.iter().any(|p| p.contains("AppData")), "{shown:?}");
        assert!(!shown.iter().any(|p| p.contains("homebrew")), "{shown:?}");
    }

    #[test]
    fn linux_does_not_search_homebrew() {
        let c = uv_candidates(Path::new("/home/me"), Path::new("/data"), Platform::Linux);
        let shown: Vec<String> = c.iter().map(|p| p.to_string_lossy().to_string()).collect();
        assert!(!shown.iter().any(|p| p.contains("homebrew")), "{shown:?}");
        assert!(shown.iter().any(|p| p.contains(".local/bin")), "{shown:?}");
    }

    #[test]
    fn windows_installs_uv_with_powershell_not_a_shell_that_does_not_exist() {
        let i = uv_installer(Platform::Windows, Path::new(r"C:\data\bin"));
        assert!(i.program.contains("powershell"), "{}", i.program);
        assert!(i.script_on_stdin.is_none(), "there is no /bin/sh to pipe into");
    }

    #[test]
    fn the_windows_installer_avoids_the_flags_that_get_it_flagged_as_malware() {
        // -WindowStyle Hidden together with -ExecutionPolicy Bypass is a known
        // detection signature. The console is suppressed with a creation flag.
        let i = uv_installer(Platform::Windows, Path::new(r"C:\data\bin"));
        assert!(!i.args.iter().any(|a| a == "Bypass"), "{:?}", i.args);
        assert!(!i.args.iter().any(|a| a.contains("Hidden")), "{:?}", i.args);
        assert!(i.args.iter().any(|a| a == "RemoteSigned"), "{:?}", i.args);
        assert!(i.args.iter().any(|a| a == "-NonInteractive"), "{:?}", i.args);
    }

    #[test]
    fn the_posix_installer_pipes_the_shell_script_in() {
        let i = uv_installer(Platform::Mac, Path::new("/data/bin"));
        assert_eq!(i.program, "sh");
        assert!(i.script_on_stdin.as_deref().unwrap().ends_with("install.sh"));
    }

    #[test]
    fn no_installer_edits_the_users_shell_profiles() {
        for platform in [Platform::Mac, Platform::Windows, Platform::Linux] {
            let i = uv_installer(platform, Path::new("/data/bin"));
            assert!(
                i.env.iter().any(|(k, v)| k == "UV_NO_MODIFY_PATH" && v == "1"),
                "{platform:?} would rewrite the user's rc files to install its own dependency"
            );
        }
    }

    #[test]
    fn every_installer_targets_the_directory_we_control() {
        for platform in [Platform::Mac, Platform::Windows, Platform::Linux] {
            let i = uv_installer(platform, Path::new("/data/bin"));
            assert!(i.env.iter().any(|(k, v)| k == "UV_INSTALL_DIR" && v.contains("/data/bin")),
                    "{platform:?}");
        }
    }

    #[test]
    fn the_venv_lives_in_user_space_not_in_the_bundle() {
        // A notarized .app is read-only; writing a venv inside it fails at
        // install time on a machine that has never seen a developer build.
        let v = venv_dir(Path::new("/Users/me/Library/Application Support/PraisonAI"));
        assert!(v.starts_with("/Users/me/Library"), "{v:?}");
        assert!(!v.to_string_lossy().contains(".app"));
    }

    #[test]
    fn the_plan_is_python_then_venv_then_dependencies() {
        let steps = plan(Path::new("/uv"), Path::new("/data"), ENGINE_PACKAGES, Platform::Mac);
        assert_eq!(
            steps.iter().map(|s| s.id).collect::<Vec<_>>(),
            ["python", "venv", "deps"]
        );
    }

    #[test]
    fn dependencies_are_installed_in_one_resolution() {
        // Separate invocations can each succeed and still leave a closure that
        // does not resolve together.
        let steps = plan(Path::new("/uv"), Path::new("/data"), &["a", "b", "c"], Platform::Mac);
        let deps: Vec<_> = steps.iter().filter(|s| s.id == "deps").collect();
        assert_eq!(deps.len(), 1);
        for p in ["a", "b", "c"] {
            assert!(deps[0].args.iter().any(|a| a == p), "{p} missing");
        }
    }

    #[test]
    fn the_install_targets_the_venv_we_just_made() {
        // Without --python, uv installs into whatever it considers current,
        // and the engine starts against an environment with no dependencies.
        let steps = plan(Path::new("/uv"), Path::new("/data"), ENGINE_PACKAGES, Platform::Mac);
        let deps = steps.iter().find(|s| s.id == "deps").unwrap();
        let i = deps.args.iter().position(|a| a == "--python").unwrap();
        assert_eq!(deps.args[i + 1], venv_python(Path::new("/data"), Platform::Mac).display().to_string());
    }

    #[test]
    fn every_step_has_copy_a_person_can_read() {
        for s in plan(Path::new("/uv"), Path::new("/data"), ENGINE_PACKAGES, Platform::Mac) {
            assert!(!s.label.is_empty());
            assert!(s.label.chars().next().unwrap().is_uppercase(), "{}", s.label);
            assert!(!s.label.contains("venv"), "jargon in user copy: {}", s.label);
            assert!(!s.label.contains("uv"), "jargon in user copy: {}", s.label);
        }
    }

    #[test]
    fn the_python_version_is_pinned() {
        assert!(PYTHON_VERSION.starts_with("3."), "{PYTHON_VERSION}");
        assert!(!PYTHON_VERSION.contains("latest"));
    }

    #[test]
    fn the_reprovision_step_is_the_plans_deps_step() {
        // Re-applying a changed package set must install exactly as first-run
        // does: one resolution, targeting this venv's interpreter.
        let step = deps_step(Path::new("/uv"), Path::new("/data"), ENGINE_PACKAGES, Platform::Mac);
        assert_eq!(step.id, "deps");
        let i = step.args.iter().position(|a| a == "--python").unwrap();
        assert_eq!(
            step.args[i + 1],
            venv_python(Path::new("/data"), Platform::Mac).display().to_string()
        );
        for p in ENGINE_PACKAGES {
            assert!(step.args.iter().any(|a| a == p), "{p} missing");
        }
    }

    #[test]
    fn the_stamp_sits_inside_the_venv_so_deleting_it_clears_the_record() {
        let p = stamp_path(Path::new("/data"));
        assert!(p.starts_with(venv_dir(Path::new("/data"))), "{p:?}");
    }

    #[test]
    fn reordering_the_packages_is_not_drift_but_changing_one_is() {
        // The stamp is order-independent, so shuffling ENGINE_PACKAGES alone
        // does not reinstall; a version bump or an added name does.
        let stamp = stamp_contents(&["praisonaiagents>=1.7.2", "b"]);
        assert!(!needs_reprovision(Some(&stamp), &["b", "praisonaiagents>=1.7.2"]));
        assert!(needs_reprovision(Some(&stamp), &["praisonaiagents>=1.7.3", "b"]));
        assert!(needs_reprovision(Some(&stamp), &["praisonaiagents>=1.7.2"]));
    }

    #[test]
    fn no_stamp_is_treated_as_drift_so_pre_stamp_installs_get_updated_once() {
        // An install made before stamping existed has no record; those users
        // must get the current set once, not never.
        assert!(needs_reprovision(None, ENGINE_PACKAGES));
    }

    #[test]
    fn a_matching_stamp_is_not_drift_so_startup_stays_fast() {
        let stamp = stamp_contents(ENGINE_PACKAGES);
        assert!(!needs_reprovision(Some(&stamp), ENGINE_PACKAGES));
    }

    #[test]
    fn uv_env_sets_native_tls_and_resumable_cache_dir() {
        let env = uv_env(Path::new("/data"));
        let expected_cache = Path::new("/data").join("uv-cache").to_string_lossy().into_owned();
        assert!(env.iter().any(|(k, v)| k == "UV_NATIVE_TLS" && v == "true"), "{env:?}");
        assert!(
            env.iter().any(|(k, v)| k == "UV_CACHE_DIR" && v == &expected_cache),
            "{env:?}"
        );
    }

    #[test]
    fn plan_with_clear_adds_clear_flag_to_venv_step_only_when_requested() {
        let cleared = plan_with_clear(
            Path::new("/uv"),
            Path::new("/data"),
            ENGINE_PACKAGES,
            Platform::Mac,
            true,
        );
        let venv_clear = cleared.iter().find(|s| s.id == "venv").unwrap();
        assert!(venv_clear.args.iter().any(|a| a == "--clear"), "{:?}", venv_clear.args);

        let normal = plan_with_clear(
            Path::new("/uv"),
            Path::new("/data"),
            ENGINE_PACKAGES,
            Platform::Mac,
            false,
        );
        let venv_normal = normal.iter().find(|s| s.id == "venv").unwrap();
        assert!(!venv_normal.args.iter().any(|a| a == "--clear"), "{:?}", venv_normal.args);
    }

    #[test]
    fn should_clear_venv_when_stamp_missing_or_corrupt() {
        assert!(should_clear_venv(None, ENGINE_PACKAGES));
        assert!(should_clear_venv(Some("corrupt-garbage"), ENGINE_PACKAGES));
        let valid = stamp_contents(ENGINE_PACKAGES);
        assert!(!should_clear_venv(Some(&valid), ENGINE_PACKAGES));
    }

    #[test]
    fn checkpoint_roundtrips_json_schema() {
        let dir = std::env::temp_dir().join(format!("prov-cp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cp = ProvisionCheckpoint {
            uv_done: true,
            python_done: true,
            venv_done: false,
        };
        save_checkpoint(&dir, &cp).expect("save checkpoint");
        let raw = std::fs::read_to_string(checkpoint_path(&dir)).expect("read raw");
        let val: serde_json::Value = serde_json::from_str(&raw).expect("parse json");
        assert_eq!(val["uv_done"], serde_json::json!(true));
        assert_eq!(val["python_done"], serde_json::json!(true));
        assert_eq!(val["venv_done"], serde_json::json!(false));
        assert_eq!(load_checkpoint(&dir), cp);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_progress_line_advances_monotonically_and_strips_ansi() {
        let p1 = parse_progress_line("deps", "\x1b[32mResolved 42 packages in 1.2s\x1b[0m", 58)
            .expect("resolved line");
        assert_eq!(p1.pct, 64);
        assert_eq!(p1.detail, "Resolved 42 packages in 1.2s");

        let p2 = parse_progress_line("deps", "Downloading torch 50%", p1.pct)
            .expect("downloading line");
        assert!(p2.pct >= p1.pct && p2.pct <= 100, "got {}", p2.pct);

        let p3 = parse_progress_line("deps", "Installed 42 packages in 4.1s", p2.pct)
            .expect("installed line");
        assert!(p3.pct >= 95 && p3.pct <= 100, "got {}", p3.pct);
    }

    #[test]
    fn classify_network_error_distinguishes_tls_from_offline() {
        assert_eq!(classify_network_error("certificate verify failed: self-signed"), "tls_error");
        assert_eq!(classify_network_error("TLS handshake error"), "tls_error");
        assert_eq!(classify_network_error("dns lookup failed: nodename nor servname"), "offline");
    }

    #[test]
    fn free_disk_mb_reports_positive_space_on_temp_dir() {
        let mb = free_disk_mb(&std::env::temp_dir()).expect("statvfs/diskfree should succeed");
        assert!(mb > 0, "expected positive free MB, got {mb}");
    }

    #[test]
    fn previous_release_engine_stamp_triggers_upgrade() {
        let old = stamp_contents(&[
            "praisonaiagents>=1.9.7",
            "praisonai>=4.9.7",
            "pillow>=10.0.0",
        ]);
        assert!(needs_reprovision(Some(&old), ENGINE_PACKAGES));
    }

    #[test]
    fn deps_step_passes_upgrade_and_includes_pillow_and_current_floors() {
        let step = deps_step(Path::new("/uv"), Path::new("/data"), ENGINE_PACKAGES, Platform::Mac);
        assert!(
            step.args.iter().any(|a| a == "--upgrade"),
            "deps_step must pass --upgrade so existing venvs pull newer releases: {:?}",
            step.args
        );
        assert!(ENGINE_PACKAGES.contains(&"praisonaiagents>=1.9.9"));
        assert!(ENGINE_PACKAGES.contains(&"praisonai>=4.9.9"));
        assert!(ENGINE_PACKAGES.contains(&"pillow>=10.0.0"));
    }

    #[test]
    fn path_directories_are_searched_for_uv() {
        let path = std::env::join_paths([Path::new(r"C:\tools\uv"), Path::new(r"C:\Windows\System32")])
            .unwrap();
        let c = uv_candidates_with_path(
            Path::new(r"C:\Users\me"),
            Path::new(r"C:\data"),
            Platform::Windows,
            Some(path.as_os_str()),
        );
        let shown: Vec<String> = c.iter().map(|p| p.to_string_lossy().to_string()).collect();
        assert!(
            shown.iter().any(|p| p.contains("tools") && p.ends_with("uv.exe")),
            "{shown:?}"
        );
    }

    #[test]
    fn pip_fallback_upgrades_the_engine_venv() {
        let step = pip_install_step(Path::new(r"C:\data\venv\Scripts\python.exe"), ENGINE_PACKAGES);
        assert!(step.program.ends_with("python.exe"), "{}", step.program);
        assert!(step.args.iter().any(|a| a == "pip"));
        assert!(step.args.iter().any(|a| a == "--upgrade"));
        assert!(step.args.iter().any(|a| a == "praisonai>=4.9.9"));
    }

    #[test]
    fn leftover_4_9_7_engine_is_below_the_current_floors() {
        assert!(installed_below_engine_floors(Some("4.9.7"), Some("1.9.8")));
        assert!(installed_below_engine_floors(Some("4.9.9"), Some("1.9.8")));
        assert!(!installed_below_engine_floors(Some("4.9.9"), Some("1.9.9")));
        assert!(installed_below_engine_floors(None, Some("1.9.9")));
    }
}
