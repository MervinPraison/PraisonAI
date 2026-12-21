//! Where the engine and its interpreter live -- resolved, not assumed.
//!
//! The previous shape baked `env!("CARGO_MANIFEST_DIR")` into the binary and
//! joined a checkout-relative path onto it. That works only on the machine that
//! ran `cargo build`: a shipped `.app` looks for the engine inside whatever
//! directory the build happened to use, finds nothing, and reports "no virtual
//! environment found in this checkout" to a user who never had a checkout.
//!
//! Everything here is pure over a `Fs` trait so the bundled case can be tested
//! on a machine that has no bundle.

use std::path::{Path, PathBuf};

use crate::platform::Platform;

pub trait Fs {
    fn is_file(&self, p: &Path) -> bool;
    fn is_dir(&self, p: &Path) -> bool;
}

pub struct RealFs;
impl Fs for RealFs {
    fn is_file(&self, p: &Path) -> bool {
        p.is_file()
    }
    fn is_dir(&self, p: &Path) -> bool {
        p.is_dir()
    }
}

/// What the shell was able to find, and where each part came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub script: PathBuf,
    /// How the script was found, for the failure message and for tests.
    pub origin: Origin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// `PRAISONAI_ENGINE` -- an explicit override always wins.
    Override,
    /// Bundled as a Tauri resource next to the executable. The shipping case.
    Resource,
    /// A source checkout. Development only.
    Checkout,
}

/// Search order: explicit override, then the bundle, then a checkout.
///
/// `resource_dir` is `app.path().resource_dir()`; `checkout_root` is the
/// compiled-in build path, which is consulted **last** and only if it still
/// exists, so a stale build path can never shadow a real bundle.
pub fn resolve_engine(
    env_override: Option<&Path>,
    resource_dir: Option<&Path>,
    checkout_root: Option<&Path>,
    fs: &impl Fs,
) -> Result<Layout, String> {
    if let Some(p) = env_override {
        return if fs.is_file(p) {
            Ok(Layout { script: p.to_path_buf(), origin: Origin::Override })
        } else {
            Err(format!("PRAISONAI_ENGINE is set to {} but no file is there", p.display()))
        };
    }
    if let Some(dir) = resource_dir {
        let p = dir.join("engine/server.py");
        if fs.is_file(&p) {
            return Ok(Layout { script: p, origin: Origin::Resource });
        }
    }
    if let Some(root) = checkout_root {
        let p = root.join("src/praisonai-desktop/engine/server.py");
        if fs.is_file(&p) {
            return Ok(Layout { script: p, origin: Origin::Checkout });
        }
    }
    Err("engine/server.py was not found in the app bundle or in a checkout".to_string())
}

/// Interpreter candidates, in the order a shipped app should try them.
///
/// User-space first: a notarized bundle cannot write inside itself, so the
/// provisioned venv lives in Application Support. The checkout venvs are the
/// development case and come after.
pub fn python_candidates(
    env_override: Option<&Path>,
    user_data: Option<&Path>,
    checkout_root: Option<&Path>,
    platform: Platform,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = env_override {
        out.push(p.to_path_buf());
    }
    // A Windows venv keeps its interpreter in `Scripts\python.exe`. Looking
    // only for `bin/python3` meant every candidate failed `is_file()` and the
    // app reported "no usable Python found" on every launch, including
    // immediately after provisioning one successfully.
    let rel = platform.venv_python_rel();
    if let Some(d) = user_data {
        out.push(d.join("venv").join(rel));
    }
    if let Some(root) = checkout_root {
        for venv in ["src/praisonai-agents/.venv", "src/praisonai-agents/venv", "venv"] {
            out.push(root.join(venv).join(rel));
        }
    }
    out
}

/// Where the engine keeps its state -- the same rule the engine applies, so
/// both sides name the same directory.
///
/// Tauri's `app_data_dir()` returns a path built from the bundle identifier;
/// the engine uses `~/Library/Application Support/PraisonAI`. Using
/// `app_data_dir()` meant the shell looked for the lockfile somewhere the
/// engine never wrote one, so every launch decided `Spawn(NoLock)` and an
/// orphaned engine was never reclaimed.
pub fn data_dir(
    env_override: Option<&Path>,
    home: Option<&Path>,
    platform: Platform,
    app_data: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = env_override {
        return Some(p.to_path_buf());
    }
    // Must match `default_data_dir` in engine/server.py exactly. If the two
    // disagree the shell looks for a lockfile the engine never wrote there,
    // decides `Spawn(NoLock)` every launch, and orphans accumulate.
    match platform {
        Platform::Mac => home.map(|h| h.join("Library/Application Support/PraisonAI")),
        // %APPDATA% on Windows, $XDG_DATA_HOME on Linux -- passed in as
        // `app_data` so the lookup stays testable.
        Platform::Windows => app_data
            .map(Path::to_path_buf)
            .or_else(|| home.map(|h| h.join("AppData/Roaming")))
            .map(|base| base.join("PraisonAI")),
        Platform::Linux => app_data
            .map(Path::to_path_buf)
            .or_else(|| home.map(|h| h.join(".local/share")))
            .map(|base| base.join("PraisonAI")),
    }
}

/// The `.app` the executable is running from, if any.
///
/// `Foo.app/Contents/MacOS/foo` -> `Foo.app`. Returns `None` for a bare binary,
/// which is exactly what "launch at login is only available in the installed
/// app" needs to be able to say truthfully.
pub fn app_bundle(exe: &Path) -> Option<PathBuf> {
    exe.ancestors()
        .find(|a| a.extension().is_some_and(|e| e == "app"))
        .map(Path::to_path_buf)
}

/// Candidate Tauri resource directories derived from `current_exe()`, matching
/// `tauri_utils::platform::resource_dir_from` for macOS, Linux, and Windows.
pub fn resource_dir_candidates(
    exe: &Path,
    appdir: Option<&Path>,
    platform: Platform,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let exe_dir = exe.parent();
    match platform {
        Platform::Mac => {
            if let Some(dir) = exe_dir {
                out.push(dir.join("../Resources"));
            }
        }
        Platform::Linux => {
            if let Some(dir) = exe_dir {
                out.push(dir.join("../lib/PraisonAI"));
            }
            if let Some(ad) = appdir {
                out.push(ad.join("usr/lib/PraisonAI"));
            }
            out.push(PathBuf::from("/usr/lib/PraisonAI"));
        }
        Platform::Windows => {
            if let Some(dir) = exe_dir {
                out.push(dir.to_path_buf());
            }
        }
    }
    out
}

/// Resolve `engine/cli.py`: explicit `PRAISONAI_CLI` override, then installed
/// bundle resource directories, then development checkout last.
pub fn resolve_cli(
    env_override: Option<&Path>,
    resource_dirs: &[PathBuf],
    checkout_root: Option<&Path>,
    fs: &impl Fs,
) -> Result<Layout, String> {
    if let Some(p) = env_override {
        return if fs.is_file(p) {
            Ok(Layout { script: p.to_path_buf(), origin: Origin::Override })
        } else {
            Err(format!("PRAISONAI_CLI is set to {} but no file is there", p.display()))
        };
    }
    for dir in resource_dirs {
        let p = dir.join("engine/cli.py");
        if fs.is_file(&p) {
            return Ok(Layout { script: p, origin: Origin::Resource });
        }
    }
    if let Some(root) = checkout_root {
        let p = root.join("src/praisonai-desktop/engine/cli.py");
        if fs.is_file(&p) {
            return Ok(Layout { script: p, origin: Origin::Checkout });
        }
    }
    Err("engine/cli.py was not found in the app bundle or in a checkout".to_string())
}

/// Expand a leading `~` or `~/...` path component against `home`.
/// Leaves `~otheruser/...` and paths without a leading tilde untouched.
pub fn expand_tilde(path: &Path, home: Option<&Path>) -> PathBuf {
    let Some(home) = home else {
        return path.to_path_buf();
    };
    if let Ok(rest) = path.strip_prefix("~") {
        if rest.as_os_str().is_empty() {
            return home.to_path_buf();
        }
        return home.join(rest);
    }
    path.to_path_buf()
}

/// Resolve a Python 3 interpreter for CLI commands.
///
/// Order:
/// 1. Explicit `PRAISONAI_PYTHON` override (tilde-expanded). Allowed even outside
///    a venv; fails loudly if set to a missing path.
/// 2. Managed venv under `home_override` (tilde-expanded), then `default_data_dir`,
///    then checkout venv candidates.
/// 3. System Python on `PATH` (skipping Windows Store `WindowsApps` stubs) and
///    standard Unix system locations so fresh pre-venv installs can still run
///    CLI commands (`--help`, `doctor`, `computer status`, `engine health`, `api`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_cli_python(
    home_override: Option<&Path>,
    default_data_dir: Option<&Path>,
    env_override: Option<&Path>,
    checkout_root: Option<&Path>,
    user_home: Option<&Path>,
    path_env: Option<&str>,
    platform: Platform,
    fs: &impl Fs,
) -> Result<PathBuf, String> {
    if let Some(raw) = env_override.filter(|p| !p.as_os_str().is_empty()) {
        let expanded = expand_tilde(raw, user_home);
        return if fs.is_file(&expanded) {
            Ok(expanded)
        } else {
            Err(format!(
                "PRAISONAI_PYTHON is set to {} but no file is there",
                expanded.display()
            ))
        };
    }

    let rel = platform.venv_python_rel();
    let mut tried = Vec::new();
    let mut check_venv_dir = |base: &Path| -> Option<PathBuf> {
        let expanded = expand_tilde(base, user_home);
        let cand = expanded.join("venv").join(rel);
        if fs.is_file(&cand) {
            Some(cand)
        } else {
            if !tried.contains(&cand) {
                tried.push(cand);
            }
            None
        }
    };

    if let Some(home) = home_override.filter(|p| !p.as_os_str().is_empty()) {
        if let Some(found) = check_venv_dir(home) {
            return Ok(found);
        }
    }
    if let Some(default_dir) = default_data_dir.filter(|p| !p.as_os_str().is_empty()) {
        if let Some(found) = check_venv_dir(default_dir) {
            return Ok(found);
        }
    }
    if let Some(root) = checkout_root {
        for venv in ["src/praisonai-agents/.venv", "src/praisonai-agents/venv", "venv"] {
            let cand = root.join(venv).join(rel);
            if fs.is_file(&cand) {
                return Ok(cand);
            }
            tried.push(cand);
        }
    }

    // Fall back to system Python 3 on PATH (and standard Unix install prefixes).
    let exe_name = if platform.is_windows() {
        "python.exe"
    } else {
        "python3"
    };
    if let Some(path_str) = path_env {
        for dir in path_str.split(platform.path_separator()) {
            if dir.is_empty() {
                continue;
            }
            if platform.is_windows() {
                let lower = dir.to_ascii_lowercase();
                if lower.contains("microsoft\\windowsapps")
                    || lower.contains("microsoft/windowsapps")
                {
                    continue;
                }
            }
            let cand = Path::new(dir).join(exe_name);
            if fs.is_file(&cand) {
                return Ok(cand);
            }
        }
    }

    if !platform.is_windows() {
        for fixed in [
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/usr/bin/python3",
        ] {
            let cand = PathBuf::from(fixed);
            if fs.is_file(&cand) {
                return Ok(cand);
            }
            tried.push(cand);
        }
    }

    let tried_str: Vec<String> = tried.iter().map(|p| p.display().to_string()).collect();
    Err(format!(
        "no usable Python 3 found (tried: {}). Launch PraisonAI Desktop once to finish first-run Python provisioning, or set PRAISONAI_PYTHON.",
        tried_str.join("; ")
    ))
}

/// High-level CLI dispatch action decided in Rust before spawning Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliDispatchAction {
    /// Instant `--version` / `-V` response (no Python needed).
    Version { json: bool },
    /// Launch or focus the GUI (`praisonai-desktop open`).
    Open { home: Option<PathBuf>, help: bool },
    /// Delegate to `engine/cli.py` with optional `--home` override for venv selection.
    Python { home: Option<PathBuf> },
}

/// Inspect CLI arguments (excluding `argv[0]`), parsing leading global flags
/// (`--json`, `--format`, `--home`, `--port`, `--timeout`) before deciding
/// whether to handle `--version`/`-V` or `open` in Rust or dispatch to Python.
pub fn parse_cli_dispatch(args: &[String]) -> CliDispatchAction {
    let mut i = 0;
    let mut home: Option<PathBuf> = None;
    let mut format_json = false;
    let mut invalid_global = false;
    let mut saw_version = false;

    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--json" => {
                format_json = true;
                i += 1;
            }
            "--version" | "-V" => {
                saw_version = true;
                i += 1;
            }
            "--format" => {
                if let Some(val) = args.get(i + 1).map(String::as_str) {
                    match val {
                        "json" => format_json = true,
                        "text" => format_json = false,
                        _ => invalid_global = true,
                    }
                    i += 2;
                } else {
                    invalid_global = true;
                    i += 1;
                }
            }
            "--home" => {
                if let Some(val) = args.get(i + 1) {
                    if !val.is_empty() {
                        home = Some(PathBuf::from(val));
                    } else {
                        invalid_global = true;
                    }
                    i += 2;
                } else {
                    invalid_global = true;
                    i += 1;
                }
            }
            "--port" | "--timeout" => {
                if args.get(i + 1).is_some() {
                    i += 2;
                } else {
                    invalid_global = true;
                    i += 1;
                }
            }
            _ if arg.starts_with("--format=") => {
                match &arg["--format=".len()..] {
                    "json" => format_json = true,
                    "text" => format_json = false,
                    _ => invalid_global = true,
                }
                i += 1;
            }
            _ if arg.starts_with("--home=") => {
                let val = &arg["--home=".len()..];
                if !val.is_empty() {
                    home = Some(PathBuf::from(val));
                } else {
                    invalid_global = true;
                }
                i += 1;
            }
            _ if arg.starts_with("--port=") => {
                if arg["--port=".len()..].is_empty() {
                    invalid_global = true;
                }
                i += 1;
            }
            _ if arg.starts_with("--timeout=") => {
                if arg["--timeout=".len()..].is_empty() {
                    invalid_global = true;
                }
                i += 1;
            }
            _ => break,
        }
    }

    if i == args.len() && saw_version && !invalid_global {
        return CliDispatchAction::Version { json: format_json };
    }

    if !saw_version && args.get(i).map(String::as_str) == Some("open") {
        let rest = &args[i + 1..];
        let mut help = false;
        let mut j = 0;
        while j < rest.len() {
            let token = rest[j].as_str();
            if token == "--help" || token == "-h" {
                help = true;
            } else if token == "--home" {
                if let Some(val) = rest.get(j + 1) {
                    if !val.is_empty() {
                        home = Some(PathBuf::from(val));
                    }
                    j += 1;
                }
            } else if let Some(val) = token.strip_prefix("--home=") {
                if !val.is_empty() {
                    home = Some(PathBuf::from(val));
                }
            }
            j += 1;
        }
        return CliDispatchAction::Open { home, help };
    }

    if home.is_none() {
        let mut j = i;
        while j < args.len() {
            if args[j] == "--" {
                break;
            }
            if args[j] == "--home" {
                if let Some(val) = args.get(j + 1) {
                    if !val.is_empty() {
                        home = Some(PathBuf::from(val));
                        break;
                    }
                }
            } else if let Some(val) = args[j].strip_prefix("--home=") {
                if !val.is_empty() {
                    home = Some(PathBuf::from(val));
                    break;
                }
            }
            j += 1;
        }
    }

    CliDispatchAction::Python { home }
}

/// True when `argv` (excluding argv[0]) starts with an explicit CLI subcommand
/// or CLI flag. Rejects macOS LaunchServices `-psn_*` args so GUI launches
/// always fall through to Tauri.
pub fn should_dispatch_cli(args: &[String]) -> bool {
    let Some(first) = args.first().map(String::as_str) else {
        return false;
    };
    matches!(
        first,
        "engine"
            | "doctor"
            | "chat"
            | "chats"
            | "approve"
            | "settings"
            | "logs"
            | "computer"
            | "api"
            | "open"
            | "--help"
            | "-h"
            | "--version"
            | "-V"
            | "--home"
            | "--port"
            | "--json"
            | "--timeout"
            | "--format"
    ) || first.starts_with("--home=")
        || first.starts_with("--port=")
        || first.starts_with("--timeout=")
        || first.starts_with("--format=")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    struct FakeFs {
        files: HashSet<PathBuf>,
    }
    impl FakeFs {
        fn new(paths: &[&str]) -> Self {
            Self { files: paths.iter().map(PathBuf::from).collect() }
        }
    }
    impl Fs for FakeFs {
        fn is_file(&self, p: &Path) -> bool {
            self.files.contains(p)
        }
        fn is_dir(&self, _p: &Path) -> bool {
            false
        }
    }

    // The regression this module exists for.
    #[test]
    fn bundled_app_finds_its_engine_with_no_checkout_present() {
        let fs = FakeFs::new(&["/Applications/PraisonAI.app/Contents/Resources/engine/server.py"]);
        let got = resolve_engine(
            None,
            Some(Path::new("/Applications/PraisonAI.app/Contents/Resources")),
            Some(Path::new("/Users/builder/praisonai-package")),
            &fs,
        )
        .unwrap();
        assert_eq!(got.origin, Origin::Resource);
    }

    #[test]
    fn a_stale_build_path_never_shadows_the_bundle() {
        let fs = FakeFs::new(&[
            "/Applications/PraisonAI.app/Contents/Resources/engine/server.py",
            "/Users/builder/praisonai-package/src/praisonai-desktop/engine/server.py",
        ]);
        let got = resolve_engine(
            None,
            Some(Path::new("/Applications/PraisonAI.app/Contents/Resources")),
            Some(Path::new("/Users/builder/praisonai-package")),
            &fs,
        )
        .unwrap();
        assert_eq!(got.origin, Origin::Resource, "the bundle must win");
    }

    #[test]
    fn checkout_is_used_when_there_is_no_bundle() {
        let fs = FakeFs::new(&["/repo/src/praisonai-desktop/engine/server.py"]);
        let got = resolve_engine(None, None, Some(Path::new("/repo")), &fs).unwrap();
        assert_eq!(got.origin, Origin::Checkout);
    }

    #[test]
    fn missing_everywhere_is_an_error_not_a_default_path() {
        let fs = FakeFs::new(&[]);
        let err = resolve_engine(None, Some(Path::new("/res")), Some(Path::new("/repo")), &fs)
            .unwrap_err();
        assert!(err.contains("not found"), "{err}");
    }

    #[test]
    fn override_wins_over_both() {
        let fs = FakeFs::new(&["/tmp/dev/server.py", "/res/engine/server.py"]);
        let got = resolve_engine(
            Some(Path::new("/tmp/dev/server.py")),
            Some(Path::new("/res")),
            None,
            &fs,
        )
        .unwrap();
        assert_eq!(got.origin, Origin::Override);
    }

    #[test]
    fn a_broken_override_fails_loudly_rather_than_falling_back() {
        // Silently ignoring a set-but-wrong override is how someone debugs the
        // wrong engine for an hour.
        let fs = FakeFs::new(&["/res/engine/server.py"]);
        let err =
            resolve_engine(Some(Path::new("/nope.py")), Some(Path::new("/res")), None, &fs)
                .unwrap_err();
        assert!(err.contains("PRAISONAI_ENGINE"), "{err}");
    }

    #[test]
    fn user_space_python_is_tried_before_any_checkout() {
        let c = python_candidates(
            None,
            Some(Path::new("/Users/me/Library/Application Support/PraisonAI")),
            Some(Path::new("/repo")),
            Platform::Mac,
        );
        assert!(c[0].starts_with("/Users/me/Library"), "{c:?}");
        assert!(c.iter().any(|p| p.starts_with("/repo")));
    }

    #[test]
    fn python_override_is_first() {
        let c = python_candidates(
            Some(Path::new("/usr/bin/python3")),
            Some(Path::new("/d")),
            None,
            Platform::Mac,
        );
        assert_eq!(c[0], PathBuf::from("/usr/bin/python3"));
    }

    #[test]
    fn a_windows_venv_is_looked_for_in_scripts_not_bin() {
        // Every candidate ended in bin/python3, so `is_file()` failed on all of
        // them and the app said "no usable Python found" even straight after
        // provisioning one successfully.
        let c = python_candidates(None, Some(Path::new(r"C:\d")), None, Platform::Windows);
        assert!(
            c.iter().all(|p| p.to_string_lossy().contains("Scripts")),
            "{c:?}"
        );
        assert!(
            !c.iter().any(|p| p.to_string_lossy().contains("bin/python3")),
            "{c:?}"
        );
    }

    #[test]
    fn linux_venvs_use_the_posix_layout() {
        let c = python_candidates(None, Some(Path::new("/home/me/.local/share/PraisonAI")), None,
                                  Platform::Linux);
        assert!(c[0].ends_with("venv/bin/python3"), "{c:?}");
    }

    #[test]
    fn the_data_dir_matches_what_the_engine_writes() {
        // engine/server.py: home / "Library/Application Support/PraisonAI"
        assert_eq!(
            data_dir(None, Some(Path::new("/Users/me")), Platform::Mac, None),
            Some(PathBuf::from("/Users/me/Library/Application Support/PraisonAI"))
        );
    }

    #[test]
    fn windows_keeps_its_data_in_appdata_not_a_library_folder() {
        let got = data_dir(
            None,
            Some(Path::new(r"C:\Users\me")),
            Platform::Windows,
            Some(Path::new(r"C:\Users\me\AppData\Roaming")),
        );
        let shown = got.as_ref().unwrap().to_string_lossy().to_string();
        assert!(shown.contains("AppData"), "{shown}");
        assert!(!shown.contains("Library"), "{shown}");
    }

    #[test]
    fn windows_without_appdata_still_lands_under_the_home_directory() {
        let got = data_dir(None, Some(Path::new(r"C:\Users\me")), Platform::Windows, None);
        let shown = got.as_ref().unwrap().to_string_lossy().to_string();
        assert!(shown.contains("AppData"), "{shown}");
        assert!(!shown.contains("Library"), "{shown}");
    }

    #[test]
    fn linux_follows_the_xdg_data_directory() {
        // A value that is NOT the fallback, so this proves the variable is
        // read rather than merely matching the default by coincidence.
        let got = data_dir(None, Some(Path::new("/home/me")), Platform::Linux,
                           Some(Path::new("/mnt/data/xdg")));
        assert_eq!(got, Some(PathBuf::from("/mnt/data/xdg/PraisonAI")));
    }

    #[test]
    fn linux_without_xdg_uses_the_spec_default() {
        assert_eq!(
            data_dir(None, Some(Path::new("/home/me")), Platform::Linux, None),
            Some(PathBuf::from("/home/me/.local/share/PraisonAI"))
        );
    }

    #[test]
    fn the_data_dir_honours_the_same_override_the_engine_does() {
        for platform in [Platform::Mac, Platform::Windows, Platform::Linux] {
            assert_eq!(
                data_dir(Some(Path::new("/tmp/alt")), Some(Path::new("/Users/me")), platform, None),
                Some(PathBuf::from("/tmp/alt")),
                "{platform:?}"
            );
        }
    }

    #[test]
    fn app_bundle_is_found_from_the_executable() {
        assert_eq!(
            app_bundle(Path::new("/Applications/PraisonAI.app/Contents/MacOS/praisonai")),
            Some(PathBuf::from("/Applications/PraisonAI.app"))
        );
    }

    #[test]
    fn a_bare_binary_has_no_bundle() {
        assert_eq!(app_bundle(Path::new("/repo/target/debug/praisonai")), None);
    }

    #[test]
    fn cli_dispatch_allowlist_accepts_verbs_and_ignores_macos_psn() {
        assert!(!should_dispatch_cli(&[]));
        assert!(!should_dispatch_cli(&["-psn_0_123456".to_string()]));
        assert!(should_dispatch_cli(&["doctor".to_string()]));
        assert!(should_dispatch_cli(&["computer".to_string(), "status".to_string()]));
        assert!(should_dispatch_cli(&["--json".to_string(), "doctor".to_string()]));
        assert!(should_dispatch_cli(&["--version".to_string()]));
        assert!(should_dispatch_cli(&["open".to_string()]));
    }

    #[test]
    fn resolve_cli_prefers_bundle_over_checkout_across_platforms() {
        let mac_dirs = resource_dir_candidates(
            Path::new("/Applications/PraisonAI.app/Contents/MacOS/praisonai-desktop"),
            None,
            Platform::Mac,
        );
        let mac_fs = FakeFs::new(&[
            "/Applications/PraisonAI.app/Contents/MacOS/../Resources/engine/cli.py",
            "/repo/src/praisonai-desktop/engine/cli.py",
        ]);
        let mac_got = resolve_cli(None, &mac_dirs, Some(Path::new("/repo")), &mac_fs).unwrap();
        assert_eq!(mac_got.origin, Origin::Resource);

        let linux_dirs = resource_dir_candidates(
            Path::new("/usr/bin/praisonai-desktop"),
            None,
            Platform::Linux,
        );
        let linux_fs = FakeFs::new(&["/usr/lib/PraisonAI/engine/cli.py"]);
        let linux_got = resolve_cli(None, &linux_dirs, Some(Path::new("/repo")), &linux_fs).unwrap();
        assert_eq!(linux_got.origin, Origin::Resource);

        let win_dirs = resource_dir_candidates(
            Path::new("/Users/me/AppData/Local/PraisonAI/praisonai-desktop.exe"),
            None,
            Platform::Windows,
        );
        assert_eq!(
            win_dirs,
            vec![PathBuf::from("/Users/me/AppData/Local/PraisonAI")]
        );

        let dev_fs = FakeFs::new(&["/repo/src/praisonai-desktop/engine/cli.py"]);
        let dev_got = resolve_cli(None, &[], Some(Path::new("/repo")), &dev_fs).unwrap();
        assert_eq!(dev_got.origin, Origin::Checkout);
    }

    fn s(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| (*a).to_string()).collect()
    }

    #[test]
    fn cli_dispatch_allowlist_accepts_equals_form_global_flags() {
        assert!(should_dispatch_cli(&s(&["--home=/tmp/p", "doctor"])));
        assert!(should_dispatch_cli(&s(&["--port=8765", "doctor"])));
        assert!(should_dispatch_cli(&s(&["--timeout=5", "doctor"])));
        assert!(should_dispatch_cli(&s(&["--format=json", "--version"])));
        assert!(should_dispatch_cli(&s(&["--format=text", "doctor"])));
        assert!(!should_dispatch_cli(&s(&["--unknown=1"])));
    }

    #[test]
    fn expand_tilde_handles_bare_and_prefixed_paths() {
        let home = Some(Path::new("/Users/me"));
        assert_eq!(expand_tilde(Path::new("~"), home), PathBuf::from("/Users/me"));
        assert_eq!(
            expand_tilde(Path::new("~/alt/data"), home),
            PathBuf::from("/Users/me/alt/data")
        );
        assert_eq!(
            expand_tilde(Path::new("~other/data"), home),
            PathBuf::from("~other/data")
        );
        assert_eq!(
            expand_tilde(Path::new("/abs/path"), home),
            PathBuf::from("/abs/path")
        );
        assert_eq!(
            expand_tilde(Path::new("~/alt"), None),
            PathBuf::from("~/alt")
        );
    }

    #[test]
    fn parse_cli_dispatch_handles_version_with_leading_and_trailing_flags() {
        assert_eq!(
            parse_cli_dispatch(&s(&["--version"])),
            CliDispatchAction::Version { json: false }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["-V"])),
            CliDispatchAction::Version { json: false }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--json", "--version"])),
            CliDispatchAction::Version { json: true }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--version", "--json"])),
            CliDispatchAction::Version { json: true }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--format", "json", "--version"])),
            CliDispatchAction::Version { json: true }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--format=json", "--version"])),
            CliDispatchAction::Version { json: true }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--version", "--format=json"])),
            CliDispatchAction::Version { json: true }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--format=text", "--version"])),
            CliDispatchAction::Version { json: false }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--home=/tmp/x", "--format=json", "-V"])),
            CliDispatchAction::Version { json: true }
        );
        // Invalid format falls through to Python argparse for error reporting.
        assert_eq!(
            parse_cli_dispatch(&s(&["--format=yaml", "--version"])),
            CliDispatchAction::Python { home: None }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--version", "--help"])),
            CliDispatchAction::Python { home: None }
        );
    }

    #[test]
    fn parse_cli_dispatch_handles_open_with_leading_flags() {
        assert_eq!(
            parse_cli_dispatch(&s(&["open"])),
            CliDispatchAction::Open { home: None, help: false }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["open", "--help"])),
            CliDispatchAction::Open { home: None, help: true }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--home", "/tmp/p", "open"])),
            CliDispatchAction::Open {
                home: Some(PathBuf::from("/tmp/p")),
                help: false,
            }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--home=/tmp/p", "open"])),
            CliDispatchAction::Open {
                home: Some(PathBuf::from("/tmp/p")),
                help: false,
            }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--home=~/custom", "open", "-h"])),
            CliDispatchAction::Open {
                home: Some(PathBuf::from("~/custom")),
                help: true,
            }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--port=8765", "open"])),
            CliDispatchAction::Open { home: None, help: false }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["--home=~/custom", "doctor"])),
            CliDispatchAction::Python {
                home: Some(PathBuf::from("~/custom")),
            }
        );
        assert_eq!(
            parse_cli_dispatch(&s(&["doctor", "--", "--home", "/ignored"])),
            CliDispatchAction::Python { home: None }
        );
    }

    #[test]
    fn resolve_cli_python_allows_non_venv_override_and_fails_loudly_when_missing() {
        let fs = FakeFs::new(&[
            "/usr/bin/python3",
            "/Users/me/custom/python3",
            "/Users/me/Library/Application Support/PraisonAI/venv/bin/python3",
        ]);
        // Non-venv PRAISONAI_PYTHON succeeds directly.
        let got = resolve_cli_python(
            None,
            Some(Path::new("/Users/me/Library/Application Support/PraisonAI")),
            Some(Path::new("/usr/bin/python3")),
            None,
            Some(Path::new("/Users/me")),
            None,
            Platform::Mac,
            &fs,
        )
        .unwrap();
        assert_eq!(got, PathBuf::from("/usr/bin/python3"));

        // Tilde-expanded PRAISONAI_PYTHON works.
        let got_tilde = resolve_cli_python(
            None,
            None,
            Some(Path::new("~/custom/python3")),
            None,
            Some(Path::new("/Users/me")),
            None,
            Platform::Mac,
            &fs,
        )
        .unwrap();
        assert_eq!(got_tilde, PathBuf::from("/Users/me/custom/python3"));

        // Missing PRAISONAI_PYTHON fails loudly instead of falling back.
        let err = resolve_cli_python(
            None,
            Some(Path::new("/Users/me/Library/Application Support/PraisonAI")),
            Some(Path::new("~/does-not-exist/python3")),
            None,
            Some(Path::new("/Users/me")),
            Some("/usr/bin"),
            Platform::Mac,
            &fs,
        )
        .unwrap_err();
        assert!(err.contains("PRAISONAI_PYTHON"), "{err}");
        assert!(
            err.replace('\\', "/")
                .contains("/Users/me/does-not-exist/python3"),
            "{err}"
        );
    }

    #[test]
    fn resolve_cli_python_checks_home_override_then_default_then_checkout_then_system() {
        let fs_home = FakeFs::new(&[
            "/Users/me/alt/venv/bin/python3",
            "/Users/me/Library/Application Support/PraisonAI/venv/bin/python3",
            "/usr/bin/python3",
        ]);
        let got = resolve_cli_python(
            Some(Path::new("~/alt")),
            Some(Path::new("/Users/me/Library/Application Support/PraisonAI")),
            None,
            None,
            Some(Path::new("/Users/me")),
            Some("/usr/bin"),
            Platform::Mac,
            &fs_home,
        )
        .unwrap();
        assert_eq!(got, PathBuf::from("/Users/me/alt/venv/bin/python3"));

        // Empty --home falls back to default data dir venv.
        let fs_default = FakeFs::new(&[
            "/Users/me/Library/Application Support/PraisonAI/venv/bin/python3",
            "/usr/bin/python3",
        ]);
        let got_default = resolve_cli_python(
            Some(Path::new("/tmp/empty-home")),
            Some(Path::new("/Users/me/Library/Application Support/PraisonAI")),
            None,
            None,
            Some(Path::new("/Users/me")),
            Some("/usr/bin"),
            Platform::Mac,
            &fs_default,
        )
        .unwrap();
        assert_eq!(
            got_default,
            PathBuf::from("/Users/me/Library/Application Support/PraisonAI/venv/bin/python3")
        );

        // Fresh pre-venv install falls back to PATH python3.
        let fs_path = FakeFs::new(&["/opt/custom/bin/python3", "/usr/bin/python3"]);
        let got_path = resolve_cli_python(
            Some(Path::new("/tmp/empty-home")),
            Some(Path::new("/Users/me/Library/Application Support/PraisonAI")),
            None,
            None,
            Some(Path::new("/Users/me")),
            Some("/opt/custom/bin:/usr/bin"),
            Platform::Mac,
            &fs_path,
        )
        .unwrap();
        assert_eq!(got_path, PathBuf::from("/opt/custom/bin/python3"));

        // Fresh install with empty PATH still finds standard Unix python3.
        let fs_std = FakeFs::new(&["/opt/homebrew/bin/python3"]);
        let got_std = resolve_cli_python(
            None,
            Some(Path::new("/Users/me/Library/Application Support/PraisonAI")),
            None,
            None,
            Some(Path::new("/Users/me")),
            None,
            Platform::Mac,
            &fs_std,
        )
        .unwrap();
        assert_eq!(got_std, PathBuf::from("/opt/homebrew/bin/python3"));

        // Nothing anywhere returns an actionable error.
        let fs_empty = FakeFs::new(&[]);
        let err = resolve_cli_python(
            None,
            Some(Path::new("/Users/me/Library/Application Support/PraisonAI")),
            None,
            None,
            Some(Path::new("/Users/me")),
            None,
            Platform::Mac,
            &fs_empty,
        )
        .unwrap_err();
        assert!(err.contains("PRAISONAI_PYTHON"), "{err}");
    }

    #[test]
    fn resolve_cli_python_windows_path_skips_windows_apps_stub() {
        let fs = FakeFs::new(&[
            "C:/Users/me/AppData/Local/Microsoft/WindowsApps/python.exe",
            "C:/Python312/python.exe",
        ]);
        let got = resolve_cli_python(
            None,
            Some(Path::new("C:/Users/me/AppData/Roaming/PraisonAI")),
            None,
            None,
            Some(Path::new("C:/Users/me")),
            Some("C:/Users/me/AppData/Local/Microsoft/WindowsApps;C:/Python312"),
            Platform::Windows,
            &fs,
        )
        .unwrap();
        assert_eq!(got, PathBuf::from("C:/Python312/python.exe"));
    }
}
