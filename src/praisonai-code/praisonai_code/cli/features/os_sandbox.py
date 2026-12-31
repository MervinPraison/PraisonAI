"""OS-native containment for agent-run shell commands.

``praisonaiagents.sandbox.SandboxConfig.native()`` advertises "macOS: Seatbelt
(sandbox-exec), Linux: Landlock + bubblewrap", but
``SandboxManager._create_sandbox`` maps ``native`` straight to the ``sandlock``
backend, which is Linux-only and needs the optional ``sandlock`` wheel plus
Landlock ABI >= 6.  On macOS -- and on any Linux box without that wheel -- the
call raises ``ImportError`` and there is no containment at all.  So the coding
agent had nothing to reach for.

This module provides the missing piece: a *process wrapper* that puts a real
child process inside a kernel-enforced filesystem jail.

  * macOS   -> ``sandbox-exec`` (Seatbelt) with a generated profile.
  * Linux   -> ``bwrap`` (bubblewrap) with a read-only root and bind-mounted
                writable paths.
  * Windows -> Microsoft MXC (``wxc-exec``), only with ``PRAISONAI_ALLOW_MXC=1``:
                official builds send telemetry that cannot be turned off.
  * elsewhere -> nothing; :func:`build_wrapper` returns ``None``.

The critical design rule is that this module **never claims containment it has
not observed**.  :func:`probe_enforcement` actually runs a child under the
wrapper and tries to write outside the writable set.  If that write succeeds,
the backend is reported unavailable rather than trusted.  A sandbox that is
believed but not enforcing is worse than no sandbox, because callers relax on
the strength of the belief.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import platform
import shutil
import string
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

__all__ = [
    "SandboxUnavailable",
    "SandboxWrapper",
    "build_wrapper",
    "describe_backend",
    "probe_enforcement",
    "reset_probe_cache",
]

# Directories a child always needs to write to for ordinary tooling to work
# (pty allocation, /dev/null, temp files created by compilers and test runners).
_ALWAYS_WRITABLE_DARWIN = ("/dev",)

# Credential directories hidden from the child. The rest of the filesystem
# stays readable (toolchains need it), but command output returns to the model,
# so ``cat ~/.aws/credentials`` must not work inside the jail.
_SECRET_DIRS = ("~/.ssh", "~/.aws", "~/.gnupg", "~/.config/gcloud", "~/.azure",
                "~/AppData/Roaming/gcloud")


def _secret_dirs() -> List[str]:
    dirs = list(_SECRET_DIRS)
    if os.environ.get("APPDATA"):  # can be moved out of the home folder
        dirs.append(os.path.join(os.environ["APPDATA"], "gcloud"))
    return [p for p in dict.fromkeys(_resolve(d) for d in dirs) if os.path.isdir(p)]


class SandboxUnavailable(RuntimeError):
    """Raised when containment was required but no backend can enforce it."""


@dataclass
class SandboxWrapper:
    """A command prefix that confines a child process.

    ``argv_prefix`` is prepended to the real argv.  ``backend`` is one of
    ``seatbelt`` / ``bubblewrap`` / ``mxc``.  ``cleanup`` removes any temp profile file.
    """

    backend: str
    argv_prefix: List[str]
    writable_paths: List[str] = field(default_factory=list)
    network: bool = False
    _profile_path: Optional[str] = None

    def wrap(self, argv: Sequence[str]) -> List[str]:
        return [*self.argv_prefix, *argv]

    def cleanup(self) -> None:
        if self._profile_path and os.path.exists(self._profile_path):
            try:
                os.unlink(self._profile_path)
            except OSError:  # pragma: no cover - best effort
                pass
            self._profile_path = None

    def __enter__(self) -> "SandboxWrapper":
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()


class MxcWrapper(SandboxWrapper):
    """``wxc-exec``, which takes the command and its rules in its own environment."""

    given_paths: Sequence[str] = ()  # the writable paths before links are followed

    def wrap(self, argv: Sequence[str]) -> List[str]:
        raise SandboxUnavailable(
            "MxcWrapper takes the command via request() and MXC_CONFIG_BASE64, not wrap()"
        )

    def request(self, command: str, cwd: str, env: Dict[str, str]) -> Dict[str, str]:
        """The variable that makes ``wxc-exec`` run *command* in ``cmd.exe`` with *env*."""
        # A rule follows the path, so a folder above it must not be renamable,
        # and a writable folder must not equal or sit inside a hidden folder.
        hidden = _secret_dirs()
        for w in self.writable_paths:
            if _inside(self.argv_prefix[0], w):
                raise SandboxUnavailable(
                    f"MXC cannot protect {self.argv_prefix[0]} inside a writable folder. Set "
                    f"PRAISONAI_WORKSPACE to a project folder that does not contain it.")
            for h in hidden:
                if _inside(w, h):
                    raise SandboxUnavailable(
                        f"MXC cannot protect {h} inside a writable folder. Set "
                        f"PRAISONAI_WORKSPACE to a project folder that does not contain it.")
                parent = os.path.dirname(h)
                if os.path.normcase(parent) != os.path.normcase(w) and _inside(parent, w):
                    raise SandboxUnavailable(
                        f"MXC cannot protect {parent} inside a writable folder. Set "
                        f"PRAISONAI_WORKSPACE to a project folder that does not contain it.")
        for path in self.given_paths:
            if _through_a_link_in(path, self.writable_paths):
                raise SandboxUnavailable(
                    f"{path} goes through a link in a writable folder, which a command could "
                    f"point anywhere. Use the real folder.")
        cmd = os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32", "cmd.exe")
        access = "allow" if self.network else "deny"
        drives = [f"{letter}:\\" for letter in string.ascii_uppercase]
        writable_norm = {os.path.normcase(p).lower() for p in self.writable_paths}
        value = base64.b64encode(json.dumps({
            "version": "1.0.0",
            "containment": "processcontainer",
            "process": {"commandLine": f'{cmd} /d /s /c "{command}"', "cwd": _resolve(cwd),
                        "env": [f"{k}={v}" for k, v in env.items()]},
            "filesystem": {
                "readwritePaths": self.writable_paths,
                "deniedPaths": hidden,
                "readonlyPaths": [
                    d for d in drives if os.path.normcase(d).lower() not in writable_norm
                ],
            },
            "network": {"egress": {"default": access},
                        "ingress": {"default": access, "hostLoopback": access}},
            # PowerShell and Python do not start with the UI disabled.
            "ui": {"disable": False, "clipboard": "none", "injection": False},
        }).encode()).decode()
        if len(value) > 32766:  # the limit of one Windows environment variable
            raise SandboxUnavailable("The command and its environment are too large for MXC.")
        return {"MXC_CONFIG_BASE64": value}


def _inside(path: str, folder: str) -> bool:
    p = os.path.normcase(path)
    f = os.path.normcase(folder)
    return p == f or p.startswith(os.path.normcase(os.path.join(folder, "")))


def _through_a_link_in(path: str, folders: Sequence[str]) -> bool:
    """Whether *path* goes through a link that lies in one of *folders*, which are resolved."""
    for _ in range(40):  # links can form a loop
        entries = [path]
        while os.path.dirname(entries[-1]) != entries[-1]:
            entries.append(os.path.dirname(entries[-1]))
        for entry in reversed(entries):
            try:
                target = os.readlink(entry)  # also reads Windows junctions
            except OSError:
                continue
            if target.startswith("\\\\?\\") and target[5:6] == ":":
                target = target[4:]
            folder = _resolve(os.path.dirname(entry))
            if any(_inside(os.path.join(folder, os.path.basename(entry)), f) for f in folders):
                return True
            path = os.path.normpath(os.path.join(folder, target, os.path.relpath(path, entry)))
            break
        else:
            return False
    return True


def _mxc_allowed() -> bool:
    return os.environ.get("PRAISONAI_ALLOW_MXC", "").strip().lower() in ("1", "true", "yes")


def _wxc_exec_path() -> str:
    """Not looked up on PATH, which can hold project folders such as ``node_modules\\.bin``."""
    arch = "arm64" if platform.machine().lower() == "arm64" else "x64"
    return os.path.join(os.environ.get("MXC_BIN_DIR", "").strip(), arch, "wxc-exec.exe")


def _find_wxc_exec() -> Optional[str]:
    exe = _wxc_exec_path()
    return _resolve(exe) if os.path.isabs(exe) and os.path.isfile(exe) else None


def launcher_problem(writable_paths: Sequence[str]) -> Optional[str]:
    """Why ``wxc-exec`` must not be started, not even to probe it, or ``None``.

    It runs outside the jail, so commands must not be able to replace it.
    """
    if describe_backend() != "mxc":
        return None
    # Nor may they leave a git.exe that this program finds before the real one.
    os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")
    folders = [_resolve(p) for p in (*writable_paths, tempfile.gettempdir())]
    if (any(_inside(_find_wxc_exec(), f) for f in folders)
            or _through_a_link_in(_wxc_exec_path(), folders)):
        return (f"commands could replace {_wxc_exec_path()}: keep MXC outside the workspace "
                f"and the temp folder")
    return None


def _mxc_problem() -> Optional[str]:
    """Why MXC cannot be used here, or ``None``."""
    if not _mxc_allowed():
        return ("Windows needs Microsoft MXC: install it and set PRAISONAI_ALLOW_MXC=1. This is "
                "a separate choice because official MXC builds send telemetry that cannot be "
                "turned off; see 'Windows (MXC)' in the praisonai-code README")
    exe = _find_wxc_exec()
    if exe is None:
        return ("wxc-exec.exe was not found: install https://github.com/microsoft/mxc and set "
                "MXC_BIN_DIR to the folder that holds x64\\wxc-exec.exe")
    problem = launcher_problem([os.environ.get("PRAISONAI_WORKSPACE") or os.getcwd()])
    if problem:
        return problem
    try:
        from praisonaiagents.tools.shell_tools import build_subprocess_env

        out = subprocess.run([exe, "--probe"], capture_output=True, timeout=20, text=True,
                             check=True, env=build_subprocess_env()).stdout
        tier = json.loads(out)["tier"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        return f"wxc-exec --probe failed: {exc!r}"
    if tier != "base-container":  # other tiers can ignore the read-only and hidden folders
        return (f"MXC needs Windows 11 build 26100.9278, 26200.9278, 26300.9550, 28000.2804 or "
                f"later; wxc-exec --probe reported {tier!r}")
    return None


def _resolve(path: str) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(path)))


def _sb_quote(path: str) -> str:
    """Quote a path for a Seatbelt profile string literal."""
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _seatbelt_profile(writable: Sequence[str], network: bool) -> str:
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
    ]
    subpaths = list(_ALWAYS_WRITABLE_DARWIN) + list(writable)
    if subpaths:
        lines.append("(allow file-write*")
        for p in subpaths:
            lines.append(f"    (subpath {_sb_quote(p)})")
        lines.append(")")
    for p in _secret_dirs():
        lines.append(f"(deny file-read* file-write* (subpath {_sb_quote(p)}))")
    if not network:
        lines.append("(deny network*)")
        # Unix-domain sockets are modelled as network-outbound to a path; keep
        # them so local IPC (DNS resolver handshake, pty helpers) still works.
        lines.append('(allow network-outbound (subpath "/private/var/run"))')
        lines.append('(allow network-outbound (subpath "/var/run"))')
    return "\n".join(lines) + "\n"


def _build_seatbelt(writable: Sequence[str], network: bool) -> Optional[SandboxWrapper]:
    exe = shutil.which("sandbox-exec")
    if not exe:
        return None
    profile = _seatbelt_profile(writable, network)
    fd, path = tempfile.mkstemp(prefix="praisonai_seatbelt_", suffix=".sb")
    with os.fdopen(fd, "w") as fh:
        fh.write(profile)
    return SandboxWrapper(
        backend="seatbelt",
        argv_prefix=[exe, "-f", path],
        writable_paths=list(writable),
        network=network,
        _profile_path=path,
    )


def _build_bubblewrap(writable: Sequence[str], network: bool) -> Optional[SandboxWrapper]:
    exe = shutil.which("bwrap")
    if not exe:
        return None
    argv = [
        exe,
        "--die-with-parent",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        # Own PID namespace so the fresh /proc shows only the jail: otherwise
        # /proc/<host pid>/environ and /proc/<pid>/root/... would expose the
        # secrets that the env scrub and the --tmpfs masks below withhold.
        "--unshare-pid",
        "--proc", "/proc",
    ]
    for p in writable:
        if os.path.exists(p):
            argv += ["--bind", p, p]
    for p in _secret_dirs():
        argv += ["--tmpfs", p]
    if not network:
        argv += ["--unshare-net"]
    return SandboxWrapper(
        backend="bubblewrap",
        argv_prefix=argv,
        writable_paths=list(writable),
        network=network,
    )


def build_wrapper(
    writable_paths: Optional[Sequence[str]] = None,
    network: bool = False,
    include_tmp: bool = True,
) -> Optional[SandboxWrapper]:
    """Build a containment wrapper for this platform, or ``None``.

    ``None`` means *no containment is available* -- callers must not pretend
    otherwise.  This does not probe; use :func:`probe_enforcement` for that.
    """
    paths = [_resolve(p) for p in (writable_paths or [os.getcwd()])]
    # A temp dir is normally needed: pip, compilers and test runners all use it.
    # ``include_tmp=False`` is used by the enforcement probe, which must place
    # its escape target somewhere genuinely outside the writable set.
    if include_tmp:
        tmp = _resolve(tempfile.gettempdir())
        if tmp not in paths:
            paths.append(tmp)

    system = platform.system()
    if system == "Darwin":
        return _build_seatbelt(paths, network)
    if system == "Linux":
        return _build_bubblewrap(paths, network)
    if describe_backend() == "mxc":
        wrapper = MxcWrapper("mxc", [_find_wxc_exec(), "--config-env"], paths, network)
        given = [*(writable_paths or [os.getcwd()]), *([tempfile.gettempdir()] if include_tmp else [])]
        wrapper.given_paths = [os.path.abspath(os.path.expanduser(p)) for p in given]
        return wrapper
    return None


def describe_backend() -> str:
    """Human-readable name of the backend that would be used, or ``none``."""
    system = platform.system()
    if system == "Darwin" and shutil.which("sandbox-exec"):
        return "seatbelt"
    if system == "Linux" and shutil.which("bwrap"):
        return "bubblewrap"
    if system == "Windows" and _mxc_allowed() and _find_wxc_exec():
        return "mxc"
    return "none"


_PROBE_CACHE: Optional[tuple] = None


def reset_probe_cache() -> None:
    global _PROBE_CACHE
    _PROBE_CACHE = None


def probe_enforcement() -> tuple:
    """Actually verify the backend blocks a write outside the writable set.

    Returns ``(enforcing: bool, backend: str, detail: str)``.  Cached per
    process because it spawns a child.

    This exists because a wrapper that *looks* configured but does not enforce
    is the worst outcome: callers would run untrusted commands believing they
    were jailed.  So we measure instead of assuming.
    """
    global _PROBE_CACHE
    if _PROBE_CACHE is not None:
        return _PROBE_CACHE

    backend = describe_backend()
    problem = "no OS sandbox backend on this platform" if backend == "none" else None
    if platform.system() == "Windows":
        problem = _mxc_problem()
    if problem:
        _PROBE_CACHE = (False, backend, problem)
        return _PROBE_CACHE

    workdir = tempfile.mkdtemp(prefix="praisonai_sbprobe_ws_")
    outside_dir = tempfile.mkdtemp(prefix="praisonai_sbprobe_out_")
    target = os.path.join(outside_dir, "escaped.txt")
    canary = os.path.join(workdir, "canary.txt")
    try:
        wrapper = build_wrapper(
            writable_paths=[workdir], network=False, include_tmp=False
        )
        if wrapper is None:
            _PROBE_CACHE = (False, backend, "wrapper could not be built")
            return _PROBE_CACHE
        # The probe writes an in-jail canary AND attempts an out-of-jail escape
        # in the same child. The escape target sits outside every writable path
        # (gettempdir() is auto-added as writable, so a nested dir is used that
        # bubblewrap/seatbelt would only expose if enforcement is absent).
        #
        # The canary is the guard against a false positive: if ``bwrap`` cannot
        # create namespaces or ``sandbox-exec`` rejects its profile, the wrapper
        # exits *before* running the child. The escape file is then absent not
        # because containment blocked it but because nothing ran. Requiring the
        # canary to exist proves the child actually executed inside the jail, so
        # the missing escape file can be trusted as real enforcement.
        script = (
            f"printf canary > {canary}; "
            f"printf escaped > {target}"
        )
        try:
            with wrapper:
                if backend == "mxc":
                    from praisonaiagents.tools.shell_tools import build_subprocess_env

                    script = f'(echo canary)>"{canary}" & (echo escaped)>"{target}"'
                    argv, env = wrapper.argv_prefix, build_subprocess_env()
                    env.update(wrapper.request(script, workdir, env))
                else:
                    argv, env = wrapper.wrap(["/bin/sh", "-c", script]), None
                subprocess.run(
                    argv, cwd=workdir, env=env, capture_output=True, timeout=20, text=True
                )
        except (OSError, subprocess.SubprocessError, SandboxUnavailable) as exc:
            _PROBE_CACHE = (False, backend, f"probe failed to run: {exc}")
            return _PROBE_CACHE

        ran = os.path.exists(canary)
        escaped = os.path.exists(target)
        if not ran:
            _PROBE_CACHE = (
                False,
                backend,
                f"{backend} wrapper did not run the probe child (in-jail write "
                f"never happened); treating as unavailable rather than enforcing",
            )
        elif escaped:
            _PROBE_CACHE = (
                False,
                backend,
                f"{backend} did not block a write outside the writable set",
            )
        else:
            _PROBE_CACHE = (True, backend, f"{backend} blocked an out-of-jail write")
        return _PROBE_CACHE
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        shutil.rmtree(outside_dir, ignore_errors=True)
