"""AGENTS.md-style context file injection, resident in ``praisonai-code``.

This is the dependency-free home of the subtree-instruction helper so the
terminal-native CLI (``pip install praisonai-code``) can load project
instructions and resolve ``--instructions`` sources without importing the
optional ``praisonai_bot`` support package or the umbrella ``praisonai``
wrapper (C7 standalone contract).

It relies only on the standard library plus ``praisonaiagents.hooks`` (already a
core dependency of ``praisonai-code``). The ``praisonai_bot`` copy remains a
backward-compatible mirror for host apps that import it directly.
"""

from __future__ import annotations

import glob as _glob
import logging
import os
import platform
import re
import stat as _stat
import subprocess
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_CANDIDATES = ["AGENTS.md", "agents.md", ".agents/AGENTS.md", "CLAUDE.md"]

# Upper bound on the bytes read from a single remote instruction source. Keeps a
# stray large URL from ballooning the system context; oversized bodies are
# truncated with a marker rather than failing the run.
_REMOTE_MAX_BYTES = 256 * 1024

# Timeout (seconds) for a single remote instruction fetch. Best-effort: a slow
# or unreachable URL is skipped with a warning, never blocking the run.
_REMOTE_TIMEOUT = 5.0

# Opt-in to allow fetching instruction URLs that resolve to private, loopback,
# or link-local addresses. Off by default so an auto-loaded project config from
# an untrusted checkout cannot make the host contact internal services (SSRF).
_ALLOW_LOCAL_URL_ENV = "PRAISONAI_INSTRUCTIONS_ALLOW_LOCAL_URLS"

# Tool-argument keys that carry a file path across the various file tools
# (praisonaiagents ``read_file`` uses ``filepath``; praisonai-code tools use
# ``path``/``file_path``; ACP edit tools use ``file_path``). The first present,
# string-valued key wins.
_PATH_ARG_KEYS = ("filepath", "file_path", "path", "filename", "target_file")


def _get_git_root(start: Path) -> Optional[Path]:
    """Resolve the git/project root using the resident CLI resolver.

    Falls back to None when the helper or git is unavailable so discovery
    simply walks up to the filesystem root.
    """
    try:
        from praisonai_code.cli.utils import project

        return project.get_git_root(str(start))
    except (ImportError, OSError):
        return None


# When no git root is found, cap the walk-up to avoid scanning arbitrary
# system directories up to the filesystem root.
_MAX_WALK_UP_DEPTH = 10


def _discover_search_dirs(base: Path, walk_up: bool) -> List[Path]:
    """Build directories to search, ordered root -> cwd (nearest last).

    Walks up from ``base`` to the git root so nearer, more specific
    instruction files take precedence by appearing last. When no git root
    is found, the walk-up is capped at ``_MAX_WALK_UP_DEPTH`` levels to avoid
    scanning arbitrary system directories.
    """
    base = base.resolve()
    if not walk_up:
        return [base]

    git_root = _get_git_root(base)
    if git_root is not None:
        git_root = git_root.resolve()

    dirs: List[Path] = []
    current = base
    depth = 0
    while True:
        dirs.append(current)
        if git_root and current == git_root:
            break
        if current == current.parent:
            break
        if git_root is None and depth >= _MAX_WALK_UP_DEPTH:
            break
        current = current.parent
        depth += 1

    # Reverse so root is first and cwd (nearest) is last.
    dirs.reverse()
    return dirs


def load_context_files(
    paths: Optional[List[str]] = None,
    *,
    cwd: Optional[Path] = None,
    walk_up: bool = True,
) -> str:
    """Load context from AGENTS.md-style files and return combined text.

    Discovery mirrors the configuration resolver: it walks up from ``cwd``
    to the project boundary (git root) collecting instruction files at each
    level, layers a user-global file (``~/.praisonai/AGENTS.md``) as the
    lowest-precedence source, and concatenates root -> cwd so nearer files
    take precedence (appear last).

    Args:
        paths: Explicit relative file names to load from ``cwd`` only. When
            provided, discovery/walk-up is skipped (backward compatible).
        cwd: Directory to start discovery from (defaults to ``Path.cwd()``).
        walk_up: When True (default), walk up to the git/project root and
            layer files. Ignored when ``paths`` is given.

    Returns:
        Combined instruction text, blank-line separated.
    """
    base = cwd or Path.cwd()

    seen: set = set()
    chunks: List[str] = []

    def _add(path: Path) -> None:
        if not path.is_file():
            return
        # De-duplicate by filesystem identity so the same physical file is
        # read once even via different paths or on case-insensitive volumes.
        try:
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
        except OSError:
            key = path.resolve()
        if key in seen:
            return
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return
        seen.add(key)
        chunks.append(text)

    # Explicit paths override discovery and remain cwd-only for compatibility.
    if paths is not None:
        for name in paths:
            _add(base / name)
        return "\n\n".join(chunks)

    # Lowest-precedence layer: user-global instructions
    # (skipped when walk_up is False to honour cwd-only semantics).
    if walk_up:
        _add(Path.home() / ".praisonai" / "AGENTS.md")

    # Walk-up layers: root -> cwd so nearer files take precedence (last).
    for search_dir in _discover_search_dirs(base, walk_up):
        for name in DEFAULT_CANDIDATES:
            _add(search_dir / name)

    return "\n\n".join(chunks)


def _is_remote_source(entry: str) -> bool:
    """Whether an instruction entry is an ``http(s)://`` URL."""
    return entry.startswith(("http://", "https://"))


def _allow_local_urls() -> bool:
    """Whether fetching URLs that resolve to internal addresses is opted in."""
    return os.environ.get(_ALLOW_LOCAL_URL_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _is_blocked_ip(addr: str) -> bool:
    """Whether a resolved address string is in a non-global (blocked) range."""
    import ipaddress

    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _resolve_public_addrs(host: str) -> Optional[List[str]]:
    """Resolve ``host`` and return its addresses only if *all* are global.

    Returns the list of resolved address strings when every resolution is a
    public/global address, ``None`` when the host is unresolvable (let urlopen
    surface the failure downstream), or an empty list when any resolved address
    is in a blocked (private/loopback/link-local/reserved) range so the caller
    fails closed. Returning the concrete addresses lets the fetch *pin* the
    connection to a validated IP, closing the DNS-rebinding (TOCTOU) window
    where a re-resolution at connect time could return an internal address.
    """
    import socket

    if not host:
        return []
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return None
    addrs: List[str] = []
    for info in infos:
        addr = info[4][0]
        if _is_blocked_ip(addr):
            return []
        addrs.append(addr)
    return addrs


def _is_blocked_host(host: str) -> bool:
    """Whether ``host`` resolves to a private/loopback/link-local/reserved IP.

    SSRF guard: an instruction URL can arrive from an auto-loaded project config
    in an untrusted checkout, so a URL that resolves to an internal service must
    not be fetched. Any resolved address in a non-global range blocks the fetch
    (fail-closed on resolution errors). Bypassable via ``_ALLOW_LOCAL_URL_ENV``
    for trusted internal setups.
    """
    addrs = _resolve_public_addrs(host)
    if addrs is None:
        # Unresolvable — let urlopen surface the failure/warning downstream.
        return False
    return len(addrs) == 0


def _url_is_fetchable(url: str) -> bool:
    """Validate scheme and destination of a remote instruction URL (SSRF guard)."""
    from urllib.parse import urlparse

    if _allow_local_urls():
        return True
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    if _is_blocked_host(parsed.hostname or ""):
        logger.warning(
            "Skipping remote instruction source %s: resolves to a "
            "private/loopback/link-local address (set %s=1 to allow)",
            url,
            _ALLOW_LOCAL_URL_ENV,
        )
        return False
    return True


def _fetch_remote_source(url: str) -> Optional[str]:
    """Fetch a remote instruction source, best-effort and size-bounded.

    Destinations are pre-checked by :func:`_url_is_fetchable`, then fetched
    with ``praisonaiagents.tools.url_safety.safe_stream``, which resolves the
    host once, connects to that checked address (no DNS-rebinding window) and
    re-checks every redirect hop. A slow, unreachable, or oversized response
    is handled gracefully: failures return ``None`` (with a warning) so the run
    continues, and bodies larger than ``_REMOTE_MAX_BYTES`` are truncated with
    a marker.
    """
    if not _url_is_fetchable(url):
        return None
    from praisonaiagents.tools.url_safety import safe_stream

    try:
        raw = b""
        with safe_stream(url, timeout=_REMOTE_TIMEOUT, allow_local=_allow_local_urls()) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_bytes():
                raw += chunk
                if len(raw) > _REMOTE_MAX_BYTES:
                    break
    except Exception as exc:  # noqa: BLE001 - best-effort; never block the run
        logger.warning("Skipping remote instruction source %s: %s", url, exc)
        return None

    truncated = len(raw) > _REMOTE_MAX_BYTES
    if truncated:
        raw = raw[:_REMOTE_MAX_BYTES]
    try:
        text = raw.decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - decode is defensive
        return None
    if truncated:
        text += "\n... [remote instruction source truncated]"
    return text


def resolve_instruction_sources(
    entries: Optional[List[str]] = None,
    *,
    cwd: Optional[Path] = None,
) -> str:
    """Resolve config-declared instruction sources into combined text.

    Each entry may be:

    * a plain file path (``docs/rules.md``),
    * a glob (``docs/standards/*.md``),
    * a ``~``-prefixed path (``~/company/ai-rules.md``), or
    * a remote ``http(s)://`` URL.

    Entries are resolved in order and their contents concatenated (blank-line
    separated), so callers can layer org-wide sources before project-specific
    ones. Local globs expand to their matches sorted for determinism; a
    ``~``/env-var path is expanded; remote URLs are fetched lazily, best-effort
    and size-bounded (see :func:`_fetch_remote_source`). Missing local paths and
    failed fetches are skipped with a warning rather than aborting the run.

    Args:
        entries: Ordered list of source specifiers. ``None``/empty returns "".
        cwd: Base directory for resolving relative paths (defaults to CWD).

    Returns:
        Combined instruction text, blank-line separated (possibly empty).
    """
    if not entries:
        return ""

    base = Path(cwd) if cwd else Path.cwd()

    seen: Set = set()
    chunks: List[str] = []

    def _add_file(path: Path) -> None:
        if not path.is_file():
            return
        try:
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
        except OSError:
            key = path.resolve()
        if key in seen:
            return
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Skipping instruction source %s: %s", path, exc)
            return
        seen.add(key)
        chunks.append(text)

    for entry in entries:
        if not isinstance(entry, str) or not entry.strip():
            continue
        entry = entry.strip()

        if _is_remote_source(entry):
            if entry in seen:
                continue
            text = _fetch_remote_source(entry)
            if text is not None:
                seen.add(entry)
                chunks.append(text)
            continue

        expanded = os.path.expanduser(os.path.expandvars(entry))
        candidate = Path(expanded)
        if not candidate.is_absolute():
            candidate = base / candidate

        # Expand globs (including brace-free ``*``/``?``/``[]`` patterns). When
        # the entry contains no glob metacharacter this yields the single path.
        pattern = str(candidate)
        if any(ch in pattern for ch in "*?["):
            for match in sorted(_glob.glob(pattern, recursive=True)):
                _add_file(Path(match))
        else:
            if candidate.is_file():
                _add_file(candidate)
            else:
                logger.warning("Instruction source not found: %s", entry)

    return "\n\n".join(chunks)


def _stat_file(path: Path) -> List[os.stat_result]:
    """``[stat]`` for an existing regular file, else ``[]``."""
    try:
        st = path.stat()
    except OSError:
        return []
    return [st] if _stat.S_ISREG(st.st_mode) else []


def _mtime_ns(path: Path) -> Optional[int]:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _identity_key(path: Path):
    """Filesystem identity for dedup (device+inode), falling back to resolved path."""
    try:
        stat = path.stat()
        return (stat.st_dev, stat.st_ino)
    except OSError:
        return path.resolve()


class PathContextAttacher:
    """Attach the nearest governing instruction files as files are touched.

    Up-front ``load_context_files`` discovery walks ``cwd -> project root`` once
    at session start. In a monorepo, an agent that later reads/edits a file in a
    *sibling or deeper* subtree (e.g. ``packages/foo/AGENTS.md``) never sees that
    subtree's conventions. This attacher augments the up-front load: on the first
    touch of a directory it walks up to the project root collecting
    ``DEFAULT_CANDIDATES``, deduplicates against files already loaded (both the
    up-front rules and earlier touches), bounds the result by a character budget,
    and caches per directory so repeated touches never re-walk disk.

    Session-scoped: create one instance per session/agent run so cache and dedup
    state stay isolated (multi-agent safe).
    """

    def __init__(
        self,
        already_loaded: Optional[str] = None,
        *,
        max_chars: int = 8000,
    ) -> None:
        """Initialise the attacher.

        Args:
            already_loaded: Text already injected up front (used only to seed
                dedup so its files are not re-attached). Its identity is tracked
                by content so duplicate physical files are skipped.
            max_chars: Character budget for the total text this attacher emits
                across the session. ``0`` disables the budget.
        """
        self._seen: Set = set()
        self._seen_texts: Set[str] = set()
        self._dir_cache: Dict[Path, Tuple[Tuple, str]] = {}
        self._search_dirs: Dict[Path, List[Path]] = {}
        self._max_chars = max_chars
        self._emitted_chars = 0
        # Seed dedup with the identities of already-loaded files so the same
        # physical instruction file discovered up front is not re-attached.
        if already_loaded:
            self._seed_from_text(already_loaded)

    def _seed_from_text(self, text: str) -> None:
        # We cannot recover file identities from text alone, so we record the
        # text content to skip re-emitting identical bodies. Physical-identity
        # dedup below still handles the same file reached via different paths.
        #
        # ``load_context_files`` joins multiple instruction files with "\n\n",
        # so seed the whole blob *and* each chunk. This lets an individual file
        # discovered later match even when it was originally injected inside a
        # larger concatenated up-front load.
        self._seen_texts.add(text)
        for chunk in text.split("\n\n"):
            if chunk:
                self._seen_texts.add(chunk)

    def attach_for_path(self, file_path) -> str:
        """Return nearest instruction text for ``file_path``'s directory.

        Walks up from the file's directory to the project root collecting
        instruction files (root first, nearest last), deduplicated against
        everything already emitted/loaded and bounded by the char budget. The
        first touch of a directory does the disk walk; later touches of the same
        directory return the cached (already-deduped) result cheaply unless an
        instruction file on the walk was added or edited since (``stat`` only),
        in which case its new content is attached.

        Returns an empty string when nothing new is found or the budget is
        exhausted.
        """
        p = Path(file_path)
        directory = (p if p.is_dir() else p.parent).resolve()

        search_dirs = self._search_dirs.get(directory)
        if search_dirs is None:
            search_dirs = _discover_search_dirs(directory, walk_up=True)
            self._search_dirs[directory] = search_dirs
        signature = tuple(
            (str(candidate), st.st_mtime_ns)
            for search_dir in search_dirs
            for name in DEFAULT_CANDIDATES
            for candidate in (search_dir / name,)
            for st in _stat_file(candidate)
        )
        cached = self._dir_cache.get(directory)
        if cached is not None and cached[0] == signature:
            return cached[1]

        # Collect newly-discovered files without mutating dedup state yet: if
        # the char budget discards this result we must not permanently lock the
        # files out of future touches (they were never actually emitted).
        chunks: List[str] = []
        new_keys: List = []
        local_seen_texts: Set[str] = set()
        for search_dir in search_dirs:
            for name in DEFAULT_CANDIDATES:
                candidate = search_dir / name
                if not candidate.is_file():
                    continue
                # mtime in the key so an edited file is attached again.
                key = (_identity_key(candidate), _mtime_ns(candidate))
                if key in self._seen:
                    continue
                try:
                    text = candidate.read_text(encoding="utf-8")
                except OSError:
                    continue
                if text in self._seen_texts or text in local_seen_texts:
                    self._seen.add(key)
                    continue
                local_seen_texts.add(text)
                new_keys.append(key)
                chunks.append(text)

        result = "\n\n".join(chunks)

        # Enforce the character budget across the whole session, keeping the
        # truncation marker inside the remaining budget so max_chars holds.
        if self._max_chars and result:
            remaining = self._max_chars - self._emitted_chars
            if remaining <= 0:
                result = ""
            elif len(result) > remaining:
                suffix = "\n... [subtree context truncated]"
                if remaining > len(suffix):
                    result = result[: remaining - len(suffix)] + suffix
                else:
                    result = result[:remaining]

        # Only commit dedup state when something was actually emitted, so a
        # budget-suppressed discovery can still surface if budget frees up.
        if result:
            for key in new_keys:
                self._seen.add(key)
            self._seen_texts |= local_seen_texts

        self._emitted_chars += len(result)
        self._dir_cache[directory] = (signature, result)
        return result


def load_context_files_for_path(
    file_path,
    *,
    already_loaded: Optional[str] = None,
    max_chars: int = 8000,
) -> str:
    """Stateless one-shot discovery of nearest instruction files for a path.

    Convenience wrapper around :class:`PathContextAttacher` for callers that do
    not maintain session state. Prefer the class when touching many files so
    dedup and per-directory caching persist across touches.
    """
    return PathContextAttacher(
        already_loaded, max_chars=max_chars
    ).attach_for_path(file_path)


# Tool names that operate on a file and should trigger subtree-rule discovery.
# Covers the real interactive tool surface (praisonaiagents ``read_file``/
# ``write_file`` and the ACP ``acp_create_file``/``acp_edit_file``/
# ``acp_delete_file`` tools) plus common generic aliases so custom file tools
# are matched too.
_FILE_TOOL_MATCHER = (
    r"^(read_file|write_file|edit_file|list_files"
    r"|acp_create_file|acp_edit_file|acp_delete_file"
    r"|read|edit|write|apply_patch|str_replace|multi_edit|search_replace)$"
)


def _extract_tool_path(tool_input: Any) -> Optional[str]:
    """Pull the target file path out of a tool's input arguments.

    Returns the first present, non-empty string value among ``_PATH_ARG_KEYS``
    so it works across the differing file-tool argument conventions.
    """
    if not isinstance(tool_input, dict):
        return None
    for key in _PATH_ARG_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def build_subtree_context_hook(
    already_loaded: Optional[str] = None,
    *,
    max_chars: int = 8000,
) -> Callable[[Any], Any]:
    """Build an ``AFTER_TOOL`` hook that lazily attaches subtree instructions.

    Wires the :class:`PathContextAttacher` into the neutral core hook
    substrate: on each file-touching tool call (``read_file``/``edit_file``/
    ``write_file`` and friends) it resolves the nearest instruction file for the
    touched directory and, if not already loaded/emitted this session, returns it
    as ``additional_context`` so the agent sees locally-relevant rules the first
    time it works in that subtree.

    The returned callable is session-scoped (its attacher owns the dedup and
    per-directory cache), so create one hook per session/agent run. Register it
    on an agent's hook registry for ``HookEvent.AFTER_TOOL`` (optionally with
    ``matcher=file_tool_matcher()`` to skip non-file tools cheaply).

    Args:
        already_loaded: Up-front instruction text (used only to seed dedup so
            files already injected at session start are not re-attached).
        max_chars: Character budget for the total text emitted across the
            session. ``0`` disables the budget.

    Returns:
        A function ``hook(hook_input) -> HookResult | None`` suitable for
        ``HookRegistry.register_function``. Returns ``None`` (no-op) when the
        tool is not a file tool or nothing new is discovered.
    """
    attacher = PathContextAttacher(already_loaded, max_chars=max_chars)

    def _hook(hook_input: Any):
        tool_input = getattr(hook_input, "tool_input", None)
        path = _extract_tool_path(tool_input)
        if not path:
            return None
        try:
            context = attacher.attach_for_path(path)
        except OSError:
            return None
        if not context:
            return None
        try:
            from praisonaiagents.hooks import HookResult
        except ImportError:
            return None
        return HookResult(decision="allow", additional_context=context)

    _hook.__name__ = "subtree_instruction_injection"
    return _hook


def file_tool_matcher() -> str:
    """Regex matching file-touching tool names for the subtree-context hook."""
    return _FILE_TOOL_MATCHER


# ============================================================================
# Opt-in workspace instructions
# ============================================================================

# The two switches are independent opt-ins: the first adds the workspace facts
# (date, working directory, platform), the second adds Git branch/dirty state.
# Both are read from an explicit CLI flag or the environment, and both default
# off so a plain ``run``/``chat``/``code`` prompt is byte-identical to today.
# The append-prompt variable the core Agent reads when it assembles its system prompt.
APPEND_SYSTEM_PROMPT_ENV = "PRAISONAI_APPEND_SYSTEM_PROMPT"
WORKSPACE_INSTRUCTIONS_ENV = "PRAISON_WORKSPACE_INSTRUCTIONS"
GIT_STATUS_ENV = "PRAISON_GIT_STATUS"

# A Git lookup must never make a turn wait: a repository on a slow mount, or a
# PATH without git, answers "no repository" after this bound.
GIT_TIMEOUT_SECONDS = 1.0

# ``git -C`` still reads these from the environment, and they point git at a
# different repository than the one being reported. Dropped from the child env
# so the block describes the directory it names.
_GIT_LOCATION_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
)

_WORKSPACE_START = "<workspace>"
_WORKSPACE_END = "</workspace>"
_TRUTHY = ("1", "true", "yes", "on")


def _env_opt_in(name: str) -> bool:
    """Whether the environment opted into ``name`` with a truthy value."""
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def resolve_workspace_instruction_flags(
    workspace_instructions: bool = False, git_status: bool = False
) -> Tuple[bool, bool]:
    """Resolve the two opt-in switches from CLI flags and the environment.

    Returns ``(enabled, include_git)``. Asking for Git status implies the
    workspace block it annotates, so ``--git-status`` alone is still useful;
    neither switch is ever turned on implicitly.
    """
    enabled = bool(workspace_instructions) or _env_opt_in(WORKSPACE_INSTRUCTIONS_ENV)
    include_git = bool(git_status) or _env_opt_in(GIT_STATUS_ENV)
    return enabled or include_git, include_git


def _git_env() -> Dict[str, str]:
    """The process environment without the variables that relocate the repo."""
    return {
        name: value
        for name, value in os.environ.items()
        if name not in _GIT_LOCATION_VARIABLES
    }


def _git_output(cwd: str, args: List[str]) -> Optional[str]:
    """stdout of one ``git -C cwd`` call, or None when git is absent or says no."""
    try:
        completed = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-c",
                "core.fsmonitor=false",
                "-C",
                cwd,
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
            env=_git_env(),
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        # A branch name Git can return but Python cannot decode must not stop
        # the turn; `errors="replace"` already keeps it readable, and this
        # covers a caller/module that raises before decoding.
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _git_summary(cwd: str) -> Optional[str]:
    """``repo (branch main, 3 modified, 1 untracked)``, or None outside a repo."""
    status = _git_output(
        cwd, ["status", "--porcelain=v2", "--branch", "--untracked-files=all"]
    )
    if status is None:
        return None
    lines = status.splitlines()
    prefix = "# branch.head "
    branch_line = next((line for line in lines if line.startswith(prefix)), None)
    if branch_line is None:
        # The status succeeded but did not report a branch. That is missing
        # information, not the detached-HEAD case.
        parts = ["branch unknown"]
    else:
        branch = branch_line[len(prefix) :].strip()
        # A successful empty branch (or Git's explicit marker) is detached;
        # only a failed lookup is unknown.
        if branch in ("", "(detached)"):
            parts = ["detached HEAD"]
        else:
            parts = [f"branch {escape(branch)}"]
    modified = sum(line.startswith(("1 ", "2 ", "u ")) for line in lines)
    untracked = sum(line.startswith("? ") for line in lines)
    if modified:
        parts.append(f"{modified} modified")
    if untracked:
        parts.append(f"{untracked} untracked")
    return "repo (" + ", ".join(parts) + ")"


def build_workspace_instructions_block(
    *,
    cwd: Optional[str] = None,
    now: Optional[datetime] = None,
    system: Optional[str] = None,
    machine: Optional[str] = None,
    include_git: bool = False,
) -> str:
    """Return the ``<workspace>`` block for the current run.

    Args:
        cwd: Working directory to report (defaults to the process cwd).
        now: Clock to read the date from (defaults to ``datetime.now()``).
        system: OS name to report (defaults to ``platform.system()``).
        machine: Architecture to report (defaults to ``platform.machine()``).
        include_git: When True, collect Git branch/dirty state. Off by default
            so a workspace block alone never runs a subprocess.

    The date is local, without a time zone: the block states the calendar day
    the user is working in, which is what "today" means to them.
    """
    workdir = cwd or os.getcwd()
    displayed_path = escape(workdir.replace("\r", r"\r").replace("\n", r"\n"))
    lines = [
        _WORKSPACE_START,
        f"Date: {(now or datetime.now()).strftime('%Y-%m-%d')}",
        f"Working directory: {displayed_path}",
    ]

    if include_git:
        git = _git_summary(workdir)
        if git:
            lines.append(f"Git: {git}")

    os_name = system or platform.system() or "unknown"
    arch = machine or platform.machine()
    lines.append(f"Platform: {os_name} ({arch})" if arch else f"Platform: {os_name}")
    lines.append(_WORKSPACE_END)
    return "\n".join(lines)


def workspace_instructions_block(
    workspace_instructions: bool = False,
    git_status: bool = False,
    *,
    cwd: Optional[str] = None,
    now: Optional[datetime] = None,
    system: Optional[str] = None,
    machine: Optional[str] = None,
) -> str:
    """Return the opt-in workspace block for this invocation, or ``""``.

    The block is appended to ``--append-system-prompt``, the invocation-scoped
    channel every agent-construction path already reads. Nothing here touches
    agent kwargs, tool selection or the execution branch.
    """
    enabled, include_git = resolve_workspace_instruction_flags(
        workspace_instructions, git_status
    )
    if not enabled:
        return ""
    return build_workspace_instructions_block(
        cwd=cwd,
        now=now,
        system=system,
        machine=machine,
        include_git=include_git,
    )


def append_workspace_instructions(
    prompt: Optional[str],
    workspace_instructions: bool = False,
    git_status: bool = False,
    *,
    cwd: Optional[str] = None,
    now: Optional[datetime] = None,
    system: Optional[str] = None,
    machine: Optional[str] = None,
) -> Optional[str]:
    """``prompt`` with the opt-in workspace block appended, or ``prompt`` as is.

    ``prompt`` is the resolved ``--append-system-prompt`` value. Keeping the
    merge here means the command only sets the environment variable the core
    Agent already reads; no constructor, tool or branch is touched.
    """
    block = workspace_instructions_block(
        workspace_instructions,
        git_status,
        cwd=cwd,
        now=now,
        system=system,
        machine=machine,
    )
    if not block:
        return prompt
    return f"{prompt}\n\n{block}" if prompt else block


_last_generated_workspace_block: Optional[str] = None


def _without_workspace_block(prompt: str, block: Optional[str]) -> str:
    """Remove the exact block an earlier in-process invocation appended."""
    if not block:
        return prompt
    if prompt.endswith(block):
        return prompt[: -len(block)].rstrip()
    return prompt


def export_workspace_instructions(
    prompt: Optional[str],
    workspace_instructions: bool = False,
    git_status: bool = False,
    *,
    cwd: Optional[str] = None,
    now: Optional[datetime] = None,
    system: Optional[str] = None,
    machine: Optional[str] = None,
) -> Optional[str]:
    """Append the opt-in block to ``prompt`` and export it to the Agent.

    Returns the merged prompt (or ``prompt`` unchanged when both switches are
    off). Only :data:`APPEND_SYSTEM_PROMPT_ENV` is written, the same variable
    ``--append-system-prompt`` uses, so every construction path picks it up.
    """
    # The env var outlives one `run_main` call in an in-process host. Remove only
    # the exact block this module appended last time: a user prompt that happens
    # to contain a literal <workspace> element is their text, not ours.
    global _last_generated_workspace_block
    enabled, _ = resolve_workspace_instruction_flags(workspace_instructions, git_status)
    if not enabled:
        if prompt:
            os.environ[APPEND_SYSTEM_PROMPT_ENV] = prompt
        else:
            os.environ.pop(APPEND_SYSTEM_PROMPT_ENV, None)
        _last_generated_workspace_block = None
        return prompt
    cleaned = _without_workspace_block(prompt, _last_generated_workspace_block) if prompt else prompt
    merged = append_workspace_instructions(
        cleaned,
        workspace_instructions,
        git_status,
        cwd=cwd,
        now=now,
        system=system,
        machine=machine,
    )
    block = workspace_instructions_block(workspace_instructions, git_status, cwd=cwd, now=now, system=system, machine=machine)
    _last_generated_workspace_block = block or None
    if merged:
        os.environ[APPEND_SYSTEM_PROMPT_ENV] = merged
    elif cleaned is None or cleaned == "":
        os.environ.pop(APPEND_SYSTEM_PROMPT_ENV, None)
    elif prompt is not None:
        os.environ[APPEND_SYSTEM_PROMPT_ENV] = cleaned
    return merged


def refresh_workspace_instructions_for_cwd(cwd: str) -> None:
    """Rebuild the generated block for a directory selected after export.

    Worktree isolation chdirs after the CLI has already exported the prompt;
    this replaces only the block this module generated, leaving user text alone.
    """
    global _last_generated_workspace_block
    enabled, include_git = resolve_workspace_instruction_flags()
    if not enabled:
        return
    prompt = os.environ.get(APPEND_SYSTEM_PROMPT_ENV) or ""
    base = _without_workspace_block(prompt, _last_generated_workspace_block)
    block = build_workspace_instructions_block(cwd=cwd, include_git=include_git)
    _last_generated_workspace_block = block
    os.environ[APPEND_SYSTEM_PROMPT_ENV] = f"{base}\n\n{block}" if base else block
