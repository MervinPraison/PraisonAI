"""File editing tools for fuzzy find-and-replace operations.

This module provides tools for making targeted edits to files,
supporting fuzzy matching and patch operations similar to those
used in skill management.
"""

import os
import re
import logging
import hashlib
import difflib
from typing import List, Optional, Tuple
from ..approval import require_approval
from . import _file_locks
from .path_safety import is_within_root

logger = logging.getLogger(__name__)

# Minimum similarity ratio for an accepted block-anchor (fuzzy) match.
_BLOCK_ANCHOR_THRESHOLD = 0.7
# Minimum similarity for a "closest match" hint on the no-match error path.
_CLOSEST_HINT_THRESHOLD = 0.6
# Bounds for the hint search/output: skip long targets, cap total comparison
# work (sum of len(window) * len(target)), and truncate long displayed lines.
_CLOSEST_HINT_MAX_CHARS = 2000
_CLOSEST_HINT_BUDGET = 2_000_000
_CLOSEST_HINT_LINE_CHARS = 200

# Maximum characters of diagnostics output appended to a tool result.
_DIAGNOSTICS_MAX_CHARS = 2000

# Seconds before a diagnostics subprocess is abandoned.
_DIAGNOSTICS_TIMEOUT = 10

# Languages whose LSP server was probed and found missing are recorded here so
# the "diagnostics unavailable (install X)" note is surfaced only once per run,
# per language, instead of on every edit.
_LSP_MISSING_WARNED = set()

# Project markers that declare a formatter (read as text, never executed).
_PYPROJECT_RUFF_FORMAT = re.compile(r"^\s*\[\s*tool\.ruff\.format\s*\]", re.M)
_PYPROJECT_BLACK = re.compile(r"^\s*\[\s*tool\.black\s*\]", re.M)
_PYPROJECT_RUFF = re.compile(r"^\s*\[\s*tool\.ruff\s*[\].]", re.M)
_CARGO_EDITION = re.compile(r'^\s*edition\s*=\s*"(\d{4})"', re.M)
_BIOME_EXTS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts",
               ".json", ".jsonc", ".css")
_MARKER_READ_LIMIT = 256 * 1024


class EditTools:
    """Tools for file editing and patching operations."""
    
    def __init__(self, workspace=None, post_edit_diagnostics: str = "auto",
                 post_edit_format: str = "auto", formatters: Optional[dict] = None,
                 root: Optional[str] = None):
        """Initialize EditTools with optional workspace containment.
        
        Args:
            workspace: Optional Workspace instance for path containment
            root: Optional base directory that confines all path resolution when
                no ``workspace`` is supplied. Defaults to the current working
                directory. Any path resolving outside this root is rejected,
                closing the "read any host file (e.g. /etc/passwd)" gap in the
                no-workspace fallback.
            post_edit_diagnostics: When to run a lightweight, language-appropriate
                check on a file after a successful edit/patch and append the
                results to the tool output. One of:
                - ``"auto"`` (default): run a checker if one is available, but
                  only append a ``Diagnostics`` section when problems are found
                  (so clean edits return the plain success string — backward
                  compatible).
                - ``"on"``: always append a ``Diagnostics`` section when a
                  checker is available, even if it reports no problems.
                - ``"off"``: never run diagnostics (zero overhead).
                Checkers are auto-detected by file type and silently skipped
                when unavailable; a missing linter never fails the edit.
            post_edit_format: When to run a configured, language-appropriate
                formatter on a file after a successful edit/patch, then persist
                the formatted result. Mirrors ``post_edit_diagnostics``. One of:
                - ``"auto"`` (default): run a formatter only when the enclosing
                  project declares it (``ruff.toml`` / ``[tool.ruff]`` → ruff,
                  ``[tool.black]`` → black, ``biome.json(c)`` → biome,
                  ``rustfmt.toml`` / ``Cargo.toml`` → rustfmt, ``go.mod`` →
                  gofmt). With no marker the edit is left byte-for-byte as
                  written, so no formatter is ever imposed. Prettier is not
                  marker-gated because it runs with ``--no-config`` (project
                  config may load JS plugins) and so cannot match house style.
                - ``"on"``: as ``"auto"``, then fall back to any formatter found
                  on PATH for the file type (ruff/black, prettier, gofmt,
                  rustfmt) even without a project marker.
                - ``"off"``: never run a formatter (zero overhead).
                Formatters are auto-detected by file type and silently skipped
                when unavailable; a missing or failing formatter never fails the
                edit (the edit still succeeds, just unformatted).
            formatters: Optional mapping of lowercase file extension (e.g.
                ``".py"``) to a ``(tool_name, argv_template)`` formatter, where
                ``argv_template`` is a list whose entries may include the literal
                placeholder ``"{path}"`` (replaced with the file path) — or whose
                final element is the path when no placeholder is given. Lets a
                project pin its own formatter (e.g. ``black`` instead of
                ``ruff format``). Unspecified extensions fall back to the
                built-in defaults.
        """
        self._workspace = workspace
        # Pin the fallback base at construction time so a later process-wide
        # os.chdir() cannot silently move the containment boundary of a
        # long-lived instance (or the module-level default helpers). An explicit
        # ``root`` takes precedence; otherwise capture the current working
        # directory now rather than re-reading it on every call.
        if root:
            self._root = os.path.realpath(os.path.expanduser(root))
        else:
            self._root = os.path.realpath(os.getcwd())
        self._file_cache = {}  # Cache for staleness checking
        mode = (post_edit_diagnostics or "auto")
        if isinstance(mode, str):
            mode = mode.lower()
        if mode not in ("auto", "on", "off"):
            mode = "auto"
        self._post_edit_diagnostics = mode

        fmt_mode = (post_edit_format or "auto")
        if isinstance(fmt_mode, str):
            fmt_mode = fmt_mode.lower()
        if fmt_mode not in ("auto", "on", "off"):
            fmt_mode = "off"
        self._post_edit_format = fmt_mode
        self._formatters = formatters or {}
    
    def _validate_path(self, filepath: str) -> str:
        """Validate and resolve a file path within workspace constraints.

        When an explicit ``workspace`` is configured, resolution is delegated to
        it.  Otherwise the fallback confines resolution to a base directory
        (mirroring ``file_tools.py``) so an absolute path like ``/etc/passwd`` —
        which never contains the literal ``..`` — cannot escape the workspace
        and read arbitrary host files.  The base is pinned at construction time
        (current working directory by default, overridable via the ``root``
        constructor argument) so it cannot drift with later ``os.chdir`` calls.

        Containment is enforced purely via ``realpath`` + ``commonpath`` rather
        than a naive ``..`` substring check, so legitimate in-workspace names
        that merely contain ``..`` (e.g. ``v1..2.md``) are accepted while any
        path that actually resolves outside the base is rejected.
        """
        if self._workspace is not None:
            return str(self._workspace.resolve(filepath))

        # Fallback: confine to the base directory pinned at construction time.
        filepath = os.path.expanduser(filepath)
        real_base = os.path.realpath(self._root)
        normalized = os.path.normpath(filepath)
        if not os.path.isabs(normalized):
            normalized = os.path.join(real_base, normalized)
        absolute = os.path.realpath(normalized)
        if absolute != real_base and os.path.commonpath([absolute, real_base]) != real_base:
            raise ValueError(f"Path traversal detected: {filepath} escapes workspace {real_base}")
        return absolute
    
    def _detect_line_ending(self, content: str) -> str:
        """Detect the line ending style of the content.
        
        Returns:
            '\\r\\n' for CRLF, '\\n' for LF (default)
        """
        if '\r\n' in content:
            return '\r\n'
        return '\n'
    
    def _count_occurrences(self, content: str, search_string: str) -> int:
        """Count the number of occurrences of search_string in content."""
        return content.count(search_string)
    
    def _compute_content_hash(self, content: str) -> str:
        """Compute a SHA256 hash of the content for staleness checking."""
        return hashlib.sha256(content.encode('utf-8')).hexdigest()

    @staticmethod
    def _decode_with_bom(raw_bytes: bytes) -> Tuple[str, bytes]:
        """Decode UTF-8 bytes, returning (content, bom_prefix).

        Raises ValueError for unsupported UTF-16 BOMs so callers can surface a
        friendly error.  Mirrors the BOM handling in ``edit_file`` so both
        entry points behave identically.
        """
        bom = b''
        if raw_bytes.startswith(b'\xef\xbb\xbf'):  # UTF-8 BOM
            bom = b'\xef\xbb\xbf'
            raw_bytes = raw_bytes[3:]
        elif raw_bytes.startswith(b'\xff\xfe') or raw_bytes.startswith(b'\xfe\xff'):
            raise ValueError("UTF-16 encoding is not supported. Please convert the file to UTF-8.")
        return raw_bytes.decode('utf-8'), bom

    def _encode_preserving(self, content: str, line_ending: str, bom: bytes) -> bytes:
        """Encode ``content`` back to bytes, re-applying line ending and BOM."""
        if line_ending == '\r\n':
            content = content.replace('\r\n', '\n').replace('\n', '\r\n')
        return bom + content.encode('utf-8')
    
    def _render_diff(self, old_content: str, new_content: str, filepath: str, max_lines: int = 10) -> str:
        """Generate a bounded unified diff between old and new content.
        
        Args:
            old_content: Original content
            new_content: Modified content
            filepath: Path to the file (for diff header)
            max_lines: Maximum number of diff lines to include
            
        Returns:
            Unified diff string, truncated if necessary
        """
        old_lines = old_content.splitlines(keepends=True)
        new_lines = new_content.splitlines(keepends=True)
        
        diff = difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"{filepath} (before)",
            tofile=f"{filepath} (after)",
            n=3  # Context lines
        )
        
        diff_lines = []
        for i, line in enumerate(diff):
            if i >= max_lines:
                diff_lines.append("... (diff truncated)\n")
                break
            # Truncate very long lines
            if len(line) > 200:
                line = line[:197] + "...\n"
            diff_lines.append(line)
        
        return ''.join(diff_lines) if diff_lines else "No changes detected"

    # ------------------------------------------------------------------
    # Post-edit diagnostics
    #
    # After a successful mutation we optionally run a lightweight, language
    # appropriate check on the single modified file and surface concise
    # diagnostics so an agent can self-correct within the same loop.  All
    # imports are deferred and any failure is swallowed: a missing or broken
    # checker must never turn a successful edit into a failure.
    # ------------------------------------------------------------------

    @staticmethod
    def _diagnostics_command(safe_path: str) -> Optional[Tuple[str, List[str]]]:
        """Resolve a (tool_name, argv) checker for ``safe_path`` by extension.

        Returns ``None`` when no checker is available for the file type or none
        of the candidate executables are installed.  Lazy-imports ``shutil``.
        """
        import shutil

        ext = os.path.splitext(safe_path)[1].lower()
        # Ordered candidates per extension: first installed executable wins.
        candidates: List[Tuple[str, List[str]]] = []
        if ext in (".py", ".pyi"):
            if shutil.which("ruff"):
                # Restrict to error-class rules (pyflakes/syntax) so that
                # stylistically-imperfect-but-valid edits do not flood output;
                # this keeps behaviour close to a syntax gate. ``--no-cache``
                # avoids polluting the workspace.
                candidates.append((
                    "ruff",
                    ["ruff", "check", "--quiet", "--no-cache",
                     "--select", "E9,F63,F7,F82", safe_path],
                ))
            # py_compile is always available via the running interpreter and
            # catches syntax errors with zero third-party dependencies.
            import sys
            candidates.append(("py_compile", [sys.executable, "-m", "py_compile", safe_path]))
        elif ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
            if shutil.which("eslint"):
                # ``--no-config-lookup`` prevents ESLint from discovering and
                # executing repository-controlled config/plugins (arbitrary code
                # execution risk in untrusted workspaces).
                candidates.append((
                    "eslint",
                    ["eslint", "--no-config-lookup", safe_path],
                ))
            if shutil.which("tsc") and ext in (".ts", ".tsx"):
                # Per-file invocation without a project ``tsconfig.json``: relax
                # project-config coupling so a single valid file does not report
                # spurious "no inputs"/missing-lib errors.
                candidates.append((
                    "tsc",
                    ["tsc", "--noEmit", "--skipLibCheck", "--allowJs",
                     "--target", "ESNext", "--moduleResolution", "node",
                     safe_path],
                ))
        elif ext == ".json":
            # Validate JSON with the stdlib; emitted via a tiny inline check.
            import sys
            candidates.append((
                "json",
                [sys.executable, "-c",
                 "import json,sys;json.load(open(sys.argv[1]))", safe_path],
            ))

        for tool_name, argv in candidates:
            exe = argv[0]
            if os.path.isabs(exe) or shutil.which(exe):
                return tool_name, argv
        return None

    @staticmethod
    def _bound_output(output: str) -> str:
        """Truncate ``output`` to the shared diagnostics character budget."""
        if len(output) > _DIAGNOSTICS_MAX_CHARS:
            return output[:_DIAGNOSTICS_MAX_CHARS] + "\n... (diagnostics truncated)"
        return output

    def _try_lsp_diagnostics(self, safe_path: str, display_path: str) -> Optional[str]:
        """Query the existing LSP client for diagnostics on ``safe_path``.

        Returns a formatted, bounded diagnostics block (matching the shape used
        by the per-language checker) when a language server is available for the
        file's language, ``None`` when no server is configured/installed so the
        caller can fall back to the legacy checker.  Everything is lazy: the LSP
        client is only imported and spawned when a server actually exists, so
        Python-only/silent runs pay no startup cost.  Any failure returns
        ``None`` so a missing/slow server never blocks a successful edit.
        """
        try:
            from ..lsp.config import detect_language, probe
        except Exception:
            return None

        language = detect_language(safe_path)
        if language is None:
            return None

        # Only spawn a server whose command is actually installed; otherwise
        # return ``None`` so the caller can fall back to the zero-config
        # per-language checker (and, when nothing else reports, surface the
        # "diagnostics unavailable" note in ``_run_diagnostics``).
        available, command, install_hint = probe(language)
        if not available:
            return None

        try:
            import asyncio
            from ..lsp.client import LSPClient
            from ..lsp.types import DiagnosticSeverity
        except Exception as e:
            logger.debug("LSP diagnostics unavailable for %s: %s", display_path, e)
            return None

        async def _collect() -> Optional[list]:
            client = LSPClient(language=language, workspace_file=safe_path)
            # Keep the whole exchange inside the shared diagnostics budget so a
            # slow server cannot stall the edit result.
            client.config.timeout = min(client.config.timeout, _DIAGNOSTICS_TIMEOUT)
            try:
                if not await client.start():
                    return None
                if not await client.open_document(safe_path):
                    return None
                # Diagnostics arrive asynchronously via publishDiagnostics; poll
                # briefly within the timeout budget for the server to report.
                # ``get_diagnostics`` returns ``[]`` both before any publish and
                # after a clean publish, so also watch the client's diagnostics
                # store keyed by URI to tell "not reported yet" from "reported,
                # no problems" — that lets a clean file return promptly instead
                # of sleeping the full timeout, and distinguishes a real
                # all-clear (``[]``) from "never published" (``None``) so the
                # caller can fall back to the legacy checker only in the latter.
                loop = asyncio.get_event_loop()
                uri = f"file://{os.path.abspath(safe_path)}"
                published = getattr(client, "_diagnostics", None)
                deadline = loop.time() + _DIAGNOSTICS_TIMEOUT
                diags: Optional[list] = None
                while loop.time() < deadline:
                    diags = await client.get_diagnostics(safe_path)
                    if diags or (isinstance(published, dict) and uri in published):
                        break
                    diags = None
                    await asyncio.sleep(0.2)
                return diags
            finally:
                try:
                    await client.close_document(safe_path)
                except Exception:
                    logger.debug("Could not close %s on the %s language server "
                                 "after diagnostics", safe_path, language,
                                 exc_info=True)
                await client.stop()

        try:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                running = False
            else:
                running = True
            if running:
                # An event loop is already running (e.g. async agent context);
                # don't risk re-entrancy — defer to the checker fallback.
                return None
            diagnostics = asyncio.run(
                asyncio.wait_for(_collect(), timeout=_DIAGNOSTICS_TIMEOUT + 5)
            )
        except Exception as e:
            logger.debug("LSP diagnostics error for %s: %s", display_path, e)
            return None

        if diagnostics is None:
            return None

        if not diagnostics:
            if self._post_edit_diagnostics == "on":
                return f"\n\nDiagnostics (lsp:{language}): no problems found"
            return ""

        _severity_label = {
            DiagnosticSeverity.ERROR: "error",
            DiagnosticSeverity.WARNING: "warning",
            DiagnosticSeverity.INFORMATION: "info",
            DiagnosticSeverity.HINT: "hint",
        }
        lines = []
        for d in diagnostics:
            try:
                line = d.range.start.line + 1
                char = d.range.start.character + 1
                label = _severity_label.get(d.severity, "error")
                message = " ".join((d.message or "").split())
                lines.append(f"{display_path}:{line}:{char}: {label}: {message}")
            except Exception:
                continue
        if not lines:
            if self._post_edit_diagnostics == "on":
                return f"\n\nDiagnostics (lsp:{language}): no problems found"
            return ""

        output = self._bound_output("\n".join(lines))
        return f"\n\nDiagnostics (lsp:{language}):\n{output}"

    def _lsp_unavailable_note(self, safe_path: str) -> str:
        """Return a one-time, actionable note when the file's LSP server is absent.

        Emitted only when the edited file has a known language server that is
        not installed *and* no legacy checker is available, so the model/user
        sees that the post-edit self-correction signal is unavailable (and how
        to restore it) instead of silently receiving nothing. Deduplicated per
        language per run via ``_LSP_MISSING_WARNED``.
        """
        try:
            from ..lsp.config import detect_language, probe
        except Exception:
            return ""
        language = detect_language(safe_path)
        if language is None or language in _LSP_MISSING_WARNED:
            return ""
        available, command, install_hint = probe(language)
        if available or command is None:
            return ""
        _LSP_MISSING_WARNED.add(language)
        hint = f"; install with `{install_hint}`" if install_hint else ""
        return (
            f"\n\nDiagnostics (lsp:{language}): unavailable — language server "
            f"`{command}` not found on PATH{hint}"
        )

    def _run_diagnostics(self, safe_path: str, display_path: str) -> str:
        """Run diagnostics on ``safe_path`` and return a bounded diagnostics block.

        Tries the wired-in LSP client first (for any language the user has a
        language server installed for) and falls back to the zero-config
        per-language checker when no server is available.  Returns an empty
        string when diagnostics are disabled, no checker is available, or (in
        ``auto`` mode) no problems are found.  Any exception is logged and
        swallowed so the edit result is never lost.
        """
        if self._post_edit_diagnostics == "off":
            return ""
        # Prefer the existing LSP client when a language server is available so
        # multi-language edits get language-aware diagnostics; ``None`` means no
        # server, so we fall through to the legacy checker below.
        try:
            lsp_block = self._try_lsp_diagnostics(safe_path, display_path)
            if lsp_block is not None:
                return lsp_block
        except Exception as e:  # never let LSP wiring break a successful edit
            logger.debug("LSP diagnostics skipped for %s: %s", display_path, e)
        try:
            resolved = self._diagnostics_command(safe_path)
            if resolved is None:
                # No LSP server and no legacy checker: if the file's language
                # has a known-but-uninstalled language server, surface a single
                # actionable note so the lost self-correction signal is visible
                # rather than a silent no-op.
                return self._lsp_unavailable_note(safe_path)
            tool_name, argv = resolved

            import subprocess
            try:
                proc = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=_DIAGNOSTICS_TIMEOUT,
                    cwd=os.path.dirname(safe_path) or None,
                )
            except (subprocess.TimeoutExpired, OSError) as e:
                logger.debug("Diagnostics skipped for %s: %s", display_path, e)
                return ""

            output = (proc.stdout or "") + (proc.stderr or "")
            output = output.strip()
            # Replace absolute paths with the display path for cleaner output.
            if output and safe_path != display_path:
                output = output.replace(safe_path, display_path)

            has_problems = proc.returncode != 0 or bool(output)
            if not has_problems:
                if self._post_edit_diagnostics == "on":
                    return f"\n\nDiagnostics ({tool_name}): no problems found"
                return ""

            if not output:
                output = f"check failed (exit code {proc.returncode})"
            output = self._bound_output(output)
            return f"\n\nDiagnostics ({tool_name}):\n{output}"
        except Exception as e:  # never let diagnostics break a successful edit
            logger.debug("Diagnostics error for %s: %s", display_path, e)
            return ""

    # ------------------------------------------------------------------
    # Post-edit formatting
    #
    # Symmetric to the post-edit diagnostics hook: after a successful mutation
    # we optionally run a configured, language-appropriate formatter on the
    # single modified file and persist the formatted result.  All imports are
    # deferred and any failure is swallowed: a missing or broken formatter must
    # never turn a successful edit into a failure (the edit succeeds, just
    # unformatted).
    # ------------------------------------------------------------------

    def _detect_project_formatter(self, safe_path: str) -> Optional[Tuple[str, List[str]]]:
        """Return the formatter the project around ``safe_path`` declares.

        Walks up from the file's directory, stopping at the configured root, a
        ``.git`` boundary or the filesystem root, and returns the formatter
        named by the nearest matching marker. Marker files are only read as
        text; nothing in the project is executed. Returns ``None`` when no
        marker declares a formatter for this file type.
        """
        ext = os.path.splitext(safe_path)[1].lower()
        if ext not in (".py", ".pyi", ".go", ".rs") and ext not in _BIOME_EXTS:
            return None

        def _read(path: str) -> Optional[str]:
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    return f.read(_MARKER_READ_LIMIT)
            except OSError:
                return None

        directory = os.path.dirname(os.path.realpath(safe_path))
        while True:
            def has(name: str) -> bool:
                return os.path.isfile(os.path.join(directory, name))

            if ext in (".py", ".pyi"):
                text = _read(os.path.join(directory, "pyproject.toml")) or ""
                ruff_file = has("ruff.toml") or has(".ruff.toml")
                if _PYPROJECT_RUFF_FORMAT.search(text):
                    choice = "ruff"
                elif _PYPROJECT_BLACK.search(text):
                    choice = "black"
                elif ruff_file or _PYPROJECT_RUFF.search(text):
                    choice = "ruff"
                else:
                    choice = None
                if choice == "ruff":
                    return "ruff", ["ruff", "format", "--quiet", "--no-cache", safe_path]
                if choice == "black":
                    return "black", ["black", "--quiet", safe_path]
            elif ext in _BIOME_EXTS:
                if has("biome.json") or has("biome.jsonc"):
                    return "biome", ["biome", "format", "--write", safe_path]
            elif ext == ".go":
                if has("go.mod"):
                    return "gofmt", ["gofmt", "-w", safe_path]
            elif ext == ".rs":
                if has("rustfmt.toml") or has(".rustfmt.toml") or has("Cargo.toml"):
                    argv = ["rustfmt", "--quiet"]
                    match = _CARGO_EDITION.search(
                        _read(os.path.join(directory, "Cargo.toml")) or "")
                    if match:
                        argv += ["--edition", match.group(1)]
                    return "rustfmt", argv + [safe_path]

            parent = os.path.dirname(directory)
            if (directory == self._root or parent == directory
                    or os.path.exists(os.path.join(directory, ".git"))):
                return None
            directory = parent

    def _format_command(self, safe_path: str) -> Optional[Tuple[str, List[str]]]:
        """Resolve a (tool_name, argv) formatter for ``safe_path``.

        Honours any caller-supplied ``formatters`` override first, then the
        formatter the project declares (see ``_detect_project_formatter``).
        Only in ``"on"`` mode does it fall back to any formatter on PATH for
        the file type.  Returns ``None`` when nothing applies or the executable
        is not installed, so the caller can silently skip.  Lazy-imports
        ``shutil``.
        """
        import shutil

        ext = os.path.splitext(safe_path)[1].lower()

        def _materialise(argv_template: List[str]) -> List[str]:
            # Substitute the literal ``{path}`` placeholder where present; if no
            # entry references it, append the path so a bare formatter command
            # still receives the file to format.
            if any("{path}" in part for part in argv_template):
                return [part.replace("{path}", safe_path) for part in argv_template]
            return list(argv_template) + [safe_path]

        def _resolvable(exe: str) -> bool:
            # Accept an absolute path, a binary on PATH, or a project-local
            # relative command (e.g. ``./node_modules/.bin/prettier``) that
            # exists relative to the edited file's directory.
            if os.path.isabs(exe) or shutil.which(exe):
                return True
            if os.sep in exe or (os.altsep and os.altsep in exe):
                candidate = os.path.join(os.path.dirname(safe_path), exe)
                return os.path.isfile(candidate) and os.access(candidate, os.X_OK)
            return False

        # Caller override takes precedence and pins the project's formatter.
        override = self._formatters.get(ext)
        if override:
            tool_name, argv_template = override
            argv = _materialise(list(argv_template))
            if _resolvable(argv[0]):
                return tool_name, argv
            return None

        detected = self._detect_project_formatter(safe_path)
        if detected and shutil.which(detected[1][0]):
            return detected
        if self._post_edit_format != "on":
            return None

        candidates: List[Tuple[str, List[str]]] = []
        if ext in (".py", ".pyi"):
            if shutil.which("ruff"):
                candidates.append((
                    "ruff", ["ruff", "format", "--quiet", "--no-cache", safe_path],
                ))
            if shutil.which("black"):
                candidates.append(("black", ["black", "--quiet", safe_path]))
        elif ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json",
                     ".css", ".scss", ".less", ".html", ".md", ".yaml", ".yml"):
            if shutil.which("prettier"):
                # Run prettier without discovering workspace config or
                # EditorConfig files so we never execute repository-controlled
                # JS/TS config code from the edited project.
                candidates.append((
                    "prettier",
                    ["prettier", "--write", "--no-config", "--no-editorconfig",
                     "--log-level", "warn", safe_path],
                ))
        elif ext == ".go":
            if shutil.which("gofmt"):
                candidates.append(("gofmt", ["gofmt", "-w", safe_path]))
        elif ext == ".rs":
            if shutil.which("rustfmt"):
                candidates.append(("rustfmt", ["rustfmt", "--quiet", safe_path]))

        for tool_name, argv in candidates:
            if _resolvable(argv[0]):
                return tool_name, argv
        return None

    def _apply_post_edit_format(self, safe_path: str) -> bool:
        """Run a configured formatter on ``safe_path`` in place.

        Does nothing when formatting is disabled or no formatter is available.
        Any failure (missing binary, timeout, non-zero exit) is logged at debug
        level and swallowed: a formatter must never fail an edit.

        Returns ``True`` only when a formatter ran to completion with a zero
        exit code (so the on-disk content is trustworthy and the cached hash
        should be refreshed).  Returns ``False`` when no formatter ran or it
        failed, so the caller keeps the known-good post-edit hash and does not
        adopt partial/corrupt formatter output as the new baseline.
        """
        if self._post_edit_format == "off":
            return False
        try:
            resolved = self._format_command(safe_path)
            if resolved is None:
                return False
            _tool_name, argv = resolved

            import subprocess
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=_DIAGNOSTICS_TIMEOUT,
                cwd=os.path.dirname(safe_path) or None,
            )
            if proc.returncode != 0:
                output = ((proc.stdout or "") + (proc.stderr or "")).strip()
                suffix = f": {self._bound_output(output)}" if output else ""
                logger.debug(
                    "Formatter %s failed for %s with exit code %s%s",
                    _tool_name, safe_path, proc.returncode, suffix,
                )
                return False
            return True
        except Exception as e:  # never let formatting break a successful edit
            logger.debug("Formatter skipped/failed for %s: %s", safe_path, e)
            return False

    def _refresh_hash_after_format(self, safe_path: str) -> None:
        """Re-record the on-disk hash after an in-place format.

        A formatter may rewrite the file, so the hash recorded right after the
        edit can become stale.  Re-hash the current on-disk content (BOM
        stripped, exactly as ``read_file`` would) so a follow-up edit in the
        same session is not falsely flagged as stale.  Best-effort: any failure
        is swallowed so it cannot break a successful edit.
        """
        try:
            with open(safe_path, 'rb') as f:
                raw_bytes = f.read()
            if raw_bytes.startswith(b'\xef\xbb\xbf'):
                raw_bytes = raw_bytes[3:]
            content = raw_bytes.decode('utf-8')
            new_hash = self._compute_content_hash(content)
            self._file_cache[safe_path] = new_hash
            _file_locks.record_read_hash(safe_path, new_hash)
        except Exception as e:
            logger.debug("Hash refresh skipped after format for %s: %s", safe_path, e)

    # ------------------------------------------------------------------
    # Fuzzy matching ladder
    #
    # Each strategy receives the full file ``content`` and the target
    # ``old`` string and returns a list of ``(start, end)`` character spans
    # that the target maps onto.  ``_find_span`` walks the ladder in order
    # and stops at the first strategy yielding exactly one confident span.
    # ------------------------------------------------------------------

    @staticmethod
    def _exact(content: str, old: str) -> List[Tuple[int, int]]:
        """Strategy 1: byte-for-byte substring matches."""
        spans = []
        start = content.find(old)
        while start != -1:
            spans.append((start, start + len(old)))
            start = content.find(old, start + 1)
        return spans

    @staticmethod
    def _line_offsets(content: str) -> List[Tuple[int, int]]:
        """Return (start, end) char offsets for each line (keeping newline)."""
        offsets = []
        pos = 0
        for line in content.splitlines(keepends=True):
            offsets.append((pos, pos + len(line)))
            pos += len(line)
        return offsets

    def _line_block_match(self, content: str, old: str, transform) -> List[Tuple[int, int]]:
        """Generic line-block matcher.

        Compares ``old`` against the file line-by-line after applying
        ``transform`` to each line.  Returns char spans covering the whole
        matched block (from the start of the first line to the end of the
        last line).
        """
        old_lines = old.splitlines()
        if not old_lines:
            return []

        content_lines = content.splitlines(keepends=True)
        offsets = self._line_offsets(content)
        norm_old = [transform(line) for line in old_lines]
        norm_content = [transform(line.rstrip('\n').rstrip('\r')) for line in content_lines]

        n = len(norm_old)
        spans = []
        for i in range(len(norm_content) - n + 1):
            if norm_content[i:i + n] == norm_old:
                start = offsets[i][0]
                # Exclude the last matched line's terminator from the span so
                # the replacement (which carries no trailing newline) does not
                # consume it and merge with the following line.
                last = content_lines[i + n - 1]
                term = len(last) - len(last.rstrip('\r\n'))
                end = offsets[i + n - 1][1] - term
                spans.append((start, end))
        return spans

    def _line_trimmed(self, content: str, old: str) -> List[Tuple[int, int]]:
        """Strategy 2: match ignoring leading/trailing whitespace per line."""
        return self._line_block_match(content, old, lambda line: line.strip())

    def _ws_normalised(self, content: str, old: str) -> List[Tuple[int, int]]:
        """Strategy 3: match collapsing all internal whitespace runs."""
        def norm(line):
            return re.sub(r'\s+', ' ', line).strip()
        return self._line_block_match(content, old, norm)

    def _indent_flexible(self, content: str, old: str) -> List[Tuple[int, int]]:
        """Strategy 4: match ignoring indentation but preserving inner text.

        Normalises tabs/spaces indentation and the relative structure so a
        block indented differently than ``old_string`` still matches.
        """
        def norm(line):
            return line.replace('\t', '    ').strip()
        return self._line_block_match(content, old, norm)

    def _block_anchor(self, content: str, old: str) -> List[Tuple[int, int]]:
        """Strategy 5: similarity-scored block anchoring.

        Uses the first and last lines of ``old`` as anchors, then scores the
        enclosed candidate block with difflib.  Only returns a span when the
        single best candidate exceeds the similarity threshold and has a
        proportionate length, guarding against silent corruption.
        """
        old_lines = old.splitlines()
        if len(old_lines) < 2:
            return []

        content_lines = content.splitlines(keepends=True)
        offsets = self._line_offsets(content)
        stripped = [line.rstrip('\n').rstrip('\r').strip() for line in content_lines]
        first_anchor = old_lines[0].strip()
        last_anchor = old_lines[-1].strip()
        if not first_anchor or not last_anchor:
            return []

        n = len(old_lines)
        target = '\n'.join(line.strip() for line in old_lines)
        candidates = []
        for i, line in enumerate(stripped):
            if line != first_anchor:
                continue
            for j in range(i + 1, len(stripped)):
                if stripped[j] != last_anchor:
                    continue
                block_len = j - i + 1
                # Disproportionate-length guard.
                if block_len > n * 2 or block_len < max(2, n // 2):
                    continue
                candidate = '\n'.join(stripped[i:j + 1])
                ratio = difflib.SequenceMatcher(None, candidate, target).ratio()
                if ratio >= _BLOCK_ANCHOR_THRESHOLD:
                    # Exclude the closing line's terminator from the span so
                    # the replacement does not swallow the following newline.
                    last = content_lines[j]
                    term = len(last) - len(last.rstrip('\r\n'))
                    candidates.append((ratio, offsets[i][0], offsets[j][1] - term))
                # Continue scanning: a later matching last_anchor may yield a
                # higher-similarity block, and breaking here would skip it.

        if not candidates:
            return []
        candidates.sort(reverse=True)
        # If the top two candidates tie, treat as ambiguous (caller handles).
        if len(candidates) > 1 and abs(candidates[0][0] - candidates[1][0]) < 1e-9:
            return [(candidates[0][1], candidates[0][2]),
                    (candidates[1][1], candidates[1][2])]
        return [(candidates[0][1], candidates[0][2])]

    def _find_spans(self, content: str, old: str):
        """Walk the fuzzy ladder and return matching spans for ``old``.

        Returns:
            - list of (start, end) spans from the first strategy that
              produces at least one match; callers inspect the span count to
              decide ambiguity (more than one span = ambiguous).
            - empty list when no strategy matches.
        """
        strategies = (
            self._exact,
            self._line_trimmed,
            self._ws_normalised,
            self._indent_flexible,
            self._block_anchor,
        )
        for strategy in strategies:
            spans = strategy(content, old)
            if spans:
                return spans
        return []

    @staticmethod
    def _closest_region(content: str, old: str, max_lines: int = 20000):
        """Find the block of ``content`` most similar to ``old``.

        Used only on the no-match path.  Returns ``(start_index, n_lines)`` or
        ``None`` when nothing is similar enough or the search would be too
        expensive (bounded by input size and a total comparison budget).
        """
        if len(old) > _CLOSEST_HINT_MAX_CHARS:
            return None
        old_lines = [line.strip() for line in old.splitlines()]
        lines = content.splitlines()
        n = len(old_lines)
        if not n or not lines or len(lines) > max_lines:
            return None
        n = min(n, len(lines))
        stripped = [line.strip() for line in lines]
        target = '\n'.join(old_lines)
        matcher = difflib.SequenceMatcher(autojunk=False)
        matcher.set_seq2(target)
        budget = _CLOSEST_HINT_BUDGET
        best_ratio, best_i = _CLOSEST_HINT_THRESHOLD, None
        for i in range(len(lines) - n + 1):
            window = '\n'.join(stripped[i:i + n])
            matcher.set_seq1(window)
            if matcher.real_quick_ratio() <= best_ratio:
                continue
            budget -= len(window)  # quick_ratio() is a pure-Python pass over window
            if budget < 0:
                break
            if matcher.quick_ratio() <= best_ratio:
                continue
            budget -= len(window) * len(target)
            if budget < 0:
                break  # optional hint: keep the best found so far
            ratio = matcher.ratio()
            if ratio > best_ratio:
                best_ratio, best_i = ratio, i
        return None if best_i is None else (best_i, n)

    @staticmethod
    def _format_region(lines, start: int, n: int) -> str:
        """Render up to 10 lines from ``start`` with line numbers, each truncated."""
        shown = lines[start:start + min(n, 10)]
        width = _CLOSEST_HINT_LINE_CHARS
        body = '\n'.join(
            f"{start + k + 1:>5}| "
            + (line if len(line) <= width else line[:width] + "... [truncated]")
            for k, line in enumerate(shown))
        if n > len(shown):
            body += "\n  ..."
        return f"lines {start + 1}-{start + n}:\n{body}"

    def _not_found_error(self, prefix: str, content: str, old: str, region) -> str:
        """Build the no-match error, adding ``region`` (from _closest_region) if any."""
        preview = old[:50] + ("..." if len(old) > 50 else "")
        if not region:
            return f"{prefix}: '{preview}'"
        hint = self._format_region(content.splitlines(), *region)
        return (f"{prefix}: '{preview}'. Closest match in the file, {hint}\n"
                f"Adjust old_string to match these lines exactly, "
                f"or re-read the file if it changed.")

    @require_approval(risk_level="high")
    def edit_file(self, filepath: str, old_string: str, new_string: str, 
                  replace_all: bool = False, expected_hash: Optional[str] = None,
                  force: bool = False) -> str:
        """Edit a file by replacing text using precise find-and-replace.
        
        The entire read-modify-write runs under a per-file lock, so concurrent
        edits to the same path (parallel tools / multi-agent teams) serialise
        instead of corrupting the file.  By default the edit also aborts if the
        file changed on disk since it was last read via this tool, preventing
        silent clobbering of externally-modified files.
        
        Args:
            filepath: Path to the file to edit
            old_string: Text to find and replace
            new_string: Replacement text
            replace_all: Whether to replace all occurrences (default: first only)
            expected_hash: Optional SHA256 hash of expected content for staleness check
            force: Bypass the automatic staleness guard for an intentional
                blind write (an explicit ``expected_hash`` is still honoured)
            
        Returns:
            Success message with diff or error description
        """
        try:
            safe_path = self._validate_path(filepath)
            
            if not os.path.exists(safe_path):
                return f"Error: File not found: {filepath}"
            
            # Serialise the whole read-modify-write on this canonical path so
            # concurrent edits/writes cannot interleave and corrupt the file.
            with _file_locks.get_lock(safe_path):
                # Detect BOM and read file content
                with open(safe_path, 'rb') as f:
                    raw_bytes = f.read()
                
                # Check for UTF-8 BOM only (we don't support UTF-16)
                bom = b''
                if raw_bytes.startswith(b'\xef\xbb\xbf'):  # UTF-8 BOM
                    bom = b'\xef\xbb\xbf'
                    raw_bytes = raw_bytes[3:]
                elif raw_bytes.startswith(b'\xff\xfe') or raw_bytes.startswith(b'\xfe\xff'):
                    # UTF-16 BOM detected - not supported
                    return "Error: UTF-16 encoding is not supported. Please convert the file to UTF-8."
                
                # Decode content (UTF-8 only)
                content = raw_bytes.decode('utf-8')
                
                # Detect line endings
                line_ending = self._detect_line_ending(content)
                
                current_hash = self._compute_content_hash(content)
                
                # Explicit staleness check (caller-supplied hash takes priority).
                if expected_hash is not None:
                    if current_hash != expected_hash:
                        return (f"Error: File has been modified since last read. "
                               f"Please re-read the file before editing. "
                               f"Expected hash: {expected_hash[:8]}..., "
                               f"Current hash: {current_hash[:8]}...")
                # Automatic staleness guard: if a prior read recorded a hash for
                # this path, abort when the on-disk content has since changed.
                elif not force:
                    recorded = _file_locks.get_read_hash(safe_path)
                    if recorded is not None and recorded != current_hash:
                        return (f"Error: File changed since it was read - "
                               f"re-read before editing (or pass force=True to override). "
                               f"Recorded hash: {recorded[:8]}..., "
                               f"Current hash: {current_hash[:8]}...")
                
                # Cache the current content hash for future staleness checks
                self._file_cache[safe_path] = current_hash
                _file_locks.record_read_hash(safe_path, current_hash)
                
                # Validation
                if old_string == "":
                    return "Error: old_string must be non-empty"
                
                # Locate the target using the fuzzy matching ladder.  Exact
                # substring matches are preferred and behave exactly as before;
                # fuzzy strategies only engage when an exact match is not found.
                spans = self._find_spans(content, old_string)
                
                if not spans:
                    # No "already applied" shortcut: similarity cannot prove
                    # *where* a prior edit landed (ties pick the wrong site),
                    # and a false success silently drops an edit.  The hint
                    # shows the closest lines, so a retried edit is visible.
                    return self._not_found_error(
                        "Error: String not found in file", content, old_string,
                        self._closest_region(content, old_string))
                
                occurrences = len(spans)
                
                # Check for ambiguous match
                if occurrences > 1 and not replace_all:
                    preview = old_string[:30] + ("..." if len(old_string) > 30 else "")
                    return (f"Error: Ambiguous match - '{preview}' occurs {occurrences} times. "
                           f"Please provide more surrounding context to make the match unique, "
                           f"or use replace_all=True to replace all occurrences.")
                
                # Perform replacement using located spans (apply right-to-left so
                # earlier offsets remain valid as we splice in new_string).
                if replace_all:
                    new_content = content
                    for start, end in sorted(spans, reverse=True):
                        new_content = new_content[:start] + new_string + new_content[end:]
                    replacements = occurrences
                else:
                    start, end = spans[0]
                    new_content = content[:start] + new_string + content[end:]
                    replacements = 1
                
                # Generate diff
                diff = self._render_diff(content, new_content, filepath)
                
                # Normalize line endings for the new content
                if line_ending == '\r\n':
                    new_content = new_content.replace('\r\n', '\n').replace('\n', '\r\n')
                
                # Write updated content back with BOM if present
                with open(safe_path, 'wb') as f:
                    if bom:
                        f.write(bom)
                    f.write(new_content.encode('utf-8'))
                
                # Update caches with the new content hash so a follow-up edit
                # in the same session is not flagged as stale.  Hash the exact
                # on-disk form (CRLF preserved) so a subsequent binary read of
                # the same file produces an identical hash and is not falsely
                # flagged as stale.
                new_hash = self._compute_content_hash(new_content)
                self._file_cache[safe_path] = new_hash
                _file_locks.record_read_hash(safe_path, new_hash)

                # Optionally format the touched file in place, then refresh the
                # recorded hash so a follow-up edit is not flagged as stale.
                # Only adopt the on-disk content as the new baseline when the
                # formatter succeeded; on failure we keep the known-good
                # post-edit hash rather than trusting partial output.
                if self._post_edit_format != "off":
                    if self._apply_post_edit_format(safe_path):
                        self._refresh_hash_after_format(safe_path)

                result = f"Success: Made {replacements} replacement(s) in {filepath}\n\nDiff:\n{diff}"
                return result + self._run_diagnostics(safe_path, filepath)
            
        except Exception as e:
            error_msg = f"Error editing file {filepath}: {str(e)}"
            logger.error(error_msg)
            return error_msg

    # ------------------------------------------------------------------
    # Multi-file structured patch
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_patch(patch: str):
        """Parse a structured multi-file patch into operations.

        Supported section headers (one operation each):

            *** Add File: path/to/file
            <full file content lines>

            *** Update File: path/to/file
            @@
            <old block>
            ===
            <new block>

            *** Delete File: path/to/file

            *** Move File: old/path -> new/path
            @@                      (optional hunks; rename + edit in one op)
            <old block>
            ===
            <new block>

        ``Update File`` and ``Move File`` may contain multiple ``@@`` hunks.
        Returns a list of dicts: ``{"op", "path", ...}`` (a move carries
        ``{"op": "move", "src", "dst", "hunks"}``).  Raises ``ValueError`` on
        malformed input.
        """
        lines = patch.splitlines()
        ops = []
        i = 0
        n = len(lines)

        _SENTINELS = ("*** Begin Patch", "*** End Patch")

        def _header(line):
            for op, prefix in (("add", "*** Add File:"),
                               ("update", "*** Update File:"),
                               ("delete", "*** Delete File:"),
                               ("move", "*** Move File:")):
                if line.strip().startswith(prefix):
                    return op, line.split(":", 1)[1].strip()
            return None, None

        def _is_boundary(line):
            """A line that terminates a body/hunk: a header or a sentinel."""
            return _header(line)[0] is not None or line.strip() in _SENTINELS

        def _parse_hunks(idx):
            """Consume ``@@`` hunks starting at ``idx``; return (hunks, idx)."""
            hunks = []
            while idx < n and not _is_boundary(lines[idx]):
                if lines[idx].strip().startswith("@@"):
                    idx += 1
                    old_block, new_block = [], []
                    in_new = False
                    while idx < n and not lines[idx].strip().startswith("@@") and not _is_boundary(lines[idx]):
                        if lines[idx].strip() == "===":
                            in_new = True
                            idx += 1
                            continue
                        (new_block if in_new else old_block).append(lines[idx])
                        idx += 1
                    hunks.append(("\n".join(old_block), "\n".join(new_block)))
                else:
                    idx += 1
            return hunks, idx

        while i < n:
            line = lines[i]
            if not line.strip() or line.strip() in _SENTINELS:
                i += 1
                continue
            op, path = _header(line)
            if op is None:
                raise ValueError(f"Unexpected line in patch (expected a section header): {line!r}")
            i += 1
            if op == "delete":
                ops.append({"op": "delete", "path": path})
            elif op == "add":
                body = []
                while i < n and not _is_boundary(lines[i]):
                    body.append(lines[i])
                    i += 1
                ops.append({"op": "add", "path": path, "content": "\n".join(body)})
            elif op == "update":
                hunks, i = _parse_hunks(i)
                ops.append({"op": "update", "path": path, "hunks": hunks})
            elif op == "move":
                # Payload is "<old> -> <new>"; the separator is a literal
                # " -> " so paths containing "->" without surrounding spaces
                # are unaffected.
                if "->" not in path:
                    raise ValueError(
                        f"Malformed Move File header (expected '<old> -> <new>'): {path!r}")
                src, dst = path.split("->", 1)
                src, dst = src.strip(), dst.strip()
                if not src or not dst:
                    raise ValueError(
                        f"Malformed Move File header (empty source or destination): {path!r}")
                hunks, i = _parse_hunks(i)
                ops.append({"op": "move", "src": src, "dst": dst, "hunks": hunks})
        return ops

    @require_approval(risk_level="high")
    def apply_patch(self, patch: str, force: bool = False) -> str:
        """Apply a structured multi-file patch atomically.

        The patch may Add, Update, Delete, and Move/rename multiple files in a
        single call.  A ``*** Move File: <old> -> <new>`` operation renames a
        file (optionally applying ``@@`` hunks so it is renamed *and* edited in
        one atomic step) without re-transmitting the whole body.  All
        operations are validated first; only if every operation is valid are
        the changes committed to disk.  The commit phase stages
        writes/deletes/moves and rolls them back if any step fails, so on any
        error the filesystem is left in its original state.  BOM and CRLF line
        endings are preserved on Update and Move, matching ``edit_file``.

        Every affected path is locked for the duration of validate+commit, so
        a concurrent edit/write to any of those files serialises rather than
        racing.  Updated files are also checked against their last-read hash by
        default; pass ``force=True`` to bypass that staleness guard.

        Args:
            patch: Structured patch text (see ``_parse_patch`` for format).
            force: Bypass the automatic staleness guard on Update operations.

        Returns:
            Combined success message with diffs, or an error description.
        """
        import contextlib

        try:
            try:
                ops = self._parse_patch(patch)
            except ValueError as e:
                return f"Error: Invalid patch: {e}"

            if not ops:
                return "Error: Patch contains no operations"

            # Acquire per-path locks for every affected file up front, in a
            # stable (sorted) order to avoid deadlock when two patches share
            # files.  Held across validate+commit so no concurrent edit/write
            # can interleave with this atomic patch.  A move locks both its
            # source and destination so the rename is race-safe on both ends.
            affected = set()
            for op in ops:
                if op["op"] == "move":
                    affected.add(self._validate_path(op["src"]))
                    affected.add(self._validate_path(op["dst"]))
                else:
                    affected.add(self._validate_path(op["path"]))
            lock_paths = sorted(affected)
            with contextlib.ExitStack() as stack:
                for lp in lock_paths:
                    stack.enter_context(_file_locks.get_lock(lp))
                return self._apply_patch_locked(ops, force)

        except Exception as e:
            error_msg = f"Error applying patch: {str(e)}"
            logger.error(error_msg)
            return error_msg

    def _apply_patch_locked(self, ops, force: bool) -> str:
        """Validate and commit ``ops`` while holding the per-path locks."""
        try:
            # Phase 1: validate every operation and compute new content.
            # Each planned entry: (kind, safe_path, display, encoded_bytes,
            # diff, content_hash, src_path). encoded_bytes is None for deletes;
            # src_path is the source path for a move (None otherwise), so the
            # commit phase can remove the origin after writing the destination.
            planned = []
            # Track output paths produced within this transaction so two
            # operations cannot silently target the same destination (the
            # later commit would clobber the earlier result while reporting
            # success). Each op validates against the *initial* filesystem, so
            # this cross-op guard is what prevents intra-patch conflicts.
            produced = {}
            consumed = {}  # paths removed by a move/delete within this patch

            def _claim_output(path, display):
                prior = produced.get(path)
                if prior is not None:
                    return (f"Error: Conflicting operations target the same path "
                           f"'{display}' (also produced by '{prior}')")
                produced[path] = display
                return None

            for op in ops:
                if op["op"] == "move":
                    src_path = self._validate_path(op["src"])
                    dst_path = self._validate_path(op["dst"])
                    if src_path == dst_path:
                        return (f"Error: Cannot move '{op['src']}' to '{op['dst']}': "
                               f"source and destination are the same path")
                    if not os.path.exists(src_path):
                        return f"Error: Cannot move '{op['src']}': file not found"
                    # The destination must be free both on disk and within this
                    # transaction (unless a prior op in this patch removed it).
                    if os.path.exists(dst_path) and dst_path not in consumed:
                        return (f"Error: Cannot move '{op['src']}' to '{op['dst']}': "
                               f"destination already exists")
                    conflict = _claim_output(dst_path, f"{op['src']} -> {op['dst']}")
                    if conflict:
                        return conflict
                    # Read in binary to preserve BOM/CRLF like update does.
                    with open(src_path, 'rb') as f:
                        raw_bytes = f.read()
                    try:
                        original, bom = self._decode_with_bom(raw_bytes)
                    except ValueError as e:
                        return f"Error: Cannot move '{op['src']}': {e}"
                    original_hash = self._compute_content_hash(original)
                    # Automatic staleness guard on the source, mirroring update.
                    if not force:
                        recorded = _file_locks.get_read_hash(src_path)
                        if recorded is not None and recorded != original_hash:
                            return (f"Error: Cannot move '{op['src']}': file changed "
                                   f"since it was read - re-read before editing "
                                   f"(or pass force=True to override).")
                    line_ending = self._detect_line_ending(original)
                    updated = original
                    for old_block, new_block in op["hunks"]:
                        if not old_block:
                            return f"Error: Empty hunk in move for '{op['src']}'"
                        spans = self._find_spans(updated, old_block)
                        if not spans:
                            return self._not_found_error(
                                f"Error: Hunk not found in '{op['src']}'", updated, old_block,
                                self._closest_region(updated, old_block))
                        if len(spans) > 1:
                            preview = old_block[:30] + ("..." if len(old_block) > 30 else "")
                            return (f"Error: Ambiguous hunk in '{op['src']}': '{preview}' "
                                   f"matches {len(spans)} locations")
                        start, end = spans[0]
                        updated = updated[:start] + new_block + updated[end:]
                    encoded = self._encode_preserving(updated, line_ending, bom)
                    on_disk_form = encoded[len(bom):].decode('utf-8')
                    display = f"{op['src']} -> {op['dst']}"
                    planned.append(("move", dst_path, display, encoded,
                                    self._render_diff(original, updated, display),
                                    self._compute_content_hash(on_disk_form),
                                    src_path))
                    # The source path is now free for a later op in this patch.
                    consumed[src_path] = display
                    produced.pop(src_path, None)
                    continue

                safe_path = self._validate_path(op["path"])

                if op["op"] == "add":
                    if os.path.exists(safe_path) and safe_path not in consumed:
                        return f"Error: Cannot add '{op['path']}': file already exists"
                    conflict = _claim_output(safe_path, op["path"])
                    if conflict:
                        return conflict
                    encoded = op["content"].encode('utf-8')
                    planned.append(("add", safe_path, op["path"], encoded,
                                    self._render_diff("", op["content"], op["path"]),
                                    self._compute_content_hash(op["content"]), None))

                elif op["op"] == "delete":
                    if not os.path.exists(safe_path):
                        return f"Error: Cannot delete '{op['path']}': file not found"
                    # Automatic staleness guard: don't silently delete a file
                    # that changed on disk since it was last read via these tools.
                    if not force:
                        recorded = _file_locks.get_read_hash(safe_path)
                        if recorded is not None:
                            with open(safe_path, 'rb') as f:
                                raw_bytes = f.read()
                            try:
                                original, _ = self._decode_with_bom(raw_bytes)
                            except ValueError as e:
                                return f"Error: Cannot delete '{op['path']}': {e}"
                            if recorded != self._compute_content_hash(original):
                                return (f"Error: Cannot delete '{op['path']}': file changed "
                                       f"since it was read - re-read before editing "
                                       f"(or pass force=True to override).")
                    planned.append(("delete", safe_path, op["path"], None, "", None, None))
                    consumed[safe_path] = op["path"]
                    produced.pop(safe_path, None)

                elif op["op"] == "update":
                    if not os.path.exists(safe_path):
                        return f"Error: Cannot update '{op['path']}': file not found"
                    conflict = _claim_output(safe_path, op["path"])
                    if conflict:
                        return conflict
                    # Read in binary to preserve BOM/CRLF like edit_file does.
                    with open(safe_path, 'rb') as f:
                        raw_bytes = f.read()
                    try:
                        original, bom = self._decode_with_bom(raw_bytes)
                    except ValueError as e:
                        return f"Error: Cannot update '{op['path']}': {e}"
                    # Automatic staleness guard: abort if the file changed on
                    # disk since it was last read via these tools.
                    if not force:
                        original_hash = self._compute_content_hash(original)
                        recorded = _file_locks.get_read_hash(safe_path)
                        if recorded is not None and recorded != original_hash:
                            return (f"Error: Cannot update '{op['path']}': file changed "
                                   f"since it was read - re-read before editing "
                                   f"(or pass force=True to override).")
                    line_ending = self._detect_line_ending(original)
                    updated = original
                    for old_block, new_block in op["hunks"]:
                        if not old_block:
                            return f"Error: Empty hunk in update for '{op['path']}'"
                        spans = self._find_spans(updated, old_block)
                        if not spans:
                            return self._not_found_error(
                                f"Error: Hunk not found in '{op['path']}'", updated, old_block,
                                self._closest_region(updated, old_block))
                        if len(spans) > 1:
                            preview = old_block[:30] + ("..." if len(old_block) > 30 else "")
                            return (f"Error: Ambiguous hunk in '{op['path']}': '{preview}' "
                                   f"matches {len(spans)} locations")
                        start, end = spans[0]
                        updated = updated[:start] + new_block + updated[end:]
                    encoded = self._encode_preserving(updated, line_ending, bom)
                    # Hash the exact on-disk form (CRLF preserved, BOM stripped)
                    # so a subsequent binary read of this file produces an
                    # identical hash and is not falsely flagged as stale.
                    on_disk_form = encoded[len(bom):].decode('utf-8')
                    planned.append(("update", safe_path, op["path"], encoded,
                                    self._render_diff(original, updated, op["path"]),
                                    self._compute_content_hash(on_disk_form), None))

            # Phase 2: commit all operations atomically.  Writes are staged to
            # temp files in the same directory and swapped in with os.replace;
            # deletes are staged by renaming the original aside.  If any step
            # fails, all already-applied operations are rolled back so the
            # filesystem is left untouched.
            messages = []
            applied = []  # rollback log: (action, *paths)
            tmp_suffix = ".praison_patch_tmp"

            def _free_temp_path(base: str) -> str:
                """Return a staging path derived from ``base`` that does not
                collide with an existing file, so move/write staging never
                truncates or later deletes an unrelated user file that happens
                to sit at the default ``<path>.praison_patch_tmp`` name."""
                candidate = base + tmp_suffix
                counter = 0
                while os.path.lexists(candidate):
                    counter += 1
                    candidate = f"{base}{tmp_suffix}.{counter}"
                return candidate

            try:
                for kind, safe_path, display, encoded, diff, content_hash, src_path in planned:
                    if kind == "delete":
                        backup = _free_temp_path(safe_path)
                        os.replace(safe_path, backup)
                        applied.append(("delete", safe_path, backup))
                        self._file_cache.pop(safe_path, None)
                        _file_locks.clear_read_hash(safe_path)
                        messages.append(f"Deleted {display}")
                    elif kind == "move":
                        # Write the (optionally edited) content to the
                        # destination, then rename the source aside so a
                        # failure can restore it.  ``safe_path`` is the
                        # validated destination; the destination is known not
                        # to exist (checked in phase 1).
                        os.makedirs(os.path.dirname(safe_path) or ".", exist_ok=True)
                        tmp_path = _free_temp_path(safe_path)
                        src_backup = _free_temp_path(src_path)
                        try:
                            with open(tmp_path, 'wb') as f:
                                f.write(encoded)
                            os.replace(tmp_path, safe_path)
                            os.replace(src_path, src_backup)
                        except Exception:
                            if os.path.exists(tmp_path):
                                try:
                                    os.remove(tmp_path)
                                except OSError:
                                    pass
                            # If the destination was already written but the
                            # source rename failed, drop the destination so the
                            # partial move is not left behind.
                            if os.path.exists(safe_path):
                                try:
                                    os.remove(safe_path)
                                except OSError:
                                    pass
                            raise
                        # Capture the source's recorded read-hash before we
                        # clear it, so a later rollback can restore it and keep
                        # the staleness guard armed on the restored source.
                        prev_src_hash = _file_locks.get_read_hash(src_path)
                        applied.append(("move", safe_path, src_path, src_backup,
                                        prev_src_hash))
                        self._file_cache.pop(src_path, None)
                        _file_locks.clear_read_hash(src_path)
                        self._file_cache[safe_path] = content_hash
                        _file_locks.record_read_hash(safe_path, content_hash)
                        if self._post_edit_format != "off":
                            if self._apply_post_edit_format(safe_path):
                                self._refresh_hash_after_format(safe_path)
                        diagnostics = self._run_diagnostics(safe_path, display)
                        messages.append(f"Renamed {display}\n{diff}{diagnostics}")
                    else:
                        os.makedirs(os.path.dirname(safe_path) or ".", exist_ok=True)
                        tmp_path = _free_temp_path(safe_path)
                        existed = os.path.exists(safe_path)
                        backup = _free_temp_path(safe_path + ".praison_patch_bak") if existed else None
                        try:
                            with open(tmp_path, 'wb') as f:
                                f.write(encoded)
                            if existed:
                                os.replace(safe_path, backup)
                            os.replace(tmp_path, safe_path)
                        except Exception:
                            # Clean up any partially-staged temp file before
                            # propagating to the rollback handler.
                            if os.path.exists(tmp_path):
                                try:
                                    os.remove(tmp_path)
                                except OSError:
                                    pass
                            raise
                        applied.append(("write", safe_path, backup))
                        self._file_cache[safe_path] = content_hash
                        _file_locks.record_read_hash(safe_path, content_hash)
                        # Optionally format the touched file in place before
                        # diagnostics run, refreshing the recorded hash only
                        # when the formatter succeeded so partial/corrupt output
                        # is never adopted as the new baseline.
                        if self._post_edit_format != "off":
                            if self._apply_post_edit_format(safe_path):
                                self._refresh_hash_after_format(safe_path)
                        verb = "Added" if kind == "add" else "Updated"
                        diagnostics = self._run_diagnostics(safe_path, display)
                        messages.append(f"{verb} {display}\n{diff}{diagnostics}")
            except Exception:
                # Roll back in reverse order to restore the original state.
                for entry in reversed(applied):
                    action, target = entry[0], entry[1]
                    backup = entry[2]
                    try:
                        if action == "delete":
                            os.replace(backup, target)
                        elif action == "write":
                            if backup is not None:
                                os.replace(backup, target)
                            elif os.path.exists(target):
                                os.remove(target)
                        elif action == "move":
                            # entry = ("move", dst, src, src_backup, prev_src_hash):
                            # drop the freshly-written destination, restore the
                            # source, and re-arm its staleness guard so a later
                            # edit still detects external modifications.
                            src, src_backup = entry[2], entry[3]
                            prev_src_hash = entry[4] if len(entry) > 4 else None
                            if os.path.exists(target):
                                os.remove(target)
                            os.replace(src_backup, src)
                            _file_locks.clear_read_hash(target)
                            self._file_cache.pop(target, None)
                            if prev_src_hash is not None:
                                _file_locks.record_read_hash(src, prev_src_hash)
                                self._file_cache[src] = prev_src_hash
                    except OSError:
                        logger.error("Rollback failed for %s", target)
                raise

            # Success: discard delete/write backups and move source backups.
            for entry in applied:
                if entry[0] == "move":
                    backup = entry[3]
                else:
                    backup = entry[2]
                if backup is not None and os.path.exists(backup):
                    try:
                        os.remove(backup)
                    except OSError:
                        pass

            return "Success: Applied patch to {} file(s)\n\n{}".format(
                len(planned), "\n\n".join(messages))

        except Exception as e:
            error_msg = f"Error applying patch: {str(e)}"
            logger.error(error_msg)
            return error_msg

    def read_file(self, filepath: str) -> Tuple[str, str]:
        """Read a file and cache its content hash for staleness checking.
        
        Args:
            filepath: Path to the file to read
            
        Returns:
            Tuple of (content, hash) where hash can be used for staleness checking
        """
        try:
            safe_path = self._validate_path(filepath)
            
            if not os.path.exists(safe_path):
                return f"Error: File not found: {filepath}", ""
            
            # Serialise with concurrent writers on this path so the read (and
            # the hash it records) reflects a stable, fully-written file rather
            # than content observed mid-write.
            with _file_locks.get_lock(safe_path):
                # Read in binary mode to match edit_file behavior
                with open(safe_path, 'rb') as f:
                    raw_bytes = f.read()
                
                # Strip UTF-8 BOM if present (matching edit_file logic)
                if raw_bytes.startswith(b'\xef\xbb\xbf'):
                    raw_bytes = raw_bytes[3:]
                
                # Decode content (UTF-8 only, matching edit_file)
                content = raw_bytes.decode('utf-8')
                
                content_hash = self._compute_content_hash(content)
                self._file_cache[safe_path] = content_hash
                # Record the read hash in the shared registry so a later
                # edit/write to this path engages the staleness guard by default.
                _file_locks.record_read_hash(safe_path, content_hash)
            
            return content, content_hash
            
        except Exception as e:
            error_msg = f"Error reading file {filepath}: {str(e)}"
            logger.error(error_msg)
            return error_msg, ""
    
    def search_files(self, directory: str, pattern: str, 
                    file_pattern: str = "*") -> str:
        """Search for text patterns within files.
        
        Args:
            directory: Directory to search in
            pattern: Text pattern to search for
            file_pattern: File name pattern (glob) to filter files
            
        Returns:
            JSON string with search results
        """
        import json
        import glob
        from pathlib import Path
        
        try:
            safe_dir = self._validate_path(directory)
            
            if not os.path.exists(safe_dir):
                return json.dumps({"error": f"Directory not found: {directory}"})
            
            results = []
            search_pattern = os.path.join(safe_dir, "**", file_pattern)
            
            for filepath in glob.glob(search_pattern, recursive=True):
                # realpath first: the glob result may hold "link/.." segments
                filepath = os.path.realpath(filepath)
                if os.path.isfile(filepath) and is_within_root(filepath, safe_dir):
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            lines = f.readlines()
                        
                        matches = []
                        for line_num, line in enumerate(lines, 1):
                            if pattern.lower() in line.lower():
                                matches.append({
                                    "line_number": line_num,
                                    "line": line.strip(),
                                    "match_start": line.lower().find(pattern.lower())
                                })
                        
                        if matches:
                            relative_path = os.path.relpath(filepath, safe_dir)
                            results.append({
                                "file": relative_path,
                                "matches": matches
                            })
                    
                    except (UnicodeDecodeError, PermissionError):
                        # Skip files that can't be read
                        continue
            
            return json.dumps({
                "pattern": pattern,
                "directory": directory,
                "results": results,
                "total_files": len(results),
                "total_matches": sum(len(r["matches"]) for r in results)
            }, indent=2)
            
        except Exception as e:
            error_msg = f"Error searching files: {str(e)}"
            logger.error(error_msg)
            return json.dumps({"error": error_msg})


# Create default instance for direct function access
_edit_tools = EditTools()

@require_approval(risk_level="high")
def edit_file(filepath: str, old_string: str, new_string: str, 
              replace_all: bool = False, expected_hash: Optional[str] = None,
              force: bool = False) -> str:
    """Edit a file by replacing text using precise find-and-replace.
    
    Args:
        filepath: Path to the file to edit
        old_string: Text to find and replace
        new_string: Replacement text
        replace_all: Whether to replace all occurrences (default: first only)
        expected_hash: Optional SHA256 hash of expected content for staleness check
        force: Bypass the automatic staleness guard for an intentional blind write
        
    Returns:
        Success message with diff or error description
    """
    return _edit_tools.edit_file(filepath, old_string, new_string, replace_all,
                                 expected_hash, force)


@require_approval(risk_level="high")
def apply_patch(patch: str, force: bool = False) -> str:
    """Apply a structured multi-file patch atomically (Add/Update/Delete/Move).

    Args:
        patch: Structured patch text with ``*** Add File:``,
            ``*** Update File:``, ``*** Delete File:`` and
            ``*** Move File: <old> -> <new>`` sections. A Move may carry
            optional ``@@`` hunks to rename and edit a file in one operation.
        force: Bypass the automatic staleness guard on Update/Move operations.

    Returns:
        Combined success message with diffs or an error description.
    """
    return _edit_tools.apply_patch(patch, force)


def read_file(filepath: str) -> Tuple[str, str]:
    """Read a file and cache its content hash for staleness checking.
    
    Args:
        filepath: Path to the file to read
        
    Returns:
        Tuple of (content, hash) where hash can be used for staleness checking
    """
    return _edit_tools.read_file(filepath)


def search_files(directory: str, pattern: str, 
                file_pattern: str = "*") -> str:
    """Search for text patterns within files.
    
    Args:
        directory: Directory to search in
        pattern: Text pattern to search for
        file_pattern: File name pattern (glob) to filter files
        
    Returns:
        JSON string with search results
    """
    return _edit_tools.search_files(directory, pattern, file_pattern)


def create_edit_tools(workspace=None, post_edit_diagnostics: str = "auto",
                      post_edit_format: str = "auto",
                      formatters: Optional[dict] = None,
                      root: Optional[str] = None) -> EditTools:
    """Create EditTools instance with optional workspace containment.
    
    Args:
        workspace: Optional Workspace instance for path containment
        post_edit_diagnostics: Diagnostics mode ("auto"|"on"|"off"); see
            ``EditTools.__init__`` for details.
        post_edit_format: Formatter mode ("off"|"auto"|"on"); see
            ``EditTools.__init__`` for details. Defaults to ``"auto"``, which
            formats only when the project declares a formatter.
        formatters: Optional ext -> ``(tool_name, argv_template)`` override map;
            see ``EditTools.__init__`` for details.
        root: Optional base directory confining path resolution when no
            ``workspace`` is supplied; see ``EditTools.__init__`` for details.
        
    Returns:
        EditTools instance configured with workspace
    """
    return EditTools(workspace=workspace, post_edit_diagnostics=post_edit_diagnostics,
                     post_edit_format=post_edit_format, formatters=formatters,
                     root=root)