"""Tools for executing shell commands safely.

This module provides a safe interface for executing shell commands with:
- Timeout control
- Output capture
- Error handling
- Resource limits
"""

import re
import subprocess
import shlex
import logging
import math
import os
import time
import platform
import threading
# psutil is imported lazily inside methods that need it
# to avoid hard failure when the package is not installed
from typing import Dict, List, Optional, Union
from ..approval import require_approval

logger = logging.getLogger(__name__)

# Minimum grace period (seconds) always granted for stdout/stderr reader threads
# to flush already-written output after the process exits, even when the command
# consumed nearly all of its timeout budget.
_DRAIN_GRACE_SECONDS = 1.0


class _StreamDrainTimeout(Exception):
    """Raised when the direct child has already exited but a reader thread is
    still blocked draining an inherited pipe past the timeout budget.

    Distinct from ``subprocess.TimeoutExpired`` because the direct child is gone:
    the caller must report a timeout WITHOUT trying to kill an already-exited
    process.
    """


class _CommandCancelled(Exception):
    """Raised when a cooperative cancellation signal fires while the child
    process is still running, so the caller kills the process group and reports
    an ``interrupted`` outcome instead of waiting for the timeout."""

# Shell metacharacters this executor cannot honour. Detection is quote-aware:
# `git commit -m "fix: a > b"` is a legitimate command whose ">" is inside a
# quoted argument, and rejecting it would be its own false failure.
#
# A newline separates commands just as ";" does: `echo first\ntouch proof.txt`
# is two commands, and passing it to shell=False runs only `echo` while `touch`
# silently never runs -- exactly the false-success this guard exists to stop.
_SHELL_METACHARS = (">>", "<<", "&&", "||", ">", "<", "|", ";", "&", "`", "$(", "\n", "\r")

# A command substitution keeps its power inside DOUBLE quotes -- POSIX shells
# still evaluate `$(...)` and backticks there -- so `echo "$(whoami)"` is not an
# inert literal. Single quotes DO make them literal, so those stay honoured.
_DQUOTE_SUBSTITUTIONS = ("$(", "`")


def _find_shell_syntax(command: str):
    """Return the first unquoted shell metacharacter in *command*, else None.

    Command substitutions (``$(`` and backticks) are also reported when they
    appear inside double quotes, because a POSIX shell evaluates them there;
    single-quoted content stays literal and is left alone.
    """
    if not isinstance(command, str):
        return None
    quote = None
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            if quote == '"':
                for token in _DQUOTE_SUBSTITUTIONS:
                    if command.startswith(token, i):
                        return token
            if ch == quote:
                quote = None
            elif ch == "\\" and quote == '"':
                i += 1
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "\\":
            i += 1
        else:
            for token in _SHELL_METACHARS:
                if command.startswith(token, i):
                    return token
        i += 1
    return None
find_shell_syntax = _find_shell_syntax  # public name for other PraisonAI packages (G-22); the private name stays


# Credential-looking variable names are withheld from model-driven commands:
# a gateway serving untrusted chat would otherwise hand `env` / `echo $X` every
# LLM key, channel token and its own GATEWAY_AUTH_TOKEN.
_SECRET_NAME_PARTS = frozenset({"TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "CREDENTIALS", "APIKEY"})
_ENV_REF = re.compile(r"\$(\w+|\{[^}]*\})")
_ENV_REF_NT = re.compile(r"\$(\w+|\{[^}]*\})|%(\w+)%")


def _is_secret_name(name: str) -> bool:
    upper = name.upper()
    return upper.endswith("_KEY") or any(part in _SECRET_NAME_PARTS for part in upper.split("_"))


# What a model-run command inherits from the parent: only what tools need to
# start, none of which carries a credential. A denylist of secret-looking
# names let DATABASE_URL, AWS_ACCESS_KEY_ID or a PAT-in-a-URL through.
_CHILD_ENV_NAMES = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "COLORTERM",
    "TMPDIR", "TMP", "TEMP", "TZ", "PWD", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH",
    "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "WINDIR", "USERPROFILE",
    "APPDATA", "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMDATA", "NUMBER_OF_PROCESSORS",
})


def _build_subprocess_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Allowlisted parent environment, plus explicit *extra_env*.

    Operators who need another variable inside a command name it in
    PRAISONAI_SHELL_ENV_ALLOWLIST (comma-separated).
    """
    allow = {n.strip() for n in os.environ.get("PRAISONAI_SHELL_ENV_ALLOWLIST", "").split(",") if n.strip()}
    process_env = {k: v for k, v in os.environ.items()
                   if k in allow or ((k.upper() in _CHILD_ENV_NAMES or k.startswith("LC_"))
                                     and not _is_secret_name(k))}
    if extra_env:
        process_env.update(extra_env)
    return process_env
build_subprocess_env = _build_subprocess_env  # public name for other PraisonAI packages (G-22); the private name stays


def _expandvars(value: str, env: Dict[str, str]) -> str:
    """``os.path.expandvars`` against *env* rather than ``os.environ``.

    On Windows ``%VAR%`` is expanded too and names are case-insensitive,
    matching ``ntpath.expandvars``.
    """
    windows = platform.system() == 'Windows'
    if windows:
        env = {k.upper(): v for k, v in env.items()}

    def _sub(match):
        name = (match.group(1) or match.group(2)).strip("{}")
        return env.get(name.upper() if windows else name, match.group(0))

    if windows:
        return _ENV_REF_NT.sub(_sub, value) if ("$" in value or "%" in value) else value
    return _ENV_REF.sub(_sub, value) if "$" in value else value


def _is_path_list(value: str) -> bool:
    """Whether *value* lists paths, as ``PATH`` does, and holds no shell syntax."""
    return f"{os.pathsep}/" in value and re.fullmatch(r"[\w./+~:-]+", value) is not None


def _strip_command_quotes(command: str) -> str:
    """Drop one pair of quotes wrapped around a whole command line."""
    if command and len(command) >= 2 and command[0] == command[-1] and command[0] in ("'", '"'):
        # In "my python" "my script.py" the next quote ends a token.
        # In "python -c "print(123)"" it starts a quoted argument.
        next_quote = command.index(command[0], 1)
        # Skip apostrophes escaped by shlex.join inside a quoted path.
        # Parsing the whole command can succeed even with an extra wrapper.
        escaped_apostrophe = """'"'"'"""
        while command.startswith(escaped_apostrophe, next_quote):
            next_quote = command.find("'", next_quote + len(escaped_apostrophe))
        rest = command[next_quote + 1:]
        separate_argument = rest[:1].isspace()
        if separate_argument and command[next_quote - 1].isspace():
            # A quote surrounded by spaces is ambiguous. Look for a
            # separate quoted argument, possibly after unquoted flags.
            # In a wrapped command the next quote closes the padded
            # argument and is followed by whitespace or the wrapper.
            boundary = rest.find(command[0])
            separate_argument = rest.lstrip().startswith(("'", '"')) or (
                0 < boundary < len(rest) - 2
                and rest[boundary - 1].isspace()
                and not rest[boundary + 1].isspace()
            )
        if next_quote == -1 or not separate_argument:
            command = command[1:-1]
    return command


def _expand_arg(arg: str, env: Dict[str, str]) -> str:
    """Expand variables, then a leading ``~``, in one command argument."""
    return os.path.expanduser(_expandvars(arg, env))


def _resolve_cwd(cwd: str, env: Dict[str, str]) -> str:
    """Return the directory a command given *cwd* runs in.

    Expands ``~`` and variables. A missing directory falls back to the home
    directory, then to the current one.
    """
    cwd = _expandvars(os.path.expanduser(cwd), env)
    if os.path.isdir(cwd):
        return cwd
    home = os.path.expanduser("~")
    fallback = home if os.path.isdir(home) else os.getcwd()
    logger.warning(f"Working directory '{cwd}' does not exist, using '{fallback}'")
    return fallback


def start_folder(root: str, cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None) -> str:
    """Return the directory for a command given *cwd* by a tool that works in *root*, not in the current one."""
    return os.path.join(root, _expandvars(os.path.expanduser(cwd or ""), _build_subprocess_env(env)))


class ShellTools:
    """Tools for executing shell commands safely."""
    
    def __init__(self):
        """Initialize ShellTools."""
        self._check_dependencies()
        # Commands started with run_in_background=True, keyed by process_id
        self._background: Dict[str, Dict] = {}
        self._background_lock = threading.Lock()
    
    def _check_dependencies(self):
        """Check if required packages are installed (lazy — no hard failure)."""
        pass
    
    @require_approval(risk_level="critical")
    def execute_command(
        self,
        command: str,
        cwd: Optional[str] = None,
        timeout: int = 30,
        env: Optional[Dict[str, str]] = None,
        max_output_size: int = 10000,
        spill: bool = True,
        spill_dir: Optional[str] = None,
        run_in_background: bool = False,
        auto_background_after: Optional[float] = None,
    ) -> Dict[str, Union[str, int, bool]]:
        """Execute a shell command safely.
        
        Args:
            command: Command to execute
            cwd: Working directory
            timeout: Maximum execution time in seconds
            env: Environment variables
            max_output_size: Maximum output size in bytes
            spill: When True (default), output that exceeds ``max_output_size``
                is written in full to a retrievable artifact and the result
                keeps a bounded head/tail preview plus a pointer to that file,
                so the omitted middle (often where the real error lives) can be
                inspected via read_file/grep. Set False to keep the legacy
                middle-truncation behaviour with no persistence.
            spill_dir: Optional directory for overflow artifacts (defaults to a
                session/workspace dir via ``PRAISONAI_TOOL_OUTPUT_DIR`` or the
                system temp dir).
            run_in_background: When True, start the command and return
                immediately with a ``process_id`` instead of waiting (use for
                dev servers, watchers, long builds/test suites). ``timeout`` is
                ignored. Inspect it with ``get_command_output`` and end it with
                ``stop_command``.
            auto_background_after: Seconds to wait in the foreground before
                handing off a running command. A timeout at or before the
                threshold terminates it. ``timeout`` applies only in the
                foreground. After handoff, use ``get_command_output`` and
                ``stop_command``. The command runs with closed stdin.

        Returns:
            Dictionary with execution results
        """
        try:
            command = _strip_command_quotes(command)
            # Treat empty-string cwd same as None to avoid subprocess failure
            if not cwd:
                cwd = None
            # REFUSE shell syntax rather than silently mangling it.
            #
            # This executor runs shell=False, so a redirect, pipe, chain or
            # substitution is NOT interpreted -- it is passed to the program as
            # a literal argument. `echo written > redir.txt` therefore returned
            # exit_code 0, success True, stdout "written > redir.txt", and
            # created no file. The caller (often a model deciding what to do
            # next) was told its redirect had SUCCEEDED, which is worse than an
            # error: there is no signal to correct on.
            #
            # shell=True is not the fix -- running model-authored strings
            # through a shell is the injection surface this executor exists to
            # avoid. Failing loudly is.
            _unsupported = _find_shell_syntax(command)
            if _unsupported:
                return {
                    "error": (
                        f"Shell syntax {_unsupported!r} is not supported by this executor, "
                        "which runs commands directly (shell=False) so untrusted input cannot "
                        "reach a shell. Run the steps separately, or use a tool that provides "
                        "a real shell inside a sandbox."
                    ),
                    "stdout": "",
                    "stderr": "",
                    "exit_code": 1,
                    "success": False,
                }

            # Always split command for safety (no shell execution)
            # Use shlex.split with appropriate posix flag
            if platform.system() == 'Windows':
                # Non-POSIX shlex preserves backslashes and surrounding quotes.
                # Popen quotes the argv list itself, so remove the delimiters.
                command = [
                    arg[1:-1] if len(arg) >= 2 and arg[0] in ("'", '"') and arg[-1] == arg[0] else arg
                    for arg in shlex.split(command, posix=False)
                ]
            else:
                command = shlex.split(command)
            # Guard against empty command list (e.g. LLM passed empty string)
            if not command:
                return {"error": "Empty command", "stdout": "", "stderr": "", "exit_code": 1}
            
            # Set up process environment (secrets stripped, explicit env kept)
            process_env = _build_subprocess_env(env)

            # Expand tilde and environment variables in command arguments
            # (shell=False means the shell won't do this for us). Expansion
            # uses the scrubbed env so `echo $OPENAI_API_KEY` cannot leak it.
            command = [_expand_arg(arg, process_env) for arg in command]

            # Expand tilde and variables in cwd (subprocess doesn't do this)
            if cwd:
                cwd = _resolve_cwd(cwd, process_env)

            if run_in_background:
                return self._start_background(command, cwd, process_env)

            if auto_background_after is not None and not math.isfinite(auto_background_after):
                raise ValueError("auto_background_after must be finite")
            if auto_background_after is not None and auto_background_after > 0:
                return self._execute_with_auto_background(
                    command,
                    cwd,
                    process_env,
                    auto_background_after=float(auto_background_after),
                    timeout=timeout,
                    max_output_size=max_output_size,
                    spill=spill,
                    spill_dir=spill_dir,
                )

            # Start process
            start_time = time.time()
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                shell=False,  # Always use shell=False for security
                env=process_env,
                text=True
            )
            
            # Observe the agent's cooperative cancellation signal (when running
            # inside an agent tool call) so an interrupt (/stop, Ctrl-C) aborts
            # this subprocess promptly instead of waiting for the timeout. When
            # run standalone the event is None and behaviour is unchanged.
            cancel_event = self._current_cancel_event()

            try:
                # Read stdout/stderr incrementally so a progress channel (when
                # active) can surface output live while the command runs. Falls
                # back to fully-buffered behaviour when no sink is listening.
                stdout, stderr = self._communicate_streaming(process, timeout, cancel_event)

                # Handle over-budget output. Rather than permanently discarding
                # the middle (often where the real error lives), spill the full
                # buffer to a retrievable artifact and keep a bounded preview
                # plus a pointer. Zero overhead when within budget.
                result: Dict[str, Union[str, int, bool]] = {
                    'exit_code': process.returncode,
                    'success': process.returncode == 0,
                    'execution_time': time.time() - start_time,
                }
                stdout, stdout_path = self._handle_overflow(
                    stdout, "stdout", max_output_size, spill, spill_dir
                )
                stderr, stderr_path = self._handle_overflow(
                    stderr, "stderr", max_output_size, spill, spill_dir
                )
                result['stdout'] = stdout
                result['stderr'] = stderr
                if stdout_path:
                    result['stdout_artifact'] = stdout_path
                if stderr_path:
                    result['stderr_artifact'] = stderr_path
                return result
            
            except _CommandCancelled as e:
                # A cooperative interrupt (/stop, Ctrl-C) fired while the child
                # was still running. Kill the whole process group so descendants
                # do not keep mutating state, then report an interrupted outcome.
                self._kill_process_tree(process)
                result = self._partial_result(
                    e, 'Command interrupted by user', max_output_size, spill, spill_dir
                )
                result.update(interrupted=True, execution_time=time.time() - start_time)
                return result

            except _StreamDrainTimeout as e:
                # The direct child already exited; only an inherited pipe kept a
                # reader blocked. Report a timeout but do NOT kill — the direct
                # child's PID is gone (and may have been recycled), so killing it
                # would be unsafe and misleading.
                result = self._partial_result(
                    e, f'Command output streaming timed out after {timeout} seconds',
                    max_output_size, spill, spill_dir,
                )
                result.update(timed_out=True, execution_time=timeout)
                return result

            except subprocess.TimeoutExpired as e:
                # Kill process on timeout
                self._kill_process_tree(process)
                result = self._partial_result(
                    e, f'Command timed out after {timeout} seconds',
                    max_output_size, spill, spill_dir,
                )
                result.update(timed_out=True, execution_time=timeout)
                return result
                
        except Exception as e:
            # Name the exception type and log the traceback. Some exceptions
            # here really are command-execution failures caused by bad caller
            # input (e.g. a non-string command, or an env value that is not a
            # string), which must keep returning a result dict the model can
            # recover from rather than propagating. But an internal programming
            # error (a signature mismatch, say) lands here too, and reporting it
            # as a bare "Error executing command: <message>" is how such a bug
            # gets mistaken for a command failure. The type name plus a
            # traceback makes the difference visible at a glance.
            error_msg = f"Error executing command: {type(e).__name__}: {e}"
            logger.error(error_msg, exc_info=True)
            return {
                'stdout': '',
                'stderr': error_msg,
                'exit_code': -1,
                'success': False,
                'execution_time': 0
            }
    
    def _partial_result(self, exc, reason, max_output_size, spill, spill_dir):
        """Build a failed result that keeps output captured before ``exc``."""
        collect = getattr(exc, 'collect_output', None)
        stdout, stderr = collect() if collect else ('', '')
        stdout, stdout_path = self._handle_overflow(
            stdout, "stdout", max_output_size, spill, spill_dir
        )
        stderr, stderr_path = self._handle_overflow(
            stderr, "stderr", max_output_size, spill, spill_dir
        )
        result: Dict[str, Union[str, int, bool]] = {
            'stdout': stdout,
            'stderr': f"{stderr.rstrip()}\n{reason}" if stderr.strip() else reason,
            'exit_code': -1,
            'success': False,
        }
        if stdout_path:
            result['stdout_artifact'] = stdout_path
        if stderr_path:
            result['stderr_artifact'] = stderr_path
        return result

    def _spawn_logged_process(self, command, cwd, process_env, *, separate_stderr=False):
        """Spawn a process group with file-backed output that survives handoff."""
        from contextlib import ExitStack
        from tempfile import NamedTemporaryFile

        paths = []
        try:
            with ExitStack() as files:
                stdout = files.enter_context(NamedTemporaryFile(prefix="praisonai-bg-", suffix=".log", delete=False))
                paths.append(stdout.name)
                stderr = subprocess.STDOUT
                if separate_stderr:
                    stderr = files.enter_context(NamedTemporaryFile(prefix="praisonai-bg-stderr-", suffix=".log", delete=False))
                    paths.append(stderr.name)
                process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                    cwd=cwd, shell=False, env=process_env,
                    start_new_session=platform.system() != "Windows",
                )
        except BaseException:
            for path in paths:
                self._unlink_quietly(path)
            raise
        return process, paths[0], paths[1] if separate_stderr else None

    def _register_background(self, process, log_path: str, stderr_path=None) -> str:
        import uuid

        process_id = uuid.uuid4().hex[:8]
        with self._background_lock:
            if not self._background:
                import atexit
                atexit.register(self._stop_all_background)
            self._background[process_id] = {"process": process, "log_path": log_path, "stderr_path": stderr_path}
        return process_id

    def _start_background(self, command, cwd, process_env):
        """Start *command* detached, writing stdout+stderr to a log file."""
        process, log_path, _ = self._spawn_logged_process(command, cwd, process_env)
        process_id = self._register_background(process, log_path)
        return {
            'success': True,
            'process_id': process_id,
            'pid': process.pid,
            'status': 'running',
            'log_file': log_path,
        }

    def _execute_with_auto_background(
        self,
        command,
        cwd,
        process_env,
        *,
        auto_background_after: float,
        timeout: int,
        max_output_size: int,
        spill: bool,
        spill_dir: Optional[str],
    ) -> Dict[str, Union[str, int, bool]]:
        """Run *command* synchronously up to *auto_background_after* seconds, else demote to background."""
        from ..streaming.events import _tool_progress_sink, emit_tool_progress

        started = time.monotonic()
        process, log_path, stderr_path = self._spawn_logged_process(
            command, cwd, process_env, separate_stderr=True
        )
        handed_off = False
        try:
            foreground_limit = auto_background_after if timeout is None else min(auto_background_after, timeout)
            deadline = started + foreground_limit
            cancel_event = self._current_cancel_event()
            report_progress = _tool_progress_sink.get() is not None
            progress_offsets = {}
            progress_chunk_size = 4096
            if not report_progress:
                cancelled = self._wait_for_process(process, deadline, cancel_event)
            else:
                with (
                    open(log_path, encoding="utf-8", errors="replace") as stdout,
                    open(stderr_path, encoding="utf-8", errors="replace") as stderr,
                ):
                    def report_output():
                        for name, stream in (("stdout", stdout), ("stderr", stderr)):
                            if chunk := stream.read(progress_chunk_size):
                                progress_offsets[name] = progress_offsets.get(name, 0) + len(chunk)
                                emit_tool_progress(chunk, metadata={"stream": name})

                    cancelled = self._wait_for_process(process, deadline, cancel_event, report_output)
            running = process.poll() is None
            if running and not cancelled and (timeout is None or auto_background_after < timeout):
                process_id = self._register_background(process, log_path, stderr_path)
                handed_off = True
                return {
                    "success": True,
                    "backgrounded": True,
                    "status": "running",
                    "process_id": process_id,
                    "pid": process.pid,
                    "log_file": log_path,
                    "stderr_log_file": stderr_path,
                    "output": self._background_output(log_path, stderr_path, min(max_output_size, 64 * 1024)),
                    "execution_time": time.monotonic() - started,
                }

            if running or cancelled:
                self._terminate_background(process)
            result = {
                "success": not running and not cancelled and process.returncode == 0,
                "exit_code": -1 if running or cancelled else process.returncode,
                "execution_time": time.monotonic() - started,
            }
            for stream, path in (("stdout", log_path), ("stderr", stderr_path)):
                with open(path, encoding="utf-8", errors="replace") as output:
                    content = output.read()
                if report_progress and not cancelled and not running:
                    start = progress_offsets.get(stream, 0)
                    for offset in range(start, len(content), progress_chunk_size):
                        emit_tool_progress(content[offset:offset + progress_chunk_size], metadata={"stream": stream})
                result[stream], artifact = self._handle_overflow(content, stream, max_output_size, spill, spill_dir)
                if artifact:
                    result[f"{stream}_artifact"] = artifact
            if cancelled or running:
                reason = "Command interrupted by user" if cancelled else f"Command timed out after {timeout} seconds"
                result["stderr"] = "\n".join(filter(None, (result["stderr"].rstrip(), reason)))
                result["interrupted" if cancelled else "timed_out"] = True
            return result
        finally:
            if not handed_off:
                try:
                    if process.poll() is None:
                        self._terminate_background(process)
                finally:
                    self._unlink_quietly(log_path)
                    self._unlink_quietly(stderr_path)

    @staticmethod
    def _wait_for_process(process, deadline, cancel_event, on_poll=None):
        """Wait for exit, the deadline, or cancellation. Return whether cancelled."""
        while True:
            if on_poll is not None:
                on_poll()
            if process.poll() is not None:
                return False
            if cancel_event is not None and cancel_event.is_set():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.05, remaining))

    def _background_output(self, log_path, stderr_path, max_bytes, tail=None):
        if tail is not None and tail <= 0:
            return ""
        if stderr_path is None:
            stdout = self._read_log_tail(log_path, max_bytes)
            return stdout if tail is None else "\n".join(stdout.splitlines()[-tail:])
        stdout = self._read_log_tail(log_path, max_bytes // 2)
        stderr = self._read_log_tail(stderr_path, max_bytes - max_bytes // 2)
        if tail is None:
            return "\n".join(filter(None, (stdout.rstrip("\n"), stderr)))
        stdout_lines, stderr_lines = stdout.splitlines(), stderr.splitlines()
        stdout_limit = min(len(stdout_lines), max((tail + 1) // 2, tail - len(stderr_lines)))
        stderr_limit = min(len(stderr_lines), tail - stdout_limit)
        return "\n".join(stdout_lines[len(stdout_lines) - stdout_limit:] + stderr_lines[len(stderr_lines) - stderr_limit:])

    @staticmethod
    def _unlink_quietly(path: str) -> None:
        try:
            os.unlink(path)
        except OSError as exc:
            logger.debug("Could not remove temporary command log %s: %s", path, exc)

    @staticmethod
    def _read_log_tail(log_path: str, max_bytes: int = 64 * 1024) -> str:
        try:
            with open(log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - max_bytes))
                return f.read(max_bytes).decode("utf-8", errors="replace")
        except OSError as e:
            return f"<unable to read output: {e}>"

    def get_command_output(
        self,
        process_id: str,
        tail: int = 200,
        wait: float = 0.0,
    ) -> Dict[str, Union[str, int, bool, None]]:
        """Get status and latest output of a backgrounded command.

        Args:
            process_id: The process_id returned by execute_command
            tail: Maximum output lines to return. Automatically backgrounded
                commands share the line budget between stdout and stderr.
            wait: Optional bounded wait in seconds (0 = non-blocking poll)

        Returns:
            Dictionary with status ("running" or "exited"), exit_code and output
        """
        entry = self._background.get(process_id)
        if entry is None:
            return {'success': False, 'error': f'No background command with process_id {process_id!r}'}
        process = entry["process"]
        if not math.isfinite(wait):
            return {"success": False, "error": "wait must be finite"}
        if wait > 0:
            self._wait_for_process(process, time.monotonic() + wait, self._current_cancel_event())
        exit_code = process.poll()
        # Both streams are bounded even when a detached command is chatty.
        output = self._background_output(entry["log_path"], entry["stderr_path"], 64 * 1024, tail=tail)
        return {
            'success': exit_code in (None, 0),
            'process_id': process_id,
            'pid': process.pid,
            'status': 'running' if exit_code is None else 'exited',
            'exit_code': exit_code,
            'output': output,
            'log_file': entry["log_path"],
            **({"stderr_log_file": entry["stderr_path"]} if entry["stderr_path"] else {}),
        }

    def stop_command(self, process_id: str) -> Dict[str, Union[str, int, bool, None]]:
        """Stop a background command and its children.

        Args:
            process_id: The process_id returned by execute_command

        Returns:
            Dictionary with the final status and exit_code
        """
        entry = self._background.get(process_id)
        if entry is None:
            return {'success': False, 'error': f'No background command with process_id {process_id!r}'}
        process = entry["process"]
        if process.poll() is None:
            self._terminate_background(process)
        return {
            'success': True,
            'process_id': process_id,
            'status': 'exited',
            'exit_code': process.returncode,
        }

    def _terminate_background(self, process):
        """Terminate a background process group, escalating to kill."""
        if platform.system() != 'Windows':
            import signal
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # The parent exiting does not mean its children did: SIGKILL
            # whatever is left in the group so nothing outlives stop_command.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        else:
            self._kill_process_tree(process)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def _stop_all_background(self):
        """Do not leave dev servers/watchers orphaned when the interpreter exits."""
        for entry in list(self._background.values()):
            try:
                if entry["process"].poll() is None:
                    self._terminate_background(entry["process"])
            except Exception as exc:
                logger.debug("Failed to stop background command: %s", exc, exc_info=True)

    def _current_cancel_event(self):
        """Return the agent's cooperative cancellation Event, if any.

        Sourced from the injected AgentState set by the agent tool-execution
        loop. Returns ``None`` when the tool runs outside an agent (standalone),
        keeping behaviour and imports lazy with zero overhead.
        """
        try:
            from .injected import get_current_state
            state = get_current_state()
        except Exception:
            return None
        if state is None:
            return None
        return getattr(state, 'cancel_event', None)

    @staticmethod
    def _kill_process_tree(process):
        """Kill a child process and its descendants (best-effort).

        Uses psutil to reach the whole tree when available, falling back to
        ``taskkill /T`` on Windows or ``process.kill()`` otherwise. Safe to
        call if the process already exited.
        """
        try:
            import psutil
            parent = psutil.Process(process.pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            parent.kill()
        except ImportError:
            if platform.system() == 'Windows':
                # Own try: a missing/hung taskkill must not skip process.kill().
                try:
                    subprocess.run(
                        ['taskkill', '/F', '/T', '/PID', str(process.pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        timeout=10,
                    )
                except Exception:
                    pass
            try:
                process.kill()
            except Exception:
                pass
        except psutil.NoSuchProcess:
            # Process already gone — nothing to kill.
            pass

    def _communicate_streaming(self, process, timeout, cancel_event=None):
        """Read stdout/stderr line-buffered, emitting live progress.

        Reads both streams concurrently in background threads so a line on
        either stream is surfaced via ``emit_tool_progress`` as soon as it
        arrives. Preserves ``subprocess.communicate`` semantics: returns the
        full ``(stdout, stderr)`` strings and raises ``TimeoutExpired`` on
        timeout. When no progress sink is active, this still buffers the full
        output identically to the previous behaviour (the emit call is a cheap
        no-op).
        """
        import threading

        # Capture the active progress sink (set by the agent's tool-execution
        # loop via a contextvar) in THIS thread, then emit to it directly from
        # the reader threads. Capturing the sink up-front avoids relying on
        # contextvar propagation into the spawned threads.
        _sink = None
        try:
            from ..streaming import events as _stream_events
            _sink = _stream_events._tool_progress_sink.get()
        except Exception:  # streaming module unavailable — no streaming
            _sink = None

        # Stop forwarding progress once the tool has returned (e.g. on timeout),
        # so a still-draining reader thread can never emit after the result.
        stop_emitting = threading.Event()

        def _emit(line, stream_name):
            if _sink is None or stop_emitting.is_set():
                return
            try:
                _sink(_stream_events.StreamEvent(
                    type=_stream_events.StreamEventType.TOOL_PROGRESS,
                    content=line,
                    metadata={"stream": stream_name},
                ))
            except Exception as exc:  # never break command execution on a progress failure
                logger.debug("Tool progress emission failed: %s", exc, exc_info=True)

        stdout_chunks: List[str] = []
        stderr_chunks: List[str] = []
        read_errors: List[BaseException] = []

        def _pump(stream, sink_list, stream_name):
            if stream is None:
                return
            try:
                for line in iter(stream.readline, ''):
                    if line == '':
                        break
                    sink_list.append(line)
                    _emit(line, stream_name)
            except Exception as exc:
                # Surface a failed read (e.g. UnicodeDecodeError) so the caller's
                # error path reports it instead of silently returning a partial
                # prefix as if the command had succeeded.
                read_errors.append(exc)
                logger.debug("Error reading %s stream: %s", stream_name, exc, exc_info=True)
            finally:
                try:
                    stream.close()
                except Exception as exc:
                    logger.debug("Failed to close %s stream: %s", stream_name, exc, exc_info=True)

        t_out = threading.Thread(target=_pump, args=(process.stdout, stdout_chunks, "stdout"), daemon=True)
        t_err = threading.Thread(target=_pump, args=(process.stderr, stderr_chunks, "stderr"), daemon=True)
        t_out.start()
        t_err.start()

        def _with_partial(exc, drain=True):
            # Keep whatever the command already printed: on a timeout/interrupt
            # the real error usually lives in the output produced so far. The
            # caller collects only AFTER killing the child, so the pipes close
            # and readline() returns trailing text written without a newline.
            def _collect():
                if drain:
                    for reader in (t_out, t_err):
                        reader.join(timeout=_DRAIN_GRACE_SECONDS)
                return "".join(stdout_chunks), "".join(stderr_chunks)
            exc.collect_output = _collect
            return exc

        deadline = None if timeout is None else time.monotonic() + timeout
        if cancel_event is None:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                # The direct child is still running. Disable any further emission
                # and re-raise TimeoutExpired so the caller's timeout path KILLS
                # the process before returning — a recorded read error must not
                # short-circuit that cleanup (otherwise the still-running child
                # leaks with its pipes open).
                stop_emitting.set()
                raise _with_partial(exc)
        else:
            # Poll in short slices so a cooperative interrupt aborts the child
            # promptly (within the poll interval) rather than only on timeout.
            _POLL = 0.1
            while True:
                if cancel_event.is_set():
                    stop_emitting.set()
                    raise _with_partial(_CommandCancelled())
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        stop_emitting.set()
                        raise _with_partial(subprocess.TimeoutExpired(process.args, timeout))
                    wait_slice = min(_POLL, remaining)
                else:
                    wait_slice = _POLL
                try:
                    process.wait(timeout=wait_slice)
                    break
                except subprocess.TimeoutExpired:
                    continue

        # Wait for the readers to drain the pipe buffers before returning,
        # preserving subprocess.communicate()'s "all captured output" semantics.
        # A bounded join keeps the overall call within the original timeout
        # budget: if a background child inherited stdout/stderr and keeps the
        # pipe open after the direct child exits, a reader can stay blocked in
        # readline(). Rather than hang indefinitely, fall back to the configured
        # timeout result once the remaining budget is exhausted. A small minimum
        # grace is always allowed so a command that used most of its timeout can
        # still flush its already-written output.
        for reader in (t_out, t_err):
            if deadline is None:
                remaining = None
            else:
                remaining = max(_DRAIN_GRACE_SECONDS, deadline - time.monotonic())
            reader.join(timeout=remaining)

        if t_out.is_alive() or t_err.is_alive():
            # Readers still blocked on a leaked (inherited) pipe past the budget,
            # but the DIRECT child has already exited (process.wait() returned).
            # Stop emitting and signal a drain-timeout so the caller reports a
            # timeout WITHOUT trying to kill an already-exited process.
            stop_emitting.set()
            raise _with_partial(_StreamDrainTimeout(), drain=False)

        if read_errors:
            raise read_errors[0]

        return "".join(stdout_chunks), "".join(stderr_chunks)

    def _handle_overflow(self, text, kind, max_output_size, spill, spill_dir):
        """Bound over-budget output, spilling the full buffer to an artifact.

        Returns ``(preview, artifact_path_str)``. When ``text`` fits inside
        ``max_output_size`` this is a no-op returning ``(text, None)`` with zero
        overhead. On overflow with ``spill=True`` the full output is persisted
        and a head/tail preview plus pointer is returned; with ``spill=False``
        the legacy middle-truncated preview is returned and nothing is saved.
        """
        if len(text) <= max_output_size:
            return text, None

        from ._output_overflow import spill as _spill, bounded_with_pointer

        path = _spill(text, kind, spill_dir) if spill else None
        preview = bounded_with_pointer(text, max_output_size, path)
        return preview, (str(path) if path else None)

    def list_processes(self) -> List[Dict[str, Union[int, str, float]]]:
        """List running processes with their details.
        
        Returns:
            List of process information dictionaries
        """
        try:
            import psutil
        except ImportError:
            return [{"error": "psutil is required for list_processes. Install with: pip install psutil"}]
        try:
            processes = []
            for proc in psutil.process_iter(['pid', 'name', 'username', 'memory_percent', 'cpu_percent']):
                try:
                    pinfo = proc.info
                    # Handle None values for memory_percent and cpu_percent
                    # These can be None for system processes or zombie processes
                    mem_pct = pinfo['memory_percent']
                    cpu_pct = pinfo['cpu_percent']
                    processes.append({
                        'pid': pinfo['pid'],
                        'name': pinfo['name'],
                        'username': pinfo['username'],
                        'memory_percent': round(mem_pct, 2) if mem_pct is not None else 0.0,
                        'cpu_percent': round(cpu_pct, 2) if cpu_pct is not None else 0.0
                    })
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    pass
            return processes
        except Exception as e:
            error_msg = f"Error listing processes: {str(e)}"
            logger.error(error_msg)
            return []
    
    @require_approval(risk_level="critical")
    def kill_process(
        self,
        pid: int,
        force: bool = False
    ) -> Dict[str, Union[bool, str]]:
        """Kill a process by its PID.
        
        Args:
            pid: Process ID to kill
            force: Whether to force kill (-9)
            
        Returns:
            Dictionary with operation results
        """
        try:
            import psutil
        except ImportError:
            return {
                'success': False,
                'message': 'psutil is required for kill_process. Install with: pip install psutil'
            }
        try:
            process = psutil.Process(pid)
            if force:
                process.kill()  # SIGKILL
            else:
                process.terminate()  # SIGTERM
            
            return {
                'success': True,
                'message': f'Process {pid} killed successfully'
            }
        except psutil.NoSuchProcess:
            return {
                'success': False,
                'message': f'No process found with PID {pid}'
            }
        except psutil.AccessDenied:
            return {
                'success': False,
                'message': f'Access denied to kill process {pid}'
            }
        except Exception as e:
            error_msg = f"Error killing process: {str(e)}"
            logger.error(error_msg)
            return {
                'success': False,
                'message': error_msg
            }
    
    def get_system_info(self) -> Dict[str, Union[float, int, str, Dict]]:
        """Get system information.
        
        Returns:
            Dictionary with system information
        """
        try:
            import psutil
        except ImportError:
            return {"error": "psutil is required for get_system_info. Install with: pip install psutil"}
        try:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            # Use appropriate root path for the OS
            root_path = os.path.abspath(os.sep)
            disk = psutil.disk_usage(root_path)
            
            return {
                'cpu': {
                    'percent': cpu_percent,
                    'cores': psutil.cpu_count(),
                    'physical_cores': psutil.cpu_count(logical=False)
                },
                'memory': {
                    'total': memory.total,
                    'available': memory.available,
                    'percent': memory.percent,
                    'used': memory.used,
                    'free': memory.free
                },
                'disk': {
                    'total': disk.total,
                    'used': disk.used,
                    'free': disk.free,
                    'percent': disk.percent
                },
                'boot_time': psutil.boot_time(),
                'platform': platform.system()
            }
        except Exception as e:
            error_msg = f"Error getting system info: {str(e)}"
            logger.error(error_msg)
            return {}

_shell_tools = ShellTools()
execute_command = _shell_tools.execute_command
list_processes = _shell_tools.list_processes
kill_process = _shell_tools.kill_process
get_command_output = _shell_tools.get_command_output
stop_command = _shell_tools.stop_command
get_system_info = _shell_tools.get_system_info

if __name__ == "__main__":
    # Example usage
    print("\n==================================================")
    print("ShellTools Demonstration")
    print("==================================================\n")
    
    # 1. Execute command
    print("1. Command Execution")
    print("------------------------------")
    # Cross-platform directory listing
    if platform.system() == 'Windows':
        result = execute_command("dir")
    else:
        result = execute_command("ls -la")
    print(f"Success: {result['success']}")
    print(f"Output:\n{result['stdout']}")
    if result['stderr']:
        print(f"Errors:\n{result['stderr']}")
    print(f"Execution time: {result['execution_time']:.2f}s")
    print()
    
    # 2. System Information
    print("2. System Information")
    print("------------------------------")
    info = get_system_info()
    print(f"CPU Usage: {info['cpu']['percent']}%")
    print(f"Memory Usage: {info['memory']['percent']}%")
    print(f"Disk Usage: {info['disk']['percent']}%")
    print(f"Platform: {info['platform']}")
    print()
    
    # 3. Process List
    print("3. Process List (top 5 by CPU)")
    print("------------------------------")
    processes = sorted(
        list_processes(),
        key=lambda x: x['cpu_percent'],
        reverse=True
    )[:5]
    for proc in processes:
        print(f"PID: {proc['pid']}, Name: {proc['name']}, CPU: {proc['cpu_percent']}%")
    print()
    
    print("\n==================================================")
    print("Demonstration Complete")
    print("==================================================")
