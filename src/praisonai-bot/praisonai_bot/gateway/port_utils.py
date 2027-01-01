"""
Port checking and PID lock utilities for gateway collision prevention.

Provides utilities to check if ports are in use and manage single-instance locks.
"""

from __future__ import annotations

import base64
import os
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def is_port_in_use(host: str = "127.0.0.1", port: int = 8765) -> bool:
    """Check if a port is already in use.
    
    Args:
        host: Host to check (default: 127.0.0.1)
        port: Port to check (default: 8765)
        
    Returns:
        True if port is in use, False otherwise
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) == 0


def check_port_available(host: str, port: int) -> Tuple[bool, Optional[int]]:
    """Check if a port is available and attempt to find the process using it.
    
    Args:
        host: Host to check
        port: Port to check
        
    Returns:
        Tuple of (is_available, pid_using_port)
    """
    if not is_port_in_use(host, port):
        return True, None
    
    # Try to find the process using the port. Wrapped in a broad except so a
    # diagnostic can never break startup: on psutil 7 'connections' was removed
    # from the valid process_iter attrs and raises ValueError, so the callers'
    # actionable collision message would otherwise be unreachable.
    try:
        import psutil
        for proc in psutil.process_iter(['pid', 'name']):
            try:
                # psutil >=6 renamed Process.connections() to net_connections();
                # fall back to the old name on older releases.
                get_conns = getattr(proc, 'net_connections', None) or proc.connections
                connections = get_conns(kind='inet')
                for conn in connections:
                    if (hasattr(conn, 'laddr') and conn.laddr and
                        conn.laddr.port == port and
                        conn.laddr.ip in ('0.0.0.0', '127.0.0.1', host)):
                        return False, proc.info['pid']
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
    except Exception:
        # psutil missing or an unexpected failure: fall through and let the
        # caller render its generic collision guidance rather than crashing.
        pass
    
    return False, None


def _process_create_time(pid: int) -> Optional[float]:
    """Return a process start-time fingerprint, or None if unavailable.

    PIDs are recycled. Without a start-time fingerprint, a recycled PID is
    indistinguishable from the original and ``stop`` would signal whatever
    process inherited the number.
    """
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        # psutil missing, process already exited, or access denied: fall back
        # to a PID-only lock rather than crashing.
        return None


def _is_process_running_windows(pid: int) -> bool:
    if pid > 0xFFFFFFFF:
        return False

    import ctypes

    SYNCHRONIZE = 0x100000
    ERROR_INVALID_PARAMETER = 87
    WAIT_OBJECT_0 = 0
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel32.CloseHandle.restype = ctypes.c_int

    handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not handle:
        return ctypes.get_last_error() != ERROR_INVALID_PARAMETER
    try:
        # Keep the lock unless the handle confirms exit. An exit code of 259
        # alone cannot distinguish a live process from one that exited with it.
        return kernel32.WaitForSingleObject(handle, 0) != WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


def is_process_running(pid: Optional[int]) -> bool:
    """Probe a PID without sending a signal, including on Windows."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        return _is_process_running_windows(pid)
    try:
        # Send signal 0 on POSIX to check if process exists.
        os.kill(pid, 0)
        return True
    except PermissionError:
        # The process exists and belongs to another user. "I may not signal
        # it" is not "it is not running" — treating it as dead deletes a live
        # gateway's lock and admits a second poller for the same bot token.
        return True
    except (OSError, OverflowError, SystemError, ValueError):
        return False


# Kernel locks by (PID, path); a forked child inherits this but not the locks.
# The file must stay open: the kernel drops the lock when it is closed.
_kernel_locks: Dict[Tuple[int, str], Any] = {}


class GatewayPIDLock:
    """Manages PID lock file for single-instance gateway enforcement."""
    
    def __init__(self, lock_dir: Optional[Path] = None, host: str = "127.0.0.1", port: int = 8765,
                 lock_name: Optional[str] = None):
        """Initialize PID lock manager.
        
        Args:
            lock_dir: Directory for lock file (default: PRAISONAI_HOME or ~/.praisonai/)
            host: Gateway host
            port: Gateway port
            lock_name: Override the lock file name (used by the state lock)
        """
        self._explicit_lock_dir = lock_dir is not None
        self.lock_dir = Path(lock_dir) if lock_dir is not None else resolve_state_dir()
        self.ssl_cert = ""  # certificate file; set before ``acquire_lock`` to serve HTTPS
        # Make lock file specific to host and port to allow multiple instances
        safe_host = host.replace(":", "_").replace(".", "_")
        self.lock_file = self.lock_dir / (lock_name or f"gateway-{safe_host}-{port}.pid")
        self._resolved_legacy_lock_file: Optional[Path] = None
        self.lock_dir.mkdir(parents=True, exist_ok=True)
    
    def acquire_lock(self, host: str, port: int) -> bool:
        """Acquire the PID lock for the gateway.
        
        Args:
            host: Gateway host
            port: Gateway port
            
        Returns:
            True if lock acquired successfully, False if conflict
        """
        # The kernel lock is held until ``release_lock`` or the end of the process.
        # It lets only one of several simultaneous starts win, and it also works
        # between containers that share the folder, where a PID says nothing.
        if not self._acquire_kernel_lock():
            return False
        acquired = False
        try:
            acquired = self._acquire_locked(host, port)
        finally:
            if not acquired:
                self._release_kernel_lock()
        if acquired:
            self._resolved_legacy_lock_file = None
        return acquired

    def _kernel_lock_key(self) -> Tuple[int, str]:
        return os.getpid(), os.path.realpath(self.lock_file) + ".guard"

    def _acquire_kernel_lock(self) -> bool:
        """Lock a sidecar file (POSIX). False if another process holds the lock."""
        key = self._kernel_lock_key()
        if key in _kernel_locks:
            return True
        try:
            import fcntl
        except ImportError:  # Windows: the PID check and link() still apply
            return True
        guard = open(key[1], "a")
        try:
            # ``lockf``, not ``flock``: a forked child must not keep the lock.
            fcntl.lockf(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            guard.close()
            return False
        except OSError:  # file system without locks: only the PID check applies
            guard.close()
            return True
        _kernel_locks[key] = guard
        return True

    def _release_kernel_lock(self) -> None:
        guard = _kernel_locks.pop(self._kernel_lock_key(), None)
        if guard is not None:
            guard.close()

    def _acquire_locked(self, host: str, port: int) -> bool:
        current_pid = os.getpid()
        
        # Check if lock file exists
        if self.lock_file.exists():
            try:
                lock_content = self.lock_file.read_text().strip()
                if lock_content:
                    lines = lock_content.split('\n')
                    if lines:
                        existing_pid = int(lines[0])
                        existing_create_time = None
                        if len(lines) >= 5 and lines[4]:
                            try:
                                existing_create_time = float(lines[4])
                            except ValueError:
                                existing_create_time = None

                        if (existing_pid == current_pid
                                and self._create_time_matches(existing_pid, existing_create_time)):
                            # Re-acquire by the same process (in-process restart).
                            # A container's gateway is always PID 1, so a lock that a
                            # killed one left on a volume can carry our PID too.
                            return True

                        # A recycled PID must not be mistaken for the original
                        # holder: if the fingerprint no longer matches, the
                        # original process is gone even though the number is live.
                        if (self._is_process_running(existing_pid)
                                and self._create_time_matches(existing_pid, existing_create_time)):
                            return False  # Lock held by active process

                        # Process dead or recycled PID, remove stale lock
                        self._remove_stale_lock()
            except (ValueError, OSError):
                # Corrupted lock file, remove it
                self._remove_stale_lock()
        
        # Write new lock atomically to avoid race condition. The create-time
        # fingerprint lets a later stop/status distinguish us from a recycled PID.
        create_time = _process_create_time(current_pid)
        create_time_line = "" if create_time is None else repr(create_time)
        lock_content = f"{current_pid}\n{host}\n{port}\n{int(time.time())}\n{create_time_line}\n"
        if self.ssl_cert:
            # The certificate itself: its file may be renewed while this process
            # still serves the one it started with.
            found = re.search(rb"-----BEGIN CERTIFICATE-----([^-]+)", Path(self.ssl_cert).read_bytes())
            lock_content += (b"".join(found[1].split()).decode() if found else "?") + "\n"
        # Exclusive claim: write a private temp file, then hard-link it into
        # place. ``link`` fails if the lock already exists, so a racing claimant
        # can never overwrite a live holder (unlike rename/replace).
        temp_lock_file = self.lock_file.with_name(f"{self.lock_file.name}.{current_pid}.tmp")
        try:
            temp_lock_file.write_text(lock_content)
            try:
                os.link(temp_lock_file, self.lock_file)
            except FileExistsError:
                return False
            except OSError:
                # Filesystem without hard links: fall back to O_EXCL create.
                fd = os.open(self.lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                with os.fdopen(fd, "w") as f:
                    f.write(lock_content)
            return True
        except OSError:
            return False
        finally:
            try:
                temp_lock_file.unlink()
            except OSError:
                pass
    
    def release_lock(self) -> None:
        """Release the PID lock."""
        legacy_target = self._resolved_legacy_lock_file
        target = legacy_target or self.lock_file
        self._resolved_legacy_lock_file = None
        try:
            if target.exists():
                target.unlink()
        except OSError:
            pass
        if legacy_target is None:
            self._release_kernel_lock()  # last, so the next owner's file is not removed

    def _read_lock_file(self, lock_file: Path) -> Optional[dict]:
        """Parse a PID lock file and check whether its recorded process is live."""
        if not lock_file.exists():
            return None

        try:
            lock_content = lock_file.read_text().strip()
            if not lock_content:
                return None

            lines = lock_content.split('\n')
            if len(lines) < 4:
                return None

            pid = int(lines[0])
            host = lines[1]
            port = int(lines[2])
            timestamp = int(lines[3])
            create_time = None
            if len(lines) >= 5 and lines[4]:
                try:
                    create_time = float(lines[4])
                except ValueError:
                    create_time = None

            return {
                'pid': pid,
                'host': host,
                'port': port,
                'timestamp': timestamp,
                'create_time': create_time,
                'ssl_cert': lines[5] if len(lines) >= 6 else "",
                # Alive AND still the process we recorded: a recycled PID is not
                # the original gateway even though the number is running.
                'is_running': (self._is_process_running(pid)
                               and self._create_time_matches(pid, create_time)),
            }
        except (ValueError, OSError):
            return None

    def get_lock_info(self) -> Optional[dict]:
        """Get information about the current lock.
        
        When ``PRAISONAI_HOME`` points to a custom directory and no PID lock
        exists there yet, read/stop/discovery callers (those not passing an
        explicit ``lock_dir``) fall back to checking ``~/.praisonai`` for a
        *live* PID lock so an upgraded CLI can still discover and stop a
        pre-upgrade gateway.

        Returns:
            Dict with lock info or None if no valid lock
        """
        if self.lock_file.exists():
            self._resolved_legacy_lock_file = None
            return self._read_lock_file(self.lock_file)

        if not self._explicit_lock_dir:
            from .._paths import is_custom_praisonai_home, legacy_praisonai_home

            if is_custom_praisonai_home():
                legacy_file = legacy_praisonai_home() / self.lock_file.name
                legacy_info = self._read_lock_file(legacy_file)
                if legacy_info and legacy_info.get("is_running"):
                    self._resolved_legacy_lock_file = legacy_file
                    return legacy_info

        self._resolved_legacy_lock_file = None
        return None
    
    def _create_time_matches(self, pid: int, expected_create_time: Optional[float]) -> bool:
        """Return True if pid's start time matches the recorded fingerprint.

        A missing fingerprint (older lock or psutil unavailable) is treated as a
        match so behaviour degrades to the previous PID-only check rather than
        wrongly reclaiming a live lock.
        """
        if expected_create_time is None:
            return True
        actual = _process_create_time(pid)
        if actual is None:
            return True
        return abs(actual - expected_create_time) < 1e-3
    
    def _lock_is_ours(self) -> bool:
        """Return True if the current lock file identifies a live process.

        Used before a stop/refuse decision so a recycled PID is never mistaken
        for the original gateway.
        """
        info = self.get_lock_info()
        return bool(info and info.get('is_running'))
    
    def _is_process_running(self, pid: int) -> bool:
        """Check if a process with given PID is running."""
        return is_process_running(pid)
    
    def _remove_stale_lock(self) -> None:
        """Remove stale lock file."""
        try:
            if self.lock_file.exists():
                self.lock_file.unlink()
        except OSError:
            pass


def resolve_state_dir() -> Path:
    """Return the gateway's shared mutable state root (``PRAISONAI_HOME`` or ``~/.praisonai``).

    All gateway locks, durable queues, pairing stores, home channels and hook
    stores live under this root, so ``PRAISONAI_HOME`` identifies and isolates
    a gateway instance.
    """
    from .._paths import praisonai_home

    return praisonai_home()


def state_lock(state_dir: Optional[Path] = None, host: str = "127.0.0.1",
               port: int = 8765) -> GatewayPIDLock:
    """Single-instance lock keyed on the shared state directory, regardless of port.

    Two gateways sharing one state root would poll the same bot tokens and write
    the same SQLite stores concurrently (split-brain), so only one may own it.
    """
    return GatewayPIDLock(lock_dir=state_dir, host=host,
                          port=port, lock_name="gateway.state.pid")


def has_live_state_lock(state_dir: Path) -> bool:
    """Return ``True`` if a live gateway currently holds the state lock in *state_dir*.

    Performs a non-destructive read-only probe without creating *state_dir* or
    any lock files. Checks both the PID lock file and the POSIX kernel lock
    sidecar (without disturbing any kernel lock held by the current process).
    """
    root = Path(state_dir)
    if not root.is_dir():
        return False

    lock_file = root / "gateway.state.pid"
    if lock_file.is_file():
        info = state_lock(state_dir=root).get_lock_info()
        if info and info.get("is_running"):
            return True

    guard_path = os.path.realpath(lock_file) + ".guard"
    if (os.getpid(), guard_path) in _kernel_locks:
        return True
    if os.path.isfile(guard_path):
        try:
            import fcntl
        except ImportError:
            return False
        try:
            with open(guard_path, "a") as guard:
                fcntl.lockf(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            return True
        except OSError:
            return False
    return False


def tls_files(config) -> Tuple[Optional[str], Optional[str]]:
    """The certificate and key files the gateway serves HTTPS with, or two ``None``.

    Raises ``ValueError`` when only one is set or the pair cannot be loaded.
    """
    cert, key = (os.path.abspath(os.path.expanduser(str(path))) if path else None
                 for path in (getattr(config, "ssl_cert", None), getattr(config, "ssl_key", None)))
    if not cert and not key:
        return None, None
    if not (cert and key):
        raise ValueError(
            "gateway: ssl_cert and ssl_key must both be set to serve HTTPS; "
            f"{'ssl_key' if cert else 'ssl_cert'} is missing or empty.")
    import ssl

    try:
        # The password callback keeps OpenSSL from prompting on the terminal.
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key, password=lambda: "")
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"gateway: cannot serve HTTPS with ssl_cert {cert} and ssl_key {key}: {exc}") from exc
    return cert, key


def _on_this_machine(host: str) -> bool:
    """Whether *host* is an address of this machine: only those can be bound."""
    try:
        family, *_, address = socket.getaddrinfo(host, 0, type=socket.SOCK_STREAM)[0]
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.bind(address)
    except (OSError, UnicodeError):
        return False
    return True


def local_endpoint(host: str, port: int) -> tuple:
    """Scheme and extra ``urlopen`` arguments to reach the gateway running here on *port*.

    A gateway that serves HTTPS keeps its certificate in its lock. The TLS
    context trusts that one certificate, whatever host name it was issued for, so a
    local request also works with a self-signed one.
    """
    from .._paths import is_custom_praisonai_home, legacy_praisonai_home

    cert = ""
    state_dir = resolve_state_dir()
    if state_dir.is_dir():
        locks: Tuple[GatewayPIDLock, ...] = (
            GatewayPIDLock(host=host, port=port),
            state_lock(),
        )
    elif is_custom_praisonai_home() and legacy_praisonai_home().is_dir():
        legacy_dir = legacy_praisonai_home()
        locks = (
            GatewayPIDLock(lock_dir=legacy_dir, host=host, port=port),
            state_lock(legacy_dir),
        )
    else:
        locks = ()
    for lock in locks:
        info = lock.get_lock_info() or {}
        if info.get("is_running") and info.get("port") == port:
            cert = cert or info.get("ssl_cert", "")
    if not cert or not _on_this_machine(host):
        return "http", {}
    import ssl

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    try:
        context.load_verify_locations(cadata=base64.b64decode(cert))
    except (OSError, ValueError):
        pass  # not readable: the request then fails with a certificate error
    return "https", {"context": context}


def format_state_collision_error(state_dir: Path, lock_info: Optional[dict] = None) -> str:
    """Error shown when another live gateway already owns the shared state."""
    holder = ""
    if lock_info:
        holder = f" (PID {lock_info['pid']} on {lock_info['host']}:{lock_info['port']})"
    return "\n".join([
        f"Error: another gateway already owns the state at {state_dir}{holder}.",
        "",
        "  Two gateways sharing state poll the same bot tokens and write the same",
        "  queues, causing 409 Conflict errors and duplicate delivery.",
        "  Stop it:  praisonai gateway stop",
        "  Or run an isolated gateway with its own state and bot tokens:",
        "    PRAISONAI_HOME=/srv/gateway-b praisonai gateway start",
    ])


def format_collision_error(host: str, port: int, lock_info: Optional[dict] = None) -> str:
    """Format a user-friendly error message for port collisions.
    
    Args:
        host: Gateway host
        port: Gateway port
        lock_info: Optional lock information
        
    Returns:
        Formatted error message with actionable guidance
    """
    port_desc = f"{host}:{port}" if host != "127.0.0.1" else f"port {port}"
    
    lines = [
        f"Error: Gateway {port_desc} is already in use.",
        ""
    ]
    
    if lock_info and lock_info.get('is_running'):
        pid = lock_info['pid']
        lines.extend([
            f"  Another gateway may be running (PID {pid}).",
            "  Stop it:  praisonai gateway stop",
            "",
            "  Only ONE gateway process may poll each bot token. To run a second,",
            "  isolated gateway give it its own state, bot tokens and port:",
            f"    PRAISONAI_HOME=/srv/gateway-b GATEWAY_PORT={port + 1} praisonai gateway start",
        ])
    else:
        lines.extend([
            "  Another process may be using this port.",
            f"  Use a different port:  praisonai gateway start --port {port + 1}",
            f"  Or set environment variable:  GATEWAY_PORT={port + 1}",
        ])
    
    return "\n".join(lines)
