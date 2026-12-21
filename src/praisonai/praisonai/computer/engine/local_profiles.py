"""Local hardware RAM profiling, GPU inference serialization, and quirk guards.

Consumes ``praisonaiagents.local`` read-only without introducing any network
calls during default/offline operation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import subprocess
import sys
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)


class HardwareTier(str, Enum):
    """Unified-memory / RAM tiers for local multimodal execution."""

    TINY_8GB = "tiny_8gb"
    LEAN_16GB = "lean_16gb"
    BALANCED_32GB = "balanced_32gb"
    FULL_48GB = "full_48gb"


@dataclass(frozen=True)
class LocalHardwareProfile:
    """Hardware-aware local model sizing and concurrency policy."""

    tier: HardwareTier
    ram_gb: float
    serialize_gpu_prefill: bool
    recommended_vlm: str
    recommended_stt: str
    recommended_decider: str
    max_num_ctx: int
    detected_engines: Tuple[str, ...] = ()
    recommended_motor: str = "mertkayacs/deixis-4b"


def _detect_windows_ram_gb(kernel32: Any = None) -> Optional[float]:
    """Detect total physical RAM on Windows via ``GlobalMemoryStatusEx`` (stdlib ``ctypes``)."""
    import ctypes

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    try:
        lib = kernel32
        if lib is None:
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return None
            lib = windll.kernel32
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if lib.GlobalMemoryStatusEx(ctypes.byref(stat)) and stat.ullTotalPhys > 0:
            return round(stat.ullTotalPhys / float(1024 ** 3), 2)
    except Exception as exc:
        logger.debug("Windows GlobalMemoryStatusEx RAM detection failed: %s", exc)
    return None


def detect_ram_gb() -> float:
    """Detect total system RAM in GiB using stdlib only (no third-party deps)."""
    if sys.platform == "win32":
        win_gb = _detect_windows_ram_gb()
        if win_gb is not None and win_gb > 0:
            return win_gb

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if isinstance(page_size, int) and isinstance(phys_pages, int) and page_size > 0 and phys_pages > 0:
                return round((page_size * phys_pages) / float(1024 ** 3), 2)
        except (ValueError, OSError) as exc:
            logger.debug("os.sysconf RAM detection unavailable: %s", exc)

    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            mem_bytes = int(out.decode("utf-8").strip())
            if mem_bytes > 0:
                return round(mem_bytes / float(1024 ** 3), 2)
        except Exception as exc:
            logger.debug("sysctl hw.memsize RAM detection failed: %s", exc)

    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / float(1024 ** 2), 2)
        except Exception as exc:
            logger.debug("/proc/meminfo RAM detection failed: %s", exc)

    return 16.0


def detect_hardware_profile(
    ram_gb: Optional[float] = None,
    *,
    probe_local_engines: bool = False,
) -> LocalHardwareProfile:
    """Select the appropriate :class:`LocalHardwareProfile` for this machine.

    By default ``probe_local_engines=False`` so callers remain deterministic and
    zero-egress unless local daemon probing is explicitly requested.
    """
    detected_ram = float(ram_gb) if ram_gb is not None else detect_ram_gb()

    detected_engines: Tuple[str, ...] = ()
    if probe_local_engines:
        try:
            from praisonaiagents.local import discover

            found = discover()
            engines: set[str] = set()
            for entry in found:
                if isinstance(entry, Mapping):
                    if entry.get("blocked") is not None:
                        continue
                    eng = entry.get("engine")
                else:
                    if getattr(entry, "blocked", None) is not None:
                        continue
                    eng = getattr(entry, "engine", None)
                if eng is not None:
                    name = _normalize_engine_name(eng)
                    if name:
                        engines.add(name)
            detected_engines = tuple(sorted(engines))
        except Exception as exc:
            logger.debug("Local engine discovery skipped: %s", exc)

    if detected_ram < 12.0:
        return LocalHardwareProfile(
            tier=HardwareTier.TINY_8GB,
            ram_gb=detected_ram,
            serialize_gpu_prefill=True,
            recommended_vlm="qwen3-vl:2b",
            recommended_stt="whisper-tiny",
            recommended_decider="mertkayacs/deem-4b",
            max_num_ctx=2048,
            detected_engines=detected_engines,
            recommended_motor="mertkayacs/deixis-0.8b",
        )
    if detected_ram < 24.0:
        return LocalHardwareProfile(
            tier=HardwareTier.LEAN_16GB,
            ram_gb=detected_ram,
            serialize_gpu_prefill=True,
            recommended_vlm="qwen3-vl:4b",
            recommended_stt="whisper-tiny",
            recommended_decider="mertkayacs/deem-4b",
            max_num_ctx=4096,
            detected_engines=detected_engines,
            recommended_motor="mertkayacs/deixis-4b",
        )
    if detected_ram < 44.0:
        return LocalHardwareProfile(
            tier=HardwareTier.BALANCED_32GB,
            ram_gb=detected_ram,
            serialize_gpu_prefill=True,
            recommended_vlm="qwen3-vl:8b",
            recommended_stt="whisper-small",
            recommended_decider="mertkayacs/deem-4b",
            max_num_ctx=8192,
            detected_engines=detected_engines,
            recommended_motor="mertkayacs/deixis-4b",
        )
    return LocalHardwareProfile(
        tier=HardwareTier.FULL_48GB,
        ram_gb=detected_ram,
        serialize_gpu_prefill=False,
        recommended_vlm="qwen3-vl:30b",
        recommended_stt="whisper-medium",
        recommended_decider="mertkayacs/deem-4b",
        max_num_ctx=16384,
        detected_engines=detected_engines,
        recommended_motor="mertkayacs/deixis-4b",
    )


class GPUInferenceSemaphore:
    """Serializes Metal / VRAM prefill on <= 32 GB machines so STT + VLM never contend."""

    def __init__(
        self,
        profile: Optional[LocalHardwareProfile] = None,
        *,
        max_concurrency: Optional[int] = None,
    ) -> None:
        if max_concurrency is not None:
            limit = max(1, int(max_concurrency))
        elif profile is not None:
            limit = 1 if profile.serialize_gpu_prefill else 2
        else:
            limit = 1
        self.max_concurrency = limit
        self._sync_sem = threading.BoundedSemaphore(limit)
        self._async_sem: Optional[asyncio.Semaphore] = None
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        self._state_lock = threading.Lock()
        self.active_count: int = 0
        self.peak_active: int = 0
        self.total_acquisitions: int = 0

    def _on_enter(self) -> None:
        with self._state_lock:
            self.active_count += 1
            self.total_acquisitions += 1
            if self.active_count > self.peak_active:
                self.peak_active = self.active_count

    def _on_exit(self) -> None:
        with self._state_lock:
            self.active_count = max(0, self.active_count - 1)

    def acquire(self, timeout: Optional[float] = None) -> bool:
        acquired = (
            self._sync_sem.acquire(timeout=timeout)
            if timeout is not None
            else self._sync_sem.acquire()
        )
        if acquired:
            self._on_enter()
        return acquired

    def release(self) -> None:
        self._on_exit()
        self._sync_sem.release()

    def __enter__(self) -> "GPUInferenceSemaphore":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def _get_async_sem(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._async_sem is None or self._async_loop is not loop:
            self._async_sem = asyncio.Semaphore(self.max_concurrency)
            self._async_loop = loop
        return self._async_sem

    async def __aenter__(self) -> "GPUInferenceSemaphore":
        await self._get_async_sem().acquire()
        self._on_enter()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._on_exit()
        self._get_async_sem().release()


_FROZEN_NUM_CTX_REGISTRY: Dict[Tuple[str, str], int] = {}
_FROZEN_LOCK = threading.Lock()


def reset_frozen_num_ctx_cache() -> None:
    """Clear remembered ``num_ctx`` pins (primarily for unit tests)."""
    with _FROZEN_LOCK:
        _FROZEN_NUM_CTX_REGISTRY.clear()


def _normalize_engine_name(engine: Any) -> str:
    if hasattr(engine, "value"):
        return str(engine.value).lower()
    return str(engine or "").strip().lower()


def apply_local_quirk_guards(
    kwargs: Mapping[str, Any],
    engine: Any,
    model: str = "",
    *,
    frozen_num_ctx: Optional[int] = None,
    num_ctx: Optional[int] = None,
    api_style: str = "openai_chat",
    disable_thinking: bool = True,
) -> Dict[str, Any]:
    """Enforce ``praisonaiagents.local.quirktable`` invariants on request kwargs.

    Guards enforced:
    - On ``api_style="ollama_native"`` (``/api/chat``, ``/api/generate``), sets
      ``think=False`` when ``disable_thinking=True`` and places frozen
      ``num_ctx`` inside ``options["num_ctx"]``.
    - On OpenAI-compatible routes (``openai_chat`` / ``openai_v1``), strips
      native ``think`` and enforces ``reasoning_effort="none"`` so thinking
      tokens never stall real-time control loops.
    - Refuses combining ``response_format`` (or Ollama ``format``) with
      ``tools`` on Ollama (silent fabrication quirk).
    - Freezes ``num_ctx`` per ``(engine, model)`` so Ollama never silently
      reloads the model mid-session.
    - Strips ``keep_alive=0`` to avoid evicting another caller's resident model.
    - Drops unsupported ``response_format`` JSON schema on ``mlx_lm``.
    """
    out: Dict[str, Any] = dict(kwargs)
    engine_name = _normalize_engine_name(engine)
    style_name = str(api_style or "openai_chat").strip().lower()
    is_ollama_native = style_name == "ollama_native"

    active_quirks = frozenset()
    try:
        from praisonaiagents.local import ApiStyle, LocalEngine, Quirk, quirks_for

        try:
            eng_enum = LocalEngine(engine_name)
        except ValueError:
            eng_enum = LocalEngine.UNKNOWN
        try:
            style_enum = ApiStyle(style_name)
        except ValueError:
            style_enum = ApiStyle.OPENAI_CHAT
        active_quirks = quirks_for(eng_enum, style_enum)
    except Exception as exc:
        logger.debug("praisonaiagents.local quirk lookup unavailable: %s", exc)
        Quirk = None  # type: ignore[assignment]

    if is_ollama_native:
        if disable_thinking:
            out["think"] = False
    else:
        if "think" in out:
            out.pop("think")
        if disable_thinking:
            out["reasoning_effort"] = "none"

    has_tools = bool(out.get("tools"))
    has_format = bool(out.get("response_format")) or bool(out.get("format"))
    ollama_format_tools_quirk = (
        engine_name == "ollama"
        or (Quirk is not None and Quirk.FORMAT_AND_TOOLS_MUTUALLY_DESTRUCTIVE in active_quirks)
    )
    if ollama_format_tools_quirk and has_tools and has_format:
        raise ValueError(
            "Cannot combine response_format/format with tools on Ollama: "
            "Ollama silently suppresses tool calls and fabricates an answer."
        )

    if engine_name in {"mlx_lm", "mlx"} and isinstance(out.get("response_format"), Mapping):
        if out["response_format"].get("type") == "json_schema":
            logger.warning("Dropping unsupported json_schema response_format for %s", engine_name)
            out.pop("response_format", None)

    if "keep_alive" in out and str(out["keep_alive"]).strip() in {"0", "0s", "0m"}:
        logger.warning("Stripping keep_alive=0 to avoid evicting shared local model")
        out.pop("keep_alive", None)

    key = (engine_name, str(model or ""))
    options = dict(out["options"]) if isinstance(out.get("options"), Mapping) else None
    requested_ctx = out.get("num_ctx")
    if requested_ctx is None and options is not None:
        requested_ctx = options.get("num_ctx")
    if requested_ctx is None and num_ctx is not None:
        requested_ctx = int(num_ctx)

    target_ctx: Optional[int] = int(frozen_num_ctx) if frozen_num_ctx is not None else None
    with _FROZEN_LOCK:
        if target_ctx is not None:
            _FROZEN_NUM_CTX_REGISTRY[key] = target_ctx
        elif key in _FROZEN_NUM_CTX_REGISTRY:
            target_ctx = _FROZEN_NUM_CTX_REGISTRY[key]
        elif requested_ctx is not None:
            target_ctx = int(requested_ctx)
            _FROZEN_NUM_CTX_REGISTRY[key] = target_ctx

    if target_ctx is not None:
        if requested_ctx is not None and int(requested_ctx) != target_ctx:
            logger.warning(
                "Pinning num_ctx for %s/%s to frozen value %d (requested %s)",
                engine_name,
                model,
                target_ctx,
                requested_ctx,
            )
        if is_ollama_native:
            out.pop("num_ctx", None)
            native_options = dict(options) if options is not None else {}
            native_options["num_ctx"] = target_ctx
            out["options"] = native_options
        else:
            if "num_ctx" in out or options is None:
                out["num_ctx"] = target_ctx
            if options is not None:
                options["num_ctx"] = target_ctx
                out["options"] = options

    return out


__all__ = [
    "HardwareTier",
    "LocalHardwareProfile",
    "GPUInferenceSemaphore",
    "detect_ram_gb",
    "detect_hardware_profile",
    "apply_local_quirk_guards",
    "reset_frozen_num_ctx_cache",
]
