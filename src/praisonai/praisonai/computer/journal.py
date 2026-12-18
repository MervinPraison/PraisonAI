"""Privacy-scrubbed Computer Use run journal, 0600 frame store, and dry-run replay."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from praisonaiagents.computer.protocols import (
    ActionResult,
    ComputerAction,
    FrameEnvelope,
)

from .privacy import scrub_secrets

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def default_runs_root() -> Path:
    """Return the default directory for persisted Computer Use run journals."""
    env_dir = os.environ.get("PRAISONAI_COMPUTER_RUNS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".local" / "state" / "praisonai" / "computer_runs"


def _resolve_inside_root(root: Path, child_name: str) -> Path:
    """Resolve ``child_name`` strictly inside ``root``, rejecting traversal."""
    if not child_name or not _SAFE_ID_RE.match(child_name) or child_name in (".", ".."):
        raise ValueError(f"Unsafe run or file identifier: {child_name!r}")
    root_resolved = root.resolve()
    try:
        from praisonaiagents.tools.path_safety import resolve_inside

        return Path(resolve_inside(root_resolved, child_name))
    except ImportError:
        candidate = (root_resolved / child_name).resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"Path escapes runs root: {child_name!r}") from exc
        return candidate


def _scrub_recursive(value: Any) -> Any:
    """Recursively scrub all string values via ``scrub_secrets`` before disk persistence."""
    if isinstance(value, str):
        return scrub_secrets(value)
    if isinstance(value, Mapping):
        return {str(k): _scrub_recursive(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_recursive(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return scrub_secrets(str(value))


def _write_secure_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes with ``0600`` owner-only permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError as exc:
        logger.debug("Could not chmod parent dir %s: %s", path.parent, exc)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    fd_handed_off = False
    try:
        try:
            os.chmod(tmp_path, 0o600)
        except OSError as exc:
            logger.debug("Could not chmod temp file %s to 0600: %s", tmp_path, exc)
        fd_handed_off = True
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if not fd_handed_off:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        os.chmod(path, 0o600)
    except OSError as exc:
        logger.debug("Could not chmod file %s to 0600: %s", path, exc)


def _append_secure_line(path: Path, line: str) -> None:
    """Append a UTF-8 JSONL line to ``path`` ensuring ``0600`` file permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write((line + "\n").encode("utf-8"))
        f.flush()
    try:
        os.chmod(path, 0o600)
    except OSError as exc:
        logger.debug("Could not chmod journal %s to 0600: %s", path, exc)


def _ext_for_mime(mime_type: str) -> str:
    m = (mime_type or "").strip().lower()
    if "png" in m:
        return "png"
    if "jpeg" in m or "jpg" in m:
        return "jpg"
    if "webp" in m:
        return "webp"
    return "bin"


class ComputerFrameStore:
    """Stores captured frame snapshots on disk with strict ``0600`` permissions."""

    def __init__(self, frames_dir: Union[str, Path]) -> None:
        self.frames_dir = Path(frames_dir)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.frames_dir, 0o700)
        except OSError as exc:
            logger.debug("Could not chmod frames_dir %s: %s", self.frames_dir, exc)

    def save_frame(
        self,
        frame: FrameEnvelope,
        *,
        frame_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist ``frame.image_bytes`` with ``0600`` permissions and return metadata."""
        ext = _ext_for_mime(frame.mime_type)
        fid = frame_id or f"frame-{frame.generation_id}-{uuid.uuid4().hex[:8]}"
        filename = f"{fid}.{ext}"
        target = _resolve_inside_root(self.frames_dir, filename)
        data = bytes(frame.image_bytes or b"")
        _write_secure_bytes(target, data)
        digest = hashlib.sha256(data).hexdigest()[:16]
        return {
            "frame_id": fid,
            "filename": filename,
            "path": str(target),
            "sha256": digest,
            "bytes_len": len(data),
            "mime_type": frame.mime_type,
            "width": frame.width,
            "height": frame.height,
            "generation_id": frame.generation_id,
            "display_id": frame.display_id or frame.geometry.display_id,
        }

    def load_frame(self, filename: str) -> Optional[bytes]:
        """Read a previously saved frame snapshot by filename."""
        target = _resolve_inside_root(self.frames_dir, filename)
        if not target.is_file():
            return None
        return target.read_bytes()

    def list_frames(self) -> List[str]:
        if not self.frames_dir.is_dir():
            return []
        return sorted(p.name for p in self.frames_dir.iterdir() if p.is_file())


class ComputerRunJournal:
    """Privacy-scrubbed append-only JSONL journal and metadata store for Computer Use runs."""

    def __init__(
        self,
        run_id: Optional[str] = None,
        *,
        root_dir: Optional[Union[str, Path]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.root_dir = Path(root_dir).expanduser() if root_dir is not None else default_runs_root()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root_dir, 0o700)
        except OSError as exc:
            logger.debug("Could not chmod runs root %s: %s", self.root_dir, exc)

        # A dot keeps adjacent numeric parts from matching the card scrubber.
        self.run_id = run_id or f"run-{int(time.time())}.{uuid.uuid4().hex[:8]}"
        self.run_dir = _resolve_inside_root(self.root_dir, self.run_id)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.run_dir, 0o700)
        except OSError as exc:
            logger.debug("Could not chmod run_dir %s: %s", self.run_dir, exc)

        self.run_meta_path = self.run_dir / "run.json"
        self.journal_path = self.run_dir / "journal.jsonl"
        self.frame_store = ComputerFrameStore(self.run_dir / "frames")

        self._lock = threading.Lock()
        self._seq: int = 0
        self._meta: Dict[str, Any] = {
            "run_id": self.run_id,
            "started_at_ms": int(time.time() * 1000),
            "ended_at_ms": None,
            "status": "running",
            "event_count": 0,
            "metadata": _scrub_recursive(dict(metadata or {})),
        }
        self._write_run_meta()

    def _write_run_meta(self) -> None:
        scrubbed = _scrub_recursive(self._meta)
        payload = json.dumps(scrubbed, indent=2, sort_keys=True).encode("utf-8")
        _write_secure_bytes(self.run_meta_path, payload)

    def record_event(self, kind: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Scrub and append a structured event line to ``journal.jsonl``."""
        scrubbed_payload = _scrub_recursive(dict(payload))
        with self._lock:
            self._seq += 1
            entry: Dict[str, Any] = {
                "seq": self._seq,
                "ts_ms": int(time.time() * 1000),
                "run_id": self.run_id,
                "kind": str(kind),
                "payload": scrubbed_payload,
            }
            line = json.dumps(entry, sort_keys=True, separators=(",", ":"))
            _append_secure_line(self.journal_path, line)
            self._meta["event_count"] = self._seq
        return entry

    def record_frame(
        self,
        frame: FrameEnvelope,
        *,
        save_bytes: bool = True,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Optionally snapshot frame bytes (0600) and append a ``frame`` event."""
        if save_bytes:
            snap = self.frame_store.save_frame(frame)
        else:
            snap = {
                "frame_id": f"frame-{frame.generation_id}",
                "bytes_len": len(frame.image_bytes or b""),
                "mime_type": frame.mime_type,
                "width": frame.width,
                "height": frame.height,
                "generation_id": frame.generation_id,
                "display_id": frame.display_id or frame.geometry.display_id,
            }
        if extra:
            snap.update(dict(extra))
        return self.record_event("frame", snap)

    def record_action(
        self,
        action: ComputerAction,
        result: ActionResult,
        *,
        tier: str = "",
        latency_ms: float = 0.0,
        safety_verdict: Any = None,
        confirm_decision: Any = None,
        preemption: Any = None,
        verification: Any = None,
    ) -> Dict[str, Any]:
        """Record a scrubbed action, verdict, confirmation, preemption, and timing entry."""
        payload: Dict[str, Any] = {
            "action_id": result.action_id,
            "verb": action.verb,
            "point": {"x": action.point.x, "y": action.point.y} if action.point else None,
            "text": action.text,
            "key": action.key,
            "keys": list(action.keys),
            "target_ref": action.target_ref,
            "app_name": action.app_name,
            "tier": tier,
            "success": result.success,
            "delivered_via": result.delivered_via,
            "blocked_reason": result.blocked_reason,
            "stale_fence": result.stale_fence,
            "message": result.message,
            "latency_ms": round(float(latency_ms), 3),
            "safety_verdict": safety_verdict,
            "confirm_decision": confirm_decision,
            "preemption": preemption,
            "verification": verification or result.metadata.get("verification"),
        }
        return self.record_event("action", payload)

    def finalize(
        self,
        status: str = "completed",
        summary: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Finalize ``run.json`` with scrubbed status and summary."""
        scrubbed_summary = (
            _scrub_recursive(dict(summary)) if summary is not None else None
        )
        with self._lock:
            self._meta["ended_at_ms"] = int(time.time() * 1000)
            self._meta["status"] = str(status)
            self._meta["event_count"] = self._seq
            if scrubbed_summary is not None:
                self._meta["summary"] = scrubbed_summary
            self._write_run_meta()
            return dict(self._meta)

    @classmethod
    def list_runs(
        cls,
        root_dir: Optional[Union[str, Path]] = None,
    ) -> List[Dict[str, Any]]:
        """List persisted runs under ``root_dir`` sorted newest-first."""
        root = Path(root_dir).expanduser() if root_dir is not None else default_runs_root()
        if not root.is_dir():
            return []
        runs: List[Dict[str, Any]] = []
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            meta_file = entry / "run.json"
            if not meta_file.is_file():
                continue
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    runs.append(data)
            except Exception as exc:
                logger.warning("Skipping unreadable run.json %s: %s", meta_file, exc)
        runs.sort(key=lambda r: int(r.get("started_at_ms") or 0), reverse=True)
        return runs

    @classmethod
    def search_runs(
        cls,
        query: str,
        root_dir: Optional[Union[str, Path]] = None,
    ) -> List[Dict[str, Any]]:
        """Case-insensitive substring search across run metadata and journal events."""
        q = (query or "").strip().lower()
        root = Path(root_dir).expanduser() if root_dir is not None else default_runs_root()
        all_runs = cls.list_runs(root_dir=root)
        if not q:
            return all_runs
        matched: List[Dict[str, Any]] = []
        for run in all_runs:
            if q in json.dumps(run, sort_keys=True).lower():
                matched.append(run)
                continue
            rid = str(run.get("run_id") or "")
            if not rid:
                continue
            try:
                jpath = _resolve_inside_root(root, rid) / "journal.jsonl"
            except ValueError:
                continue
            if jpath.is_file():
                try:
                    text = jpath.read_text(encoding="utf-8")
                    if q in text.lower():
                        matched.append(run)
                except OSError as exc:
                    logger.debug("Could not read journal %s during search: %s", jpath, exc)
        return matched

    @classmethod
    def replay_run(
        cls,
        run_id: str,
        root_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Dry-run replay returning the structured timeline without touching OS input."""
        root = Path(root_dir).expanduser() if root_dir is not None else default_runs_root()
        run_dir = _resolve_inside_root(root, run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Computer run {run_id!r} not found in {root}")

        meta_path = run_dir / "run.json"
        meta: Dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        timeline: List[Dict[str, Any]] = []
        actions: List[Dict[str, Any]] = []
        frames: List[Dict[str, Any]] = []

        journal_path = run_dir / "journal.jsonl"
        if journal_path.is_file():
            for raw_line in journal_path.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    evt = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping corrupt journal line in %s: %s", journal_path, exc)
                    continue
                timeline.append(evt)
                kind = evt.get("kind")
                if kind == "action":
                    actions.append(evt.get("payload") or {})
                elif kind == "frame":
                    frames.append(evt.get("payload") or {})

        frame_files = ComputerFrameStore(run_dir / "frames").list_frames()
        return {
            "run_id": run_id,
            "dry_run": True,
            "os_input_dispatched": False,
            "metadata": meta,
            "event_count": len(timeline),
            "action_count": len(actions),
            "frame_count": len(frames),
            "frame_files": frame_files,
            "actions": actions,
            "frames": frames,
            "timeline": timeline,
        }


def list_runs(root_dir: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """List persisted Computer Use runs under ``root_dir``."""
    return ComputerRunJournal.list_runs(root_dir=root_dir)


def search_runs(
    query: str,
    root_dir: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Search persisted Computer Use runs by substring query."""
    return ComputerRunJournal.search_runs(query, root_dir=root_dir)


def replay_run(
    run_id: str,
    root_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Dry-run replay of a recorded Computer Use run without OS input."""
    return ComputerRunJournal.replay_run(run_id, root_dir=root_dir)


__all__ = [
    "default_runs_root",
    "ComputerFrameStore",
    "ComputerRunJournal",
    "list_runs",
    "search_runs",
    "replay_run",
]
