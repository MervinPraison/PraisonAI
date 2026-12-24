"""Declarative session identity for YAML agent runs (issue #7883).

CLI resume-or-create is available via ``--session`` plus ``--create-session``
(#7884). This module reads an optional session block from the agents YAML so
``praisonai run agents.yaml`` can pin a stable session id without extra flags.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

_RUN_SESSION_KEYS = frozenset(
    {"session", "session_id", "create_session", "require_existing_session"}
)


@dataclass(frozen=True)
class YamlRunSession:
    """Session options declared in an agents YAML file."""

    session_id: Optional[str] = None
    create_session: Optional[bool] = None
    require_existing_session: bool = False


def _coerce_bool(value: Any, key: str) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "1", "on"):
            return True
        if lowered in ("false", "no", "0", "off"):
            return False
    raise ValueError(f"YAML {key} must be a boolean.")


def _is_session_name(value: Any) -> bool:
    """A mapping under ``session`` holds bot/gateway settings, not an identity."""
    return not isinstance(value, (dict, list, bool))


def _has_run_session_keys(settings: Dict[str, Any]) -> bool:
    return any(
        key not in ("session", "session_id") or _is_session_name(settings[key])
        for key in _RUN_SESSION_KEYS.intersection(settings)
    )


def _session_id_from(settings: Dict[str, Any]) -> Optional[str]:
    for key in ("session_id", "session"):
        value = settings.get(key)
        if value and _is_session_name(value):
            session_id = str(value).strip()
            if session_id:
                return session_id
    return None


def parse_yaml_run_session(config: Dict[str, Any]) -> YamlRunSession:
    """Extract run-session fields from a parsed YAML mapping (non-mutating)."""
    if not isinstance(config, dict):
        return YamlRunSession()

    block: Dict[str, Any] = {}
    nested = config.get("run")
    has_root_settings = _has_run_session_keys(config)
    if has_root_settings and nested is not None and not isinstance(nested, dict):
        raise ValueError("YAML run must be a mapping.")

    # Older files can carry unrelated run metadata without session settings.
    if isinstance(nested, dict) and (has_root_settings or _has_run_session_keys(nested)):
        unknown_keys = nested.keys() - _RUN_SESSION_KEYS
        if unknown_keys:
            names = ", ".join(sorted(map(str, unknown_keys)))
            raise ValueError(f"Unknown YAML run session settings: {names}.")
        block.update(nested)

    session_id = _session_id_from(block) or _session_id_from(config)
    for key in ("create_session", "require_existing_session"):
        if key in config:
            block.setdefault(key, config[key])

    create_session = _coerce_bool(block.get("create_session"), "create_session")
    require_existing = _coerce_bool(block.get("require_existing_session"), "require_existing_session") is True

    return YamlRunSession(
        session_id=session_id,
        create_session=create_session,
        require_existing_session=require_existing,
    )


def strip_yaml_run_session_keys(config: Dict[str, Any]) -> Dict[str, Any]:
    """Remove run-session keys so agent validation does not treat them as agents."""
    if not isinstance(config, dict):
        return config
    out = dict(config)
    for key in _RUN_SESSION_KEYS:
        out.pop(key, None)
    nested = out.get("run")
    if isinstance(nested, dict):
        cleaned = {k: v for k, v in nested.items() if k not in _RUN_SESSION_KEYS}
        if cleaned:
            out["run"] = cleaned
        else:
            out.pop("run", None)
    return out


def resolve_create_session(spec: YamlRunSession) -> bool:
    """Whether a missing on-disk session should be created for this YAML run."""
    if not spec.session_id:
        return False
    if spec.require_existing_session:
        return False
    if spec.create_session is not None:
        return spec.create_session
    # Default for declarative YAML: match Python ``Session(session_id=...)`` semantics.
    return True


def _load_yaml_mapping(file_path: str) -> Dict[str, Any]:
    path = Path(file_path)
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return raw if isinstance(raw, dict) else {}


def load_yaml_run_session(file_path: str) -> YamlRunSession:
    return parse_yaml_run_session(_load_yaml_mapping(file_path))


def _can_hold_session(config: Dict[str, Any], framework: Optional[str]) -> bool:
    """Whether this run keeps a session (mirrors the wrapper's own checks)."""
    is_workflow = (
        config.get("process") == "workflow"
        or ("steps" in config and "workflow" in config)
        or config.get("type") in ("job", "hybrid")
    )
    return not is_workflow and (framework or "praisonai").lower() == "praisonai"


def _saved_team_run(session_id: str) -> Optional[Dict[str, Any]]:
    """The team state saved in a session, when it records task progress."""
    from praisonaiagents.session.store import get_default_session_store

    try:
        store = get_default_session_store()
        if not store.session_exists(session_id):
            return None
        state = (store.get_session(session_id).metadata or {}).get("team_session_state")
    except Exception as exc:
        # The team restore reads the same record, so it skips nothing either.
        logger.debug("Reading session %s failed", session_id, exc_info=exc)
        return None
    if isinstance(state, dict) and isinstance(state.get("tasks"), dict) and state["tasks"]:
        return state
    return None


def begin_declared_run(session_id: str) -> None:
    """Make the next run in a YAML-declared session do its outstanding tasks.

    Restoring a team skips every task saved as completed or failed. A declared
    session is reused by each run of the file, so after a finished run all tasks
    are due again, and after a stopped run the ones from the first unfinished
    task on. Shared state and conversation are kept. Explicit ``--session`` and
    ``--continue`` do not come here and restore the saved run as it is.
    """
    from praisonaiagents.session.store import get_default_session_store

    state = _saved_team_run(session_id)
    if state is None:
        return
    done: Dict[str, Any] = {}
    for task_id, task in state["tasks"].items():
        if not isinstance(task, dict) or task.get("status") != "completed":
            break
        done[task_id] = task
    if len(done) == len(state["tasks"]):
        done = {}
    updated = {**state, "tasks": done}
    if not done:
        # No task is restored, so an edited task list is not a mismatch.
        updated.pop("tasks_fingerprint", None)
    try:
        saved = get_default_session_store().update_session_metadata(
            session_id, team_session_state=updated
        )
    except Exception as exc:
        logger.debug("Preparing session %s failed", session_id, exc_info=exc)
        saved = False
    if not saved:
        logger.warning(
            "Could not start a new run in session %s; tasks it already finished "
            "may be skipped.", session_id,
        )


def apply_yaml_session_defaults(
    file_path: str,
    *,
    cli_session: Optional[str],
    cli_create_session: bool,
    cli_continue: bool,
    cli_fork: bool = False,
    cli_no_save: bool = False,
    cli_framework: Optional[str] = None,
) -> Tuple[Optional[str], bool]:
    """Merge CLI session flags with YAML declarations (CLI wins when set)."""
    if cli_session is not None or cli_continue:
        return cli_session, cli_create_session

    config = _load_yaml_mapping(file_path)
    spec = parse_yaml_run_session(config)
    nested = config.get("run")
    for settings in (config, nested if isinstance(nested, dict) else {}):
        for key in ("session", "session_id"):
            if not _is_session_name(settings.get(key)):
                logger.warning(
                    "'%s' in %s is ignored: it must be a session name, for "
                    "example '%s: nightly'.", key, file_path, key,
                )
    if not spec.session_id:
        return cli_session, cli_create_session
    only_named = spec.create_session is None and not spec.require_existing_session
    if (
        only_named and not cli_create_session and not cli_fork
        and not _can_hold_session(config, cli_framework)
    ):
        logger.warning(
            "Session '%s' in %s is ignored: workflow files and other frameworks "
            "do not keep a session.", spec.session_id, file_path,
        )
        return cli_session, cli_create_session

    if cli_create_session:
        return spec.session_id, True

    can_create = not cli_fork and resolve_create_session(spec)
    if cli_no_save and can_create:
        from .project_sessions import session_exists_anywhere

        # A declarative resume-or-create can run once without a saved identity.
        if not session_exists_anywhere(spec.session_id):
            return None, False
    if cli_no_save and not cli_fork and _saved_team_run(spec.session_id):
        # Restoring would skip the saved tasks, and --no-save must not change them.
        logger.warning(
            "Session '%s' is not used: --no-save runs the file on its own.",
            spec.session_id,
        )
        return None, False
    return spec.session_id, can_create and not cli_no_save
