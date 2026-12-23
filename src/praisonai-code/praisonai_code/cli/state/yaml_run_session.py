"""Declarative session identity for YAML agent runs (issue #7883).

CLI resume-or-create is available via ``--session`` plus ``--create-session``
(#7884). This module reads an optional session block from the agents YAML so
``praisonai run agents.yaml`` can pin a stable session id without extra flags.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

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


def _session_id_from(settings: Dict[str, Any]) -> Optional[str]:
    for key in ("session_id", "session"):
        value = settings.get(key)
        if value:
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
    has_root_settings = bool(_RUN_SESSION_KEYS.intersection(config))
    if has_root_settings and nested is not None and not isinstance(nested, dict):
        raise ValueError("YAML run must be a mapping.")

    # Older files can carry unrelated run metadata without session settings.
    if isinstance(nested, dict) and (has_root_settings or _RUN_SESSION_KEYS.intersection(nested)):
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


def load_yaml_run_session(file_path: str) -> YamlRunSession:
    path = Path(file_path)
    if not path.is_file():
        return YamlRunSession()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return YamlRunSession()
    if not isinstance(raw, dict):
        return YamlRunSession()
    return parse_yaml_run_session(raw)


def apply_yaml_session_defaults(
    file_path: str,
    *,
    cli_session: Optional[str],
    cli_create_session: bool,
    cli_continue: bool,
    cli_fork: bool = False,
    cli_no_save: bool = False,
) -> Tuple[Optional[str], bool]:
    """Merge CLI session flags with YAML declarations (CLI wins when set)."""
    if cli_session is not None or cli_continue:
        return cli_session, cli_create_session

    spec = load_yaml_run_session(file_path)
    if not spec.session_id:
        return cli_session, cli_create_session

    if cli_create_session:
        return spec.session_id, True

    can_create = not cli_fork and resolve_create_session(spec)
    if cli_no_save and can_create:
        from .project_sessions import session_exists_anywhere

        # A declarative resume-or-create can run once without a saved identity.
        if not session_exists_anywhere(spec.session_id):
            return None, False
    return spec.session_id, can_create and not cli_no_save
