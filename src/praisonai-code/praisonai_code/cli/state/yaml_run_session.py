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


def _is_session_block(run: Any) -> bool:
    """Whether ``run`` declares a session, rather than unrelated run metadata."""
    return isinstance(run, dict) and _has_run_session_keys(run)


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

    # Older files can carry unrelated run metadata next to a root session name.
    if _is_session_block(nested):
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


def _required_session(config: Dict[str, Any]) -> Optional[str]:
    """The session that the file must run in, also when its other settings are malformed."""
    nested = config.get("run")
    nested = nested if _is_session_block(nested) else {}
    settings = {**config, **nested}
    for key, required in (("require_existing_session", True), ("create_session", False)):
        try:
            if _coerce_bool(settings.get(key), key) is required:
                return _session_id_from(nested) or _session_id_from(config)
        except ValueError:
            continue
    return None


def _load_yaml_mapping(file_path: str) -> Dict[str, Any]:
    path = Path(file_path)
    if not path.is_file():
        return {}
    try:
        from praisonaiagents.utils.text_file import read_text
        raw = yaml.safe_load(read_text(path))
    except (OSError, yaml.YAMLError):
        return {}
    return raw if isinstance(raw, dict) else {}


def load_yaml_run_session(file_path: str) -> YamlRunSession:
    return parse_yaml_run_session(_load_yaml_mapping(file_path))


def _framework_keeps_sessions(framework: Optional[str]) -> bool:
    """Whether the adapter that runs the file declares session support."""
    name = str(framework or "").strip().lower() or "praisonai"
    if name == "praisonai":
        return True  # Built in; skip loading the wrapper's registry.
    from praisonai_code._wrapper_bridge import optional_wrapper_attr

    try:
        lookup = optional_wrapper_attr(
            "praisonai.framework_adapters.registry", "adapter_capability"
        )
        # None: the adapter cannot be loaded, which the run itself reports.
        return lookup is not None and lookup(name, "SUPPORTS_SESSION_CONTINUITY") is True
    except Exception as exc:
        logger.debug("Looking up framework %s failed", name, exc_info=exc)
        return False


def _can_hold_session(config: Dict[str, Any], framework: Optional[str]) -> bool:
    """Whether this run keeps a session (mirrors the wrapper's own checks)."""
    is_workflow = (
        config.get("process") == "workflow"
        or ("steps" in config and "workflow" in config)
        or config.get("type") in ("job", "hybrid")
    )
    return not is_workflow and _framework_keeps_sessions(framework)


def _ignore_session_settings(config: Dict[str, Any], file_path: str) -> None:
    """Report session settings in a file whose run keeps no session.

    The settings have no use here, so not even a malformed one stops the run.
    The exception is a file that asks to run only in an existing session: such a
    run would start without the context that it requires.
    """
    reason = "workflow files and frameworks without session support do not keep a session"
    required = _required_session(config)
    if required:
        raise ValueError(
            f"{file_path} asks to run only in the existing session '{required}', "
            f"but {reason}. Remove require_existing_session (or create_session: false) "
            "to run it without a session."
        )
    try:
        spec = parse_yaml_run_session(config)
    except ValueError as exc:
        logger.warning(
            "The session settings in %s are ignored: %s. They are also not valid: %s",
            file_path, reason, exc,
        )
        return
    if not spec.session_id:
        return
    logger.warning("Session '%s' in %s is ignored: %s.", spec.session_id, file_path, reason)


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


def _wrapper_reuses_declared_sessions() -> bool:
    """Whether the installed ``praisonai`` can run a declared session again.

    The packages are released separately. An older ``praisonai`` restores every
    finished task, so it would answer from the saved run without a word.
    """
    from ..._wrapper_bridge import optional_wrapper_attr

    adapter = optional_wrapper_attr(
        "praisonai.framework_adapters.praisonai_adapter", "PraisonAIAdapter"
    )
    # Without the wrapper the run itself reports what to install.
    return adapter is None or getattr(adapter, "SUPPORTS_DECLARED_SESSION", False)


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
    nested = config.get("run")
    for settings in (config, nested if isinstance(nested, dict) else {}):
        for key in ("session", "session_id"):
            if not _is_session_name(settings.get(key)):
                logger.warning(
                    "'%s' in %s is ignored: it must be a session name, for "
                    "example '%s: nightly'.", key, file_path, key,
                )
    has_root_settings = _has_run_session_keys(config)
    if not has_root_settings and not _is_session_block(nested):
        return cli_session, cli_create_session
    # --create-session and --fork ask for a session, so the run reports them.
    if not cli_create_session and not cli_fork and not _can_hold_session(config, cli_framework):
        _ignore_session_settings(config, file_path)
        return cli_session, cli_create_session

    spec = parse_yaml_run_session(config)
    if has_root_settings and nested and not _is_session_block(nested):
        logger.warning(
            "'run' in %s is ignored: %s is not a session setting (%s).",
            file_path,
            ", ".join(map(str, nested)) if isinstance(nested, dict) else repr(nested),
            ", ".join(sorted(_RUN_SESSION_KEYS)),
        )
    if not spec.session_id:
        return cli_session, cli_create_session
    if not cli_fork and not _wrapper_reuses_declared_sessions():
        if not cli_create_session and not resolve_create_session(spec):
            raise ValueError(
                f"{file_path} asks to run only in the existing session "
                f"'{spec.session_id}', which needs a newer praisonai package. "
                "Run: pip install -U praisonai"
            )
        logger.warning(
            "Session '%s' in %s is ignored: it needs a newer praisonai package. "
            "Run: pip install -U praisonai", spec.session_id, file_path,
        )
        return None, False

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
        if not resolve_create_session(spec):
            raise ValueError(
                f"{file_path} asks to run only in the existing session '{spec.session_id}', "
                "but --no-save runs the file on its own when that session has saved tasks. "
                f"Remove --no-save, or add --session {spec.session_id} to continue the saved run."
            )
        logger.warning(
            "Session '%s' is not used: --no-save runs the file on its own.",
            spec.session_id,
        )
        return None, False
    return spec.session_id, can_create and not cli_no_save
