"""Importable gateway administration API (Issue #3985).

Gateway self-healing (``doctor --fix``) and provisioning (``onboard``) previously
existed only as private helpers inside the Typer command modules, so a program
embedding the gateway, provisioning it from CI/CD, or asserting "my gateway
repaired itself" in a test had to shell out to the CLI or reach into unsupported
``cli/`` internals (which also require the CLI-only ``typer`` dependency).

This module owns the typer-free repair machinery (config-version migration and
auth-token minting, driven through the shared core health registry) and exposes
it as importable, non-interactive functions returning a small typed result. The
Typer commands in ``cli/commands/gateway.py`` re-import these helpers so there is
one canonical flow (DRY).
"""

from __future__ import annotations

import contextlib
import os
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from praisonai_bot.gateway.preflight import resolve_env_token as _resolve_env_token

PathLike = Union[str, "os.PathLike[str]"]


@dataclass
class _RepairBackup:
    """Track the last config published by this health check run."""

    last_written: Optional[bytes] = None


def _check_gateway_secret_strength(config_path: str):
    """Inspect the gateway's own auth_token for known-weak/placeholder values.

    Returns an actionable error string when the gateway is on an EXTERNAL bind
    and its resolved ``auth_token`` is either missing or a known-weak/
    placeholder value (caller should fail closed, mirroring startup). On a
    loopback bind a warning is printed for a weak token and ``None`` is returned
    (consistent with the permissive-loopback posture). Returns ``None`` when the
    token is strong, absent on a loopback bind, or the config cannot be read.
    """
    from praisonai_bot.bots._config_compose import load_config_to_run

    if not os.path.exists(config_path):
        return None

    try:
        cfg = load_config_to_run(config_path) or {}
    except Exception:  # pragma: no cover — defensive
        return None

    gw = cfg.get("gateway", cfg) or {}
    raw_token = gw.get("auth_token") or os.environ.get("GATEWAY_AUTH_TOKEN", "")
    token = _resolve_env_token(raw_token) if raw_token else ""

    from praisonaiagents.gateway.protocols import (
        is_weak_secret,
        resolve_auth_mode,
        WeakGatewaySecretError,
    )

    # A strong, present token needs no further checks.
    if token and not is_weak_secret(token):
        return None

    bind_host = gw.get("bind_host") or gw.get("host") or "127.0.0.1"
    is_local = resolve_auth_mode(str(bind_host)) == "local"

    # Operators who sign in at a fronting proxy need no shared token (#8279);
    # ``_check_trusted_proxy_policy`` looks at that policy.
    if not token and (gw.get("auth") or {}).get("trusted_proxy") is not None:
        return None

    # Absent token: only a concern on an external bind, where startup fails
    # closed for a missing required secret. Doctor must agree (#3259).
    if not token:
        if is_local:
            return None
        return (
            f"Refusing to start: gateway.auth_token is required for external "
            f"bind {bind_host} but is missing.\n"
            f"Fix:  praisonai onboard         (30 seconds, 3 prompts)\n"
            f'Or:   export GATEWAY_AUTH_TOKEN="$(openssl rand -hex 16)"'
        )

    # Present-but-weak token: warn on loopback, fail closed externally or with a tunnel.
    if is_local and not gw.get("tunnel"):
        # Advisory only — must go to stderr so callers rendering a
        # machine-readable JSON document to stdout stay parseable.
        print(
            f"⚠  gateway.auth_token is a known-weak/placeholder value "
            f"(loopback bind {bind_host}). Rotate before exposing externally.",
            file=sys.stderr,
        )
        return None

    return str(WeakGatewaySecretError(field="gateway.auth_token"))


def _config_has_explicit_weak_token(config_path: str) -> bool:
    """True when gateway.yaml pins an explicit (non-``${ENV}``) weak auth_token.

    Such a value is read verbatim at startup (``GatewayConfig.auth_token``) and
    by :func:`_check_gateway_secret_strength`, so it takes precedence over the
    ``GATEWAY_AUTH_TOKEN`` env var. Minting only into the env would leave the
    weak YAML value active — the repair must rewrite the YAML too (#3554).
    A ``${ENV}`` reference is NOT rewritten: it resolves from the env store the
    env-var repair already fixes, so overwriting it would clobber operator
    indirection.
    """
    from praisonai_bot.bots._config_compose import load_composed_yaml

    if not os.path.exists(config_path):
        return False
    try:
        cfg = load_composed_yaml(config_path) or {}
    except Exception:  # pragma: no cover — defensive
        return False

    gw = cfg.get("gateway", cfg) or {}
    raw_token = gw.get("auth_token")
    if not raw_token or not isinstance(raw_token, str):
        return False
    if raw_token.startswith("${") and raw_token.endswith("}"):
        return False

    from praisonaiagents.gateway.protocols import is_weak_secret

    return is_weak_secret(raw_token)


def _auth_token_is_included(config_path: str) -> bool:
    """True when only ``$include`` files, not the root itself, set the auth token."""
    from praisonai_bot.bots._config_compose import load_composed_yaml
    from praisonai_bot.gateway._layered_edit import files_defining, is_layered

    if not is_layered(config_path):
        return False
    nested = isinstance(load_composed_yaml(config_path).get("gateway"), dict)
    keys = ("gateway", "auth_token") if nested else ("auth_token",)
    return os.path.realpath(config_path) not in files_defining(config_path, keys)


def _persist_yaml_auth_token(
    config_path: str, new_token: str, *, repair_backup: Optional[_RepairBackup] = None,
) -> None:
    """Rewrite the ``gateway.auth_token`` in gateway.yaml in place (#3554)."""
    from copy import deepcopy

    from praisonai_bot.bots._config_compose import load_composed_yaml

    config_path = os.path.realpath(config_path)
    with _config_edit_lock(config_path):
        cfg = load_composed_yaml(config_path) or {}
        before = deepcopy(cfg)

        if isinstance(cfg.get("gateway"), dict):
            cfg["gateway"]["auth_token"] = new_token
        else:
            cfg["auth_token"] = new_token

        _save_config_edit(config_path, before, cfg, repair_backup=repair_backup)


def _save_config_edit(
    config_path: str, before: dict, after: dict, *, repair_backup: Optional[_RepairBackup] = None,
) -> None:
    """Save an edit of the effective config; the caller holds the edit lock.

    With ``$include`` only the change is written, as an override in the root
    file. Included files are never written.
    """
    from praisonai_bot.gateway._layered_edit import is_layered, layered_edit

    data = layered_edit(config_path, before, after) if is_layered(config_path) else after
    _atomic_write_yaml(config_path, data, repair_backup=repair_backup)


def _migration_overrides(before: dict, after: dict) -> dict:
    """Return the changes a higher-priority YAML layer can express."""
    if before.keys() - after.keys():
        raise ValueError(
            "This gateway migration removes a setting. Please edit the source YAML "
            "that defines it and retry."
        )

    overrides = {}
    for key, value in after.items():
        if key not in before:
            overrides[key] = value
        elif isinstance(before[key], dict) and isinstance(value, dict):
            nested = _migration_overrides(before[key], value)
            if nested:
                overrides[key] = nested
        elif before[key] != value:
            overrides[key] = value
    return overrides


def _plan_config_migration(config_path: str, root: dict) -> tuple[dict, List[str], Union[int, str]]:
    """Plan a migration of the effective config without flattening included files."""
    from praisonaiagents.gateway.config import migrate_config_with_doctor
    from praisonai_bot.bots._config_compose import INCLUDE_KEY, deep_merge, load_composed_yaml

    if INCLUDE_KEY in root:
        from copy import deepcopy

        effective = load_composed_yaml(config_path)
        migrated, reasons = migrate_config_with_doctor(deepcopy(effective))
        # Keep shared files unchanged. Pin only the migrated values in the root.
        updated_root = deep_merge(root, _migration_overrides(effective, migrated))
        return updated_root, reasons, effective.get("config_version", "unstamped")

    migrated, reasons = migrate_config_with_doctor(root)
    return migrated, reasons, root.get("config_version", "unstamped")


def _check_config_version(config_path: str):
    """Return the planned migration, an error message, or None when current."""
    import yaml

    if not os.path.exists(config_path):
        return None
    try:
        with open(config_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    except Exception:  # pragma: no cover — defensive
        return None
    if not isinstance(cfg, dict):
        return None

    try:
        updated_root, reasons, from_version = _plan_config_migration(config_path, cfg)
    except ImportError:
        # Core too old to know about config versioning; nothing to migrate.
        return None
    except (OSError, ValueError) as exc:
        return str(exc)
    if updated_root == cfg:
        return None
    return reasons, from_version, updated_root.get("config_version", from_version)


def _repair_config_version(config_path: str, *, repair_backup: Optional[_RepairBackup] = None):
    """Apply the migration to the root with an atomic write and backup.

    A layered root keeps its comments and layout. Any other file, and a layered
    root whose text cannot take the edit, is written out again in full.
    """
    import yaml

    from praisonai_bot.bots._config_compose import INCLUDE_KEY, deep_merge, load_composed_yaml
    from praisonai_bot.gateway._layered_edit import layered_edit

    config_path = os.path.realpath(config_path)
    with _config_edit_lock(config_path):
        with open(config_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}

        updated_root, reasons, _ = _plan_config_migration(config_path, cfg)
        if updated_root != cfg:
            data = updated_root
            if INCLUDE_KEY in cfg:
                before = load_composed_yaml(config_path)
                own = {key: value for key, value in updated_root.items() if key != INCLUDE_KEY}
                with contextlib.suppress(ValueError):
                    data = layered_edit(config_path, before, deep_merge(before, own))
            _atomic_write_yaml(config_path, data, repair_backup=repair_backup)
        return reasons


def _atomic_write_yaml(
    config_path: str, data: Union[dict, bytes], *, repair_backup: Optional[_RepairBackup] = None,
) -> None:
    """Replace YAML (a mapping, or ready bytes) and keep the bytes from before the current repair.

    The caller holds the edit lock. If another writer changed the file since
    our last repair step, preserve that version before replacing it.
    """
    import yaml

    payload = data if isinstance(data, bytes) else yaml.safe_dump(
        data, default_flow_style=False, sort_keys=False,
    ).encode("utf-8")
    rotate_backup = True
    if repair_backup is not None and repair_backup.last_written is not None:
        with open(config_path, "rb") as fh:
            rotate_backup = fh.read() != repair_backup.last_written
    if rotate_backup:
        _keep_included_backup(config_path)
    _atomic_write_bytes(config_path, payload, backup=rotate_backup)
    if repair_backup is not None:
        repair_backup.last_written = payload


def _keep_included_backup(config_path: str) -> None:
    """Refuse an edit whose backup would overwrite a file that the config includes."""
    from praisonai_bot.gateway._layered_edit import files_defining, is_layered

    backup = os.path.realpath(_backup_path(config_path))
    if os.path.exists(backup) and is_layered(config_path) and backup in files_defining(config_path, ()):
        raise ValueError(
            f"{config_path} includes {backup}, which is where its backup is saved. "
            "Rename that file, update $include, and retry."
        )


def _backup_path(config_path: PathLike) -> str:
    return os.fspath(config_path) + ".bak"


def _stage_config_bytes(config_path: str, payload: bytes) -> str:
    """Write and flush a private temp file beside the target before publication."""
    import tempfile

    directory = os.path.dirname(os.path.abspath(config_path))
    fd, tmp_path = tempfile.mkstemp(prefix=".gateway.", suffix=".yaml.tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
    return tmp_path


def _atomic_write_bytes(config_path: str, payload: bytes, *, backup: bool = True) -> None:
    """Publish the backup before replacing the live config under the edit lock."""
    pending = _stage_config_bytes(config_path, payload)
    previous = None
    saved_backup = None
    rollback = None
    backup_path = _backup_path(config_path)
    try:
        mode = None
        if os.path.isfile(config_path):
            mode = stat.S_IMODE(os.stat(config_path).st_mode)
            os.chmod(pending, mode)
            if backup:
                previous = _stage_config_bytes(config_path, Path(config_path).read_bytes())
                if os.path.isfile(backup_path):
                    saved_backup = _stage_config_bytes(config_path, Path(backup_path).read_bytes())

        try:
            if previous is not None:
                os.replace(previous, backup_path)
            os.replace(pending, config_path)
        except BaseException:
            # If publication started, the visible backup contains the prior live bytes.
            if previous is not None and not os.path.exists(previous):
                try:
                    if not os.path.exists(pending):
                        rollback = _stage_config_bytes(config_path, Path(backup_path).read_bytes())
                        os.chmod(rollback, mode)
                        os.replace(rollback, config_path)
                    if saved_backup is None:
                        os.unlink(backup_path)
                    else:
                        os.replace(saved_backup, backup_path)
                except OSError as rollback_error:
                    recovery_path = saved_backup or backup_path
                    saved_backup = None
                    raise OSError(
                        f"Could not roll back {config_path}; recovery copy at {recovery_path}"
                    ) from rollback_error
            raise
    finally:
        for path in (pending, previous, saved_backup, rollback):
            if path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(path)


def _replace_gateway_config(config_path: PathLike, content: str) -> None:
    """Publish a complete generated config under the normal backup lock."""
    target = os.path.realpath(config_path)
    with _config_edit_lock(target):
        _atomic_write_bytes(target, content.encode("utf-8"))


def restore_config(config_path: PathLike) -> str:
    """Restore ``gateway.yaml`` from the backup taken before its last rewrite.

    The backup's bytes are written back atomically (comments preserved), and
    the config being replaced becomes the new ``.bak`` so a restore can itself
    be undone. The backup must pass the gateway configuration schema.

    Returns:
        The path of the backup that was restored.

    Raises:
        FileNotFoundError: If no backup exists for ``config_path``.
        ValueError: If the backup is unreadable or fails the config schema.
    """
    import yaml

    from praisonai_bot._code_bridge import code_available
    from praisonai_bot.bots._config_compose import load_config_to_run
    from praisonai_bot.bots._config_schema import validate_gateway_config

    config_path = os.path.realpath(config_path)
    src = _backup_path(config_path)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"no backup available to restore: {src}")
    with _config_edit_lock(config_path):
        with open(src, "rb") as fh:
            payload = fh.read()
        try:
            parsed = load_config_to_run(src, runs_as=config_path)
        except (yaml.YAMLError, UnicodeDecodeError):
            raise ValueError(f"backup {src} is not valid YAML") from None
        if not isinstance(parsed, dict):
            raise ValueError(f"backup {src} is not a YAML mapping")
        try:
            validate_gateway_config(parsed, apply_env_substitution=code_available())
        except ValueError:
            raise ValueError(f"backup {src} does not match the gateway config schema") from None
        _atomic_write_bytes(config_path, payload, backup=True)
    return src


def edit_gateway_channel(
    config_path: PathLike,
    name: str,
    settings: Optional[Dict] = None,
    *,
    remove: bool = False,
) -> dict:
    """Add, update or remove one ``channels:`` entry in place (Issue #6079).

    A surgical read-modify-write: ``settings`` is merged into
    ``channels[name]`` (created if absent, ``platform`` defaulting to ``name``)
    or, with ``remove=True``, the block is deleted. Other channels and
    top-level keys are untouched. The edited document is validated against
    ``GatewayConfigSchema`` before the atomic write, so an invalid mutation is
    rejected rather than persisted. Disable a channel with
    ``settings={"enabled": False}``. When the channel comes from an ``$include``
    file, the change is saved as an override in ``config_path``.

    Returns:
        The resulting channel block (``{}`` when removed).

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        KeyError: If ``remove=True`` and the channel is not configured.
        ValueError: If the edited config fails validation, or an override in
            ``config_path`` cannot express the change (the message names the
            included file).
    """
    from praisonai_bot.bots._config_compose import load_config_to_run

    config_path = os.path.realpath(config_path)
    if not os.path.isfile(config_path):
        raise FileNotFoundError(config_path)
    # Hold a sidecar lock across read-modify-write so concurrent edits of
    # different channels cannot overwrite each other.
    with _config_edit_lock(config_path):
        cfg = load_config_to_run(config_path) or {}
        return _apply_channel_edit(config_path, cfg, name, settings, remove)


def _apply_channel_edit(config_path, cfg, name, settings, remove) -> dict:
    from copy import deepcopy

    from praisonai_bot.bots._channel_access import channel_platform
    from praisonai_bot.bots._config_compose import check_config_to_run
    from praisonai_bot.bots._config_schema import validate_gateway_config

    before = deepcopy(cfg)
    channels = _editable_channels(cfg)
    if remove:
        if name not in channels:
            raise KeyError(f"channel {name!r} is not configured in {config_path}")
        channels.pop(name)
        block: dict = {}
    else:
        block = dict(channels.get(name) or {})
        if not block.get("platform"):
            block["platform"] = channel_platform(name, {**block, **(settings or {})}, _resolve_env_token)
        block.update(settings or {})
        channels[name] = block
    cfg["channels"] = channels

    # Check the document itself: the validator may otherwise satisfy its
    # "at least one channel" rule from env credentials, which are not saved.
    if not any(
        not isinstance(b, dict) or b.get("enabled", True) is not False
        for b in channels.values()
    ):
        raise ValueError("at least one enabled channel must remain configured")
    # Validation runs the command of a secret, so refuse an unlisted one first.
    check_config_to_run(cfg, config_path)
    # Validate an env-resolved copy (as the runtime does; unset ``${VAR}``
    # refs are left as-is) while the saved file keeps the references.
    validate_gateway_config(cfg)
    _save_config_edit(config_path, before, cfg)
    return block


def _editable_channels(cfg: dict) -> dict:
    """Return ``cfg``'s ``channels`` map, moving legacy declarations into it.

    Single-bot (top-level ``platform``) and BotOS (``platforms``) files are
    only honoured by the loader while ``channels`` is empty, so they are
    converted in place before an edit adds a ``channels:`` block. ``${VAR}``
    references are copied verbatim.
    """
    channels = cfg.get("channels") or {}
    if channels:
        return channels
    platform = cfg.get("platform")
    if platform:
        # Mirrors the loader's single-bot migration, which wins over BotOS.
        from praisonai_bot.bots._channel_access import top_level_access
        from praisonai_bot.bots._config_schema import GatewayConfigSchema

        # Resolve a ``${VAR}`` platform first, as the loader does.
        raw = str(cfg.pop("platform"))
        platform = str(_resolve_env_token(raw) or raw).lower().strip()
        block = {"platform": platform}
        token = cfg.pop("token", None)
        block["token"] = token or GatewayConfigSchema._credential_env_ref(platform)
        if platform == "slack" and cfg.get("app_token") is not None:
            block["app_token"] = cfg.pop("app_token")
        for key, value in top_level_access(cfg).items():
            block[key] = value
            del cfg[key]
        channels[platform] = block
    elif cfg.get("platforms"):
        for pname, pcfg in cfg.pop("platforms").items():
            channels[pname] = {"platform": pname, **(pcfg or {})}
    return channels


@contextlib.contextmanager
def _config_edit_lock(config_path: str):
    """Exclusive OS advisory lock on ``<config>.lock`` (no-op if unsupported)."""
    with open(config_path + ".lock", "a+") as fh:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows
            fcntl = None
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        else:  # pragma: no cover - Windows
            try:
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            except Exception:
                pass
        yield  # released when ``fh`` closes


def _repair_gateway_secret(
    dry_run: bool = False, config_path: str = "", *, repair_backup: Optional[_RepairBackup] = None,
):
    """Mint a strong gateway auth token to repair a weak/missing one.

    The safe, idempotent repair behind ``gateway doctor --fix``: the caller has
    already detected a weak/absent ``gateway.auth_token`` (via
    :func:`_check_gateway_secret_strength`); this generates a fresh
    ``secrets.token_hex(16)`` value and persists it to ``~/.praisonai/.env`` (the
    same store ``praisonai onboard`` uses) so it survives daemon restarts. The
    new token is also exported into this process's environment so the caller can
    immediately **re-validate** that the finding cleared.

    When gateway.yaml pins an explicit (non-``${ENV}``) weak ``auth_token``, that
    value wins over the env var at both startup and re-validation, so the same
    strong token is ALSO written back into the YAML — otherwise ``--fix`` would
    report success while the weak YAML value stays active (#3554). A weak value
    from an ``$include`` file is overridden with a reference to the env var, so
    the root file does not start to hold a secret that it did not hold before. When
    ``dry_run`` is True no token is minted or written.

    Returns ``"would-repair"`` (dry-run preview) or ``"repaired"`` so the
    ``doctor`` command can render a detect → repair → re-validate line.
    """
    if dry_run:
        return "would-repair"

    import secrets as _secrets
    from praisonai_bot.cli.features.onboard import _save_env_vars

    new_token = _secrets.token_hex(16)
    _save_env_vars({"GATEWAY_AUTH_TOKEN": new_token})
    os.environ["GATEWAY_AUTH_TOKEN"] = new_token
    if config_path and _config_has_explicit_weak_token(config_path):
        value = "${GATEWAY_AUTH_TOKEN}" if _auth_token_is_included(config_path) else new_token
        _persist_yaml_auth_token(config_path, value, repair_backup=repair_backup)
    return "repaired"


def _check_trusted_proxy_policy(config_path: str):
    """Return why ``gateway.auth.trusted_proxy`` cannot start, or ``None``."""
    from praisonai_bot.bots._config_compose import load_composed_yaml

    try:
        cfg = load_composed_yaml(config_path) or {}
    except Exception:  # an unreadable file is another check's finding
        return None
    gw = cfg.get("gateway", cfg) or {}
    if (gw.get("auth") or {}).get("trusted_proxy") is None:
        return None
    try:
        from praisonaiagents.gateway.config import parse_trusted_proxy_auth
    except ImportError:
        return "gateway.auth.trusted_proxy needs a newer praisonaiagents."
    if not any(str(p).strip() for p in gw.get("trusted_proxies") or []):
        return "gateway.auth.trusted_proxy requires non-empty gateway.trusted_proxies."
    try:
        parse_trusted_proxy_auth(gw)
    except ValueError as exc:
        return f"invalid gateway.auth.trusted_proxy: {exc}"
    return None


class _TrustedProxyHealthCheck:
    """Adapter that exposes the proxy sign-in policy check to the registry."""

    check_id = "core/gateway/trusted-proxy"

    def detect(self, context):
        from praisonaiagents.runtime.doctor_protocol import Finding

        config_path = context.get("config_path")
        message = _check_trusted_proxy_policy(str(config_path)) if config_path else None
        if not message:
            return []
        return [Finding(rule_id=self.check_id, severity="error", message=message, fix_description=None)]

    def repair(self, context, findings):
        from praisonaiagents.runtime.health_check import HealthRepairResult

        return HealthRepairResult(changed=False, message=f"{findings[0].message} Edit the file.")


class _GatewaySecretHealthCheck:
    """Adapter that exposes the gateway auth-token check to the registry."""

    check_id = "core/gateway/auth-token"

    def detect(self, context):
        from praisonaiagents.runtime.doctor_protocol import Finding

        config_path = context.get("config_path")
        if not config_path:
            return []
        message = _check_gateway_secret_strength(str(config_path))
        if not message:
            return []
        return [Finding(
            rule_id=self.check_id,
            severity="error",
            message=message,
            fix_description="Mint and persist a strong gateway auth token",
        )]

    def repair(self, context, findings):
        from praisonaiagents.runtime.health_check import HealthRepairResult

        config_path = context.get("config_path")
        if not config_path:
            return HealthRepairResult(
                changed=False, message="gateway config path not provided; no action taken"
            )
        action = _repair_gateway_secret(
            dry_run=bool(context.get("dry_run")),
            config_path=str(config_path),
            repair_backup=context.get("_gateway_repair_backup"),
        )
        if action == "would-repair":
            return HealthRepairResult(
                changed=False,
                message=(
                    "gateway_auth_token: weak -> would mint a strong token "
                    "(--dry-run)"
                ),
            )
        return HealthRepairResult(changed=True, message="gateway auth token repaired")


class _GatewayConfigVersionHealthCheck:
    """Adapter that exposes config migration through the health registry."""

    check_id = "core/gateway/config-version"

    def detect(self, context):
        from praisonaiagents.runtime.doctor_protocol import Finding

        config_path = context.get("config_path")
        if not config_path:
            return []
        migration = _check_config_version(str(config_path))
        if migration is None:
            return []
        if isinstance(migration, str):
            return [Finding(
                rule_id=self.check_id,
                severity="error",
                message=migration,
                fix_description=None,
                context={"unsupported": True},
            )]
        reasons, from_version, to_version = migration
        message = "gateway config is out of date"
        if from_version != to_version:
            message += f" (config_version {from_version} -> {to_version})"
        return [Finding(
            rule_id=self.check_id,
            severity="warning",
            message=message,
            fix_description="Apply safe migrations and stamp config_version",
            context={
                "reasons": list(reasons),
                "from_version": from_version,
                "to_version": to_version,
            },
        )]

    def repair(self, context, findings):
        from praisonaiagents.runtime.health_check import HealthRepairResult

        config_path = context.get("config_path")
        if not config_path:
            return HealthRepairResult(
                changed=False, message="gateway config path not provided; no action taken"
            )
        details = findings[0].context or {}
        if details.get("unsupported"):
            return HealthRepairResult(
                changed=False,
                message=f"config: {findings[0].message} Version migration made no changes.",
            )
        reasons = list(details.get("reasons", []))
        from_version = details.get("from_version", "unstamped")
        to_version = details.get("to_version", "current")
        if context.get("dry_run"):
            lines = [f"config: would {reason}" for reason in reasons]
            if from_version != to_version:
                lines.append(
                    "config: would stamp config_version "
                    f"{from_version} -> {to_version} (--dry-run)"
                )
            return HealthRepairResult(changed=False, message="\n".join(lines))

        applied = _repair_config_version(
            str(config_path), repair_backup=context.get("_gateway_repair_backup"),
        )
        lines = [f"config: {reason}" for reason in applied]
        if from_version != to_version:
            lines.append(f"config: config_version {from_version} -> {to_version}")
        return HealthRepairResult(changed=True, message="\n".join(lines))


def _run_gateway_health_checks(config_path: str, *, fix: bool, dry_run: bool):
    """Run built-in and third-party checks through one shared lifecycle."""
    from praisonaiagents.runtime.health_registry import get_health_check_registry

    registry = get_health_check_registry()
    # Register the mandatory gateway checks as protected BEFORE plugin
    # discovery so an installed extension cannot shadow the required
    # auth-token/config-version validation and repair.
    for check in (_GatewaySecretHealthCheck(), _TrustedProxyHealthCheck(), _GatewayConfigVersionHealthCheck()):
        if check.check_id not in registry.protected_ids():
            registry.register_check(check, protected=True)
    return registry.run(
        {
            "config_path": config_path,
            "dry_run": dry_run,
            "_gateway_repair_backup": _RepairBackup() if fix and not dry_run else None,
        },
        fix=fix,
    )


@dataclass(frozen=True)
class GatewayRepairResult:
    """Closed result shape for :func:`repair_gateway_config`.

    Mirrors the degraded-owner vocabulary in
    ``praisonaiagents.gateway.degraded_state`` so a programmatic caller can act
    on what changed and what remains degraded.

    Attributes:
        auth_token_minted: A strong ``gateway.auth_token`` was minted/persisted.
        config_version_migrated: ``config_version`` was forward-migrated.
        changes: Operator-facing lines describing what was repaired.
        remaining_degraded_owners: Redacted ``{owner_kind, owner_id, state,
            reason, retry_hint}`` dicts for findings that are still unresolved
            after the run (empty on a clean verify).
    """

    auth_token_minted: bool = False
    config_version_migrated: bool = False
    changes: List[str] = field(default_factory=list)
    remaining_degraded_owners: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "auth_token_minted": self.auth_token_minted,
            "config_version_migrated": self.config_version_migrated,
            "changes": list(self.changes),
            "remaining_degraded_owners": list(self.remaining_degraded_owners),
        }


def _finding_to_degraded_owner(check_id: str, finding) -> Dict[str, str]:
    """Map a residual health :class:`Finding` to the degraded-owner shape.

    Reuses the closed ``owner_kind`` vocabulary from ``degraded_state`` and
    names the canonical remediation command in ``retry_hint`` so a caller sees
    the same operator-safe record the runtime surfaces via ``health()``.
    """
    return {
        "owner_kind": "gateway",
        "owner_id": check_id,
        "state": "cold",
        "reason": getattr(finding, "message", "") or "",
        "retry_hint": "praisonai gateway doctor --fix",
    }


def repair_gateway_config(
    config_path: PathLike,
    *,
    fix: bool = False,
    dry_run: bool = False,
) -> GatewayRepairResult:
    """Self-heal a gateway config, programmatically (Issue #3985).

    Runs the same detect → repair → re-validate lifecycle behind
    ``praisonai gateway doctor --fix``: forward-migrate an out-of-date
    ``config_version`` and mint/persist a strong ``gateway.auth_token`` when the
    configured one is weak or missing.

    Args:
        config_path: Path to the gateway ``bot.yaml`` / ``gateway.yaml``.
        fix: When ``True`` apply safe repairs; when ``False`` (default) only
            detect, leaving findings in ``remaining_degraded_owners``.
        dry_run: With ``fix=True``, preview repairs without writing anything.

    Returns:
        A :class:`GatewayRepairResult` describing what changed and what remains
        degraded. On a clean verify ``remaining_degraded_owners`` is empty.
    """
    path = os.path.expanduser(os.fspath(config_path))

    results = _run_gateway_health_checks(path, fix=fix, dry_run=dry_run)

    auth_token_minted = False
    config_version_migrated = False
    changes: List[str] = []
    remaining: List[Dict[str, str]] = []

    for result in results:
        if result.repaired and not dry_run:
            if result.check_id == "core/gateway/auth-token":
                auth_token_minted = True
            elif result.check_id == "core/gateway/config-version":
                config_version_migrated = True
        repair = getattr(result, "repair", None)
        if repair is not None and getattr(repair, "message", None):
            changes.extend(
                line for line in str(repair.message).splitlines() if line.strip()
            )
        for finding in result.residual_findings:
            remaining.append(_finding_to_degraded_owner(result.check_id, finding))

    return GatewayRepairResult(
        auth_token_minted=auth_token_minted,
        config_version_migrated=config_version_migrated,
        changes=changes,
        remaining_degraded_owners=remaining,
    )


def provision_gateway_config(
    *,
    platform: str,
    token: str,
    agents: Optional[List[str]] = None,
    config_path: Optional[PathLike] = None,
) -> Path:
    """Provision a working ``bot.yaml`` + ``.env`` non-interactively (Issue #3985).

    The argument-driven library entry the interactive ``onboard`` wizard never
    exposed: produces the same gateway-compatible config the wizard writes,
    persisting the channel token to ``~/.praisonai/.env`` (via env-var
    reference) so secrets stay out of the YAML.

    Args:
        platform: Channel platform to configure, e.g. ``"telegram"``. Must be a
            known built-in or ``pip``-installed channel; an unsupported value
            raises :class:`ValueError` rather than writing a config the gateway
            would reject at startup (Issue #3985).
        token: The channel token to persist to ``~/.praisonai/.env``. Must be a
            non-empty string; an empty credential raises :class:`ValueError`
            rather than writing a channel the gateway would boot degraded.
        agents: Agent names to declare (defaults to ``["assistant"]``). Every
            name is declared in the ``agents:`` block; the first is used as the
            channel's default route.
        config_path: Where to write the config (defaults to the onboarded
            ``~/.praisonai/bot.yaml``).

    Returns:
        The path the config was written to.

    Raises:
        ValueError: If ``platform`` is not a supported channel or ``token`` is
            empty — fail-closed so provisioning never reports success for a
            configuration the gateway cannot serve.
    """
    from praisonai_bot.cli.features.onboard import (
        _available_platforms,
        _generate_bot_yaml,
        _praison_home,
        _save_env_vars,
    )

    if not token or not str(token).strip():
        raise ValueError(
            f"provision_gateway_config: a non-empty token is required for "
            f"channel {platform!r}; the gateway would boot this channel "
            f"degraded without a credential."
        )

    available = _available_platforms()
    info = available.get(platform)
    if info is None:
        supported = ", ".join(sorted(available)) or "(none)"
        raise ValueError(
            f"provision_gateway_config: unsupported platform {platform!r}. "
            f"Supported channels: {supported}."
        )

    agent_names = list(dict.fromkeys(agents)) if agents else ["assistant"]
    agent_name = agent_names[0]

    env_var = info.get("token_env", f"{platform.upper()}_BOT_TOKEN")
    _save_env_vars({env_var: token})

    yaml_content = _generate_bot_yaml(
        [platform], agent_name=agent_name, agent_names=agent_names
    )

    if config_path is not None:
        target = Path(os.path.expanduser(os.fspath(config_path)))
    else:
        target = _praison_home() / "bot.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    _replace_gateway_config(target, yaml_content)
    return target
