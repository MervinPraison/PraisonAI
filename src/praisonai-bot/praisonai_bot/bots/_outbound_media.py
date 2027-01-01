"""
Outbound media delivery + delivery-path safety guard (Issue #2388).

The agent-callable ``send_message`` tool already accepts a ``media`` list, but
the gateway's outbound binding historically *dropped* every attachment: the
model could describe a generated chart/PDF/CSV in text but never actually
deliver the file to the user's chat. This module supplies the two missing
pieces, both wrapper-only by design:

1. :func:`validate_media_delivery_path` — an exfiltration guard run *before*
   any upload. Because the file path is model-controlled, prompt injection
   could try to name a local secret (``~/.ssh``, ``~/.aws``, ``/etc``, the
   gateway's own pairing/secret state) as the "file to send". The guard
   resolves symlinks, rejects a credential/system denylist, and supports an
   optional strict mode (allowlist roots **or** a recently-produced mtime
   window) for multi-tenant/hosted gateways.

2. :func:`deliver_media_to_adapter` — routes a validated path through whatever
   upload primitive the live platform adapter exposes
   (Telegram ``send_photo``/``send_document``, Slack ``files_upload_v2``,
   Discord channel file send), degrading gracefully when an adapter cannot
   attach files.

Core stays protocol-only: the actual SDK upload calls (heavy, optional deps)
live here in the wrapper alongside the adapters they drive.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


# Credential / system locations an agent must never be tricked into sending.
# Matched against the *resolved* (symlink-free) absolute path so a symlink or
# ``..`` traversal cannot smuggle a denied location past the check. Each entry
# is treated as a directory prefix: a path is denied when it equals the entry
# or sits anywhere beneath it.
_DENY_PREFIXES: List[str] = [
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/root",
    "/boot",
    "/var/run",
    "/run",
]

# Sensitive dot-directories/files resolved relative to the user's home. These
# are the classic exfiltration targets (SSH keys, cloud creds, shell history,
# gateway pairing/secret state) named by basename-anywhere-in-path.
_DENY_HOME_SUBDIRS: List[str] = [
    ".ssh",
    ".aws",
    ".gnupg",
    ".config/gcloud",
    ".kube",
    ".docker",
    ".netrc",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    ".env",
    ".git",
    ".praisonai/state",
    ".praisonai/secrets",
    ".praisonai/pairing",
    ".praisonai/gateway",
    ".praisonai/whatsapp",
    ".praisonai/.magic-secret",
    ".praisonai/magic-links.json",
    ".praisonai/last-link.txt",
]

# Sensitive directories and root secret files under a custom PRAISONAI_HOME.
_PRAISONAI_HOME_DENY_SUBPATHS: tuple[str, ...] = (
    "state",
    "secrets",
    "pairing",
    "gateway",
    "whatsapp",
    ".magic-secret",
    "magic-links.json",
    "last-link.txt",
)

# Basenames denied wherever they appear in the resolved path — these are the
# canonical "drop a secret next to the project" files a prompt injection might
# name from an arbitrary working directory (not just under ``~``).
_DENY_BASENAMES: List[str] = [
    ".env",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".git-credentials",
    "id_rsa",
    "id_ed25519",
    "credentials",
]


def _as_bool(value: Any, default: bool) -> bool:
    """Interpret a config flag, honouring quoted YAML/env-style strings.

    ``bool("false")`` is ``True`` in Python, so a config of ``strict: "false"``
    would silently stay enabled. This coerces the common truthy/falsey string
    spellings explicitly and falls back to ``default`` when the key is absent.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
    return bool(value)


class MediaDeliveryError(Exception):
    """Raised when an outbound media path fails the delivery-path guard."""


@dataclass
class OutboundMediaPolicy:
    """Policy controlling which agent-supplied paths may be uploaded.

    Attributes:
        enabled: Master switch. When ``False``, no media is ever uploaded
            (the historical behaviour) and text is still delivered.
        strict: When ``True``, a path must additionally satisfy *either*
            ``allow_roots`` membership *or* the recent-mtime window. Intended
            for multi-tenant / hosted gateways where only freshly produced
            files should be sendable.
        allow_roots: Allowlisted directory roots for strict mode. A path is
            accepted when it resolves to within one of these roots.
        max_bytes: Hard per-file size cap. ``0``/negative disables the cap.
        recent_mtime_seconds: In strict mode, a file modified within this many
            seconds is treated as "recently produced" and allowed even when it
            is outside ``allow_roots``. ``0`` disables the mtime window.
    """

    enabled: bool = True
    strict: bool = False
    allow_roots: List[str] = field(default_factory=list)
    max_bytes: int = 20 * 1024 * 1024
    recent_mtime_seconds: int = 3600

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "OutboundMediaPolicy":
        """Build a policy from a ``media_delivery`` YAML/dict block.

        Unknown keys are ignored so the schema can evolve without breaking
        older configs; absent keys fall back to the safe defaults above.
        """
        if not isinstance(data, dict):
            return cls()
        roots = data.get("allow_roots") or []
        if isinstance(roots, str):
            roots = [roots]
        try:
            roots = [str(r) for r in roots]
        except TypeError:
            roots = []
        return cls(
            enabled=_as_bool(data.get("enabled"), True),
            strict=_as_bool(data.get("strict"), False),
            allow_roots=roots,
            max_bytes=int(data.get("max_bytes", 20 * 1024 * 1024)),
            recent_mtime_seconds=int(data.get("recent_mtime_seconds", 3600)),
        )


def _resolved(path: str) -> Path:
    """Resolve a path to an absolute, symlink-free :class:`Path`.

    ``strict=False`` so a non-existent path still resolves (we surface a
    clearer "not found" error afterwards) while existing symlinks are
    canonicalised before the denylist check runs.
    """
    return Path(path).expanduser().resolve(strict=False)


def _is_within(child: Path, parent: Path) -> bool:
    """Return True if ``child`` equals or is nested under ``parent``."""
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _deny_check_paths(resolved: Path) -> List[Path]:
    """Paths to check against deny prefixes (handles macOS ``/private`` alias)."""
    paths = [resolved]
    resolved_str = str(resolved)
    if resolved_str.startswith("/private/") or resolved_str == "/private":
        stripped = Path(resolved_str[len("/private"):] or "/")
        paths.append(stripped)
    return paths


def validate_media_delivery_path(
    path: str,
    *,
    policy: Optional[OutboundMediaPolicy] = None,
) -> str:
    """Validate an agent-supplied outbound media path before upload.

    The path is model-controlled, so this guard is the exfiltration boundary:
    it resolves symlinks, rejects a credential/system denylist, enforces a size
    cap, and (in strict mode) requires the file to live under an allowlisted
    root or to have been produced recently.

    Args:
        path: The local filesystem path the agent asked to deliver.
        policy: The active :class:`OutboundMediaPolicy`. Defaults to a
            permissive-but-denylisted policy when omitted.

    Returns:
        The resolved, symlink-free absolute path string, safe to upload.

    Raises:
        MediaDeliveryError: when the path is missing, not a regular file,
            over the size cap, on the denylist, or rejected by strict mode.
    """
    policy = policy or OutboundMediaPolicy()

    if not isinstance(path, str) or not path.strip():
        raise MediaDeliveryError("Empty media path")

    # URLs are not local files; the outbound path guard only governs local
    # filesystem reads. Callers that support remote media handle it separately.
    if path.startswith("http://") or path.startswith("https://"):
        raise MediaDeliveryError(
            f"Refusing to deliver non-local media reference: {path!r}"
        )

    resolved = _resolved(path)

    # Denylist: system dirs (absolute) and sensitive home subdirs. Checked
    # against the resolved path so symlinks/`..` cannot bypass it.
    for prefix in _DENY_PREFIXES:
        parent = Path(prefix)
        for candidate in _deny_check_paths(resolved):
            if _is_within(candidate, parent):
                raise MediaDeliveryError(
                    f"Refusing to deliver from protected location: {prefix}"
                )
    home = Path.home().resolve(strict=False)
    for sub in _DENY_HOME_SUBDIRS:
        if _is_within(resolved, home / sub):
            raise MediaDeliveryError(
                f"Refusing to deliver from protected location: ~/{sub}"
            )
    from .._paths import is_custom_praisonai_home, praisonai_home

    if is_custom_praisonai_home():
        custom_root = praisonai_home().resolve(strict=False)
        for sub in _PRAISONAI_HOME_DENY_SUBPATHS:
            if _is_within(resolved, custom_root / sub):
                raise MediaDeliveryError(
                    f"Refusing to deliver from protected location: PRAISONAI_HOME/{sub}"
                )

    # Deny well-known credential basenames regardless of directory (e.g. a
    # project-local ``.env`` or an SSH key sitting outside ``~/.ssh``).
    name_lower = resolved.name.lower()
    for denied in _DENY_BASENAMES:
        if name_lower == denied or name_lower.startswith(denied + "."):
            raise MediaDeliveryError(
                f"Refusing to deliver protected file: {resolved.name}"
            )

    # Containment: the file must resolve inside the workspace (the configured
    # ``allow_roots``, else the current directory). Names alone cannot be
    # denylisted completely, so this is the boundary; the lists above are a
    # second layer.
    from praisonaiagents.tools.path_safety import resolve_within_root

    roots = policy.allow_roots or [os.getcwd()]
    if not any(resolve_within_root(str(resolved), root) for root in roots):
        raise MediaDeliveryError(
            f"Refusing to deliver a file outside the workspace: {path!r}"
        )

    if not resolved.exists():
        raise MediaDeliveryError(f"Media path not found: {path!r}")
    if not resolved.is_file():
        raise MediaDeliveryError(f"Media path is not a regular file: {path!r}")

    if policy.max_bytes and policy.max_bytes > 0:
        try:
            size = resolved.stat().st_size
        except OSError as e:
            raise MediaDeliveryError(f"Cannot stat media path: {e}")
        if size > policy.max_bytes:
            raise MediaDeliveryError(
                f"Media file exceeds {policy.max_bytes} bytes ({size})"
            )

    if policy.strict:
        if not _passes_strict(resolved, policy):
            raise MediaDeliveryError(
                "Media path rejected by strict policy: not under an allowed "
                "root and not recently produced"
            )

    return str(resolved)


def _passes_strict(resolved: Path, policy: OutboundMediaPolicy) -> bool:
    """Strict-mode admission: allowlisted root OR recent-mtime window."""
    for root in policy.allow_roots:
        try:
            root_path = Path(root).expanduser().resolve(strict=False)
        except Exception:
            continue
        if _is_within(resolved, root_path):
            return True

    if policy.recent_mtime_seconds and policy.recent_mtime_seconds > 0:
        try:
            import time

            age = time.time() - resolved.stat().st_mtime
        except OSError:
            return False
        if 0 <= age <= policy.recent_mtime_seconds:
            return True

    return False


# Image extensions a platform may prefer to send inline (photo) vs. as a file.
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}


def _is_image(path: str) -> bool:
    return os.path.splitext(path.lower())[1] in _IMAGE_EXTS


def _accepts_caption(func: Any) -> bool:
    """Return True if ``func`` accepts a ``caption`` keyword (or **kwargs)."""
    try:
        import inspect

        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return True
    params = sig.parameters
    if "caption" in params:
        return True
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _accepts_kwarg(func: Any, name: str) -> bool:
    """Return True if ``func`` accepts keyword ``name`` (or **kwargs).

    Used to thread a resolved ``thread_id`` into an upload primitive only when
    it can carry it, so an adapter/primitive without the parameter is left
    completely unaffected (no ``TypeError``) — mirroring the text path's
    ``_accepts_thread_id`` guard so threaded text and media route alike.
    """
    if not name:
        return False
    try:
        import inspect

        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _telegram_chat_id(channel_id: str) -> Any:
    """Coerce numeric Telegram IDs to int; pass ``@channelusername`` strings.

    ``Bot.send_photo``/``send_document`` accept ``int | str`` for ``chat_id``,
    so a public channel username must not be force-cast through ``int()``.
    """
    s = str(channel_id)
    return int(s) if s.lstrip("-").isdigit() else s


async def _deliver_media_receipt(
    adapter: Any,
    channel_id: str,
    path: str,
    *,
    caption: Optional[str] = None,
    thread_id: Optional[str] = None,
    reply_to: Any = None,
    channel: Any = None,
) -> Tuple[bool, Any]:
    """Upload *path* via *adapter* and return ``(accepted, native_receipt)``."""
    # 1) Adapter-native hook (future adapters / tests can implement this).
    #    Inspect the signature up front rather than catching a generic
    #    ``TypeError`` (which could mask a real bug or, worse, retry a partial
    #    upload). The hook is called exactly once.
    send_media = getattr(adapter, "send_media", None)
    if callable(send_media):
        kwargs: dict = {}
        if _accepts_caption(send_media):
            kwargs["caption"] = caption
        if thread_id is not None and _accepts_kwarg(send_media, "thread_id"):
            kwargs["thread_id"] = thread_id
        if reply_to is not None and _accepts_kwarg(send_media, "reply_to"):
            kwargs["reply_to"] = reply_to
        res = await send_media(channel_id, path, **kwargs)
        if (
            res is False
            or getattr(res, "ok", True) is False
            or getattr(res, "status", None) == "failed"
        ):
            return False, res
        return True, res

    platform = (getattr(adapter, "platform", "") or "").lower()
    filename = os.path.basename(path)

    # 2) Telegram (python-telegram-bot). A forum-topic thread is addressed via
    #    ``message_thread_id`` and replies via ``reply_to_message_id`` when supported.
    application = getattr(adapter, "_application", None)
    if application is not None and getattr(application, "bot", None) is not None:
        bot = application.bot
        chat_id = _telegram_chat_id(channel_id)
        with open(path, "rb") as fh:
            if _is_image(path) and hasattr(bot, "send_photo"):
                tg_kwargs = {"chat_id": chat_id, "photo": fh, "caption": caption or None}
                if thread_id is not None and _accepts_kwarg(
                    bot.send_photo, "message_thread_id"
                ):
                    tg_kwargs["message_thread_id"] = _telegram_chat_id(thread_id)
                if reply_to is not None and _accepts_kwarg(
                    bot.send_photo, "reply_to_message_id"
                ):
                    tg_kwargs["reply_to_message_id"] = (
                        _telegram_chat_id(reply_to)
                        if isinstance(reply_to, str)
                        else reply_to
                    )
                receipt = await bot.send_photo(**tg_kwargs)
            else:
                tg_kwargs = {
                    "chat_id": chat_id,
                    "document": fh,
                    "caption": caption or None,
                }
                if thread_id is not None and _accepts_kwarg(
                    bot.send_document, "message_thread_id"
                ):
                    tg_kwargs["message_thread_id"] = _telegram_chat_id(thread_id)
                if reply_to is not None and _accepts_kwarg(
                    bot.send_document, "reply_to_message_id"
                ):
                    tg_kwargs["reply_to_message_id"] = (
                        _telegram_chat_id(reply_to)
                        if isinstance(reply_to, str)
                        else reply_to
                    )
                receipt = await bot.send_document(**tg_kwargs)
        return True, receipt

    # 3) Slack (slack_sdk AsyncWebClient). A thread is addressed via ``thread_ts``.
    client = getattr(adapter, "_client", None)
    if client is not None and hasattr(client, "files_upload_v2"):
        slack_kwargs = {
            "channel": channel_id,
            "file": path,
            "title": filename,
            "initial_comment": caption or None,
        }
        if thread_id is not None and _accepts_kwarg(
            client.files_upload_v2, "thread_ts"
        ):
            slack_kwargs["thread_ts"] = thread_id
        receipt = await client.files_upload_v2(**slack_kwargs)
        return True, receipt

    # 4) Discord (discord.py). A thread channel is itself addressable by id, so
    #    prefer the thread id as the send target when one is named.
    #
    #    A transport error from ``channel.send`` (HTTP 5xx, rate limit, reset) is
    #    allowed to propagate so the caller's ``deliver_with_retry`` wrapper can
    #    apply the same bounded backoff text and the other media transports get
    #    (issue #3184). Swallowing it into ``False`` here would silently drop the
    #    file on the first blip and defeat the retry entirely. Only the missing
    #    ``discord`` dependency is caught locally — that is a permanent,
    #    non-retryable condition — and unresolved channels fall through to the
    #    ``False`` (no-primitive) return below.
    if channel is not None or (client is not None and hasattr(client, "get_channel")):
        try:
            import discord  # type: ignore
        except Exception:  # pragma: no cover — optional dep missing
            logger.warning(
                "Discord media upload unavailable for %s: discord package "
                "not importable",
                channel_id,
            )
            return False, None

        # Prefer an already-resolved channel (e.g. from ``_resolve_channel`` for
        # uncached DMs). Otherwise look up cached channel, falling back to
        # ``_resolve_channel`` when available.
        resolved_channel = channel
        if resolved_channel is None and client is not None:
            resolved_channel = client.get_channel(int(channel_id))
        if resolved_channel is None:
            resolve_fn = getattr(adapter, "_resolve_channel", None)
            if callable(resolve_fn):
                resolved_channel = await resolve_fn(channel_id)
        if resolved_channel is not None and thread_id is not None:
            if str(getattr(resolved_channel, "id", "")) != str(thread_id):
                get_thread = getattr(resolved_channel, "get_thread", None)
                thread = get_thread(int(thread_id)) if callable(get_thread) else None
                if thread is not None:
                    resolved_channel = thread
        if resolved_channel is not None:
            discord_kwargs: dict = {
                "content": caption or None,
                "file": discord.File(path),
            }
            if reply_to is not None:
                discord_kwargs["reference"] = reply_to
            receipt = await resolved_channel.send(**discord_kwargs)
            return True, receipt

    logger.info(
        "Adapter for platform %r exposes no media-upload primitive; "
        "media not attached",
        platform or "unknown",
    )
    return False, None


async def deliver_media_to_adapter(
    adapter: Any,
    channel_id: str,
    path: str,
    *,
    caption: Optional[str] = None,
    thread_id: Optional[str] = None,
    reply_to: Any = None,
    channel: Any = None,
) -> bool:
    """Upload a validated local ``path`` through a live platform ``adapter``.

    Routes through whichever upload primitive the adapter exposes, in order of
    preference, so each transport attaches files natively:

    * a purpose-built ``send_media(channel_id, path, caption=...)`` if present;
    * Telegram's ``_application.bot.send_photo`` / ``send_document``;
    * Slack's ``_client.files_upload_v2``;
    * Discord's ``_client.get_channel(...).send(file=...)``.

    When ``thread_id`` is given (a Slack ``thread_ts``, Telegram forum topic, or
    Discord thread) it is threaded into each primitive via that transport's
    native keyword so a threaded target delivers the attachment into the thread
    rather than the parent chat — matching the text path. It is passed only when
    the primitive accepts it, so adapters/primitives lacking thread support are
    completely unaffected.

    Returns ``True`` when an upload primitive accepted the file, ``False`` when
    the adapter exposes no way to attach files (caller reports text-only
    delivery rather than misleading the model).
    """
    ok, _ = await _deliver_media_receipt(
        adapter,
        channel_id,
        path,
        caption=caption,
        thread_id=thread_id,
        reply_to=reply_to,
        channel=channel,
    )
    return ok


async def deliver_long_reply_as_file_with_receipt(
    adapter: Any,
    channel_id: str,
    text: str,
    *,
    chunks_count: int,
    caps: Any = None,
    caption: Optional[str] = None,
    thread_id: Optional[str] = None,
    reply_to: Any = None,
    channel: Any = None,
    filename: str = "reply.md",
) -> Tuple[bool, Any]:
    """Deliver an over-long reply as a single UTF-8 file attachment.

    Writes *text* to *filename* inside a temporary directory off the event loop
    (cleaned up automatically), wraps the upload in active-send accounting when
    present, and returns ``(accepted, native_receipt)``. Returns ``(False, None)``
    (logging a warning on exception) so the caller can fall back to chunked text
    delivery with zero text loss.
    """
    encoded = text.encode("utf-8")
    max_mb = getattr(caps, "max_file_size_mb", 0) if caps is not None else 0
    if isinstance(max_mb, (int, float)) and not isinstance(max_mb, bool) and max_mb > 0:
        if len(encoded) > int(max_mb * 1024 * 1024):
            logger.debug(
                "Long reply (%d bytes) exceeds platform max_file_size_mb (%s); "
                "falling back to %d text chunks",
                len(encoded),
                max_mb,
                chunks_count,
            )
            return False, None

    effective_caption = (
        caption
        if caption is not None
        else f"Full reply attached ({chunks_count} parts)."
    )
    safe_name = os.path.basename(filename) or "reply.md"

    def _write_temp() -> Tuple[str, str]:
        d = tempfile.mkdtemp(prefix="praisonai_reply_")
        p = os.path.join(d, safe_name)
        with open(p, "wb") as fh:
            fh.write(encoded)
        return d, p

    uploaded = False
    receipt: Any = None
    tmpdir: Optional[str] = None
    session = getattr(adapter, "_session", None) or getattr(adapter, "_session_mgr", None)
    sending = getattr(session, "sending", nullcontext)
    try:
        tmpdir, tmp_path = await asyncio.to_thread(_write_temp)
        with sending():
            uploaded, receipt = await _deliver_media_receipt(
                adapter,
                channel_id,
                tmp_path,
                caption=effective_caption,
                thread_id=thread_id,
                reply_to=reply_to,
                channel=channel,
            )
    except Exception:
        logger.warning(
            "Failed to deliver long reply as file to %s; falling back to %d text chunks",
            channel_id,
            chunks_count,
            exc_info=True,
        )
        return False, None
    finally:
        if tmpdir is not None:
            try:
                await asyncio.to_thread(shutil.rmtree, tmpdir, True)
            except Exception:
                logger.warning(
                    "Temporary file cleanup failed for %s",
                    channel_id,
                    exc_info=True,
                )
    return bool(uploaded), receipt if uploaded else None


async def deliver_long_reply_as_file(
    adapter: Any,
    channel_id: str,
    text: str,
    *,
    chunks_count: int,
    caps: Any = None,
    caption: Optional[str] = None,
    thread_id: Optional[str] = None,
    reply_to: Any = None,
    channel: Any = None,
    filename: str = "reply.md",
) -> bool:
    """Deliver an over-long reply as a single UTF-8 file attachment.

    Returns ``True`` only when the upload primitive accepts the file; returns
    ``False`` (logging a warning on exception) so the caller can fall back to
    chunked text delivery with zero text loss.
    """
    uploaded, _ = await deliver_long_reply_as_file_with_receipt(
        adapter,
        channel_id,
        text,
        chunks_count=chunks_count,
        caps=caps,
        caption=caption,
        thread_id=thread_id,
        reply_to=reply_to,
        channel=channel,
        filename=filename,
    )
    return uploaded


__all__ = [
    "MediaDeliveryError",
    "OutboundMediaPolicy",
    "validate_media_delivery_path",
    "deliver_media_to_adapter",
    "deliver_long_reply_as_file",
    "deliver_long_reply_as_file_with_receipt",
]
