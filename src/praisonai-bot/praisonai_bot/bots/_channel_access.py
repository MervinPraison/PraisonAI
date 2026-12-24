"""Access settings of a channel, shared by every loader and adapter.

``channel_access_kwargs`` turns the access keys of a channel config into
``BotConfig`` kwargs, so the gateway, ``bot start`` and BotOS apply the same
settings. ``BotConfig`` has no field for ``blocklist``, ``admin_users`` and
``user_allowed_commands``; they travel in its ``metadata``.
"""

import inspect
import logging
import re
from typing import Any, Dict, Iterable, List, Mapping

logger = logging.getLogger(__name__)

ACCESS_KEYS = (
    "allowed_users", "allowlist", "blocklist", "allowed_channels", "admin_users",
    "user_allowed_commands", "unknown_user_policy", "owner_user_id",
)
# Ids are phone numbers here ("+1 555", "1555@s.whatsapp.net", "1555").
_PHONE_PLATFORMS = ("whatsapp", "signal")
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_PREFIX = re.compile(r"^(?:whatsapp|signal):")
_DEVICE_AND_SERVER = re.compile(r"(?<=\d)(?::\d+)?(?:@.*)?$")  # 1555[:12@s.whatsapp.net]


def split_ids(value: Any) -> List[str]:
    """Return ids as unique strings from a list, a comma string or one number."""
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple, set, frozenset)) else (value,)
    parts = (p.strip() for item in items if item is not None for p in str(item).split(","))
    return list(dict.fromkeys(p for p in parts if p))


def top_level_access(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """The access settings a single-bot file has at its top level, as a channel block takes them."""
    return {
        key: [str(v) for v in value] if isinstance(value, list) else str(value)
        for key in ACCESS_KEYS if (value := cfg.get(key)) is not None
    }


def user_ids(cfg: Mapping[str, Any]) -> List[str]:
    """Ids in ``allowed_users`` and ``allowlist`` (a second name for it: both admit)."""
    ids = split_ids([*split_ids(cfg.get("allowed_users")), *split_ids(cfg.get("allowlist"))])
    return [i for i in ids if not i.startswith("${")]  # an unset variable names nobody


def written_policy(cfg: Mapping[str, Any]) -> str:
    """The ``unknown_user_policy`` that *cfg* asks for, or ``""`` when it asks for none.

    A user list that is written but names nobody (an unset ``${VAR}``, an empty
    access group) asks for ``deny``. ``[]`` counts as not written.
    """
    policy = cfg.get("unknown_user_policy")
    policy = policy.strip().lower() if isinstance(policy, str) else ""
    written = any(v or v == "" for v in (cfg.get("allowed_users"), cfg.get("allowlist")))
    if policy or not written or user_ids(cfg):
        return policy
    logger.warning(
        "allowed_users/allowlist is set but names nobody (is an environment variable "
        "unset?), so unknown users are refused. List user ids, or set "
        "unknown_user_policy: allow to admit everyone."
    )
    return "deny"


def channel_access_kwargs(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """``BotConfig`` kwargs for the access settings in *cfg* (empty when none are set)."""
    kwargs: Dict[str, Any] = {}
    if allowed := user_ids(cfg):
        kwargs["allowed_users"] = allowed
    if channels := split_ids(cfg.get("allowed_channels")):
        kwargs["allowed_channels"] = channels
    policy = written_policy(cfg)
    if policy:
        kwargs["unknown_user_policy"] = policy
    owner = str(cfg.get("owner_user_id") or "").strip()
    if owner:
        kwargs["owner_user_id"] = owner
    metadata = {key: ids for key in ("blocklist", "admin_users") if (ids := split_ids(cfg.get(key)))}
    if cfg.get("user_allowed_commands") is not None:  # empty = allow no extra commands
        metadata["user_allowed_commands"] = split_ids(cfg["user_allowed_commands"])
    if policy == "deny":  # BotConfig cannot tell a written deny from its default
        metadata["deny_unknown_users"] = True
    if metadata:
        kwargs["metadata"] = metadata
    return kwargs


def accepts(adapter_cls: Any, name: str) -> bool:
    """Whether the adapter's constructor takes the keyword *name*."""
    params = inspect.signature(adapter_cls).parameters
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def access_setting(config: Any, key: str) -> Any:
    """Read *key* from a bot config: its own attribute, else its ``metadata``."""
    value = getattr(config, key, None)
    metadata = getattr(config, "metadata", None)
    if value is None and isinstance(metadata, dict):
        value = metadata.get(key)
    return value


def user_key(value: Any, platform: str = "") -> str:
    """The form in which user ids compare; ``""`` when *value* can name nobody.

    On WhatsApp and Signal: an account UUID as it is, a phone number by its
    digits (``+1 555``, ``signal:+1555`` and ``1555:12@s.whatsapp.net`` are ``1555``).
    """
    text = str(value or "").strip().casefold()
    if platform not in _PHONE_PLATFORMS:
        return text
    if uuid := _UUID.search(text):
        return uuid.group()
    return "".join(c for c in _DEVICE_AND_SERVER.sub("", text, count=1) if c.isdigit())


def chat_key(value: Any, platform: str = "") -> str:
    """Like ``user_key`` for a chat, whose id may also be a group's (``g1=``)."""
    text = str(value or "").strip().casefold()
    if platform in _PHONE_PLATFORMS:
        bare = _DEVICE_AND_SERVER.sub("", _PREFIX.sub("", text), count=1)
        if _UUID.search(bare) or not any(c.isalpha() for c in bare):
            return user_key(bare, platform)
    return text


def is_listed(user_id: Any, ids: Iterable[Any], platform: str = "") -> bool:
    """Whether *user_id* is in *ids*, comparing phone ids by their digits."""
    key = user_key(user_id, platform)
    return bool(key) and any(key == user_key(i, platform) for i in ids)


def is_direct_chat(user_id: Any, channel_id: Any, platform: str) -> bool:
    """Whether the chat is the user's own one: WhatsApp and Signal give it the user's id."""
    key = user_key(user_id, platform)
    return platform in _PHONE_PLATFORMS and bool(key) and key == chat_key(channel_id, platform)


def warn_if_nobody_matches(ids: Iterable[Any], platform: str) -> None:
    """Log one warning when a written user list holds no id that a sender can have."""
    ids = [str(i) for i in ids]
    if ids and platform in _PHONE_PLATFORMS and not any(user_key(i, platform) for i in ids):
        logger.warning(
            "%s: allowed_users/allowlist has no phone number%s, so none of its entries "
            "matches a user: %s. List phone numbers, or set unknown_user_policy: allow "
            "to admit everyone.",
            platform, " or account UUID" if platform == "signal" else "", ", ".join(ids),
        )


def is_sender_blocked(config: Any, user_id: Any, platform: str = "") -> bool:
    """Whether the channel ``blocklist`` names *user_id*; it wins over every other setting."""
    return is_listed(user_id, split_ids(access_setting(config, "blocklist")), platform)
