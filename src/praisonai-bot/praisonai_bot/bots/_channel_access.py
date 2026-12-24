"""Access settings of a channel, shared by every loader and adapter.

``channel_access_kwargs`` turns the access keys of a channel config into
``BotConfig`` kwargs, so the gateway, ``bot start`` and BotOS apply the same
settings. ``BotConfig`` has no field for ``blocklist``, ``admin_users`` and
``user_allowed_commands``; they travel in its ``metadata``.
"""

import inspect
from typing import Any, Dict, Iterable, List, Mapping

ACCESS_KEYS = (
    "allowed_users", "allowlist", "blocklist", "allowed_channels", "admin_users",
    "user_allowed_commands", "unknown_user_policy", "owner_user_id",
)
# Ids are phone numbers here ("+1 555", "1555@s.whatsapp.net", "1555").
_PHONE_PLATFORMS = ("whatsapp", "signal")


def split_ids(value: Any) -> List[str]:
    """Return ids as unique strings from a list, a comma string or one number."""
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple, set, frozenset)) else (value,)
    parts = (p.strip() for item in items if item is not None for p in str(item).split(","))
    return list(dict.fromkeys(p for p in parts if p))


def channel_access_kwargs(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """``BotConfig`` kwargs for the access settings in *cfg* (empty when none are set)."""
    kwargs: Dict[str, Any] = {}
    # ``allowlist`` is a second name for ``allowed_users``: both admit.
    allowed = split_ids([*split_ids(cfg.get("allowed_users")), *split_ids(cfg.get("allowlist"))])
    if allowed:
        kwargs["allowed_users"] = allowed
    if channels := split_ids(cfg.get("allowed_channels")):
        kwargs["allowed_channels"] = channels
    policy = cfg.get("unknown_user_policy")
    if isinstance(policy, str) and policy.strip():
        kwargs["unknown_user_policy"] = policy.strip().lower()
    owner = str(cfg.get("owner_user_id") or "").strip()
    if owner:
        kwargs["owner_user_id"] = owner
    metadata = {key: ids for key in ("blocklist", "admin_users") if (ids := split_ids(cfg.get(key)))}
    if cfg.get("user_allowed_commands") is not None:  # empty = allow no extra commands
        metadata["user_allowed_commands"] = split_ids(cfg["user_allowed_commands"])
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


def _id_key(value: Any, platform: str) -> str:
    text = str(value or "").strip()
    if platform in _PHONE_PLATFORMS:
        bare = text.split("@", 1)[0].split(":", 1)[0] if "@" in text else text
        if not any(c.isalpha() for c in bare):  # a UUID or a name is not a number
            return "".join(c for c in bare if c.isdigit())
    return text.casefold()


def is_listed(user_id: Any, ids: Iterable[Any], platform: str = "") -> bool:
    """Whether *user_id* is in *ids*, comparing phone ids by their digits."""
    key = _id_key(user_id, platform)
    return bool(key) and any(key == _id_key(i, platform) for i in ids)


def is_sender_blocked(config: Any, user_id: Any, platform: str = "") -> bool:
    """Whether the channel ``blocklist`` names *user_id*; it wins over every other setting."""
    return is_listed(user_id, split_ids(access_setting(config, "blocklist")), platform)
