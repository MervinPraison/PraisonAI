"""Access settings of a channel, shared by every loader and adapter.

``channel_access_kwargs`` turns the access keys of a channel config into
``BotConfig`` kwargs, so the gateway, ``bot start`` and BotOS apply the same
settings. ``BotConfig`` has no field for ``blocklist``, ``admin_users`` and
``user_allowed_commands``; they travel in its ``metadata``.
"""

import copy
import inspect
import logging
import re
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Mapping, get_type_hints

logger = logging.getLogger(__name__)

ACCESS_KEYS = (
    "allowed_users", "allowlist", "blocklist", "allowed_channels", "admin_users",
    "user_allowed_commands", "unknown_user_policy", "owner_user_id",
)
# WhatsApp's own settings for the same purpose; see ``whatsapp_filter``.
RESPOND_KEYS = ("respond_to", "respond_to_groups", "respond_to_all")
# Ids are phone numbers here ("+1 555", "1555@s.whatsapp.net", "1555").
_PHONE_PLATFORMS = ("whatsapp", "signal")
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_PREFIX = re.compile(r"^(?:whatsapp|signal):")
_DEVICE_AND_SERVER = re.compile(r"(?<=\d)(?::\d+)?(?:@.*)?$")  # 1555[:12@s.whatsapp.net]
# Text that names something else than a phone: ``@maria``, ``telegram:1``, ``${VAR}``.
_NOT_A_PHONE = re.compile(r"@[^\d+(]|\$\{|(?!(?:whatsapp|signal|tel|uuid):)[a-z]+:")
# Platforms where a username names one account, so ``blocklist`` can hold ``@name``.
# Nobody is admitted by name: a username can pass to another person.
_NAME_PLATFORMS = ("telegram", "discord")
# What other user ids look like. A platform that is not here (a plugin) is not checked.
_ID_FORMS = {
    "telegram": r"\d+", "discord": r"\d+", "slack": r"\w+",
    **dict.fromkeys(("email", "agentmail"), r"(?!@|\$\{|[A-Za-z]+:).+"),
}
# Channels that refuse unknown users under ``unknown_user_policy: pair`` and cannot
# send them a pairing code, and channels that use neither that setting nor a user list.
_NO_PAIRING = (*_PHONE_PLATFORMS, "email", "agentmail", "linear")
_NO_USER_POLICY = ("webhook", "local")
# Channels that answer everyone until an access setting limits them.
_OPEN_PLATFORMS = (*_PHONE_PLATFORMS, "linear")
# ``BotConfig`` fields that the loaders fill themselves, or pass on in another way.
_SET_BY_LOADERS = frozenset((
    "token", "mode", "webhook_url", "webhook_path", "webhook_port", "polling_interval",
    "allowed_users", "allowed_channels", "unknown_user_policy", "owner_user_id",
    "allow_bots", "bot_loop_protection", "group_policy", "mention_required",
    "streaming", "metadata",
))
# ``BotConfig`` fields with checks of their own, see ``_turn_settings``.
_TURN_SETTINGS = ("busy_mode", "ack_emoji", "done_emoji", "ack_scope", "debounce_ms")
# Channel settings without a ``BotConfig`` field. The adapters read them as
# attributes of the config, each as an object of the channel schema.
SCHEMA_SETTINGS = (
    "session", "delivery", "outbound_resilience", "commands", "max_history",
    "max_inbound_media_bytes",
)
# Schema fields that ``Bot`` takes as keywords for the config, not for the adapter.
CONFIG_ONLY = (
    *SCHEMA_SETTINGS, "allow_silence", "silence_token", "stt", "voice",
    "workspace_dir", "workspace_access", "workspace_scope", "auto_approve_tools",
)
# Settings that travel in ``BotConfig.metadata``, with the names a file may use.
_METADATA_SETTINGS = {
    "stt": ("stt",), "voice": ("voice", "tts"), "learn": ("learn", "session_learning"),
    "events": ("events",),
}


def channel_platform(name: str, block: Mapping[str, Any], resolve=lambda value: value) -> str:
    """The platform of a channel block: ``platform``, else ``type: webhook``, else its name.

    ``resolve`` fills in ``${VAR}`` for a block that is still as written.
    """
    platform = resolve(block.get("platform"))
    if not platform and str(resolve(block.get("type")) or "").strip().lower() == "webhook":
        platform = "webhook"
    return str(platform or name).strip().lower()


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
        for key in (*ACCESS_KEYS, *RESPOND_KEYS) if (value := cfg.get(key)) is not None
    }


def user_ids(cfg: Mapping[str, Any]) -> List[str]:
    """Ids in ``allowed_users`` and ``allowlist`` (a second name for it: both admit)."""
    ids = split_ids([*split_ids(cfg.get("allowed_users")), *split_ids(cfg.get("allowlist"))])
    return [i for i in ids if not i.startswith("${")]  # an unset variable names nobody


def whatsapp_mode(cfg: Mapping[str, Any]) -> str:
    """How a WhatsApp channel block connects: "cloud" (the default) or "web".

    ``whatsapp_mode`` goes before ``mode``. The modes of other platforms mean the
    Cloud API, which has only its webhook. Any other word comes back as written.
    """
    mode = str(cfg.get("whatsapp_mode") or cfg.get("mode") or "").strip().lower()
    return "cloud" if mode in ("", "poll", "ws", "webhook", "hybrid") else mode


def _names_nobody(value: Any) -> bool:
    """Whether a list is written but empty, as from an unset ``${VAR}``. ``[]`` is not written."""
    return bool(value or value == "") and all(i.startswith("${") for i in split_ids(value))


def written_policy(cfg: Mapping[str, Any]) -> str:
    """The ``unknown_user_policy`` that *cfg* asks for, or ``""`` when it asks for none.

    A user list that is written but names nobody (an unset ``${VAR}``, an empty
    access group) asks for ``deny``. ``[]`` counts as not written. So does a
    ``blocklist`` from an unset variable, also next to ``allow``: whom it should
    keep out is not known.
    """
    policy = cfg.get("unknown_user_policy")
    policy = policy.strip().lower() if isinstance(policy, str) else ""
    if policy in ("", "allow") and _names_nobody(cfg.get("blocklist")):
        logger.warning(
            "blocklist is set but names nobody (is an environment variable unset?), so "
            "unknown users are refused. List user ids, or write blocklist: [] to block nobody."
        )
        return "deny"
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
    if _names_nobody(cfg.get("allowed_channels")):
        logger.warning(
            "allowed_channels is set but names no chat (is an environment variable unset?), so "
            "no chat is on the list. List chat ids, or write allowed_channels: [] to allow every chat."
        )
        kwargs["allowed_channels"] = ["(none)"]  # an empty list would allow every chat
    policy = written_policy(cfg)
    if policy:
        kwargs["unknown_user_policy"] = policy
    owner = str(cfg.get("owner_user_id") or "").strip()
    if owner:
        kwargs["owner_user_id"] = owner
    metadata = {"blocklist": ids} if (ids := split_ids(cfg.get("blocklist"))) else {}
    for key in ("admin_users", "user_allowed_commands"):
        if cfg.get(key) is not None:  # empty = no admins, no extra commands
            metadata[key] = split_ids(cfg[key])
    if policy == "deny":  # kept apart from the default of BotConfig, see ``denies_unknown``
        metadata["deny_unknown_users"] = True
    if metadata:
        kwargs["metadata"] = metadata
    return kwargs


def with_access(config: Any, access: Mapping[str, Any]) -> Any:
    """A copy of *config* with *access* (``channel_access_kwargs``) applied.

    A setting in *access* replaces the one in *config*; user lists and blocklists add up.
    """
    if not access:
        return config
    if not hasattr(config, "__dict__"):
        logger.warning("Access settings cannot be added to a %s config; put them in it",
                       type(config).__name__)
        return config
    merged, added = copy.copy(config), dict(access.get("metadata") or {})
    if "blocklist" in added:
        added["blocklist"] = split_ids(
            [*split_ids(access_setting(config, "blocklist")), *added["blocklist"]])
    if "allowed_users" in access:
        access = {**access, "allowed_users": split_ids(
            [*split_ids(getattr(config, "allowed_users", None)), *access["allowed_users"]])}
    metadata = {**(getattr(config, "metadata", None) or {}), **added}
    if access.get("unknown_user_policy") not in (None, "deny"):
        metadata.pop("deny_unknown_users", None)
    own = {key: value for key, value in added.items() if getattr(config, key, None) is not None}
    for key, value in {**access, **own, "metadata": metadata}.items():
        setattr(merged, key, value)
    return merged


def whatsapp_filter(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """WhatsApp's own settings for who is answered, as ``WhatsAppBot`` takes them.

    ``respond_to`` and ``respond_to_groups`` are second names for
    ``allowed_numbers`` and ``allowed_groups``. ``None`` stands for not written,
    ``[""]`` for a list that is written but names nobody.
    """
    def ids(*keys: str) -> List[str] | None:
        written = [v for key in keys if (v := cfg.get(key)) is not None and v != []]
        return [i for v in written for i in split_ids(v)] or ([""] if written else None)

    everyone = cfg.get("respond_to_all")
    if not isinstance(everyone, (bool, int, type(None))):  # a list of people is not a yes
        everyone = str(everyone).strip().lower() in ("1", "true", "yes", "on")
    return {
        "allowed_numbers": ids("allowed_numbers", "respond_to"),
        "allowed_groups": ids("allowed_groups", "respond_to_groups"),
        "respond_to_all": everyone,
    }


def _own_filter(channel: Any) -> Dict[str, Any]:
    """The ``whatsapp_filter`` of a channel block of the config schema."""
    keys = ("allowed_numbers", "allowed_groups", *RESPOND_KEYS)
    return whatsapp_filter({key: getattr(channel, key, None) for key in keys})


def web_responds_to_all(channel: Any) -> bool:
    """``respond_to_all`` of WhatsApp Web for a channel block of the config schema.

    Web mode runs on a personal account, so by default it answers the account itself.
    ``respond_to_all: true`` or a written ``unknown_user_policy: allow`` opens it to
    everyone, ``allowed_channels`` to everyone in the chats it lists. A user list, a
    blocklist, ``deny`` or ``pair`` wins over all three.
    """
    policy = channel.unknown_user_policy
    if channel.allowed_users or channel.allowlist or channel.blocklist or policy in ("deny", "pair"):
        return False
    only = _own_filter(channel)
    if only["respond_to_all"] is not None:
        return bool(only["respond_to_all"])
    opened = policy == "allow" or bool(split_ids(getattr(channel, "allowed_channels", None)))
    return opened and not (only["allowed_numbers"] or only["allowed_groups"])


def with_numbers(config: Any, only: Mapping[str, Any]) -> Any:
    """*config* with the numbers of a ``whatsapp_filter`` in ``allowed_users`` (Cloud mode)."""
    if not only["allowed_numbers"] or only["respond_to_all"]:
        return config
    return with_access(config, channel_access_kwargs({"allowed_users": only["allowed_numbers"]}))


def _turn_settings(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """The busy mode, debounce and acknowledgement settings that *cfg* writes."""
    settings: Dict[str, Any] = {}
    busy_mode = cfg.get("busy_mode")
    if busy_mode in ("queue", "interrupt", "steer"):
        settings["busy_mode"] = busy_mode
    elif busy_mode is not None:
        logger.warning("Ignoring busy_mode %r: use queue, interrupt or steer", busy_mode)
    for key in ("ack_emoji", "done_emoji", "ack_scope"):
        value = cfg.get(key)
        if value is not None:
            # YAML reads a bare ``off`` as False.
            settings[key] = "off" if key == "ack_scope" and value is False else value
    raw = cfg.get("debounce_ms")
    if raw is None:
        return settings
    try:
        # A ``${VAR}`` arrives as text.
        debounce_ms = int(raw) if isinstance(raw, str) else raw
    except ValueError:
        debounce_ms = None
    if isinstance(debounce_ms, int) and not isinstance(debounce_ms, bool) and debounce_ms >= 0:
        settings["debounce_ms"] = debounce_ms
    else:
        logger.warning("Ignoring debounce_ms %r: use a whole number of 0 or more (milliseconds)", raw)
    return settings


@lru_cache(maxsize=1)
def _setting_types() -> Dict[str, Any]:
    """The other settings that ``channel_settings`` passes on, with their types."""
    from praisonaiagents.bots import BotConfig

    from ._config_schema import ChannelConfigSchema

    fields = ChannelConfigSchema.model_fields
    skip = _SET_BY_LOADERS.union(_TURN_SETTINGS)
    types = {k: v for k, v in get_type_hints(BotConfig).items() if k not in skip}
    return {**types, **{k: fields[k].annotation for k in SCHEMA_SETTINGS}}


def channel_settings(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """The settings in *cfg* that belong on the bot's config, in the type it expects.

    A value that does not fit is reported and left out, so the default stays.
    """
    from pydantic import TypeAdapter, ValidationError

    settings = _turn_settings(cfg)
    for key, kind in _setting_types().items():
        if (value := cfg.get(key)) is None:
            continue
        try:
            settings[key] = TypeAdapter(kind).validate_python(value)
        except ValidationError as exc:
            logger.warning("Ignoring the channel setting %s: %s", key, exc.errors()[0]["msg"])
    metadata = {
        key: value for key, names in _METADATA_SETTINGS.items()
        if (value := next((cfg[n] for n in names if cfg.get(n) is not None), None)) is not None
    }
    return {**settings, "metadata": metadata} if metadata else settings


def with_settings(config: Any, cfg: Mapping[str, Any]) -> Any:
    """A copy of *config* with the ``channel_settings`` of *cfg*, or *config* when it has none."""
    if not (settings := channel_settings(cfg)) or not hasattr(config, "__dict__"):
        return config
    merged = copy.copy(config)
    if added := settings.pop("metadata", None):
        merged.metadata = {**(getattr(config, "metadata", None) or {}), **added}
    for key, value in settings.items():
        setattr(merged, key, value)
    return merged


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


def denies_unknown(config: Any) -> bool:
    """Whether ``unknown_user_policy: deny`` was written, in a channel block or in Python.

    ``BotConfig`` gives its default a type of its own (older core releases do not).
    """
    if access_setting(config, "deny_unknown_users"):
        return True
    default, policy = (getattr(c, "unknown_user_policy", None) for c in (type(config), config))
    return isinstance(default, str) and type(default) is not str and type(policy) is str and policy == "deny"


def bare_id(entry: Any, platform: str) -> str:
    """*entry* without the ``<platform>:`` prefix it may be written with."""
    text = str(entry or "").strip()
    prefix, _, rest = text.partition(":")
    return rest.strip() if platform and prefix.casefold() == platform else text


def user_key(value: Any, platform: str = "") -> str:
    """The form in which user ids compare; ``""`` when *value* can name nobody.

    The platform's own prefix (``telegram:1``) is left out.
    On WhatsApp and Signal: an account UUID as it is, a phone number by its
    digits (``+1 555``, ``signal:+1555`` and ``1555:12@s.whatsapp.net`` are ``1555``).
    """
    text = bare_id(value, platform).casefold()
    if platform not in _PHONE_PLATFORMS:
        return text
    if _NOT_A_PHONE.match(text):
        return ""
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


def is_listed(user_id: Any, ids: Iterable[Any], platform: str = "", username: Any = None) -> bool:
    """Whether *ids* names the user, as ``id`` or ``<platform>:id``.

    Phone ids compare by their digits. Pass *username* to match ``@username`` too:
    the platform's own unique name (Telegram and Discord), never a display name.
    """
    keys = {user_key(user_id, platform)} - {""}
    if username and platform in _NAME_PLATFORMS:
        keys.add(f"@{username}".casefold())
    return bool(keys) and any(user_key(i, platform) in keys for i in ids)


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


def warn_if_only_listed_chats(config: Any, platform: str) -> None:
    """Log at start that ``allowed_channels`` limits the bot to the chats it lists."""
    chats = split_ids(getattr(config, "allowed_channels", None))
    if not chats or platform not in (*_PHONE_PLATFORMS, *_ID_FORMS):
        return
    exempt = ""
    if platform in _PHONE_PLATFORMS:
        exempt = " or the sender is an allowed user or the owner"
    elif platform in ("email", "agentmail"):
        exempt = " or the sender is the owner"
    logger.warning(
        "%s: allowed_channels is set, so the bot answers only in the chats it lists: %s. "
        "Direct messages get no answer unless their chat id is listed%s.",
        platform, ", ".join(chats), exempt,
    )


def lacks_pairing(platform: str) -> bool:
    """Whether *platform* is a built-in channel that cannot run the pairing exchange."""
    return platform in (*_NO_PAIRING, *_NO_USER_POLICY)


def pairing_note(config: Any, platform: str, relayed: bool = False) -> str:
    """Who is answered when *config* asks for ``pair`` where nobody can pair, else ``""``.

    Takes a ``BotConfig`` or a channel block of the config schema. A relayed channel
    has no pairing exchange either, whatever its platform.
    """
    if getattr(config, "unknown_user_policy", None) != "pair":
        return ""
    if platform in _NO_USER_POLICY and not relayed:
        return (
            "unknown_user_policy is pair, but this channel has no pairing and uses neither "
            "that setting nor allowed_users, so they keep nobody out."
        )
    if not (relayed or platform in _NO_PAIRING) or user_ids(
            {key: getattr(config, key, None) for key in ("allowed_users", "allowlist")}):
        return ""
    owner = "the owner or " if getattr(config, "owner_user_id", None) else ""
    return (
        f"unknown_user_policy is pair, but {'a relayed' if relayed else 'this'} channel cannot "
        "send pairing codes and no allowed_users are listed, so direct messages from new users "
        f"get no answer. This does not affect {owner}already paired users. To let people "
        "write, list them in allowed_users."
    )


def access_note(config: Any, platform: str, relayed: bool = False, everyone: Any = None) -> str:
    """Who is answered on a channel that does not refuse unknown users by itself, else ``""``.

    Takes a ``BotConfig`` or a channel block of the config schema. *everyone* is
    WhatsApp Web's own answer, where ``respond_to_all`` decides.
    """
    policy = getattr(config, "unknown_user_policy", None)
    if platform in _NO_USER_POLICY and not relayed:
        if policy == "pair":
            return ""  # see ``pairing_note``
        return "this channel does not check senders, so allowed_users, blocklist and " \
            "unknown_user_policy have no effect. " + (
                "Whoever types in this terminal is answered." if platform == "local"
                else "Every request with a valid signature reaches the agent.")
    web = everyone is not None
    if everyone is None:
        block = not hasattr(type(config), "unknown_user_policy")  # there, an unset policy is None
        users = user_ids({k: getattr(config, k, None) for k in ("allowed_users", "allowlist")})
        everyone = (relayed or platform in _OPEN_PLATFORMS) and not (
            users or policy in ("allow", "pair") or denies_unknown(config) or (block and policy == "deny"))
        if everyone and block and platform == "whatsapp":
            web = str(getattr(config, "whatsapp_mode", None)).strip().lower() == "web"
            only = _own_filter(config)
            everyone = web_responds_to_all(config) if web else (
                only["respond_to_all"] or not only["allowed_numbers"])
    if not everyone:
        return ""
    whom = "everyone who can message it"
    if chats := split_ids(getattr(config, "allowed_channels", None)):
        whom = "everyone in the chats in allowed_channels"
    if split_ids(access_setting(config, "blocklist")):
        whom += ", except users on the blocklist"
    note = (
        f"no setting limits who may write, so the bot answers {whom}. To limit it, "
        f"set allowed_users, or set unknown_user_policy to deny{'' if platform == 'linear' else ' or pair'}."
    )
    if web or chats or platform == "linear":
        return note
    return note + (" In a later release this channel answers only listed users by default. To keep "
                   "answering everyone, set unknown_user_policy: allow for it in bot.yaml, "
                   "gateway.yaml or BotConfig.")


def is_sender_blocked(config: Any, user_id: Any, platform: str = "", username: Any = None) -> bool:
    """Whether the channel ``blocklist`` names the user; it wins over every other setting."""
    return is_listed(user_id, split_ids(access_setting(config, "blocklist")), platform, username)


def warn_unmatched_ids(config: Any, platform: str) -> None:
    """Report, once, the access entries that no user of *platform* can match."""
    for key in ("allowed_users", "blocklist", "admin_users"):
        _warn_unmatched(platform, key, tuple(split_ids(access_setting(config, key))))


def _can_match(entry: str, platform: str, key: str) -> bool:
    if platform in _PHONE_PLATFORMS:
        return bool(user_key(entry, platform))
    form = _ID_FORMS.get(platform, ".*")
    if platform in _NAME_PLATFORMS and key == "blocklist":
        form += r"|@[\w.]+"
    return bool(re.fullmatch(form, bare_id(entry, platform)))


@lru_cache(maxsize=256)
def _warn_unmatched(platform: str, key: str, ids: tuple) -> None:
    bad = [i for i in ids if not _can_match(i, platform, key)]
    if platform in _PHONE_PLATFORMS and key == "allowed_users" and len(bad) == len(ids):
        return  # ``warn_if_nobody_matches`` reports this list at start
    if bad:
        logger.warning(
            "%s of the %s channel has entries that cannot match anyone: %s. "
            "Write each user as their %s user id.", key, platform, ", ".join(bad), platform)


def admin_ids(config: Any, platform: str = "") -> set | None:
    """Bare ids in ``admin_users``: ``None`` when it is not written, empty for no admins."""
    raw = access_setting(config, "admin_users")
    if raw is None:
        return None
    ids = {bare_id(i, platform) for i in split_ids(raw) if not i.startswith("${")}
    if not ids:
        _warn_no_admins(platform)
    return ids


@lru_cache(maxsize=256)
def _warn_no_admins(platform: str) -> None:
    logger.warning(
        "admin_users is set but names nobody (is an environment variable unset?), so "
        "privileged commands are refused on the %s channel. List user ids, or remove "
        "admin_users to leave commands open.", platform or "bot")
