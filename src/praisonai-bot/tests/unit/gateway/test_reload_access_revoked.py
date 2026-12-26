"""A reload that revokes a user's access stops their in-flight run (#7957)."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.gateway.server import WebSocketGateway


@pytest.fixture(autouse=True)
def _isolated_gateway(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    # Without a token the gateway saves a new one in the home directory and exports it.
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")


class _Controller:
    def __init__(self):
        self.reasons = []

    def request(self, reason):
        self.reasons.append(reason)


class _Pairings:
    def __init__(self, *paired):
        self._paired = set(paired)

    def is_paired(self, user_id, platform):
        return (user_id, platform) in self._paired


class _Runs(dict):
    """Keeps a stopped run, so that one test can judge it under several configs."""

    def pop(self, key, default=None):
        return self.get(key, default)


def _gateway_with_runs(*user_ids, paired=()):
    gw = WebSocketGateway()
    session = BotSessionManager()
    session._run_origins = _Runs()
    controllers = {}
    for uid in user_ids:
        controllers[uid] = session._active_runs[session._storage_key(uid)] = _Controller()
        session._run_origins[id(controllers[uid])] = (controllers[uid], uid, uid)
    gw._channel_bots["tg"] = SimpleNamespace(
        _session=session, _pairing_store=_Pairings(*paired)
    )
    return gw, controllers


def _cfg(**channel):
    return {"channels": {"tg": {"platform": "telegram", **channel}}}


def test_removed_from_allowed_users_stops_only_that_users_run():
    gw, runs = _gateway_with_runs("alice", "bob")
    stopped = gw._stop_revoked_runs(
        _cfg(allowed_users=["alice", "bob"]), _cfg(allowed_users=["bob"])
    )
    assert stopped == 1
    assert runs["alice"].reasons == ["access_revoked"]
    assert runs["bob"].reasons == []


def test_newly_blocklisted_user_run_is_stopped():
    gw, runs = _gateway_with_runs("alice")
    assert gw._stop_revoked_runs(_cfg(), _cfg(blocklist=["alice"])) == 1
    assert runs["alice"].reasons == ["access_revoked"]


@pytest.mark.parametrize("entry, stopped", [("telegram:42", 1), ("@Alice", 1), ("@bob", 0)])
def test_blocklist_entries_in_other_forms_stop_runs(entry, stopped):
    from praisonai_bot.bots._protocol_mixin import MessageHookMixin

    class _Bot(MessageHookMixin):
        platform = "telegram"
        config = SimpleNamespace(metadata={})

    gw, runs = _gateway_with_runs("42")
    bot = _Bot()
    bot._session, bot._pairing_store = gw._channel_bots["tg"]._session, _Pairings()
    gw._channel_bots["tg"] = bot
    sender = SimpleNamespace(user_id="42", username="alice")
    bot.fire_message_received(SimpleNamespace(sender=sender, content="hi"))
    assert gw._stop_revoked_runs(_cfg(), _cfg(blocklist=[entry])) == stopped
    assert runs["42"].reasons == ["access_revoked"] * stopped


def test_an_allow_list_entry_written_with_its_platform_keeps_the_run():
    gw, _ = _gateway_with_runs("42")
    old, new = _cfg(allowed_users=["42"]), _cfg(allowed_users=["telegram:42"])
    assert gw._stop_revoked_runs(old, new) == gw._stop_revoked_runs(new, old) == 0


def test_reordered_or_rewritten_lists_do_not_stop_runs():
    gw, runs = _gateway_with_runs("alice", "bob")
    old = _cfg(allowed_users=["alice", "bob"], blocklist=["eve"])
    new = _cfg(allowed_users="bob, alice", blocklist=["eve"])
    assert gw._stop_revoked_runs(old, new) == 0
    assert runs["alice"].reasons == runs["bob"].reasons == []


@pytest.mark.parametrize("new_list", [[], ["bob"]])
def test_leaving_the_allow_list_counts_unless_unknown_users_are_allowed(new_list):
    old = _cfg(allowed_users=["alice"])
    gw, runs = _gateway_with_runs("alice")
    new = _cfg(allowed_users=new_list, unknown_user_policy="allow")
    assert gw._stop_revoked_runs(old, new) == 0
    new = _cfg(allowed_users=new_list, unknown_user_policy="deny")
    assert gw._stop_revoked_runs(old, new) == 1
    assert runs["alice"].reasons == ["access_revoked"]


def test_missing_policy_means_deny_when_the_allow_list_is_emptied():
    gw, runs = _gateway_with_runs("alice")
    assert gw._stop_revoked_runs(_cfg(allowed_users=["alice"]), _cfg()) == 1
    assert runs["alice"].reasons == ["access_revoked"]


@pytest.mark.parametrize("platform, sender", [
    ("telegram", "alice"), ("slack", "alice"), ("discord", "alice"), ("email", "a@x.example"),
    ("agentmail", "a@x.example"), ("whatsapp", "15550001"), ("signal", "+15550001"),
])
def test_allowlist_admits_like_allowed_users(platform, sender):
    gw, runs = _gateway_with_runs(sender)
    users = _cfg(platform=platform, allowed_users=[sender])
    allowlist = _cfg(platform=platform, allowlist=[sender])
    assert gw._stop_revoked_runs(users, allowlist) == gw._stop_revoked_runs(allowlist, users) == 0
    other = _cfg(platform=platform, allowlist=["15550009"])
    assert gw._stop_revoked_runs(allowlist, other) == 1
    assert runs[sender].reasons == ["access_revoked"]


OPEN, UUID = {}, "9b2f0c1e-0000-4000-8000-00000000000a"


@pytest.mark.parametrize("old, new, stopped", [
    (OPEN, {"unknown_user_policy": "deny"}, 1),
    (OPEN, {"allowed_users": "${UNSET_USERS}"}, 1),
    (OPEN, {"allowed_users": [""]}, 1),
    (OPEN, {"allowed_users": ["*"]}, 1),
    (OPEN, {"allowlist": ["15550009"]}, 1),
    (OPEN, {"allowlist": ["+1 555-0001"]}, 0),
    (OPEN, {"unknown_user_policy": "deny", "owner_user_id": "+1 555-0001"}, 0),
    (OPEN, {"blocklist": ["+1 555-0001"]}, 1),
    (OPEN, {"blocklist": "15550009, +1 (555) 0001"}, 1),
    ({"blocklist": ["15550001"]}, {"blocklist": ["+1 555-0001"]}, 0),
    ({"allowed_users": ["15550001"]}, OPEN, 0),
    ({"allowed_users": ["15550001"]}, {"allowed_users": ["+1 555-0001"], "allowed_channels": ["g1"]}, 0),
    ({"allowed_channels": ["15550001"]}, {"allowed_users": ["15550001"], "allowed_channels": ["g1"]}, 0),
    ({"allowed_channels": ["15550001"]}, {"allowed_channels": ["15550009"]}, 1),
])
@pytest.mark.parametrize("platform, mode, sender", [
    ("whatsapp", "cloud", "15550001"), ("signal", "", "+15550001"),
    ("whatsapp", "web", "15550001:3@s.whatsapp.net"),
])
def test_phone_channels_follow_every_access_setting(platform, mode, sender, old, new, stopped):
    gw, _ = _gateway_with_runs(sender)
    same = {"platform": platform, "mode": mode}
    if mode == "web":  # answers only its own account until it is opened
        old, new = ({"respond_to_all": True} if cfg is OPEN else cfg for cfg in (old, new))
    assert gw._stop_revoked_runs(_cfg(**same, **old), _cfg(**same, **new)) == stopped


def test_signal_judges_a_run_by_every_id_of_its_sender():
    gw, _ = _gateway_with_runs("+15550001")
    gw._channel_bots["tg"]._sender_ids = {"+15550001": ("+15550001", UUID)}
    by_uuid, by_number = _signal(UUID), _signal("+15550001")
    assert gw._stop_revoked_runs(by_uuid, by_number) == gw._stop_revoked_runs(by_number, by_uuid) == 0
    assert gw._stop_revoked_runs(by_uuid, _signal("+15550009")) == 1
    assert gw._stop_revoked_runs(by_uuid, _cfg(platform="signal", blocklist=[UUID])) == 1


def test_signal_records_the_ids_of_an_admitted_sender():
    from praisonai_bot.bots.signal import SignalBot

    bot = SignalBot()
    asyncio.run(bot._handle_envelope({
        "source": "+15550001", "sourceUuid": UUID, "dataMessage": {"message": "hi"}}))
    assert set(bot._sender_ids["+15550001"]) == {"+15550001", UUID}


def test_whatsapp_web_group_runs_follow_the_group_rule():
    def web(**channel):
        return _cfg(platform="whatsapp", mode="web", **channel)

    sender = "15550001@s.whatsapp.net"
    gw, runs = _gateway_with_runs(sender)
    session = gw._channel_bots["tg"]._session
    session._run_origins[id(runs[sender])] = (runs[sender], sender, "g1@g.us")
    old = web(allowed_users=["15550001"], allowed_channels=["g1@g.us"])
    assert gw._stop_revoked_runs(old, web(allowlist=["15550001"], allowed_channels=["g1@g.us"])) == 0
    assert gw._stop_revoked_runs(old, web(allowed_users=["15550009"], allowed_channels=["g1@g.us"])) == 1
    assert gw._stop_revoked_runs(old, web(allowed_users=["15550001"], allowed_channels=["g2@g.us"])) == 1


def test_whatsapp_web_keeps_runs_in_the_accounts_own_chat_only():
    own, friend = "15557777@s.whatsapp.net", "15558888@s.whatsapp.net"
    gw, runs = _gateway_with_runs(own, "to a friend")
    bot, run = gw._channel_bots["tg"], runs["to a friend"]
    bot._session._run_origins[id(run)] = (run, own, friend)
    bot._own_messages = {(own, own): "", (own, friend): friend}
    # A user list that names the account does not open other people's chats to it.
    same = {"platform": "whatsapp", "mode": "web", "allowed_numbers": ["15557777"]}
    assert gw._stop_revoked_runs(_cfg(**same, respond_to_all=True), _cfg(**same)) == 1
    assert runs[own].reasons == []
    assert gw._stop_revoked_runs(_cfg(**same), _cfg(**same, blocklist=["15557777"])) == 2


def test_whatsapp_web_stops_the_accounts_own_message_with_its_chat():
    own, friend = "15557777@s.whatsapp.net", "15558888@s.whatsapp.net"
    gw, runs = _gateway_with_runs("to a friend")
    bot, run = gw._channel_bots["tg"], runs["to a friend"]
    bot._session._run_origins[id(run)] = (run, own, friend)
    bot._own_messages = {(own, friend): friend}
    owner = {"platform": "whatsapp", "mode": "web", "owner_user_id": "15557777", "respond_to_all": True}
    both, one = [friend, "g1@g.us"], ["g1@g.us"]
    assert gw._stop_revoked_runs(_cfg(**owner, allowed_channels=both), _cfg(**owner, allowed_channels=both)) == 0
    assert gw._stop_revoked_runs(_cfg(**owner, allowed_channels=both), _cfg(**owner, allowed_channels=one)) == 1


def test_whatsapp_web_pairings_are_looked_up_by_number():
    sender = "15550001@s.whatsapp.net"
    gw, _ = _gateway_with_runs(sender, paired=[("15550001", "whatsapp")])
    same = {"platform": "whatsapp", "mode": "web"}
    assert gw._stop_revoked_runs(
        _cfg(**same, allowed_users=["15550001"]), _cfg(**same, unknown_user_policy="deny")) == 0


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord"])
def test_a_chat_that_leaves_allowed_channels_stops_its_runs(platform):
    gw, runs = _gateway_with_runs("alice", "bob")
    session = gw._channel_bots["tg"]._session
    for user, chat in ("alice", "c1"), ("bob", "c2"):
        session._run_origins[id(runs[user])] = (runs[user], user, chat)
    same = {"platform": platform, "allowed_users": ["alice", "bob"]}
    both, one = _cfg(**same, allowed_channels=["c1", "c2"]), _cfg(**same, allowed_channels=["c2"])
    assert gw._stop_revoked_runs(one, both) == gw._stop_revoked_runs(both, _cfg(**same)) == 0
    assert gw._stop_revoked_runs(both, one) == 1
    assert runs["alice"].reasons == ["access_revoked"]


def test_blocklist_spelling_follows_the_platform():
    gw, _ = _gateway_with_runs("U1")
    assert gw._stop_revoked_runs(_cfg(platform="slack"), _cfg(platform="slack", blocklist="u1")) == 1


@pytest.mark.parametrize(
    "new_channels",
    [{"other": {"platform": "slack"}}, {"tg": {"platform": "telegram", "enabled": False}}],
)
def test_removed_or_disabled_channel_stops_all_its_runs(new_channels):
    gw, runs = _gateway_with_runs("alice", "bob")
    assert gw._stop_revoked_runs(_cfg(), {"channels": new_channels}) == 2
    assert runs["alice"].reasons == runs["bob"].reasons == ["access_revoked"]


@pytest.mark.parametrize("new_policy", ["deny", "pair", None])
def test_closing_an_open_channel_stops_unlisted_unpaired_users(new_policy):
    gw, runs = _gateway_with_runs(
        "stranger", "listed", "paired", paired=[("paired", "telegram")]
    )
    same = {"allowed_users": ["listed"]}
    old = _cfg(unknown_user_policy="allow", **same)
    new = _cfg(unknown_user_policy=new_policy, **same)
    assert gw._stop_revoked_runs(old, new) == 1
    assert runs["stranger"].reasons == ["access_revoked"]


def test_paired_user_who_leaves_the_allow_list_keeps_their_run():
    gw, runs = _gateway_with_runs(
        "alice", "bob", paired=[("alice", "telegram"), ("bob", "slack")]
    )
    old = _cfg(allowed_users=["alice", "bob"])
    assert gw._stop_revoked_runs(old, _cfg()) == 1
    assert runs["alice"].reasons == []
    assert runs["bob"].reasons == ["access_revoked"]


def test_unreadable_pairings_count_as_unpaired():
    gw, runs = _gateway_with_runs("alice", "bob")

    def _fail(*args):
        raise OSError("store unavailable")

    gw._channel_bots["tg"]._pairing_store.is_paired = _fail
    assert gw._stop_revoked_runs(_cfg(allowed_users=["alice"]), _cfg()) == 1
    assert runs["alice"].reasons == ["access_revoked"]


@pytest.mark.parametrize(
    "platform, stopped",
    [("telegram", 1), ("discord", 1), ("slack", 1), ("email", 0), ("agentmail", 0)],
)
def test_owner_is_exempt_only_where_the_message_handler_exempts_them(platform, stopped):
    gw, _ = _gateway_with_runs("owner")
    same = {"platform": platform, "owner_user_id": "owner"}
    old, new = _cfg(allowed_users=["owner"], **same), _cfg(**same)
    assert gw._stop_revoked_runs(old, new) == stopped


@pytest.mark.parametrize(
    "platform", ["webhook", "linear", "local", "some_plugin"]
)
def test_platforms_that_ignore_the_lists_keep_runs(platform):
    gw, runs = _gateway_with_runs("alice")
    old = _cfg(platform=platform, allowed_users=["alice"], unknown_user_policy="allow")
    new = _cfg(platform=platform, allowed_users=["bob"], unknown_user_policy="deny")
    assert gw._stop_revoked_runs(old, new) == 0
    # A new blocklist entry or a removed channel still stops them.
    blocked = _cfg(platform=platform, blocklist=["alice"])
    assert gw._stop_revoked_runs(old, blocked) == 1
    assert gw._stop_revoked_runs(old, {"channels": {}}) == 1
    assert runs["alice"].reasons == ["access_revoked"] * 2


@pytest.mark.parametrize(
    "old, new, stopped",
    [
        # WhatsApp is open until its keys say otherwise; Telegram is not.
        (dict(platform="whatsapp"), dict(platform="telegram"), ["stranger"]),
        (dict(platform="telegram", unknown_user_policy="allow"),
         dict(platform="whatsapp"), []),
        (dict(platform="telegram", unknown_user_policy="allow"),
         dict(platform="whatsapp", unknown_user_policy="deny"), ["paired", "stranger"]),
        # Pairing belongs to one platform.
        (dict(platform="slack", unknown_user_policy="allow"),
         dict(platform="telegram"), ["stranger"]),
        (dict(platform="telegram", unknown_user_policy="allow"),
         dict(platform="slack"), ["paired", "stranger"]),
    ],
)
def test_changed_platform_is_judged_by_its_own_rule(old, new, stopped):
    gw, runs = _gateway_with_runs("stranger", "paired", paired=[("paired", "telegram")])
    assert gw._stop_revoked_runs(_cfg(**old), _cfg(**new)) == len(stopped)
    assert sorted(uid for uid, run in runs.items() if run.reasons) == stopped


def test_signal_comma_separated_list_means_the_same_to_bot_and_check():
    cfg = {"platform": "signal", "account": "+1999", "allowed_users": "+1 555, +1666"}
    gw, runs = _gateway_with_runs("+1555", "+1777")
    bot = gw._build_channel_adapter("signal", "", None, None, cfg)
    assert bot.config.allowed_users == ["+1 555", "+1666"]
    assert gw._stop_revoked_runs(_signal(), _cfg(**cfg)) == 1
    assert runs["+1777"].reasons == ["access_revoked"]


def _signal(*allowed):
    return _cfg(platform="signal", allowed_users=list(allowed))


def test_signal_with_an_empty_allow_list_is_open():
    gw, runs = _gateway_with_runs("+1555", "+1666")
    assert gw._stop_revoked_runs(_signal("+1555"), _signal()) == 0
    assert gw._stop_revoked_runs(_signal(), _signal("+1 555")) == 1
    assert runs["+1555"].reasons == []
    assert runs["+1666"].reasons == ["access_revoked"]


def test_signal_ids_are_compared_by_their_digits():
    gw, runs = _gateway_with_runs("+1555", "+1666")
    old, new = _signal("+1 555", "+1 666"), _signal("1555")
    assert gw._stop_revoked_runs(old, new) == 1
    assert runs["+1666"].reasons == ["access_revoked"]


@pytest.mark.parametrize("policy, stopped", [
    ({}, 1), ({"unknown_user_policy": "deny"}, 1), ({"unknown_user_policy": "pair"}, 1),
    ({"unknown_user_policy": "allow"}, 0),
])
def test_signal_user_list_restricts_unless_allow_is_written(policy, stopped):
    gw, _ = _gateway_with_runs("+1555")
    new = _cfg(platform="signal", allowed_users=["+1666"], **policy)
    assert gw._stop_revoked_runs(_signal(), new) == stopped


class _LinkedIdentity:
    def resolve(self, platform, user_id):
        return "person-1"


@pytest.mark.parametrize(
    "session_kwargs, sender, chat_id, old, new, expected",
    [
        # Runs are tracked by sender, also when the transcript is per chat.
        ({"session_scope": "per_chat", "platform": "telegram"}, "alice", "-100200",
         _cfg(allowed_users=["alice"]), _cfg(allowed_users=["bob"]), 1),
        # A linked identity is judged by the id the channel sees.
        ({"identity_resolver": _LinkedIdentity(), "platform": "telegram"},
         "alice", "alice",
         _cfg(allowed_users=["alice"], unknown_user_policy="allow"),
         _cfg(allowed_users=["alice"], unknown_user_policy="deny"), 0),
        ({"identity_resolver": _LinkedIdentity(), "platform": "telegram"},
         "alice", "alice",
         _cfg(allowed_users=["alice"]), _cfg(allowed_users=["bob"]), 1),
        # Signal's list gates direct messages, not groups.
        ({"platform": "signal"}, "+1555", "group-1", _signal(), _signal("+1666"), 0),
        ({"platform": "signal"}, "+1555", "+1555", _signal(), _signal("+1666"), 1),
    ],
)
def test_live_run_is_judged_by_its_sender_and_chat(
    session_kwargs, sender, chat_id, old, new, expected
):
    gw = WebSocketGateway()
    session = BotSessionManager(**session_kwargs)
    gw._channel_bots["tg"] = SimpleNamespace(
        _session=session, _pairing_store=_Pairings()
    )
    started, release = threading.Event(), threading.Event()

    class _Agent:
        name = "a"
        chat_history = []

        def chat(self, prompt, **kwargs):
            started.set()
            release.wait(10)
            return "done"

    async def _run():
        turn = asyncio.create_task(
            session.chat(_Agent(), sender, "hi", chat_id=chat_id)
        )
        try:
            assert await asyncio.to_thread(started.wait, 10)
            return gw._stop_revoked_runs(old, new)
        finally:
            release.set()
            # A stopped run gives no answer, even though its agent finished.
            (answer,) = await asyncio.gather(turn, return_exceptions=True)
            assert isinstance(answer, InterruptedError) if expected else answer == "done"

    assert asyncio.run(_run()) == expected
    assert session._run_origins == {}


def test_every_concurrent_run_of_a_removed_user_is_stopped():
    """A DM and a group turn share one key in ``_active_runs``; both must stop."""
    gw = WebSocketGateway()
    session = BotSessionManager(session_scope="per_chat", platform="discord")
    gw._channel_bots["tg"] = SimpleNamespace(
        _session=session, _pairing_store=_Pairings()
    )
    release = threading.Event()
    both_started = threading.Barrier(3)

    class _Agent:
        name = "a"

        def __init__(self):
            self.chat_history = []

        def chat(self, prompt, **kwargs):
            both_started.wait(10)
            release.wait(10)
            return "done"

    async def _run():
        turns = [
            asyncio.create_task(session.chat(_Agent(), "alice", "hi", chat_id=chat))
            for chat in ("alice", "group-1")
        ]
        try:
            await asyncio.to_thread(both_started.wait, 10)
            return gw._stop_revoked_runs(
                _cfg(allowed_users=["alice"]), _cfg(allowed_users=["bob"])
            )
        finally:
            release.set()
            answers = await asyncio.gather(*turns, return_exceptions=True)
            assert [type(a) for a in answers] == [InterruptedError] * 2

    assert asyncio.run(_run()) == 2
    assert session._run_origins == {}


@pytest.mark.parametrize("raises", [False, True])
def test_streamed_iterative_autonomy_run_is_stopped(raises, monkeypatch):
    """The autonomous loop must see the controller that a reload cancels."""
    from praisonaiagents import Agent

    gw = WebSocketGateway()
    session = BotSessionManager()
    gw._channel_bots["tg"] = SimpleNamespace(
        _session=session, _pairing_store=_Pairings()
    )
    agent = Agent(
        name="a", instructions="x", model="gpt-4o-mini",
        # Only the promise ends the loop, so it goes on until it is stopped.
        autonomy={
            "mode": "iterative", "max_iterations": 5, "completion_promise": "DONE",
        },
    )
    turns, stopped = [], []

    async def _achat(prompt, **kwargs):
        turns.append(prompt)
        if len(turns) == 1:
            stopped.append(gw._stop_revoked_runs(
                _cfg(allowed_users=["alice"]), _cfg(allowed_users=["bob"])
            ))
            if raises:  # as achat() does when it sees the stop itself
                raise InterruptedError("Agent chat cancelled")
        return f"still working, step {len(turns)}"

    monkeypatch.setattr(agent, "achat", _achat)
    with pytest.raises(InterruptedError):
        asyncio.run(session.chat(agent, "alice", "hi", stream_callback=lambda event: None))

    assert stopped == [1]
    assert len(turns) == 1


def test_a_removed_user_does_not_get_the_answer_of_the_stopped_run():
    from praisonai_bot.bots._failure import failure_reply_text
    from praisonai_bot.bots.signal import SignalBot

    gw = WebSocketGateway()

    class _Agent:
        name = "a"
        chat_history = []

        def chat(self, prompt, **kwargs):
            # The reload comes during the last model call, which still completes.
            assert gw._stop_revoked_runs(_signal("+1555"), _signal("+1666")) == 1
            return "the answer"

    gw._channel_bots["tg"] = bot = SignalBot(agent=_Agent())
    sent = []

    async def _send(chat_id, text, **kwargs):
        sent.append(text)

    bot.send_message = _send
    asyncio.run(bot._handle_envelope({"source": "+1555", "dataMessage": {"message": "hi"}}))
    assert sent == [failure_reply_text(InterruptedError())]
    assert not any(bot._session._histories.values())


@pytest.mark.parametrize("full_restart", [False, True])
def test_reload_stops_revoked_runs_before_the_drain(full_restart, monkeypatch):
    gw, runs = _gateway_with_runs("alice", "bob")
    old = _cfg(allowed_users=["alice", "bob"])
    new = _cfg(allowed_users=["bob"])
    if full_restart:
        old["gateway"], new["gateway"] = {"port": 8765}, {"port": 9999}
    gw._loaded_config = old
    seen_at_drain = []

    async def _drain(timeout):
        seen_at_drain.append((list(runs["alice"].reasons), list(runs["bob"].reasons)))
        return 0

    async def _start(*args, **kwargs):
        gw._channel_bots["tg"] = SimpleNamespace()

    gw._channel_bots["tg"].drain = _drain
    gw._reload_drain_timeout = 1.0
    monkeypatch.setattr(gw, "load_gateway_config", lambda path: new)
    monkeypatch.setattr(gw, "start_channels", _start)
    monkeypatch.setattr(gw, "_start_single_channel", _start)

    asyncio.run(gw._reload_config_locked("/tmp/gateway.yaml"))

    assert gw._reload_status.last_result == "ok"
    assert seen_at_drain == [(["access_revoked"], [])]


def test_missing_channel_bot_is_ignored():
    gw = WebSocketGateway()
    assert gw._stop_revoked_runs(
        _cfg(allowed_users=["alice"]), _cfg(allowed_users=["bob"])
    ) == 0


class _SlowFirstTurn:
    """Its first turn runs until released; ``prompts`` holds every turn that ran."""

    name = "a"

    def __init__(self):
        self.chat_history, self.prompts = [], []
        self.started, self.release = threading.Event(), threading.Event()

    def chat(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if len(self.prompts) == 1:
            self.started.set()
            self.release.wait(10)
        return f"re: {prompt}"


def _one_run_slot():
    from praisonai_bot.bots._admission import AdmissionGate
    from praisonaiagents.gateway import ConcurrencyLimitPolicy

    return AdmissionGate(ConcurrencyLimitPolicy(max_concurrent_runs=1, queue_depth=5))


@pytest.mark.parametrize("first", ["alice", "bob"])
@pytest.mark.parametrize("gate", [lambda: None, _one_run_slot])
def test_waiting_messages_of_a_removed_user_are_dropped(gate, first):
    gw = WebSocketGateway()
    session = BotSessionManager(platform="telegram", admission_gate=gate())
    gw._channel_bots["tg"] = SimpleNamespace(_session=session, _pairing_store=_Pairings())
    agent = _SlowFirstTurn()

    async def _run():
        turns = [asyncio.create_task(session.chat(agent, first, "first"))]
        try:
            assert await asyncio.to_thread(agent.started.wait, 10)
            for user, text in (("alice", "a1"), ("bob", "b1"), ("alice", "a2"), ("bob", "b2")):
                turns.append(asyncio.create_task(session.chat(agent, user, text)))
            await asyncio.sleep(0.1)
            assert agent.prompts == ["first"]
            gw._stop_revoked_runs(
                _cfg(allowed_users=["alice", "bob"]), _cfg(allowed_users=["bob"])
            )
        finally:
            agent.release.set()
        return await asyncio.wait_for(asyncio.gather(*turns, return_exceptions=True), 10)

    answers = asyncio.run(_run())
    assert [type(answers[1]), type(answers[3])] == [InterruptedError] * 2
    assert [answers[2], answers[4]] == ["re: b1", "re: b2"]
    assert agent.prompts == ["first", "b1", "b2"]
    # Nothing stays locked, and a reload that admits the user again ends the check.
    gw._stop_revoked_runs(_cfg(allowed_users=["bob"]), _cfg(allowed_users=["alice", "bob"]))
    assert asyncio.run(asyncio.wait_for(session.chat(agent, "alice", "back"), 10)) == "re: back"


def test_a_message_held_in_the_debounce_window_is_dropped():
    from praisonai_bot.bots._debounce import InboundDebouncer

    gw = WebSocketGateway()
    session = BotSessionManager(platform="telegram")
    gw._channel_bots["tg"] = SimpleNamespace(_session=session, _pairing_store=_Pairings())
    agent, debouncer = _SlowFirstTurn(), InboundDebouncer(debounce_ms=60_000)
    agent.release.set()

    async def _handle(user):
        batch = await debouncer.debounce(user, f"from {user}")
        return await session.chat(agent, user, batch.final)

    async def _run():
        turns = [asyncio.create_task(_handle(user)) for user in ("alice", "bob")]
        await asyncio.sleep(0)
        assert debouncer.pending_count == 2
        gw._stop_revoked_runs(
            _cfg(allowed_users=["alice", "bob"]), _cfg(allowed_users=["bob"])
        )
        debouncer.cancel_all()  # as the bot's stop() does
        return await asyncio.gather(*turns, return_exceptions=True)

    alice, bob = asyncio.run(_run())
    assert isinstance(alice, InterruptedError) and bob == "re: from bob"
    assert agent.prompts == ["from bob"]


def test_signal_sends_no_answer_to_a_waiting_message_of_a_removed_user():
    from praisonai_bot.bots._failure import failure_reply_text
    from praisonai_bot.bots.signal import SignalBot

    gw, agent, sent = WebSocketGateway(), _SlowFirstTurn(), []
    gw._channel_bots["tg"] = bot = SignalBot(agent=agent)

    async def _send(chat_id, text, **kwargs):
        sent.append((chat_id, text))

    bot.send_message = _send

    async def _run():
        def handle(source, text):
            envelope = {
                "source": source, "timestamp": len(text), "dataMessage": {"message": text},
            }
            return asyncio.create_task(bot._handle_envelope(envelope))

        turns = [handle("+1666", "first")]
        try:
            assert await asyncio.to_thread(agent.started.wait, 10)
            turns += [handle("+1555", "waiting"), handle("+1666", "second")]
            await asyncio.sleep(0.1)
            gw._stop_revoked_runs(_signal("+1555", "+1666"), _signal("+1666"))
        finally:
            agent.release.set()
        await asyncio.wait_for(asyncio.gather(*turns), 10)

    asyncio.run(_run())
    assert agent.prompts == ["first", "second"]
    assert sorted(sent) == sorted([
        ("+1666", "re: first"), ("+1666", "re: second"),
        ("+1555", failure_reply_text(InterruptedError())),
    ])
