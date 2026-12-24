"""A reload that revokes a user's access stops their in-flight run (#7957)."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.gateway.server import WebSocketGateway


class _Controller:
    def __init__(self):
        self.reasons = []

    def request(self, reason):
        self.reasons.append(reason)


def _gateway_with_runs(*user_ids):
    gw = WebSocketGateway()
    session = BotSessionManager()
    controllers = {}
    for uid in user_ids:
        controllers[uid] = session._active_runs[session._storage_key(uid)] = _Controller()
    gw._channel_bots["tg"] = SimpleNamespace(_session=session)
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


def test_only_allowed_users_admits_a_sender():
    """Channels admit senders from ``allowed_users``, so only leaving it counts."""
    gw, runs = _gateway_with_runs("alice")
    listed, unlisted = _cfg(allowed_users=["alice"]), _cfg(allowlist=["alice"])
    assert gw._stop_revoked_runs(unlisted, listed) == 0
    assert gw._stop_revoked_runs(listed, unlisted) == 1
    assert runs["alice"].reasons == ["access_revoked"]


@pytest.mark.parametrize(
    "new_channels",
    [{"other": {"platform": "slack"}}, {"tg": {"platform": "telegram", "enabled": False}}],
)
def test_removed_or_disabled_channel_stops_all_its_runs(new_channels):
    gw, runs = _gateway_with_runs("alice", "bob")
    assert gw._stop_revoked_runs(_cfg(), {"channels": new_channels}) == 2
    assert runs["alice"].reasons == runs["bob"].reasons == ["access_revoked"]


def test_run_in_a_shared_group_session_is_found_by_its_sender():
    """Runs are tracked by sender, also when the transcript is shared per chat."""
    gw = WebSocketGateway()
    session = BotSessionManager(session_scope="per_chat", platform="telegram")
    gw._channel_bots["tg"] = SimpleNamespace(_session=session)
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
            session.chat(_Agent(), "alice", "hi", chat_id="-100200")
        )
        try:
            assert await asyncio.to_thread(started.wait, 10)
            return gw._stop_revoked_runs(
                _cfg(allowed_users=["alice"]), _cfg(allowed_users=["bob"])
            )
        finally:
            release.set()
            await turn

    assert asyncio.run(_run()) == 1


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
