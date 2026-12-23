"""A reload that revokes a user's access stops their in-flight run (#7957)."""

from types import SimpleNamespace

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


def test_emptied_allow_list_counts_only_under_deny_policy():
    old = _cfg(allowed_users=["alice"])
    gw, runs = _gateway_with_runs("alice")
    assert gw._stop_revoked_runs(old, _cfg(unknown_user_policy="allow")) == 0
    assert gw._stop_revoked_runs(old, _cfg(unknown_user_policy="deny")) == 1
    assert runs["alice"].reasons == ["access_revoked"]


def test_missing_channel_bot_is_ignored():
    gw = WebSocketGateway()
    assert gw._stop_revoked_runs(
        _cfg(allowed_users=["alice"]), _cfg(allowed_users=["bob"])
    ) == 0
