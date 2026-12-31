"""The gateway security check must reflect ``unknown_user_policy`` (Issue #5092).

An empty allowlist only opens the bot to everyone when the policy is
``allow``; under the default ``deny`` unknown DMs are dropped.
"""

from types import SimpleNamespace

import pytest

from praisonai_code.cli.features.doctor.models import CheckStatus, DoctorConfig
from praisonai_code.cli.features.doctor.checks import gateway_checks


def _run(monkeypatch, tmp_path, policy, name="telegram", **settings):
    (tmp_path / "gateway.yaml").write_text("channels: {}\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "x")
    monkeypatch.setattr(gateway_checks, "skip_if_no_wrapper", lambda *a, **k: None)
    monkeypatch.setattr(gateway_checks, "skip_if_no_bot_package", lambda *a, **k: None)
    monkeypatch.setattr(
        "praisonai_code.cli._paths.resolve_bot_config_path", lambda name: name
    )
    channel = SimpleNamespace(
        allowed_users=[], allowlist=[], blocklist=[],
        unknown_user_policy=policy, group_policy="mention_only", token="t",
    )
    vars(channel).update(settings)
    schema = SimpleNamespace(
        load_and_validate_gateway_yaml=lambda path: SimpleNamespace(
            channels={name: channel}
        )
    )
    monkeypatch.setattr(gateway_checks, "_bots_config_schema", lambda: schema)
    return gateway_checks.check_gateway_security(DoctorConfig())


def test_allow_policy_flags_open_access(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, "allow")
    assert result.status == CheckStatus.FAIL
    assert "EVERYONE" in result.details


@pytest.mark.parametrize("policy", [None, "deny"])
def test_deny_policy_does_not_claim_everyone(monkeypatch, tmp_path, policy):
    result = _run(monkeypatch, tmp_path, policy)
    assert result.status == CheckStatus.WARN
    assert "EVERYONE" not in result.details
    assert "dropped" in result.details


def test_pair_policy_passes(monkeypatch, tmp_path):
    result = _run(monkeypatch, tmp_path, "pair")
    assert result.status == CheckStatus.PASS


@pytest.mark.parametrize("name, settings", [
    ("signal", {}), ("email", {}), ("support", {"platform": "WhatsApp", "blocklist": ["1"]}),
])
def test_pair_without_pairing_support_names_the_missing_user_list(monkeypatch, tmp_path, name, settings):
    pytest.importorskip("praisonai_bot")
    result = _run(monkeypatch, tmp_path, "pair", name, **settings)
    assert result.status == CheckStatus.WARN
    assert f"{name}: unknown_user_policy is pair" in result.details
    assert "list them in allowed_users" in result.details


@pytest.mark.parametrize("mode, setting, status", [
    ("web", {"allowed_numbers": ["+1 555-0001"]}, CheckStatus.PASS),
    ("web", {"allowed_groups": ["g@g.us"]}, CheckStatus.PASS),
    ("web", {"respond_to_all": True}, CheckStatus.PASS),
    ("web", {}, CheckStatus.WARN),
    ("cloud", {"allowed_numbers": ["+1 555-0001"]}, CheckStatus.WARN),
])
def test_pair_on_whatsapp_web_counts_its_own_lists(monkeypatch, tmp_path, mode, setting, status):
    pytest.importorskip("praisonai_bot")
    result = _run(monkeypatch, tmp_path, "pair", "whatsapp", whatsapp_mode=mode, **setting)
    assert result.status == status


@pytest.mark.parametrize("key", ["allowed_users", "allowlist"])
def test_pair_with_a_user_list_passes(monkeypatch, tmp_path, key):
    result = _run(monkeypatch, tmp_path, "pair", "signal", **{key: ["+1 555-0001"]})
    assert result.status == CheckStatus.PASS


EVERYONE = "the bot answers everyone who can message it"
NO_CHECK = "this channel does not check senders"


@pytest.mark.parametrize("name, settings, text", [
    ("signal", {}, EVERYONE),
    ("support", {"platform": "whatsapp"}, EVERYONE),
    ("whatsapp", {"blocklist": ["1"]}, f"{EVERYONE}, except users on the blocklist"),
    ("whatsapp", {"respond_to": ["1"], "respond_to_all": True}, f"{EVERYONE}. To limit it"),
])
def test_an_open_phone_channel_fails(monkeypatch, tmp_path, name, settings, text):
    pytest.importorskip("praisonai_bot")
    result = _run(monkeypatch, tmp_path, None, name, **settings)
    assert result.status == CheckStatus.FAIL
    assert text in result.details and "are dropped" not in result.details


@pytest.mark.parametrize("name, settings, text", [
    ("signal", {"allowed_channels": ["g1"]}, "everyone in the chats in allowed_channels"),
    ("whatsapp", {"whatsapp_mode": "web", "respond_to_all": True}, f"{EVERYONE}. To limit it"),
    ("linear", {}, EVERYONE),
    ("webhook", {"allowed_users": ["1"]}, NO_CHECK),
])
def test_channels_that_answer_unknown_users_are_named(monkeypatch, tmp_path, name, settings, text):
    pytest.importorskip("praisonai_bot")
    result = _run(monkeypatch, tmp_path, None, name, **settings)
    assert result.status == CheckStatus.WARN
    assert text in result.details and "are dropped" not in result.details


def test_a_user_list_on_linear_passes(monkeypatch, tmp_path):
    pytest.importorskip("praisonai_bot")
    assert _run(monkeypatch, tmp_path, None, "linear", allowed_users=["u1"]).status == CheckStatus.PASS


@pytest.mark.parametrize("settings", [
    {"unknown_user_policy": "deny"},
    {"respond_to": ["+1 555-0001"]},
    {"allowed_numbers": ["+1 555-0001"]},
    {"whatsapp_mode": "web"},
    {"whatsapp_mode": " Web "},
    {"whatsapp_mode": "web", "respond_to_all": False},
])
def test_a_limited_whatsapp_channel_is_not_called_open(monkeypatch, tmp_path, settings):
    pytest.importorskip("praisonai_bot")
    result = _run(monkeypatch, tmp_path, None, "whatsapp", **settings)
    assert "everyone" not in result.details and "are dropped" in result.details
