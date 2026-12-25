"""Chat approval classifiers must not treat denial strings as approval."""

import asyncio
import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonaiagents.approval import utils as core_utils
from praisonai_bot.bots import _approval_base, _webhook_approval
from praisonai_bot.bots._approval_base import classify_with_llm


def test_classifier_string_false_is_a_denial(monkeypatch):
    class _Completions:
        def create(self, **kwargs):
            message = SimpleNamespace(content='{"approved": "false", "reason": "user declined"}')
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class _Chat:
        completions = _Completions()

    class _Client:
        def __init__(self, *args, **kwargs):
            self.chat = _Chat()

    monkeypatch.setattr("openai.OpenAI", _Client)
    monkeypatch.setattr(
        "praisonai_bot._code_bridge.import_code_module",
        lambda name: SimpleNamespace(
            resolve_llm_endpoint=lambda: SimpleNamespace(
                api_key="test", base_url="http://127.0.0.1", model="gpt-test"
            )
        ),
    )

    result = asyncio.run(
        classify_with_llm("no, don't do that", "execute_command", {"command": "ls"})
    )
    assert result["approved"] is False
    assert result["reason"] == "user declined"  # parsed, not the error fallback


@pytest.mark.parametrize(("model", "expected"), [
    ("gpt-6-luna", {"temperature": 0, "max_completion_tokens": 300, "reasoning_effort": "none"}),
    ("gpt-5.4", {"max_completion_tokens": 4000}),
    ("openai/gpt-6.2-sol", {"max_completion_tokens": 4000}),
    ("gpt-4o-mini", {"temperature": 0, "max_tokens": 300}),
    ("my-local-model", {"temperature": 0, "max_tokens": 300}),
])
def test_classifier_request_fits_the_model(monkeypatch, model, expected):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content='{"approved": true, "reason": "ok"}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)
    monkeypatch.delenv("APPROVAL_LLM_MODEL", raising=False)
    monkeypatch.setattr(
        "praisonai_bot._code_bridge.import_code_module",
        lambda name: SimpleNamespace(
            resolve_llm_endpoint=lambda: SimpleNamespace(
                api_key="test", base_url="http://127.0.0.1", model=model
            )
        ),
    )

    result = asyncio.run(classify_with_llm("yes, but use ~/x", "write_file", {"path": "a"}))

    assert result["approved"] is True
    assert sent.pop("model") == model
    sent.pop("messages")
    assert sent == expected


def _load_copy(module, name):
    spec = importlib.util.spec_from_file_location(name, module.__file__)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return copy


@pytest.fixture
def older_core(monkeypatch):
    """The bot's approval helpers as loaded next to a core without them."""
    monkeypatch.delattr(core_utils, "explicit_approval")
    base = _load_copy(_approval_base, "praisonai_bot.bots._approval_base_older_core")
    monkeypatch.setitem(sys.modules, "praisonai_bot.bots._approval_base", base)
    return base


VALUES = [
    True, False, None, 1, 0, 1.0, 0.0, 2, "", " ", "true", " YES ", "1", "on", "Approve",
    "approved", "false", "No", "0", "off", "deny", "denied", "reject", "rejected", "n",
    "maybe", [], [1], {}, {"approved": True}, object(),
]


def test_fallback_matches_core(request):
    core_approval = core_utils.explicit_approval
    base = request.getfixturevalue("older_core")
    assert base.explicit_approval is not core_approval
    for value in VALUES:
        assert base.explicit_approval(value) is core_approval(value), value


def test_webhook_backend_loads_on_older_core(older_core):
    webhook = _load_copy(_webhook_approval, "praisonai_bot.bots._webhook_approval_older_core")
    assert webhook.explicit_approval is older_core.explicit_approval


def _resolve_over_http(monkeypatch, tmp_path, body):
    """POST *body* to the gateway's resolve endpoint; return (status, Resolution)."""
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("starlette")
    pytest.importorskip("uvicorn")
    from praisonaiagents.gateway.config import GatewayConfig
    from praisonai_bot.gateway.exec_approval import ExecApprovalManager
    from praisonai_bot.gateway.server import WebSocketGateway

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    manager = ExecApprovalManager(durable=False)
    resolved = []
    monkeypatch.setattr(
        manager, "resolve", lambda _id, resolution: resolved.append(resolution) or True)
    monkeypatch.setattr(
        "praisonai_bot.gateway.exec_approval.get_exec_approval_manager", lambda: manager)
    monkeypatch.setattr(
        "praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None))
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture_server(config):
        config.load()
        server.app = config.loaded_app
        return server

    monkeypatch.setattr("uvicorn.Server", capture_server)

    async def scenario():
        await WebSocketGateway(config=GatewayConfig(auth_token="test-token")).start()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://gateway",
        ) as client:
            return await client.post(
                "/api/approval/resolve", json={"request_id": "r1", **body},
                headers={"Authorization": "Bearer test-token"},
            )

    return asyncio.run(scenario()).status_code, resolved[0]


@pytest.mark.parametrize("core", ["current", "older"])
def test_gateway_resolve_requires_explicit_approval(monkeypatch, tmp_path, request, core):
    if core == "older":
        request.getfixturevalue("older_core")
    status, denied = _resolve_over_http(
        monkeypatch, tmp_path,
        {"approved": "false", "allow_always": True, "scope_to_args": False})
    assert status == 200
    assert (denied.approved, denied.allow_always, denied.scope_to_args) == (False, False, False)
    assert denied.scope_to_agent is True

    status, granted = _resolve_over_http(
        monkeypatch, tmp_path, {"approved": True, "allow_always": True})
    assert status == 200
    assert granted.approved is True and granted.allow_always is True
    assert granted.scope_to_args is False

    for scope_value, scoped in [(False, False), (True, True), ("false", True),
                                ("maybe", True), (None, True), ([], True), ({}, True)]:
        status, granted = _resolve_over_http(
            monkeypatch, tmp_path,
            {"approved": True, "allow_always": True,
             "scope_to_agent": scope_value, "scope_to_args": scope_value},
        )
        assert status == 200
        assert granted.scope_to_agent is scoped
        assert granted.scope_to_args is scoped
