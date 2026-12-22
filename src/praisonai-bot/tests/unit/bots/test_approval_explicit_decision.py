"""Chat approval classifiers must not treat denial strings as approval."""

import asyncio
from types import SimpleNamespace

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
