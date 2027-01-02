"""ContextCompressor summarizes with an OpenAI-style client, sync or async."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from praisonaiagents.context.compressor import ContextCompressor


def _response(text):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _Completions:
    def __init__(self, calls):
        self.calls = calls
        self.threads = []

    def create(self, **params):
        self.calls.append(params)
        self.threads.append(threading.get_ident())
        return _response("LLM SUMMARY")


class _AsyncCompletions(_Completions):
    async def create(self, **params):
        self.calls.append(params)
        return _response("LLM SUMMARY")


class _Client:
    """Shaped like ``openai.OpenAI``: ``chat`` is a resource, not a method."""

    def __init__(self, completions):
        self.chat = SimpleNamespace(completions=completions)


def _conversation():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    for i in range(20):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append({"role": role, "content": f"message {i} " + "x" * 400})
    return messages


@pytest.mark.parametrize("completions_cls", [_Completions, _AsyncCompletions])
def test_openai_style_client_produces_llm_summary(completions_cls, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    calls = []
    compressor = ContextCompressor(llm=_Client(completions_cls(calls)))

    result = asyncio.run(compressor.compress(_conversation(), protect_last_n_tokens=300))

    assert len(calls) == 1
    summaries = [m["content"] for m in result.messages if "Summary]" in m["content"]]
    assert summaries == ["[Context Summary]\nLLM SUMMARY"]


def test_llm_compressor_optimizer_uses_openai_style_client(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from praisonaiagents.context.optimizer import LLMContextCompressorOptimizer

    calls = []
    optimizer = LLMContextCompressorOptimizer(
        llm_client=_Client(_Completions(calls)),
        protect_last_n_tokens=300,
        use_accurate_tokenizer=False,
    )

    messages, _ = optimizer.optimize(_conversation(), target_tokens=500)

    assert len(calls) == 1
    assert any(m["content"] == "[Context Summary]\nLLM SUMMARY" for m in messages)


def test_sync_client_request_runs_off_the_event_loop_thread(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    completions = _Completions([])
    compressor = ContextCompressor(llm=_Client(completions))

    async def run():
        loop_thread = threading.get_ident()
        await compressor.compress(_conversation(), protect_last_n_tokens=300)
        return loop_thread

    loop_thread = asyncio.run(run())

    assert len(completions.threads) == 1
    assert completions.threads[0] != loop_thread
