"""Streamed usage keeps reasoning_tokens, as the non-streaming path does."""
from types import SimpleNamespace

from praisonaiagents.llm.openai_client import process_stream_chunks


def _chunk(content=None, usage=None, finish_reason=None):
    delta = SimpleNamespace(content=content, refusal=None, reasoning_content=None, tool_calls=None)
    return SimpleNamespace(
        id="chatcmpl-1", created=1, model="o3-mini", system_fingerprint=None,
        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)] if content is not None else [],
        usage=usage,
    )


def test_process_stream_chunks_keeps_reasoning_tokens():
    usage = SimpleNamespace(
        prompt_tokens=10, completion_tokens=50,
        prompt_tokens_details=SimpleNamespace(cached_tokens=4),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
    )
    chunks = [_chunk("hi"), _chunk("!", finish_reason="stop"), _chunk(usage=usage)]
    completion = process_stream_chunks(chunks)
    assert completion.usage.prompt_tokens == 10
    assert completion.usage.completion_tokens == 50
    assert completion.usage.prompt_tokens_details.cached_tokens == 4
    assert completion.usage.completion_tokens_details.reasoning_tokens == 40
