"""Unit tests for optional Anthropic prompt-cache TTL ('1h') on LLM."""

from __future__ import annotations

from praisonaiagents.llm.llm import LLM


def _make_llm(prompt_caching=None, **extra):
    return LLM(model="anthropic/claude-sonnet-4-5", prompt_caching=prompt_caching, **extra)


def test_default_prompt_caching_emits_ephemeral_without_ttl():
    llm = _make_llm(prompt_caching=True)
    msgs, _ = llm._build_messages(
        "next question",
        system_prompt="You are helpful.",
        chat_history=[
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "ans 1"},
            {"role": "user", "content": "turn 2"},
            {"role": "assistant", "content": "ans 2"},
        ],
    )
    assert msgs[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # History prefix breakpoint (index 2: ans 1) preserves default ephemeral block.
    assert msgs[2]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_prompt_caching_1h_string_dict_and_extra_kwarg():
    history = [
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "ans 1"},
        {"role": "user", "content": "turn 2"},
        {"role": "assistant", "content": "ans 2"},
    ]
    for llm in (
        _make_llm(prompt_caching="1h"),
        _make_llm(prompt_caching={"ttl": "1h"}),
        _make_llm(prompt_caching=True, prompt_cache_ttl="1h"),
    ):
        assert "prompt_cache_ttl" not in llm.extra_settings
        msgs, _ = llm._build_messages("next", system_prompt="Sys", chat_history=history)
        assert msgs[0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert msgs[2]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_prompt_caching_5m_and_disabled():
    llm_5m = _make_llm(prompt_caching="5m")
    msgs_5m, _ = llm_5m._build_messages("hi", system_prompt="Sys")
    assert msgs_5m[0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    llm_off = _make_llm(prompt_caching=False)
    msgs_off, _ = llm_off._build_messages("hi", system_prompt="Sys")
    assert msgs_off[0] == {"role": "system", "content": "Sys"}
