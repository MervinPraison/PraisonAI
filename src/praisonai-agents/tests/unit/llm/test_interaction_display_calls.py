"""What the LiteLLM loops hand to ``display_interaction`` and, when quiet, to the ``interaction`` callback.

Reasoning steps and self-reflection, with ``get_response`` and ``get_response_async``.
"""
import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.llm.llm import LLM, _get_display_functions

SATISFIED = '{"reflection": "ok", "satisfactory": "yes"}'
NAMES = ["agent_name", "agent_role", "agent_tools", "console", "generation_time", "markdown",
         "task_description", "task_id", "task_name"]
CALL = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
WHY = {"_display_prefix": "Reasoning:\nwhy", "_callback_response": "hello"}
MORE = {"_intermediate": True}


def _run(monkeypatch, method, replies, **options):
    """Answer the requests with ``replies``; return what was shown and what was only reported."""
    shown, reported, replies = [], [], list(replies)

    def completion(self, **params):
        content, reasoning, calls = replies.pop(0)
        message = {"content": content, "reasoning_content": reasoning, "tool_calls": calls}
        if not params.get("stream"):
            return {"choices": [{"message": message}]}
        delta = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None)
        return [SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])]

    async def acompletion(self, **params):
        reply = completion(self, **params)
        if not params.get("stream"):
            return reply

        async def chunks():
            for chunk in reply:
                yield chunk
        return chunks()

    def display(message, response, **kw):
        own = {name: value for name, value in kw.items() if name.startswith("_") and value}
        shown.append((message, response, own, sorted(name for name in kw if not name.startswith("_"))))

    def callback(kind, **kw):
        if kind == "interaction":
            reported.append((kw["message"], kw["response"], sorted(kw)))

    monkeypatch.setattr(LLM, "_completion_with_retry", completion)
    monkeypatch.setattr(LLM, "_acompletion_with_retry", acompletion)
    monkeypatch.setitem(_get_display_functions(), "display_interaction", display)
    monkeypatch.setitem(_get_display_functions(), "execute_sync_callback", callback)
    llm = LLM(model="openai/local-model", base_url="http://127.0.0.1:9/v1", api_key="sk-local-fake")
    call = getattr(llm, method)("hi", **options)
    if method == "get_response_async":
        asyncio.run(call)
    assert not replies
    return shown, reported


# The first reply and, when verbose, what is shown of it.
REASONED = {
    "reasoned": (("hello", "why", None), [("Answer:\nhello", WHY)]),
    "reasoned-tool-call": (("hello", "why", [CALL]), [("Answer:\nhello", {**WHY, **MORE}), ("hello", {})]),
    "reasoning-alone": (("", "why", None), [("Reasoning:\nwhy", MORE), ("", {})]),
    "plain": (("hello", None, None), [("hello", {})]),
    "plain-tool-call": (("hello", None, [CALL]), [("hello", MORE), ("hello", {})]),
}


@pytest.mark.parametrize("case", REASONED)
@pytest.mark.parametrize("method", ["get_response", "get_response_async"])
def test_reasoning_steps(monkeypatch, method, case):
    reply, expected = REASONED[case]
    shown, reported = _run(monkeypatch, method, [reply], reasoning_steps=True, verbose=True)
    assert shown == [("hi", text, own, NAMES) for text, own in expected]
    assert not reported


@pytest.mark.parametrize("case", REASONED)
@pytest.mark.parametrize("method", ["get_response", "get_response_async"])
def test_quiet_reports_the_answer_once_and_only_from_get_response(monkeypatch, method, case):
    reply = REASONED[case][0]
    shown, reported = _run(monkeypatch, method, [reply], reasoning_steps=True, verbose=False)
    assert not shown
    names = sorted(set(NAMES) - {"console"} | {"message", "response"})
    assert reported == ([("hi", reply[0], names)] if method == "get_response" else [])


def test_reflection_after_an_empty_answer(monkeypatch):
    """``get_response`` only reflects on an empty answer, which the loop has already shown."""
    shown, _ = _run(monkeypatch, "get_response", [("", None, None), (SATISFIED, None, None)],
                    self_reflect=True, verbose=True)
    assert shown == [("hi", "", {}, NAMES)]


def test_async_reflection_shows_the_streamed_answer(monkeypatch):
    shown, _ = _run(monkeypatch, "get_response_async", [("hello", None, None), (SATISFIED, None, None)],
                    self_reflect=True, stream=True, verbose=True)
    assert shown == [("hi", "hello", {}, NAMES)]


@pytest.mark.parametrize("reasoning", [None, "why"])
@pytest.mark.parametrize("method", ["get_response", "get_response_async"])
def test_reflection_with_reasoning_steps(monkeypatch, method, reasoning):
    shown, _ = _run(monkeypatch, method, [("", None, None), (SATISFIED, reasoning, None)],
                    self_reflect=True, reasoning_steps=True, verbose=True)
    reflection = (("Reflection reasoning:", f"Reflection result:\n{SATISFIED}",
                   {"_display_prefix": reasoning, **MORE}, NAMES) if reasoning
                  else ("Self-reflection (non-streaming):", SATISFIED, MORE, NAMES))
    assert shown == [("hi", "", {}, NAMES), reflection]
