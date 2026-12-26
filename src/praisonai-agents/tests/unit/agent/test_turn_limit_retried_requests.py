"""A turn's time limit and cancel hold in every request of a turn, also in one that is tried again."""
import json
import threading

import pytest

pytest.importorskip("litellm")

from praisonaiagents.llm.openai_client import OpenAIClient  # noqa: E402
from tests.unit.agent.test_turn_time_limit import IGNORED, TOOL_LIMIT, Token, _own_home, make, run, server  # noqa: E402,F401  (fixtures)

CALL = {"name": "look", "arguments": "{}"}
USAGE = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "prompt_tokens": 1, "completion_tokens": 1}


def _tool_call(path):
    if path.endswith("/responses"):
        return {"id": "r", "object": "response", "created_at": 1, "status": "completed", "model": "m",
                "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "usage": USAGE,
                "output": [{"type": "function_call", "id": "f", "call_id": "c0", "status": "completed", **CALL}]}
    return {"id": "r", "created": 1, "object": "chat.completion", "model": "m", "usage": USAGE,
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c0", "type": "function", "function": CALL}]}}]}


@pytest.mark.parametrize("end", ["limit", "cancel"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("failures", [0, 1])
@pytest.mark.parametrize("api", ["chat/completions", "responses"])
def test_a_request_after_a_tool_ends_with_the_turn(server, monkeypatch, api, failures, mode, end):
    """The provider refuses it ``failures`` times and then stays silent."""
    asked, silent = [], threading.Event()

    def look():
        """Look."""
        return "found"

    def answer(self, _mode, body):
        if "found" not in json.dumps(body):
            return self.send(200, json.dumps(_tool_call(self.path)).encode())
        if not self.path.endswith(api):  # this model has no Chat Completions
            return self.send(400, b'{"error": {"message": "not a chat model", "type": "invalid_request_error"}}')
        asked.append(self.path)
        if len(asked) <= failures:
            return self.send(500, b'{"error": {"message": "down"}}', x_should_retry="false")
        silent.set()
        server.release.wait(IGNORED)

    agent = make(server, "native", tools=[look], retry={"max_retries": 3, "base_delay": 0.01, "max_delay": 0.01})
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: api == "responses")
    monkeypatch.setattr(server.http.RequestHandlerClass, "answer", answer)
    options = {}
    if end == "limit":
        agent.max_execution_time = TOOL_LIMIT
    else:
        options["cancel_token"] = token = Token()
        threading.Thread(target=lambda: silent.wait(IGNORED) and token._event.set(), daemon=True).start()
    out, elapsed = run(agent, mode, **options)
    assert isinstance(out, InterruptedError) and elapsed < IGNORED / 2
    assert len(asked) == failures + 1
