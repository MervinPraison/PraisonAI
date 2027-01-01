"""G-04 (truncation half): async tool output must be capped like sync.

A tool returning 400,000 characters reached the model as a 17.6 KB follow-up
request on ``chat()`` and a 401.5 KB one on ``achat()``: the async tool path
never applied the tool-output limit.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent

_TOOL_MESSAGES = []


def _reply(messages, tools):
    if tools and not any(m.get("role") == "tool" for m in messages):
        msg = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": tools[0]["function"]["name"], "arguments": "{}"}}]}
        return msg, "tool_calls"
    _TOOL_MESSAGES.extend(m["content"] for m in messages if m.get("role") == "tool")
    return {"role": "assistant", "content": "done"}, "stop"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        msg, finish = _reply(req.get("messages", []), req.get("tools"))
        body = json.dumps({
            "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        }).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub(monkeypatch, tmp_path):
    _TOOL_MESSAGES.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    # OPENAI_API_BASE takes precedence over OPENAI_BASE_URL; CI sets it.
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    monkeypatch.setenv("OPENAI_API_BASE", base_url)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    yield
    server.shutdown()


def big_tool() -> str:
    """Return a large payload."""
    return "x" * 400_000


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_large_tool_output_is_capped(stub, mode):
    agent = Agent(name="t", instructions="hi", llm="gpt-4o-mini", tools=[big_tool], output="silent")
    result = agent.chat("go") if mode == "sync" else asyncio.run(agent.achat("go"))
    assert result == "done"
    assert len(_TOOL_MESSAGES) == 1
    sent = _TOOL_MESSAGES[0]
    assert len(sent) < 50_000, f"{mode}: {len(sent):,} chars of tool output sent to the model"
    assert "400,000" in sent  # the truncation marker names the original size


def test_sync_and_async_send_the_same_capped_output(stub):
    sizes = []
    for run in (lambda a: a.chat("go"), lambda a: asyncio.run(a.achat("go"))):
        _TOOL_MESSAGES.clear()
        run(Agent(name="t", instructions="hi", llm="gpt-4o-mini", tools=[big_tool], output="silent"))
        sizes.append(len(_TOOL_MESSAGES[0]))
    assert sizes[0] == sizes[1]


def echo(x: int) -> int:
    """echo"""
    return x


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_agent_deepcopies_after_tool_use(monkeypatch, mode):
    # Capping a tool result builds the lazy ContextManager (it holds locks).
    # A clone must rebuild its own rather than fail to deep-copy it; on main
    # this already failed after a sync tool call.
    import copy
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    agent = Agent(name="d", instructions="x", tools=[echo], llm="gpt-4o-mini")
    run = (lambda a, x: a.execute_tool("echo", {"x": x})) if mode == "sync" else \
          (lambda a, x: asyncio.run(a.execute_tool_async("echo", {"x": x})))
    assert run(agent, 1) == 1
    clone = copy.deepcopy(agent)
    assert clone.context_manager is not None
    assert clone.context_manager is not agent.context_manager
    assert run(clone, 2) == 2


def test_oversized_error_dict_stays_an_error_dict(monkeypatch):
    # Many medium fields push the dict over the total budget; the capped
    # result must still carry ``error`` (and its flags) so retry, loop-guard
    # and circuit-breaker checks still see a failure.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    agent = Agent(name="e", instructions="x", llm="gpt-4o-mini", context=False)
    big = {"error": "rate limit", "approval_denied": False,
           **{f"f{i}": "y" * 4_000 for i in range(50)}}
    capped = agent._truncate_tool_result("t", big, "call_1")
    assert isinstance(capped, dict)
    assert capped["error"] and capped["approval_denied"] is False
    assert len(str(capped)) < 50_000


def test_deepcopy_keeps_assigned_context_manager(monkeypatch):
    # A manager assigned via the public setter is the user's, not lazily
    # built: the clone gets a copy of it, not a fresh default or None.
    import copy

    class _Mgr:
        marker = "custom"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    agent = Agent(name="m", instructions="x", llm="gpt-4o-mini", context=False)
    agent.context_manager = _Mgr()
    clone = copy.deepcopy(agent)
    assert isinstance(clone.context_manager, _Mgr)


@pytest.mark.parametrize("structured", [False, True])
def test_agent_honors_token_cap_when_preview_is_not_shorter(monkeypatch, structured):
    from unittest.mock import Mock

    from praisonaiagents.context.manager import ContextManager
    from praisonaiagents.runtime import tool_output_store

    monkeypatch.setattr(tool_output_store, "get_tool_output_store", Mock(side_effect=OSError))
    agent = Agent(name="capped", model="gpt-4o-mini")
    manager = ContextManager()
    manager.set_tool_budget("tool", max_tokens=210)
    agent.context_manager = manager
    output = "界" * 200
    original = {"text": output} if structured else output
    preview = manager.truncate_tool_output("tool", str(original))
    if not structured:
        assert len(preview) >= len(original)

    actual = agent._truncate_tool_result("tool", original)
    assert actual == preview
    assert manager.estimate_tokens(str(actual))[0] <= 210



def test_agent_keeps_structured_fields_that_fit_after_token_capping(monkeypatch):
    from unittest.mock import Mock

    from praisonaiagents.context.manager import ContextManager
    from praisonaiagents.runtime import tool_output_store
    from praisonaiagents.tools.result_encoding import serialize_tool_result

    monkeypatch.setattr(tool_output_store, "get_tool_output_store", Mock(side_effect=OSError))
    agent = Agent(name="capped", model="gpt-4o-mini")
    manager = ContextManager()
    manager.set_tool_budget("tool", max_tokens=500)
    agent.context_manager = manager
    original = {"text": "a" * 2050, "source": "local"}

    assert manager.estimate_tokens(serialize_tool_result(original))[0] > 500
    result = agent._truncate_tool_result("tool", original)
    assert isinstance(result, dict)
    assert result["source"] == "local"
    assert manager.estimate_tokens(serialize_tool_result(result))[0] <= 500


@pytest.mark.parametrize(
    ("budget", "original", "expected"),
    [
        (0, {"error": "rate limit"}, "rate_limit"),
        (100, {"details": "timeout " + "界" * 300, "error": "invalid input"}, "unknown"),
    ],
)
def test_context_cap_keeps_the_tool_failure_and_retry_category(monkeypatch, budget, original, expected):
    from unittest.mock import Mock

    from praisonaiagents.context.manager import ContextManager
    from praisonaiagents.runtime import tool_output_store

    monkeypatch.setattr(tool_output_store, "get_tool_output_store", Mock(side_effect=OSError))
    agent = Agent(name="capped", model="gpt-4o-mini")
    manager = ContextManager()
    manager.set_tool_budget("tool", max_tokens=budget)
    agent.context_manager = manager

    actual = agent._truncate_tool_result("tool", original)
    assert actual["error"]
    assert agent._classify_error_type(actual, None) == expected


@pytest.mark.parametrize("rewrite_error", [False, True])
def test_durable_replay_keeps_truncated_tool_error_classification(monkeypatch, tmp_path, rewrite_error):
    from contextlib import closing
    from unittest.mock import Mock

    from praisonaiagents.agent.durable import DurableRunContext
    from praisonaiagents.context.manager import ContextManager
    from praisonaiagents.runtime import tool_output_store
    from praisonaiagents.runtime.journal import JournalEvent, KIND_TOOL_RESULT, RunJournal
    from praisonaiagents.tools.result_encoding import serialize_tool_result

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(tool_output_store, "get_tool_output_store", Mock(side_effect=OSError))
    agent = Agent(name="capped", model="gpt-4o-mini", context=False)
    manager = ContextManager()
    manager.set_tool_budget("inspect", max_tokens=0)
    agent.context_manager = manager
    result = agent._truncate_tool_result("inspect", {"error": "rate limit"}, "call")
    if rewrite_error:
        result["error"] = "timed out"
    category = "timeout" if rewrite_error else "rate_limit"
    assert agent._classify_error_type(result, None) == category
    serialized = serialize_tool_result(result)

    db = str(tmp_path / "journal.db")
    with closing(RunJournal(db)) as journal:
        journal.open_run("run-1", task="inspect")
        execute = DurableRunContext(journal, "run-1", replaying=False).wrap_sync(
            lambda *args, **kwargs: result
        )
        execute("inspect", {}, tool_call_id="call")

    with closing(RunJournal(db)) as journal:
        context = DurableRunContext(journal, "run-1", replaying=True)
        tool = Mock(side_effect=AssertionError("Already completed"))
        resumed = context.wrap_sync(tool)("inspect", {}, tool_call_id="call")
        tool.assert_not_called()
        assert agent._classify_error_type(resumed, None) == category
        assert serialize_tool_result(resumed) == serialized
        messages = context.restore_messages([{"role": "user", "content": "inspect"}])
        assert messages[-1]["content"] == serialized

        # Results written before the metadata field existed keep their old shape.
        event = next(event for event in journal.events("run-1") if event.kind == KIND_TOOL_RESULT)
        legacy_payload = dict(event.payload)
        legacy_payload.pop("truncated_error_type", None)
        journal.append(JournalEvent("run-1", event.seq, event.kind, legacy_payload))
        legacy = DurableRunContext(journal, "run-1", replaying=True)
        legacy_result = legacy.wrap_sync(tool)("inspect", {}, tool_call_id="call")
        assert type(legacy_result) is dict
        assert serialize_tool_result(legacy_result) == serialized


def test_a_capped_error_keeps_the_reference_to_its_full_output(monkeypatch, tmp_path):
    from praisonaiagents.context.manager import ContextManager

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(name="capped", model="gpt-4o-mini")
    manager = ContextManager()
    manager.set_tool_budget("tool", max_tokens=200)
    agent.context_manager = manager
    original = {"error": "invalid input", "details": "界" * 800}

    preview = manager.truncate_tool_output("tool", str(original))
    result = agent._truncate_tool_result("tool", original)
    assert len(preview) > len("invalid input")
    assert "showing first/last portions" in result["error"] or "Full output" in result["error"], result
    assert agent._classify_error_type(result, None) == "unknown"


@pytest.mark.parametrize(
    "original",
    [
        {"error": "E" * 995, "code": 500},
        {"error": "E" * 990},
        {"error": "E" * 950, "details": "D" * 200, "code": 500},
        {"error": "a\n" * 450, "code": 500},
    ],
)
def test_error_dict_pushed_over_limit_by_wrapper_respects_limit(monkeypatch, original):
    from praisonaiagents.tools.result_encoding import serialize_tool_result

    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    agent = Agent(name="e", instructions="x", model="gpt-4o-mini", output="silent", context=False)
    agent.tool_output_limit = 1000

    assert len(original["error"]) <= 1000
    assert len(str(original)) > 1000

    out = agent._truncate_tool_result("load", original)
    assert isinstance(out, dict)
    assert out["error"]
    assert not out["error"].startswith("{'error'")
    assert len(str(out)) <= 1000
    assert len(serialize_tool_result(out)) <= 1000
    if "code" in original:
        assert out["code"] == 500


def test_error_dict_within_limit_keeps_structured_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    agent = Agent(name="e", instructions="x", model="gpt-4o-mini", output="silent", context=False)
    agent.tool_output_limit = 1000
    original = {"error": "E" * 500, "code": 500, "details": "keep me"}

    out = agent._truncate_tool_result("load", original)
    assert out == original
    assert out["details"] == "keep me"
    assert out["code"] == 500


def test_error_dict_over_limit_via_wrapper_spills_full_output_and_keeps_error_type(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    agent = Agent(name="e", instructions="x", model="gpt-4o-mini", output="silent", context=False)
    agent.tool_output_limit = 1000
    stored = []

    class _Store:
        def store(self, text, metadata):
            stored.append(text)
            raise RuntimeError("capture only")

    agent._artifact_store = _Store()
    original = {"error": "rate limit " + "E" * 940, "cursor": "page-42", "details": "D" * 150, "code": 429}

    out = agent._truncate_tool_result("load", original)
    assert stored and "page-42" in stored[0] and "DDDD" in stored[0]
    assert out["code"] == 429
    assert not out["error"].startswith("{'error'")
    assert len(str(out)) <= 1000
    assert agent._classify_error_type(out, None) == "rate_limit"
