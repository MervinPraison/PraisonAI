"""A turn whose model call fails is a failed turn on every route of the gateway."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from praisonaiagents import Agent
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.gateway import GatewayConfig
from praisonaiagents.gateway.hooks import HookConfig
from praisonaiagents.gateway.protocols import InProcessTurnExecutor
from praisonai_bot.gateway.api_endpoints import GatewayApiEndpoints
from praisonai_bot.gateway.server import WebSocketGateway, _turn_error_payload

REJECTED = "The model provider rejected the credentials."
TOOL_CALL = {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "book", "arguments": "{}"}}]}
CHAT = {"messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    for name in ("HOME", "USERPROFILE", "PRAISONAI_HOME", "GATEWAY_AUTH_TOKEN"):
        monkeypatch.setenv(name, str(tmp_path))


def _agent(calls=None):
    def book() -> str:
        """Book a room."""
        calls.append("book")
        return "booked"

    return Agent(name="a", instructions="x", llm="gpt-4o-mini", tools=[] if calls is None else [book])


def _api(agent):
    return GatewayApiEndpoints(SimpleNamespace(
        _admission_gate=None, list_agents=lambda: ["a"], get_agent=lambda _id: agent,
        create_session=lambda *_a, **_k: SimpleNamespace(session_id="s"),
        _dispatch_agent_turn=WebSocketGateway._dispatch_agent_turn,
    ))


def _post(body, key=None):
    async def read():
        return body

    return SimpleNamespace(json=read, headers={"idempotency-key": key} if key else {}, path_params={}, query_params={})


def _hook(agent):
    gw = WebSocketGateway.__new__(WebSocketGateway)
    gw._agents, gw._sessions, gw._hook_turn_sessions, gw._admission_gate = {"a": agent}, {}, {}, None
    gw.config, gw._executor, sent = GatewayConfig(), InProcessTurnExecutor(), []

    async def deliver(_target, text):
        sent.append(text)
        return True

    gw._deliver_hook_reply = deliver
    hook = HookConfig(path="p", action="agent", agent="a", message="{text}", deliver_to="telegram:7")
    return asyncio.run(gw._run_hook(hook, {"text": "hi"})), sent


def test_a_webhook_does_not_send_none(provider):
    result, sent = _hook(_agent())
    assert (result["ok"], result["error"], sent) == (False, REJECTED, [])
    assert "state" not in result  # nothing has happened, so the sender may try again


@pytest.mark.parametrize("status, code", [(401, "invalid_api_key"), (404, "model_not_found")])  # the core raises a 404
def test_a_webhook_whose_tools_ran_is_not_repeated(provider, status, code):
    calls = []
    provider.answers, provider.status, provider.code = [TOOL_CALL], status, code
    result, sent = _hook(_agent(calls))
    assert (result["ok"], result["state"], calls, sent) == (False, "uncertain", ["book"], [])


def test_an_agent_without_async_entry_point_raises_too(provider):
    with pytest.raises(Exception, match="token expired"):
        asyncio.run(WebSocketGateway._dispatch_agent_turn(SimpleNamespace(chat=_agent().chat), "hi"))


def test_a_room_whose_members_all_fail_has_failed(provider):
    member = _agent()

    class Room:
        async def achat(self, prompt, **_):
            return await member.achat(prompt) or ""

    result, sent = _hook(Room())
    assert (result["ok"], sent) == (False, [])


def test_a_room_with_one_silent_member_has_not_failed(provider):
    failing = _agent()

    class Room:
        async def achat(self, prompt, **_):
            return "\n".join(filter(None, [await failing.achat(prompt), "the other one answers"]))

    assert _hook(Room())[1] == ["the other one answers"]


@pytest.mark.parametrize("tool_ran, codes", [(False, [500, 500]), (True, [500, 200])])
def test_a_webhook_sent_twice_runs_again_only_if_no_tool_ran(provider, monkeypatch, tool_ran, codes):
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "t")
    calls, app = [], {}
    provider.answers = [TOOL_CALL] if tool_ran else []

    async def serve(server):
        app["app"] = server.config.app

    monkeypatch.setattr("uvicorn.Server.serve", serve)
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda *_a: (True, None))

    async def twice():
        gw = WebSocketGateway(config=GatewayConfig(auth_token="t"))
        gw._agents = {"a": _agent(calls)}
        gw.register_hook(HookConfig(path="p", action="agent", agent="a", message="{text}", idempotency_key="{id}"))
        await gw.start()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(**app), base_url="http://gateway",
                                     headers={"Authorization": "Bearer t"}) as client:
            return [await client.post("/hooks/p", json={"id": 1, "text": "hi"}) for _ in range(2)]

    first, second = asyncio.run(twice())
    assert ([first.status_code, second.status_code], calls) == (codes, ["book"] if tool_ran else [])
    assert second.json().get("deduplicated", False) is tool_ran


def test_a_webhook_without_an_answer_sends_nothing():
    class Silent:
        _last_error = ValueError("of an earlier turn")

        async def achat(self, _prompt, **_):
            return None

    result, sent = _hook(Silent())
    assert (result["ok"], sent) == (True, [])


@pytest.mark.parametrize("route, body", [("openai_chat", CHAT), ("openai_responses", {"input": "hi"})])
def test_the_api_answers_with_the_error(provider, route, body):
    response = asyncio.run(getattr(_api(_agent()), route)(_post(body)))
    error = json.loads(response.body)["error"]
    assert (response.status_code, error["code"], error["message"]) == (500, "auth", REJECTED)
    assert response.headers["x-should-retry"] == "false"  # the same key is rejected again


def test_a_passing_failure_may_be_tried_again():
    class Down:
        async def achat(self, _prompt, **_):
            raise ConnectionError("connection reset by peer")

    response = asyncio.run(_api(Down()).openai_chat(_post(CHAT)))
    assert response.status_code == 500 and "x-should-retry" not in response.headers


@pytest.mark.parametrize("wait, retry", [(30, None), (7200, "false")])
def test_the_api_passes_on_how_long_the_provider_wants_to_wait(wait, retry):
    class Busy:
        async def achat(self, _prompt, **_):
            raise Exception(f"429 rate limit exceeded, retry after {wait} seconds")

    async def both():
        api = _api(Busy())
        return await asyncio.gather(*(api.openai_chat(_post(CHAT, "k")) for _ in range(2)))

    for response in asyncio.run(both()):  # the second one waits for the first
        assert (response.headers["retry-after"], response.headers.get("x-should-retry")) == (str(wait), retry)


def test_a_request_that_waits_for_the_same_key_gets_the_error(provider):
    api = _api(_agent())

    async def both():
        return await asyncio.gather(*(api.openai_chat(_post(CHAT, "k")) for _ in range(2)))

    first, second = asyncio.run(both())
    assert first.status_code == second.status_code == 500 and first.body == second.body


@pytest.mark.parametrize("tool_ran, turns", [(False, 2), (True, 1)])
def test_a_repeated_key_runs_again_only_if_no_tool_ran(provider, tool_ran, turns):
    calls = []
    provider.answers = [TOOL_CALL] * turns if tool_ran else []
    api, asked = _api(_agent(calls)), []
    dispatch = api._gw._dispatch_agent_turn
    api._gw._dispatch_agent_turn = lambda *a, **k: asked.append(1) or dispatch(*a, **k)

    async def twice():
        return [await api.openai_chat(_post(CHAT, "k")) for _ in range(2)]

    assert [r.status_code for r in asyncio.run(twice())] == [500, 500]
    assert (len(asked), calls) == (turns, ["book"] if tool_ran else [])


def test_an_mcp_call_is_marked_as_an_error(provider):
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "a", "arguments": {"message": "hi"}}}
    result = json.loads(asyncio.run(_api(_agent()).mcp_jsonrpc(_post(call))).body)["result"]
    assert (result["isError"], result["content"][0]["text"]) == (True, REJECTED)


def test_a_background_run_is_failed(provider):
    api = _api(_agent())

    async def run():
        await api.openai_responses(_post({"input": "hi", "background": True}))
        (entry,) = api._responses.values()
        await entry["task"]
        return entry

    entry = asyncio.run(run())
    assert (entry["status"], entry["error"]) == ("failed", REJECTED)


def _final_frame(agent, **config):
    async def run():
        gw, frames = WebSocketGateway(config=GatewayConfig(**config)), []
        gw._agents = {"a": agent}
        session = gw.create_session("a")

        async def deliver(_session, _client, frame, _scope=None):
            frames.append(frame)

        gw._deliver_session_frame = deliver
        await session.queue_message("hi")
        await gw._run_session_queue(session, agent, "c")
        return [f for f in frames if f.get("status") == "final"]

    (frame,) = asyncio.run(run())
    return frame


def test_a_timeout_of_the_turn_itself_is_an_error():
    class Slow:
        async def achat(self, _prompt, **_):
            raise asyncio.TimeoutError("the provider did not answer")

    assert _final_frame(Slow(), per_turn_timeout=30)["outcome"]["status"] == "error"


def test_the_websocket_client_gets_an_error(provider):
    frame = _final_frame(_agent())
    assert (frame["outcome"]["status"], frame["outcome"]["error"]["code"]) == ("error", "auth")
    assert frame["content"] == f"Error: {REJECTED}"  # not the text of the provider


def test_the_error_text_fits_the_cause():
    limit, passing = BudgetExceededError("a", 2.0, 1.0), ConnectionError("connection reset by peer")
    assert _turn_error_payload(limit)["message"] == "The agent has reached its budget."
    assert _turn_error_payload(passing)["retryable"] is True
    passing._turn_used_tools = True
    failure = _turn_error_payload(passing)
    assert (failure["retryable"], "retry" in failure["message"]) == (False, False)
