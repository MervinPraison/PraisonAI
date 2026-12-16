"""#7655: session state helpers keep live agents, RateLimiter is loop-agnostic
and enforces tokens_per_minute, and nested/Enum Pydantic tool params keep
their schema with validation errors returned to the model."""

import asyncio
import enum

import pytest
from pydantic import BaseModel, Field

from praisonaiagents import Agent, ExecutionConfig, Session
from praisonaiagents.llm import RateLimiter
from praisonaiagents.tools.schema import annotation_to_json_schema


# --- 1. Session state helpers -------------------------------------------------

@pytest.fixture
def clean(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.chdir(tmp_path)
    from praisonaiagents.session import store as store_mod
    monkeypatch.setattr(store_mod, "_default_store", None, raising=False)
    return tmp_path


def test_state_helpers_do_not_detach_live_agent(clean):
    s = Session(session_id="chat-42", user_id="u1")
    agent = s.Agent(name="Assistant", instructions="x", memory=False)

    def turn(n):
        agent.chat_history.append({"role": "user", "content": f"q{n}"})
        agent.chat_history.append({"role": "assistant", "content": f"a{n}"})

    turn(1)
    s.save_state({"step": 1})
    turn(2)
    s.increment_state("step")
    assert s.get_state("step") == 2
    turn(3)
    s.set_state("step", 3)

    s2 = Session(session_id="chat-42", user_id="u1")
    a2 = s2.Agent(name="Assistant", instructions="x", memory=False)
    assert s2.restore_state() == {"step": 3}
    assert [m["content"] for m in a2.chat_history] == ["q1", "a1", "q2", "a2", "q3", "a3"]


# --- 2. RateLimiter -------------------------------------------------------------

class _Clock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def install(self, lim):
        lim._get_time = lambda: self.now
        lim._sleep = self._sleep

        async def _async_sleep(s):
            self._sleep(s)
            await asyncio.sleep(0)

        lim._async_sleep = _async_sleep
        lim.reset()

    def _sleep(self, s):
        self.slept.append(s)
        self.now += s


def test_shared_limiter_works_across_event_loops():
    lim = RateLimiter(requests_per_minute=60, burst=1)
    _Clock().install(lim)

    async def fan_out():
        return await asyncio.gather(*[lim.acquire_async() for _ in range(3)],
                                    return_exceptions=True)

    for _ in range(3):
        assert asyncio.run(fan_out()) == [None, None, None]


def test_tokens_per_minute_delays_after_recorded_usage():
    lim = RateLimiter(tokens_per_minute=60)
    clock = _Clock()
    clock.install(lim)
    lim.acquire()
    assert clock.slept == []  # within quota
    lim.record_tokens(121)  # bucket starts at 1 token, 1 token/s refill
    lim.acquire()
    assert sum(clock.slept) == pytest.approx(120.0)
    asyncio.run(lim.acquire_async())  # quota repaid, no further wait
    assert sum(clock.slept) == pytest.approx(120.0)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_token_acquire_larger_than_burst_waits_for_full_amount(asynchronous):
    class BoundedClock(_Clock):
        def _sleep(self, seconds):
            assert len(self.slept) < 3, "The same request never reached bucket capacity"
            super()._sleep(seconds)

    limiter = RateLimiter(tokens_per_minute=60, burst=2)
    clock = BoundedClock()
    clock.install(limiter)
    if asynchronous:
        asyncio.run(limiter.acquire_tokens_async(5))
    else:
        limiter.acquire_tokens(5)

    assert clock.now == pytest.approx(3.0)
    assert limiter.available_api_tokens == pytest.approx(0.0)


def test_agent_usage_is_debited_from_token_limiter(clean):
    lim = RateLimiter(tokens_per_minute=60)
    agent = Agent(name="a", instructions="x",
                  execution=ExecutionConfig(rate_limiter=lim))
    agent._record_llm_usage(100, 50, 0.0)
    assert lim.available_api_tokens < 0


# --- 3. Pydantic tool parameters -------------------------------------------------

class Priority(enum.Enum):
    LOW = "low"
    HIGH = "high"


class Address(BaseModel):
    street: str
    city: str


class Ticket(BaseModel):
    title: str
    priority: Priority


class Order(BaseModel):
    item: str
    ship_to: Address


class Tree(BaseModel):
    name: str
    children: list["Tree"] = []


def test_nested_and_enum_models_keep_full_schema():
    order = annotation_to_json_schema(Order)
    ship_to = order["properties"]["ship_to"]
    assert set(ship_to["properties"]) == {"street", "city"}
    assert ship_to["required"] == ["street", "city"]
    assert "$defs" not in order and "$ref" not in str(order)

    priority = annotation_to_json_schema(Ticket)["properties"]["priority"]
    assert priority["enum"] == ["low", "high"]

    tree = annotation_to_json_schema(Tree)  # recursive: stops at a plain object
    assert "name" in tree["properties"]
    assert tree["properties"]["children"]["items"] == {"type": "object"}


def test_schema_inlining_preserves_aliased_fields_and_literal_values():
    literal = {"$defs": {"value": 1}}

    class Request(BaseModel):
        address: Address = Field(alias="$defs")
        metadata: dict = Field(default=literal, examples=[literal])

    schema = annotation_to_json_schema(Request)

    assert "$defs" not in schema
    assert schema["required"] == ["$defs"]
    assert set(schema["properties"]["$defs"]["properties"]) == {"street", "city"}
    assert schema["properties"]["metadata"]["default"] == literal
    assert schema["properties"]["metadata"]["examples"] == [literal]


def test_invalid_model_argument_is_returned_as_tool_error(clean):
    got = {}

    def create(order: Order) -> str:
        """Create an order."""
        got["order"] = order
        return order.ship_to.city

    agent = Agent(name="a", instructions="x", tools=[create])
    bad = agent.execute_tool("create", {"order": {"item": "x", "address": {"street": "s", "city": "c"}}})
    assert isinstance(bad, dict) and "ship_to" in bad.get("error", "")
    assert "order" not in got

    ok = agent.execute_tool("create", {"order": {"item": "x", "ship_to": {"street": "s", "city": "c"}}})
    assert ok == "c" and isinstance(got["order"], Order)



@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("payload", [{"item": "x"}, '{"item":"x"}'])
async def test_invalid_optional_model_stops_before_tool_call(clean, asynchronous, payload):
    calls = []

    def create(order: Order | None = None) -> str:
        """Create an order."""
        calls.append(order)
        return "unexpected"

    agent = Agent(name="a", instructions="x", tools=[create])
    args = {"order": payload}
    if asynchronous:
        result = await agent.execute_tool_async("create", args)
    else:
        result = agent.execute_tool("create", args)
    assert not calls
    assert isinstance(result, dict) and "ship_to" in result.get("error", "")



def test_best_effort_coercion_returns_unconverted_model_input():
    from praisonaiagents.agent.tool_execution import _coerce_value

    invalid = {"item": "x"}
    assert _coerce_value(invalid, Order) is invalid


@pytest.mark.asyncio
async def test_invalid_model_arguments_do_not_open_async_tool_breaker(clean):
    calls = []

    async def create(order: Order) -> str:
        """Create an order."""
        calls.append(order)
        return order.ship_to.city

    agent = Agent(name="a", instructions="x", tools=[create])
    for i in range(5):
        invalid = await agent.execute_tool_async("create", {"order": {"item": str(i)}})
        assert "ship_to" in invalid["error"]
    assert not calls

    valid = {"order": {"item": "x", "ship_to": {"street": "s", "city": "c"}}}
    result = await agent.execute_tool_async("create", valid)
    assert result.splitlines()[0] == "c"
    assert len(calls) == 1
