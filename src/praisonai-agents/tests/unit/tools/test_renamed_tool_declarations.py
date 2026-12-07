"""A tool renamed with ``@tool(name=...)`` keeps its declared safety settings.

``FunctionTool`` copies the Python function name into ``__name__``, so lookups
that read ``__name__`` first never matched the advertised name. The tool still
ran, but ``restart_safe=False`` and the per-tool ``retry_policy`` were ignored,
so an effectful tool was retried.
"""
from praisonaiagents import Agent, tool
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.tools.retry import RetryPolicy

ATTEMPTS = 3
FAST = ToolConfig(retry_policy=RetryPolicy(max_attempts=ATTEMPTS, initial_delay_ms=0))


def test_renamed_restart_unsafe_tool_runs_once():
    calls = []

    @tool(name="charge_card", restart_safe=False)
    def _charge_impl(amount: int) -> str:
        """Charge a card."""
        calls.append(amount)
        raise ConnectionError("transient blip")

    agent = Agent(instructions="x", tools=[_charge_impl], tool_config=FAST)
    assert agent._tool_declares_not_idempotent("charge_card") is True
    try:
        agent.execute_tool("charge_card", {"amount": 100})
    except Exception:
        pass
    assert len(calls) == 1


def test_renamed_tool_idempotent_flag_is_found():
    @tool(name="lookup")
    def _lookup_impl(q: str) -> str:
        """Look something up."""
        return q

    _lookup_impl.idempotent = True
    agent = Agent(instructions="x", tools=[_lookup_impl])
    assert agent._is_tool_idempotent("lookup") is True


def test_renamed_tool_retry_policy_wins():
    policy = RetryPolicy(max_attempts=1, initial_delay_ms=0)

    @tool(name="fetch", retry_policy=policy)
    def _fetch_impl(u: str) -> str:
        """Fetch a URL."""
        return u

    agent = Agent(instructions="x", tools=[_fetch_impl], tool_config=FAST)
    assert agent._effective_tool_retry_policy("fetch") is policy


def test_turn_tool_declarations_take_precedence():
    inherited_policy = RetryPolicy(max_attempts=2, initial_delay_ms=0)
    turn_policy = RetryPolicy(max_attempts=1, initial_delay_ms=0)

    @tool(name="lookup", restart_safe=True, retry_policy=inherited_policy)
    def inherited(q: str) -> str:
        """Look up a shared entry."""
        return q

    @tool(name="lookup", restart_safe=False, retry_policy=turn_policy)
    def for_turn(q: str) -> str:
        """Look up a turn-specific entry."""
        return q

    agent = Agent(instructions="x", tools=[inherited])
    scope = agent._enter_turn_tool_scope([for_turn])
    try:
        assert agent._find_declared_tool("lookup") is for_turn
        assert agent._tool_declares_not_idempotent("lookup") is True
        assert agent._is_tool_idempotent("lookup") is False
        assert agent._effective_tool_retry_policy("lookup") is turn_policy
    finally:
        agent._exit_turn_tool_scope(scope)

    assert agent._effective_tool_retry_policy("lookup") is inherited_policy
