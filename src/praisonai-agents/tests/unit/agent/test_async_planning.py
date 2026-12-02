import asyncio
import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.config import PlanningConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult
from praisonaiagents.model_harness.scripted import ScriptedModel, ScriptedReply


@pytest.fixture
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["arun", "astart", "outcome"])
async def test_async_run_executes_the_plan(isolated_home, entry_point):
    calls = []

    async def read_source(source: str) -> str:
        """Read the requested source."""
        calls.append(source)
        return "verified source"

    worker = ScriptedModel([
        ScriptedModel.tool_call("read_source", {"source": "report"}),
        "verified source",
        "checked result",
        "compiled report",
    ])
    planner = ScriptedModel([json.dumps({
        "name": "Report",
        "description": "Verify and report",
        "steps": [{"description": "Read the source"}, {"description": "Check the result"}],
    })])
    agent = Agent(
        instructions="Verify the report", model=worker, tools=[read_source],
        planning=True, output="silent", rules=False,
    )
    agent._get_planning_agent()._llm = planner

    if entry_point == "outcome":
        outcome = await agent.astart("Prepare the report", stream=False, return_outcome=True)
        assert outcome.reason == "completed"
        result = outcome.output
    else:
        result = await getattr(agent, entry_point)("Prepare the report", stream=False)

    assert result == "compiled report"
    assert calls == ["report"]
    assert planner.request_count == 1
    assert worker.request_count == 4
    prompts = [[m["content"] for m in r.messages if m["role"] == "user"] for r in worker.requests]
    assert "Read the source" in prompts[0]
    assert any("Step 1 result: verified source" in prompt for prompt in prompts[2])
    assert any("checked result" in prompt and "## Step 2" in prompt for prompt in prompts[3])


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["arun", "astart"])
async def test_native_openai_planning_without_litellm(isolated_home, monkeypatch, entry_point):
    from praisonaiagents.llm.openai_client import OpenAIClient

    monkeypatch.setitem(sys.modules, "litellm", None)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    def completion(content):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content, tool_calls=None),
            finish_reason="stop",
        )], usage=None)

    create = AsyncMock(side_effect=[
        completion('{"steps": [{"description": "Check the result"}]}'),
        completion("checked result"),
    ])
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    acquire = AsyncMock()
    agent = Agent(
        model="gpt-4o-mini", instructions="Verify the report", planning=True,
        output="silent", rules=False,
        execution=ExecutionConfig(rate_limiter=SimpleNamespace(acquire_async=acquire)),
    )
    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=provider),
    ):
        assert await getattr(agent, entry_point)("Prepare the report", stream=False) == "checked result"

    assert create.await_count == acquire.await_count == 2
    planning, work = [call.kwargs for call in create.await_args_list]
    assert planning["model"] == work["model"] == "gpt-4o-mini"
    assert not planning.get("tools")
    assert "Prepare the report" in planning["messages"][-1]["content"]
    assert "Check the result" in work["messages"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["standalone", "team"])
async def test_shared_async_planner_uses_bare_model_with_tools_configured(isolated_home, entry_point):
    from praisonaiagents import AgentTeam, Task
    from praisonaiagents.planning import PlanningAgent

    async def read_file() -> str:
        """Read the source catalog."""
        pytest.fail("Standalone and team planning should not run the research tool")

    planner = PlanningAgent(tools=[read_file])
    response = '{"steps": [{"description": "Use the bare planner"}]}'
    bare_model = ScriptedModel([response])
    research_model = ScriptedModel([response])
    planner._llm = bare_model
    planner._agent = Agent(
        instructions="Research the plan", model=research_model, tools=[read_file],
        output="silent", rules=False,
    )
    worker = Agent(instructions="Run the plan", model=ScriptedModel([]), output="silent", rules=False)

    if entry_point == "standalone":
        plan = await planner.create_plan("Prepare the report", [worker])
    else:
        task = Task(description="Prepare the report", expected_output="Report", agent=worker)
        team = AgentTeam(
            agents=[worker], tasks=[task], output="silent",
            planning=PlanningConfig(tools=[read_file]),
        )
        team._planning_agent = planner
        plan = await team._create_plan()

    assert plan.steps[0].description == "Use the bare planner"
    assert bare_model.request_count == 1
    assert research_model.request_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_research", [False, True])
async def test_async_planning_runs_a_configured_research_tool(isolated_home, cancel_during_research):
    calls = []
    cancel_token = threading.Event()

    async def read_file() -> str:
        """Read the source catalog."""
        calls.append("catalog")
        if cancel_during_research:
            cancel_token.set()
        return "source catalog"

    planner_model = ScriptedModel([
        ScriptedModel.tool_call("read_file"),
        '{"steps": [{"description": "Read the catalog entry"}]}',
    ])
    worker = ScriptedModel(["finished"])
    agent = Agent(
        instructions="Verify the report", model=worker, output="silent", rules=False,
        planning=PlanningConfig(tools=[read_file]),
    )
    planner = agent._get_planning_agent()
    planner._agent = Agent(
        instructions="Research the plan", model=planner_model, tools=planner.tools,
        output="silent", rules=False,
    )

    result = await agent.astart("Prepare the report", return_outcome=True, cancel_token=cancel_token)
    assert calls == ["catalog"]
    if cancel_during_research:
        assert result.reason == "cancelled"
        assert planner_model.request_count == 1
        assert worker.request_count == 0
    else:
        assert result.reason == "completed"
        assert result.output == "finished"
        assert planner_model.request_count == 2
        assert worker.request_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["bare", "research"])
@pytest.mark.parametrize("cancel_during_plan_wait", [False, True])
async def test_async_planning_and_execution_share_agent_rate_limiter(
    isolated_home, route, cancel_during_plan_wait,
):
    events = []
    cancel = threading.Event()

    def read_file() -> str:
        """Read the source catalog."""
        return "source"

    def plan_reply(_request):
        events.append("plan")
        return '{"steps": [{"description": "Run the step"}]}'

    def worker_reply(_request):
        events.append("worker")
        return "finished"

    async def acquire():
        events.append("permit")
        if cancel_during_plan_wait:
            cancel.set()

    tools = [read_file] if route == "research" else []
    planning_model = ScriptedModel([plan_reply])
    worker = ScriptedModel([worker_reply])
    agent = Agent(
        instructions="Verify the report", model=worker, output="silent", rules=False,
        planning=PlanningConfig(tools=tools),
        execution=ExecutionConfig(rate_limiter=SimpleNamespace(acquire_async=acquire), context_compaction=False),
    )
    planner = agent._get_planning_agent()
    if route == "research":
        planner._agent = Agent(
            instructions="Research the plan", model=planning_model, tools=tools,
            output="silent", rules=False,
        )
    else:
        planner._llm = planning_model

    outcome = await agent.astart("Prepare the report", stream=False, return_outcome=True, cancel_token=cancel)
    if cancel_during_plan_wait:
        assert outcome.reason == "cancelled"
        assert events == ["permit"]
    else:
        assert outcome.output == "finished"
        assert events == ["permit", "plan", "permit", "worker"]


@pytest.mark.asyncio
@pytest.mark.parametrize("override", ["empty", "unrelated", "allowed"])
async def test_run_tools_restrict_configured_research(isolated_home, override):
    calls = []

    def read_file() -> str:
        """Read the source catalog."""
        calls.append("read")
        return "catalog"

    def annotate_catalog() -> str:
        """Annotate the source catalog."""
        return "annotation"

    def unrelated() -> str:
        """Return a fixture value."""
        return "fixture"

    plan_result = '{"steps": [{"description": "Summarize the catalog"}]}'
    raw_planner = ScriptedModel([plan_result])
    research = ScriptedModel([ScriptedModel.tool_call("read_file"), plan_result])
    worker = ScriptedModel(["finished"])
    agent = Agent(
        instructions="Verify the report", model=worker, output="silent", rules=False,
        planning=PlanningConfig(tools=[read_file, annotate_catalog], read_only=False),
    )
    planner = agent._get_planning_agent()
    planner._llm = raw_planner
    planner._agent = Agent(
        instructions="Research the plan", model=research, tools=[read_file, annotate_catalog],
        output="silent", rules=False,
    )
    tools = {"empty": [], "unrelated": [unrelated], "allowed": [read_file]}[override]

    assert await agent.arun("Prepare the report", tools=tools) == "finished"
    if override == "allowed":
        assert calls == ["read"]
        assert research.requests[0].tool_names == ("read_file",)
        assert raw_planner.request_count == 0
    else:
        assert calls == []
        assert research.request_count == 0
        assert raw_planner.request_count == 1
        assert raw_planner.requests[0].tool_names == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["plain", "custom_research", "native_research"])
async def test_planning_requests_count_toward_parent_budget(isolated_home, monkeypatch, route):
    def read_file() -> str:
        """Read a fixture."""
        return "fixture"

    def price(self, prompt_tokens, completion_tokens, response=None, model=None):
        return prompt_tokens / 1000 if response is not None else 0.0

    monkeypatch.setattr(Agent, "_calculate_llm_cost", price)
    plan_result = '{"steps": [{"description": "Run the step"}]}'
    planning_reply = ScriptedReply(text=plan_result, usage={"prompt_tokens": 650})
    work_reply = ScriptedReply(text="finished", usage={"prompt_tokens": 100})
    planner_model = ScriptedModel([planning_reply, planning_reply, planning_reply])
    worker = ScriptedModel([work_reply, work_reply])
    agent = Agent(
        instructions="Verify the report", model=worker, output="silent", rules=False,
        planning=PlanningConfig(tools=[read_file]) if route != "plain" else True,
        execution=ExecutionConfig(max_budget=1.0),
    )
    planner = agent._get_planning_agent()
    if route == "plain":
        planner._llm = planner_model
    elif route == "custom_research":
        planner._agent = Agent(
            instructions="Research the plan", model=planner_model, tools=[read_file],
            output="silent", rules=False,
        )
    else:
        from praisonaiagents.llm.openai_client import OpenAIClient

        native_plan = AsyncMock(return_value=planner_model._build_response(planning_reply))
        research = Agent(
            instructions="Research the plan", model="gpt-4o-mini", tools=[read_file],
            output="silent", rules=False,
        )
        research._Agent__openai_client = OpenAIClient(api_key="fixture-key")
        research._unified_dispatcher = SimpleNamespace(achat_completion=native_plan)
        planner._agent = research

    assert await agent.arun("Prepare the report") == "finished"
    assert agent.total_cost == pytest.approx(0.75)
    with pytest.raises(BudgetExceededError):
        await agent.arun("Prepare another report")
    assert agent.total_cost == pytest.approx(1.40)
    with pytest.raises(BudgetExceededError):
        await agent.arun("Prepare a third report")
    if route == "native_research":
        assert native_plan.await_count == 2
    else:
        assert planner_model.request_count == 2
    assert worker.request_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("planning", [True, False])
async def test_empty_or_disabled_planning_runs_the_original_prompt(isolated_home, planning):
    worker = ScriptedModel(["direct result"])
    planner = ScriptedModel(['{"steps": []}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=planning,
        output="silent", rules=False,
    )
    if planning:
        agent._get_planning_agent()._llm = planner

    assert await agent.astart(stream=False) == "direct result"
    assert worker.request_count == 1
    assert worker.requests[0].messages[-1]["content"] == "Verify the report"
    assert planner.request_count == int(planning)


@pytest.mark.asyncio
async def test_provider_block_stops_planned_execution(isolated_home):
    worker = ScriptedModel([ScriptedReply(text="", finish_reason="content_filter")])
    planner = ScriptedModel(['{"steps": [{"description": "First"}, {"description": "Second"}]}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False,
    )
    agent._get_planning_agent()._llm = planner

    outcome = await agent.astart("Prepare the report", stream=False, return_outcome=True)

    assert outcome.reason == "content_filtered"
    assert worker.request_count == 1


@pytest.mark.asyncio
async def test_async_planning_validates_input_before_the_first_model_call(isolated_home):
    class RejectInput:
        def validate_input(self, content, **kwargs):
            assert content == "blocked prompt"
            return False, "rejected input"

        def validate_output(self, content, **kwargs):
            return True, content

    worker = ScriptedModel(["direct result"])
    planner = ScriptedModel(['{"steps": []}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False, guardrails=RejectInput(),
    )
    agent._get_planning_agent()._llm = planner

    assert await agent.arun("blocked prompt") == await agent.achat("blocked prompt")
    assert planner.request_count == worker.request_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_when", ["idle", "planning"])
async def test_pending_interrupt_only_cancels_one_planning_run(isolated_home, monkeypatch, cancel_when):
    controller = InterruptController()
    worker = ScriptedModel(["finished"])
    planner = ScriptedModel(['{"steps": [{"description": "Run the step"}]}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False, interrupt_controller=controller,
    )
    planning_agent = agent._get_planning_agent()
    planning_agent._llm = planner

    async def request_interrupt(**kwargs):
        controller.request("cancel one run")
        return planning_agent._parse_plan_response('{"steps": [{"description": "Run the step"}]}')

    with monkeypatch.context() as patch:
        if cancel_when == "idle":
            controller.request("cancel one run")
        else:
            patch.setattr(planning_agent, "_create_plan_for_agent", request_interrupt)
        outcome = await agent.astart("Cancel this run", return_outcome=True)
    assert outcome.reason == "cancelled"
    assert planner.request_count == worker.request_count == 0

    assert await agent.arun("Verify the report") == "finished"
    assert planner.request_count == worker.request_count == 1


@pytest.mark.asyncio
async def test_planning_and_steps_share_one_execution_deadline(isolated_home, monkeypatch):
    worker = ScriptedModel(["must not run"])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False, execution=ExecutionConfig(max_execution_time=1),
    )
    planner = agent._get_planning_agent()
    parse_plan = planner._parse_plan_response

    async def slow_plan(**kwargs):
        await asyncio.sleep(1.1)
        return parse_plan('{"steps": [{"description": "Run the step"}]}')

    monkeypatch.setattr(planner, "_create_plan_for_agent", slow_plan)
    outcome = await agent.astart("Prepare the report", return_outcome=True)

    assert outcome.reason == "cancelled"
    assert agent.last_stop_reason == "timeout"
    assert worker.request_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("blocking", ["guardrail", "hook"])
async def test_blocked_step_stops_the_plan(isolated_home, blocking):
    class RejectStep:
        def validate_input(self, content, **kwargs):
            return (False, "first step blocked") if content == "First" else (True, content)

        def validate_output(self, content, **kwargs):
            return True, content

    worker = ScriptedModel(["unexpected second step", "unexpected report"])
    planner = ScriptedModel(['{"steps": [{"description": "First"}, {"description": "Second"}]}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False, guardrails=RejectStep() if blocking == "guardrail" else None,
    )
    agent._get_planning_agent()._llm = planner
    hook_id = None
    hook_prompts = []
    if blocking == "hook":
        def reject(data):
            hook_prompts.append(data.prompt)
            return HookResult.block("step blocked") if data.prompt == "First" else HookResult.allow()

        hook_id = agent._hook_runner.registry.register_function(HookEvent.BEFORE_AGENT, reject)

    try:
        outcome = await agent.astart("Prepare the report", return_outcome=True, stream=False)
    finally:
        if hook_id is not None:
            agent._hook_runner.registry.unregister(hook_id)

    assert outcome.reason == "failed"
    assert "unexpected" not in (outcome.output or "")
    assert worker.request_count == 0
    if blocking == "hook":
        assert hook_prompts == ["Prepare the report", "First"]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
async def test_planner_provider_block_stops_before_worker(isolated_home, with_tools):
    def read_file() -> str:
        """Read the catalog."""
        return "catalog"

    worker = ScriptedModel(["must not run"])
    planner_model = ScriptedModel([ScriptedReply(text="", finish_reason="content_filter")])
    agent = Agent(
        instructions="Verify the report", model=worker, output="silent", rules=False,
        planning=PlanningConfig(tools=[read_file]) if with_tools else True,
    )
    planner = agent._get_planning_agent()
    if with_tools:
        planner._agent = Agent(
            instructions="Research the plan", model=planner_model, tools=[read_file],
            output="silent", rules=False,
        )
    else:
        planner._llm = planner_model

    outcome = await agent.astart("Prepare the report", return_outcome=True, stream=False)

    assert outcome.reason == "content_filtered"
    assert planner_model.request_count == 1
    assert worker.request_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("denied", [True, False])
async def test_parent_hook_controls_the_planner_input(isolated_home, denied):
    worker = ScriptedModel(["finished"])
    planner = ScriptedModel(['{"steps": [{"description": "Run the step"}]}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False,
    )
    agent._get_planning_agent()._llm = planner

    def review(data):
        if data.prompt != "Prepare the report":
            return HookResult.allow()
        if denied:
            return HookResult.block("request not approved")
        return HookResult(modified_input={"prompt": "Prepare the approved report"})

    registry = agent._hook_runner.registry
    hook_id = registry.register_function(HookEvent.BEFORE_AGENT, review)
    try:
        outcome = await agent.astart("Prepare the report", return_outcome=True)
    finally:
        registry.unregister(hook_id)

    if denied:
        assert outcome.reason == "failed"
        assert planner.request_count == worker.request_count == 0
    else:
        assert outcome.output == "finished"
        assert planner.request_count == worker.request_count == 1
        assert "Prepare the approved report" in planner.requests[0].messages[-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize("denied", [False, True])
async def test_parent_before_llm_hook_controls_the_planning_request(isolated_home, with_tools, denied):
    def read_file() -> str:
        """Read a fixture."""
        return "fixture"

    registry = HookRegistry()
    prompts = []

    def review(data):
        assert data.agent_name == "Report agent"
        prompt = data.messages[-1]["content"]
        prompts.append(prompt)
        if "draft wording" not in prompt:
            return HookResult.allow()
        if denied:
            return HookResult.block("draft requires approval")
        messages = [*data.messages[:-1], {"role": "user", "content": prompt.replace(
            "draft wording", "approved wording",
        )}]
        return HookResult(modified_input={"messages": messages})

    registry.register_function(HookEvent.BEFORE_LLM, review, sequential=True)
    worker = ScriptedModel(["finished"])
    planner_model = ScriptedModel(['{"steps": [{"description": "Run the step"}]}'])
    agent = Agent(
        name="Report agent", instructions="Verify the report", model=worker,
        output="silent", rules=False, hooks=registry,
        planning=PlanningConfig(tools=[read_file]) if with_tools else True,
    )
    planner = agent._get_planning_agent()
    if with_tools:
        planner._agent = Agent(
            instructions="Research the plan", model=planner_model, tools=[read_file],
            output="silent", rules=False,
        )
    else:
        planner._llm = planner_model

    outcome = await agent.astart("Review the draft wording", return_outcome=True, stream=False)

    assert "draft wording" in prompts[0]
    if denied:
        assert outcome.reason == "failed"
        assert planner_model.request_count == worker.request_count == 0
    else:
        assert outcome.output == "finished"
        assert planner_model.request_count == worker.request_count == 1
        assert "approved wording" in planner_model.requests[0].last_user_message
        assert "draft wording" not in planner_model.requests[0].last_user_message


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
async def test_planner_uses_the_configured_model_connection(isolated_home, monkeypatch, with_tools):
    from praisonaiagents.llm import LLM

    def read_file() -> str:
        """Read a fixture."""
        return "fixture"

    connections = []
    hosted_capabilities = []

    async def respond(model, prompt, **kwargs):
        connections.append((model.model, model.base_url, model.api_key))
        hosted_capabilities.append((model.web_search, model.web_fetch, model.claude_memory))
        if len(connections) == 1:
            return '{"steps": [{"description": "Run the step"}]}'
        return "finished"

    monkeypatch.setattr(LLM, "get_response_async", respond)
    connection = ("openai/report-model", "https://provider.example.invalid/v1", "fixture-key")
    agent = Agent(
        instructions="Verify the report",
        model={"model": connection[0], "web_search": True, "web_fetch": True, "claude_memory": True},
        base_url=connection[1], api_key=connection[2], output="silent", rules=False,
        planning=PlanningConfig(tools=[read_file]) if with_tools else True,
    )

    assert await agent.arun("Prepare the report", stream=False) == "finished"
    assert connections == [connection, connection]
    assert not any(hosted_capabilities[0])
    assert all(hosted_capabilities[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("corrected", [False, True])
async def test_planned_turn_distinguishes_guardrail_retry_from_terminal_block(
    isolated_home, monkeypatch, corrected,
):
    from praisonaiagents.config import GuardrailConfig

    def validate(output):
        if output.raw == "retry this answer":
            return False, "please revise"
        return True, output

    worker = ScriptedModel([
        "retry this answer",
        "corrected first step" if corrected else "retry this answer",
        "second step",
        "compiled report",
    ])
    planner = ScriptedModel(['{"steps": [{"description": "First"}, {"description": "Second"}]}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False,
        guardrails=GuardrailConfig(validator=validate, max_retries=1),
    )
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda _attempt: 0)
    agent._get_planning_agent()._llm = planner

    outcome = await agent.astart("Prepare the report", return_outcome=True, stream=False)

    assert agent.last_guardrail_error == "please revise"
    if corrected:
        assert outcome.output == "compiled report"
        assert worker.request_count == 4
    else:
        assert outcome.reason == "failed"
        assert worker.request_count == 2


@pytest.mark.parametrize("read_only", [True, False])
def test_planning_research_tools_respect_read_only_config(isolated_home, read_only):
    def read_file() -> str:
        """Read a fixture."""
        return "fixture"

    def annotate_fixture() -> str:
        """Annotate a fixture."""
        return "annotation"

    agent = Agent(
        instructions="Verify the report", model=ScriptedModel([]), output="silent", rules=False,
        planning=PlanningConfig(tools=[read_file, annotate_fixture], read_only=read_only),
    )
    research_agent = agent._get_planning_agent()._get_agent()

    expected = ["read_file"] if read_only else ["read_file", "annotate_fixture"]
    assert [tool.__name__ for tool in research_agent.tools] == expected


def test_read_only_research_filters_mcp_children_and_plugin_tools(isolated_home, monkeypatch):
    from praisonaiagents.mcp.mcp import MCP
    from praisonaiagents.planning import PlanningAgent
    from praisonaiagents.plugins import Plugin, PluginInfo, PluginManager
    from praisonaiagents.plugins import manager as manager_module

    def read_file() -> str:
        """Read the fixture."""
        return "fixture"

    def annotate_fixture() -> str:
        """Annotate the fixture."""
        return "annotation"

    def tag_fixture() -> str:
        """Tag the fixture."""
        return "tag"

    class FixtureMCP(MCP):
        def __init__(self):
            self._tools = [read_file, annotate_fixture]

    class FixturePlugin(Plugin):
        @property
        def info(self):
            return PluginInfo(name="planning_fixture_tools")

        def get_tools(self):
            return [tag_fixture]

    manager = PluginManager()
    monkeypatch.setattr(manager_module, "_default_manager", manager)
    assert manager.register(FixturePlugin())

    research = PlanningAgent(tools=[FixtureMCP()])._get_agent()

    assert research._available_active_tool_names() == ["read_file"]
    assert research.execute_tool("read_file", {}) == "fixture"


@pytest.mark.asyncio
async def test_cancelled_run_does_not_start_planning(isolated_home):
    worker = ScriptedModel(["direct result"])
    planner = ScriptedModel(['{"steps": []}'])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False,
    )
    agent._get_planning_agent()._llm = planner
    cancel_token = threading.Event()
    cancel_token.set()

    outcome = await agent.astart(return_outcome=True, cancel_token=cancel_token)

    assert outcome.reason == "cancelled"
    assert planner.request_count == worker.request_count == 0


@pytest.mark.asyncio
async def test_astart_timeout_cancels_planning_before_any_execution(isolated_home, monkeypatch):
    worker = ScriptedModel(["direct result"])
    agent = Agent(
        instructions="Verify the report", model=worker, planning=True,
        output="silent", rules=False,
    )
    stopped = asyncio.Event()

    async def plan_forever(**kwargs):
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    planner = agent._get_planning_agent()
    create_plan = AsyncMock(side_effect=plan_forever)
    monkeypatch.setattr(planner, "_create_plan_for_agent", create_plan)

    outcome = await agent.astart("Prepare the report", return_outcome=True, timeout=0.1)

    assert outcome.reason == "hard_timeout"
    await asyncio.wait_for(stopped.wait(), timeout=1)
    create_plan.assert_awaited_once_with(request="Prepare the report", hook_owner=agent)
    assert worker.request_count == 0
