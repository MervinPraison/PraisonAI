#!/usr/bin/env python3
"""
Pytest-compatible tests for the spawn-announce pattern in AgentTeam.

This module tests the non-blocking spawn-and-announce capabilities
that enable efficient parallel sub-agent workflows with push-based completion notifications.

Following AGENTS.md §9.4: Real agentic tests that actually call the LLM.
"""
import pytest
import time
from typing import List

from praisonaiagents.agent.agent import Agent
from praisonaiagents.agents import AgentTeam, SpawnedSubAgent, SubAgentCompletionEvent, SpawnAnnounceProtocol
from praisonaiagents.task.task import Task


class TestSpawnAnnounceProtocol:
    """Test spawn-announce protocol compliance."""

    def test_protocol_compliance(self):
        """Test that AgentTeam properly implements SpawnAnnounceProtocol."""
        seed = Agent(name="seed", instructions="seed agent", llm="gpt-4o-mini")
        team = AgentTeam(agents=[seed], name="protocol_test")
        
        # Check if AgentTeam implements the protocol
        assert isinstance(team, SpawnAnnounceProtocol), "AgentTeam must implement SpawnAnnounceProtocol"
        
        # Check if all required methods are implemented
        required_methods = ['spawn_sub_agent', 'announce_completion', 'get_spawned_agents', 'wait_for_completions']
        
        for method_name in required_methods:
            assert hasattr(team, method_name), f"AgentTeam missing method: {method_name}"
            assert callable(getattr(team, method_name)), f"Method {method_name} not callable"

    def test_spawn_announce_types(self):
        """Test that spawn-announce types are properly exported."""
        # These should be importable from praisonaiagents.agents
        assert SpawnedSubAgent is not None
        assert SubAgentCompletionEvent is not None
        assert SpawnAnnounceProtocol is not None


class TestSpawnAnnouncePattern:
    """Test actual spawn-announce functionality with real LLM execution."""

    @pytest.fixture
    def agent_team(self):
        """Create a test AgentTeam."""
        # A seed agent is required: AgentTeam rejects a team with neither an
        # agent nor a handler-only task, because something has to run in order
        # to spawn anything. The list under test is get_spawned_agents(), which
        # is still empty on a new team -- that is what these tests assert.
        seed = Agent(name="seed", instructions="seed agent", llm="gpt-4o-mini")
        return AgentTeam(
            agents=[seed],
            name="spawn_announce_test",
            # Not "parallel": that value was removed. Parallel fan-out is now
            # async_execution=True on individual Tasks. These tests exercise the
            # spawn/announce protocol, not the process strategy.
            process="sequential"
        )

    @pytest.fixture
    def test_agents(self):
        """Create test agents for spawning."""
        researcher = Agent(
            name="researcher", 
            instructions="You are a research assistant. Give a brief answer in 1-2 sentences.",
            llm="gpt-4o-mini"  # Use reliable model for testing
        )
        
        writer = Agent(
            name="writer",
            instructions="You are a content writer. Give a brief answer in 1-2 sentences.",
            llm="gpt-4o-mini"
        )
        
        analyzer = Agent(
            name="analyzer", 
            instructions="You are a data analyst. Give a brief answer in 1-2 sentences.",
            llm="gpt-4o-mini"
        )
        
        return [researcher, writer, analyzer]

    @pytest.fixture
    def test_tasks(self):
        """Create test tasks for the sub-agents."""
        research_task = Task(
            description="What is 2+2? Answer briefly.",
            name="simple_math_task"
        )
        
        writing_task = Task(
            description="Write one sentence about the color blue.",
            name="color_task"
        )
        
        analysis_task = Task(
            description="List one benefit of exercise in one sentence.",
            name="exercise_task"
        )
        
        return [research_task, writing_task, analysis_task]

    @pytest.mark.live
    def test_spawn_announce_pattern_real_llm(self, agent_team, test_agents, test_tasks):
        """
        REAL AGENTIC TEST: Test spawn-announce pattern with actual LLM execution.
        
        Per AGENTS.md §9.4: Agent must call LLM and produce actual text response.
        This is NOT a smoke test - agents actually run end-to-end.
        """
        print("\n🚀 Testing spawn-announce pattern with REAL LLM execution")
        
        # Track completion events
        completed_agents = []
        completion_results = []
        
        def completion_callback(event: SubAgentCompletionEvent):
            """Callback function for handling sub-agent completions."""
            print(f"📋 Completion callback: agent {event.agent_id}, success: {event.success}")
            if event.result:
                print(f"   Result: {str(event.result)[:100]}...")
                completion_results.append(str(event.result))
            completed_agents.append(event.agent_id)
        
        print("📝 Step 1: Spawning sub-agents (non-blocking)...")
        start_time = time.time()
        
        # Spawn sub-agents using the non-blocking pattern
        spawned_agents = []
        for agent, task in zip(test_agents, test_tasks):
            spawned = agent_team.spawn_sub_agent(agent, task, completion_callback)
            spawned_agents.append(spawned)
            print(f"   Spawned: {spawned.agent_id} with task: {task.description}")
        
        spawn_time = time.time() - start_time
        print(f"✅ Spawned {len(spawned_agents)} sub-agents in {spawn_time:.3f}s")
        
        # Verify non-blocking: spawning should be very fast
        assert spawn_time < 2.0, f"Spawning took {spawn_time:.3f}s - should be non-blocking"
        
        print("🔄 Step 2: Doing other work while agents execute...")
        # Demonstrate non-blocking behavior
        work_delay = 0.5  # Shorter delay for tests
        for i in range(3):
            print(f"   Other work step {i+1}/3")
            time.sleep(work_delay)
        
        print("📊 Step 3: Checking spawned agents status...")
        current_spawned = agent_team.get_spawned_agents()
        assert len(current_spawned) <= len(spawned_agents), "Spawned agents count inconsistent"
        
        print("⏳ Step 4: Waiting for completions...")
        # Wait for completions with reasonable timeout
        completions = agent_team.wait_for_completions(timeout=60.0)
        
        total_time = time.time() - start_time
        print(f"\n📈 Results after {total_time:.3f}s:")
        print(f"   Total completions: {len(completions)}")
        print(f"   Successful: {len([c for c in completions if c.success])}")
        print(f"   Failed: {len([c for c in completions if not c.success])}")
        print(f"   Callbacks triggered: {len(completed_agents)}")
        
        # CRITICAL: Verify real LLM execution occurred
        assert len(completion_results) > 0, "No completion results - LLM may not have been called"
        
        # Print actual LLM outputs to verify end-to-end execution
        print("\n🤖 REAL LLM OUTPUTS (proving end-to-end execution):")
        for i, result in enumerate(completion_results):
            print(f"   Agent {i+1}: {result}")
        
        # Verify the spawn-announce pattern worked
        assert len(completions) >= 1, f"Expected at least 1 completion, got {len(completions)}"
        assert len(completed_agents) >= 1, f"Expected at least 1 callback, got {len(completed_agents)}"
        
        # Verify actual text was generated (not just empty responses)
        text_results = [r for r in completion_results if r and len(r.strip()) > 5]
        assert len(text_results) >= 1, "No meaningful text results from LLM execution"
        
        print("\n✅ SUCCESS: Real agentic spawn-announce pattern working!")
        print("   - Non-blocking spawning ✓")
        print("   - Push-based completion notifications ✓") 
        print("   - Event-driven coordination ✓")
        print("   - REAL LLM execution with text output ✓")

    def test_async_await_completions_thread_safety(self, agent_team, test_agents, test_tasks):
        """Test that async await_for_completions handles thread safety correctly."""
        import asyncio
        
        async def async_test():
            # Track completion events
            completed_agents = []
            
            def completion_callback(event: SubAgentCompletionEvent):
                completed_agents.append(event.agent_id)
            
            # Spawn one agent
            spawned = agent_team.spawn_sub_agent(test_agents[0], test_tasks[0], completion_callback)
            
            # Test async wait (this should not hang due to thread safety bug)
            try:
                completions = await agent_team.await_for_completions(timeout=30.0)
                assert len(completions) >= 0, "Async wait should not fail silently"
                return True
            except Exception as e:
                print(f"Async wait failed: {e}")
                return False
        
        # Run async test
        result = asyncio.run(async_test())
        assert result, "Async await_for_completions failed - thread safety bug may be present"

    def test_empty_team_spawning(self, agent_team):
        """Test edge case: spawning with no agents initially."""
        initial_spawned = agent_team.get_spawned_agents()
        assert len(initial_spawned) == 0, "New team should have no spawned agents"
        
        # Test waiting with no spawned agents
        completions = agent_team.wait_for_completions(timeout=1.0)
        assert completions == [], "Wait with no spawned agents should return empty list"


if __name__ == "__main__":
    # Allow running as script for development
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("task, prompt", [
    (Task(description="find the price"), "find the price"),
    ("find the price", "find the price"),
])
def test_both_spawn_methods_send_the_same_prompt_and_event(monkeypatch, task, prompt):
    import asyncio

    prompts = []
    agent = Agent(name="f", instructions="x", llm="gpt-4o-mini", api_key="sk-test", output="silent")

    def start(text, **kwargs):
        prompts.append(text)
        return "ok"

    async def astart(text, **kwargs):
        return start(text)

    monkeypatch.setattr(agent, "start", start)
    monkeypatch.setattr(agent, "astart", astart)
    team = AgentTeam(agents=[], output="silent")

    first = team.spawn_sub_agent(agent, task, metadata={"k": 1})
    assert team.wait_for_completions(timeout=5)

    async def spawn():
        spawned = await team.aspawn_sub_agent(agent, task, metadata={"k": 1})
        assert await team.await_for_completions(timeout=5)
        return spawned

    second = asyncio.run(spawn())
    assert prompts == [prompt, prompt]

    events = [e.data for e in team._event_bus.get_history() if e.type == "subagent.spawned"]
    assert [e["agent_id"] for e in events] == [first.agent_id, second.agent_id]
    assert events[0].keys() == events[1].keys()
    assert [(e["agent_name"], e["metadata"]) for e in events] == [("f", {"k": 1})] * 2


class _RecordingAgent:
    name = "rec"

    def __init__(self, error=None):
        self.error = error
        self.prompts = []

    def start(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return "done"

    async def astart(self, prompt):
        return self.start(prompt)


@pytest.mark.parametrize("error", [None, RuntimeError("boom")])
@pytest.mark.parametrize("is_async", [False, True])
def test_spawn_registers_and_announces_once(is_async, error):
    import asyncio
    import threading

    agent, called, done = _RecordingAgent(error), [], threading.Event()
    team = AgentTeam(agents=[], output="silent")

    def callback(event):
        called.append(event)
        done.set()

    async def spawn():
        spawned = await team.aspawn_sub_agent(agent, "go", callback)
        await asyncio.gather(*team._bg_spawn_tasks)
        return spawned

    spawned = asyncio.run(spawn()) if is_async else team.spawn_sub_agent(agent, "go", callback)
    assert done.wait(5)
    [stored] = team.wait_for_completions(timeout=5)

    assert agent.prompts == ["go"]
    first, second = team._event_bus.get_history()
    assert first.type == "subagent.spawned"
    assert first.data == {
        "agent_id": spawned.agent_id,
        "task_id": spawned.task_id,
        "parent_id": team._team_id,
        "agent_name": "rec",
        "spawn_time": spawned.spawn_time,
        "metadata": {},
    }
    assert second.type == ("subagent.error" if error else "subagent.completed")
    assert second.data == {
        "agent_id": spawned.agent_id,
        "task_id": spawned.task_id,
        "parent_id": team._team_id,
        "result": None if error else "done",
        "success": not error,
        "error": "boom" if error else None,
        "completion_time": stored.completion_time,
        "metadata": {},
    }
    assert called == [stored]
    assert team.get_spawned_agents() == []


@pytest.mark.parametrize("is_async", [False, True])
def test_announce_stores_and_publishes_the_given_metadata(is_async):
    import asyncio

    team = AgentTeam(agents=[], output="silent")
    team.spawn_sub_agent(_RecordingAgent(), "go")  # creates the event bus
    team.wait_for_completions(timeout=5)
    args, kwargs = ("a", "t", "r"), {"metadata": {"k": 1}}
    if is_async:
        asyncio.run(team.aannounce_completion(*args, **kwargs))
    else:
        team.announce_completion(*args, **kwargs)

    [stored] = team.wait_for_completions(timeout=5, agent_ids=["a"])
    published = team._event_bus.get_history()[-1]
    assert stored.metadata == published.data["metadata"] == {"k": 1}
    assert (published.type, published.data["result"]) == ("subagent.completed", "r")
