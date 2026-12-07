"""Regression tests for #7093 (Gap 2): reused agent chat_history isolation.

Verifies that orchestrator runs, batch rows, sequential/parallel loop items,
and concurrent async tasks isolate ``Agent.chat_history`` across units of work
via the shared ``ContextVar`` branch scope, while preserving:
- intra-run / intra-iteration conversation continuity when one agent executes
  multiple steps in the same run;
- standalone ``Agent.chat()`` / ``Agent.achat()`` multi-turn history;
- backward-compatible re-exports from ``praisonaiagents.workflows.workflows``.
"""

import asyncio
import threading

import pytest
from openai.types.chat import ChatCompletion


@pytest.fixture
def recorded(monkeypatch):
    """Patch sync and async completion hooks and record (current_user, prior_users)."""
    from praisonaiagents import Agent

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    log = []
    lock = threading.Lock()
    counter = [0]

    def _make_response(messages):
        users = [m["content"] for m in messages if m["role"] == "user"]
        with lock:
            counter[0] += 1
            n = counter[0]
            log.append((users[-1], users[:-1]))
        return ChatCompletion(
            id=f"chatcmpl-{n}",
            created=0,
            model="gpt-4o-mini",
            object="chat.completion",
            choices=[{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": f"reply#{n}"},
            }],
        )

    def fake_cc(self, messages, *args, **kwargs):
        return _make_response(messages)

    async def fake_acc(self, messages, *args, **kwargs):
        await asyncio.sleep(0)
        return _make_response(messages)

    monkeypatch.setattr(Agent, "_chat_completion", fake_cc)
    monkeypatch.setattr(Agent, "_achat_completion_with_retry", fake_acc)
    return log


def _agent(name="Worker"):
    from praisonaiagents import Agent

    return Agent(name=name, instructions="Be concise", model="gpt-4o-mini", output="silent")


class TestAgentTeamHistoryIsolation:
    def test_start_for_each_isolates_rows(self, recorded):
        from praisonaiagents import AgentTeam, Task

        agent = _agent("Summ")
        task = Task(
            name="s",
            description="Summarise customer {{customer}}'s complaint",
            expected_output="summary",
            agent=agent,
        )
        team = AgentTeam(agents=[agent], tasks=[task])

        result = team.start_for_each([
            {"customer": "ALICE-secret-acct-111"},
            {"customer": "BOB"},
        ])

        assert result["succeeded"] == 2
        assert len(recorded) == 2
        assert "ALICE-secret-acct-111" in recorded[0][0]
        assert "BOB" in recorded[1][0]
        assert recorded[0][1] == []
        assert recorded[1][1] == []
        assert agent.chat_history == []

    def test_astart_for_each_isolates_rows(self, recorded):
        from praisonaiagents import AgentTeam, Task

        agent = _agent("Summ")
        task = Task(
            name="s",
            description="Summarise customer {{customer}}'s complaint",
            expected_output="summary",
            agent=agent,
            async_execution=True,
        )
        team = AgentTeam(agents=[agent], tasks=[task])

        result = asyncio.run(
            team.astart_for_each([
                {"customer": "ALICE-secret-acct-111"},
                {"customer": "BOB"},
            ])
        )

        assert result["succeeded"] == 2
        assert len(recorded) == 2
        assert recorded[0][1] == []
        assert recorded[1][1] == []
        assert agent.chat_history == []

    def test_reused_team_start_isolates_runs_but_shares_within_run(self, recorded):
        from praisonaiagents import AgentTeam, Task

        agent = _agent("Writer")
        t1 = Task(name="draft", description="Draft a note", expected_output="draft", agent=agent)
        t2 = Task(name="polish", description="Polish the note", expected_output="final", agent=agent)
        team = AgentTeam(agents=[agent], tasks=[t1, t2], process="sequential")

        team.start("I am ALICE, account 1111", output="silent")
        team.start("I am BOB, account 2222", output="silent")

        assert len(recorded) == 4
        # Run 1: task 1 starts clean; task 2 sees task 1 within the same run.
        assert recorded[0][1] == []
        assert len(recorded[1][1]) == 1
        assert "ALICE" in recorded[1][1][0]
        # Run 2: starts clean (no ALICE leak), then task 2 sees only BOB's task 1.
        assert recorded[2][1] == []
        assert len(recorded[3][1]) == 1
        assert "BOB" in recorded[3][1][0]
        assert all("ALICE" not in msg for msg in recorded[3][1])
        assert agent.chat_history == []

    def test_reused_team_astart_isolates_runs(self, recorded):
        from praisonaiagents import AgentTeam, Task

        agent = _agent("AsyncWorker")
        task = Task(
            name="t",
            description="Handle request",
            expected_output="reply",
            agent=agent,
            async_execution=True,
        )
        team = AgentTeam(agents=[agent], tasks=[task], process="sequential")

        async def _run():
            await team.astart("I am ALICE 1111")
            await team.astart("I am BOB 2222")

        asyncio.run(_run())

        assert len(recorded) == 2
        assert recorded[0][1] == []
        assert recorded[1][1] == []
        assert agent.chat_history == []

    def test_concurrent_async_execution_tasks_sharing_agent_are_isolated(self, recorded):
        from praisonaiagents import AgentTeam, Task

        agent = _agent("SharedAsync")
        t1 = Task(
            name="t1",
            description="Process ALPHA payload",
            expected_output="out",
            agent=agent,
            async_execution=True,
        )
        t2 = Task(
            name="t2",
            description="Process BETA payload",
            expected_output="out",
            agent=agent,
            async_execution=True,
        )
        team = AgentTeam(agents=[agent], tasks=[t1, t2], process="sequential")

        asyncio.run(team.astart())

        assert len(recorded) == 2
        assert all(prior == [] for _, prior in recorded), recorded
        assert agent.chat_history == []


class TestWorkflowAndLoopHistoryIsolation:
    def test_reused_workflow_start_and_astart_isolate_runs(self, recorded):
        from praisonaiagents import Workflow

        agent = _agent("Support")
        wf = Workflow(steps=[agent])

        wf.start("I am ALICE, my account number is 1111")
        wf.start("I am BOB, what is my account number?")
        asyncio.run(wf.astart("I am CAROL, what is my account number?"))

        assert len(recorded) == 3
        assert recorded[0][0] == "I am ALICE, my account number is 1111"
        assert recorded[1][0] == "I am BOB, what is my account number?"
        assert recorded[2][0] == "I am CAROL, what is my account number?"
        assert all(prior == [] for _, prior in recorded), recorded
        assert agent.chat_history == []

    def test_workflow_shares_history_across_steps_within_single_run(self, recorded):
        from praisonaiagents import Task, Workflow

        agent = _agent("Author")
        wf = Workflow(steps=[
            Task(name="outline", agent=agent, action="Outline {{input}}"),
            Task(name="write", agent=agent, action="Write full text for {{input}}"),
        ])

        wf.start("Topic A")
        wf.start("Topic B")

        assert len(recorded) == 4
        # Run 1
        assert recorded[0][0].startswith("Outline Topic A")
        assert recorded[0][1] == []
        assert recorded[1][0].startswith("Write full text for Topic A")
        assert len(recorded[1][1]) == 1 and recorded[1][1][0].startswith("Outline Topic A")
        # Run 2 starts fresh and does not see Topic A
        assert recorded[2][0].startswith("Outline Topic B")
        assert recorded[2][1] == []
        assert recorded[3][0].startswith("Write full text for Topic B")
        assert len(recorded[3][1]) == 1 and recorded[3][1][0].startswith("Outline Topic B")
        assert all("Topic A" not in msg for msg in recorded[3][1])
        assert agent.chat_history == []

    @pytest.mark.parametrize("parallel", [False, True])
    def test_loop_sequential_matches_parallel_isolation(self, recorded, parallel):
        from praisonaiagents import Loop, Task, Workflow

        agent = _agent("Classifier")
        wf = Workflow(
            steps=[
                Loop(
                    Task(name="classify", agent=agent, action="Classify ticket: {{item}}"),
                    over="items",
                    parallel=parallel,
                )
            ],
            variables={
                "items": [
                    "T1-alice@corp password reset",
                    "T2 billing invoice",
                    "T3 refund request",
                ]
            },
        )

        wf.start("go")

        assert len(recorded) == 3
        first_lines = sorted(me.splitlines()[0] for me, _ in recorded)
        assert first_lines == [
            "Classify ticket: T1-alice@corp password reset",
            "Classify ticket: T2 billing invoice",
            "Classify ticket: T3 refund request",
        ]
        assert all(prior == [] for _, prior in recorded), recorded
        assert agent.chat_history == []

    def test_sequential_multi_step_loop_shares_within_item_and_isolates_across_items(self, recorded):
        from praisonaiagents import Loop, Task, Workflow

        agent = _agent("Processor")
        wf = Workflow(
            steps=[
                Loop(
                    steps=[
                        Task(name="extract", agent=agent, action="Extract {{item}}"),
                        Task(name="verify", agent=agent, action="Verify {{item}}"),
                    ],
                    over="items",
                    parallel=False,
                )
            ],
            variables={"items": ["ITEM-1", "ITEM-2"]},
        )

        wf.start("go")

        assert len(recorded) == 4
        assert recorded[0][0].startswith("Extract ITEM-1") and recorded[0][1] == []
        assert recorded[1][0].startswith("Verify ITEM-1")
        assert len(recorded[1][1]) == 1 and recorded[1][1][0].startswith("Extract ITEM-1")
        assert recorded[2][0].startswith("Extract ITEM-2") and recorded[2][1] == []
        assert recorded[3][0].startswith("Verify ITEM-2")
        assert len(recorded[3][1]) == 1 and recorded[3][1][0].startswith("Extract ITEM-2")
        assert all("ITEM-1" not in msg for msg in recorded[3][1])
        assert agent.chat_history == []


class TestStandaloneAndBranchHelpers:
    def test_standalone_agent_chat_retains_history(self, recorded):
        agent = _agent("Solo")
        agent.chat("Hello, I am ALICE")
        agent.chat("What is my name?")

        assert recorded == [
            ("Hello, I am ALICE", []),
            ("What is my name?", ["Hello, I am ALICE"]),
        ]
        assert len(agent.chat_history) == 4

    def test_fork_history_supports_custom_initial_history(self):
        agent = _agent("Forked")
        agent.chat_history = [{"role": "user", "content": "existing"}]

        seeded = agent._fork_history()
        fresh = agent._fork_history(initial_history=[])

        assert seeded.chat_history == [{"role": "user", "content": "existing"}]
        assert fresh.chat_history == []
        fresh._append_to_chat_history({"role": "user", "content": "new"})
        assert agent.chat_history == [{"role": "user", "content": "existing"}]

    def test_workflows_module_reexports_shared_branch_helpers(self):
        from praisonaiagents.agent import _branch
        from praisonaiagents.workflows import workflows

        assert workflows._BRANCH_AGENTS is _branch._BRANCH_AGENTS
        assert workflows._enter_branch is _branch._enter_branch
        assert workflows._branch_agent is _branch._branch_agent

    def test_parallel_branch_containing_sequential_loop_stays_isolated(self, recorded):
        from praisonaiagents import Loop, Parallel, Task, Workflow

        agent = _agent("Nested")
        wf = Workflow(
            steps=[
                Parallel(steps=[
                    Loop(
                        Task(name="a", agent=agent, action="BranchA {{item}}"),
                        over="items_a",
                        parallel=False,
                    ),
                    Loop(
                        Task(name="b", agent=agent, action="BranchB {{item}}"),
                        over="items_b",
                        parallel=False,
                    ),
                ])
            ],
            variables={"items_a": ["A1", "A2"], "items_b": ["B1", "B2"]},
        )

        wf.start("go")

        assert len(recorded) == 4
        assert sorted(me.splitlines()[0] for me, _ in recorded) == [
            "BranchA A1",
            "BranchA A2",
            "BranchB B1",
            "BranchB B2",
        ]
        assert all(prior == [] for _, prior in recorded), recorded
        assert agent.chat_history == []

    def test_run_scope_preserves_agent_subclass_state(self):
        from praisonaiagents import Agent, AgentTeam, Task

        class CountingAgent(Agent):
            def __init__(self):
                super().__init__(name="counter", instructions="test", llm="gpt-4o-mini")
                self.calls = 0

            def chat(self, prompt, **kwargs):
                self.calls += 1
                return f"ok#{self.calls}"

        agent = CountingAgent()
        task = Task(name="t", description="Do work", expected_output="done", agent=agent)
        team = AgentTeam(agents=[agent], tasks=[task], process="sequential")

        assert team.start("run 1", output="silent") == "ok#1"
        assert team.start("run 2", output="silent") == "ok#2"
        assert agent.calls == 2
