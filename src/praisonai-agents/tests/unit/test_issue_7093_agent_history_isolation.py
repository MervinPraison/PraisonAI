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
import gc
import threading
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion


@pytest.fixture(autouse=True)
def _isolate_home_and_cwd(tmp_path, monkeypatch):
    """Isolate PRAISONAI_HOME and working directory per test."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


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


class TestReviewFollowUpFixes:
    def test_loop_setup_before_parallel_preserves_item_history_and_isolates_items(self, recorded):
        from praisonaiagents import Loop, Parallel, Task, Workflow

        agent = _agent("LoopParallel")
        wf = Workflow(
            steps=[
                Loop(
                    steps=[
                        Task(name="setup", agent=agent, action="Setup {{item}}"),
                        Parallel(steps=[
                            Task(name="branch_a", agent=agent, action="BranchA {{item}}"),
                            Task(name="branch_b", agent=agent, action="BranchB {{item}}"),
                        ]),
                    ],
                    over="items",
                    parallel=False,
                )
            ],
            variables={"items": ["ITEM-1", "ITEM-2"]},
        )

        wf.start("go")

        assert len(recorded) == 6
        by_prefix = {me.splitlines()[0]: prior for me, prior in recorded}
        assert by_prefix["Setup ITEM-1"] == []
        assert by_prefix["Setup ITEM-2"] == []

        for branch in ("BranchA ITEM-1", "BranchB ITEM-1"):
            prior = by_prefix[branch]
            assert any("Setup ITEM-1" in m for m in prior), prior
            assert all("ITEM-2" not in m for m in prior), prior
            assert all("BranchA" not in m and "BranchB" not in m for m in prior), prior

        for branch in ("BranchA ITEM-2", "BranchB ITEM-2"):
            prior = by_prefix[branch]
            assert any("Setup ITEM-2" in m for m in prior), prior
            assert all("ITEM-1" not in m for m in prior), prior
            assert all("BranchA" not in m and "BranchB" not in m for m in prior), prior

        assert agent.chat_history == []

    def test_team_async_batch_inherits_prior_task_history_within_run(self, recorded):
        from praisonaiagents import AgentTeam, Task

        agent = _agent("BatchAfterSetup")
        t_setup = Task(
            name="setup",
            description="Establish context",
            expected_output="ctx",
            agent=agent,
            async_execution=False,
        )
        t_a = Task(
            name="branch_a",
            description="Async branch A",
            expected_output="a",
            agent=agent,
            async_execution=True,
        )
        t_b = Task(
            name="branch_b",
            description="Async branch B",
            expected_output="b",
            agent=agent,
            async_execution=True,
        )
        team = AgentTeam(agents=[agent], tasks=[t_setup, t_a, t_b], process="sequential")

        async def _run():
            await team.astart("RUN-ALPHA")
            await team.astart("RUN-BETA")

        asyncio.run(_run())

        assert len(recorded) == 6
        run1, run2 = recorded[:3], recorded[3:]
        assert run1[0][1] == []
        for _, prior in run1[1:]:
            assert len(prior) == 1 and "RUN-ALPHA" in prior[0]
            assert all("Async branch" not in m for m in prior)
        assert run2[0][1] == []
        for _, prior in run2[1:]:
            assert len(prior) == 1 and "RUN-BETA" in prior[0]
            assert all("RUN-ALPHA" not in m for m in prior)
            assert all("Async branch" not in m for m in prior)
        assert agent.chat_history == []

    def test_session_store_restore_survives_scoped_run_and_does_not_duplicate(self, recorded):
        from praisonaiagents import Agent, MemoryConfig, Workflow
        from praisonaiagents.agent._branch import _history_scope
        from praisonaiagents.session import get_default_session_store

        store = get_default_session_store()
        store.add_user_message("saved-sess", "Saved fact: pin is 9999")
        store.add_assistant_message("saved-sess", "Noted.")

        agent = Agent(
            name="Resumer",
            instructions="Be concise",
            model="gpt-4o-mini",
            output="silent",
            memory=MemoryConfig(history=True, session_id="saved-sess"),
        )
        wf = Workflow(steps=[agent])

        wf.start("Run 1 question")
        wf.start("Run 2 question")
        agent.chat("Standalone question")

        assert len(recorded) == 3
        for idx, (_, prior) in enumerate(recorded):
            saved_hits = [m for m in prior if "Saved fact: pin is 9999" in m]
            assert len(saved_hits) == 1, f"call {idx} prior={prior}"
        assert all("Run 1 question" not in m for m in recorded[1][1])
        assert all("Run 1 question" not in m and "Run 2 question" not in m for m in recorded[2][1])

        # Also verify when scoped history state was already materialized before restore.
        agent2 = Agent(
            name="ResumerPreMaterialized",
            instructions="Be concise",
            model="gpt-4o-mini",
            output="silent",
            memory=MemoryConfig(history=True, session_id="saved-sess"),
        )
        with _history_scope([agent2]):
            # Reading chat_history materializes the scope; the saved session
            # is restored into the baseline first, so the scope sees it.
            assert any(m.get("content") == "Saved fact: pin is 9999" for m in agent2.chat_history)
            agent2.chat("Pre-materialized question")
        assert any("Saved fact: pin is 9999" in m for m in recorded[3][1])
        assert any(m.get("content") == "Saved fact: pin is 9999" for m in agent2.chat_history)

    def test_db_session_restore_survives_scoped_run_and_does_not_duplicate(self, recorded):
        from praisonaiagents import Workflow

        class _FakeDb:
            def __init__(self):
                self.start_calls = 0

            def on_agent_start(self, **kwargs):
                self.start_calls += 1
                return [
                    SimpleNamespace(role="user", content="DB fact: code 4242"),
                    SimpleNamespace(role="assistant", content="Stored."),
                ]

            def on_run_start(self, **kwargs):
                return None

            def on_run_end(self, **kwargs):
                return None

            def on_message(self, **kwargs):
                return None

        fake_db = _FakeDb()
        agent = _agent("DbResumer")
        agent._db = fake_db
        agent._session_id = "db-sess"
        wf = Workflow(steps=[agent])

        wf.start("DB run 1")
        wf.start("DB run 2")
        agent.chat("DB standalone")

        assert fake_db.start_calls == 1
        assert len(recorded) == 3
        for idx, (_, prior) in enumerate(recorded):
            hits = [m for m in prior if "DB fact: code 4242" in m]
            assert len(hits) == 1, f"call {idx} prior={prior}"
        assert all("DB run 1" not in m for m in recorded[1][1])
        assert all("DB run 1" not in m and "DB run 2" not in m for m in recorded[2][1])

    def test_planning_agent_internal_history_is_isolated_across_runs(self, recorded):
        from praisonaiagents import AgentTeam, Task
        from praisonaiagents.config.feature_configs import MultiAgentPlanningConfig

        def lookup_doc(query: str) -> str:
            """Read-only lookup tool to enable PlanningAgent's internal Agent."""
            return f"doc:{query}"

        worker = _agent("PlanWorker")
        task = Task(
            name="plan_task",
            description="Handle customer {{customer}}",
            expected_output="done",
            agent=worker,
        )
        team = AgentTeam(
            agents=[worker],
            tasks=[task],
            process="sequential",
            planning=MultiAgentPlanningConfig(tools=[lookup_doc], auto_approve=True),
        )

        team.start("Request for ALICE-111", output="silent")
        team.start("Request for BOB-222", output="silent")

        planner_calls = [
            (me, prior)
            for me, prior in recorded
            if "expert planning specialist" in me
        ]
        assert len(planner_calls) == 2
        assert planner_calls[0][1] == []
        assert planner_calls[1][1] == []
        assert team._planning_agent is not None
        assert team._planning_agent._agent is not None
        assert team._planning_agent._agent.chat_history == []

    def test_astart_sync_callbacks_see_scoped_chat_history(self, recorded):
        from praisonaiagents import AgentTeam, Task
        from praisonaiagents.config.feature_configs import MultiAgentHooksConfig

        agent = _agent("CallbackWorker")
        t1 = Task(
            name="first",
            description="First async step",
            expected_output="one",
            agent=agent,
            async_execution=True,
        )
        t2 = Task(
            name="second",
            description="Second async step",
            expected_output="two",
            agent=agent,
            context=[t1],
            async_execution=True,
        )
        seen_on_start = {}
        seen_on_complete = {}

        def on_start(task, task_id):
            seen_on_start[task.name] = list(task.agent.chat_history)

        def on_complete(task, task_output):
            seen_on_complete[task.name] = list(task.agent.chat_history)

        team = AgentTeam(
            agents=[agent],
            tasks=[t1, t2],
            process="sequential",
            hooks=MultiAgentHooksConfig(
                on_task_start=on_start,
                on_task_complete=on_complete,
            ),
        )

        asyncio.run(team.astart())

        assert len(seen_on_start["first"]) == 0
        assert len(seen_on_complete["first"]) == 2
        assert len(seen_on_start["second"]) == 2
        assert len(seen_on_complete["second"]) == 4
        assert agent.chat_history == []

    @pytest.mark.parametrize("use_async_callback", [False, True])
    def test_astart_concurrent_callbacks_see_their_own_fork_history(self, recorded, use_async_callback):
        from praisonaiagents import AgentTeam, Task
        from praisonaiagents.config.feature_configs import MultiAgentHooksConfig

        agent = _agent("ConcurrentCallbackWorker")
        tasks = [
            Task(
                name=name,
                description=f"Parallel step {name}",
                expected_output=name,
                agent=agent,
                async_execution=True,
            )
            for name in ("alpha", "beta")
        ]
        seen = {}

        def record(task):
            seen[task.name] = [m["content"] for m in task.agent.chat_history]

        if use_async_callback:
            async def on_complete(task, task_output):
                record(task)
        else:
            def on_complete(task, task_output):
                record(task)

        team = AgentTeam(
            agents=[agent],
            tasks=tasks,
            process="sequential",
            hooks=MultiAgentHooksConfig(on_task_complete=on_complete),
        )

        asyncio.run(team.astart())

        assert set(seen) == {"alpha", "beta"}
        for name, other in (("alpha", "beta"), ("beta", "alpha")):
            history = seen[name]
            assert len(history) == 2, history
            assert f"Parallel step {name}" in history[0]
            assert all(f"Parallel step {other}" not in m for m in history)
        assert agent.chat_history == []

    @staticmethod
    def _store_outage(agent, store, *, writes_fail=False):
        """Make the session unreadable (and optionally unwritable) until switched off."""
        real_read = agent._read_session_view
        outage = {"on": True}

        def read(*args, **kwargs):
            if outage["on"]:
                raise OSError("store offline")
            return real_read(*args, **kwargs)

        agent._read_session_view = read
        if writes_fail:
            for name in ("add_user_message", "add_assistant_message"):
                real = getattr(store, name)

                def write(*args, _real=real, **kwargs):
                    if outage["on"]:
                        raise OSError("store offline")
                    return _real(*args, **kwargs)

                setattr(store, name, write)
        return outage, real_read

    def test_restore_after_outage_keeps_scope_turns_out_of_baseline(self, recorded, tmp_path):
        from praisonaiagents.agent._branch import _history_scope

        agent, store = _resumed_agent("json", "DeferredResumer", tmp_path)
        outage, _ = self._store_outage(agent, store)

        with _history_scope([agent]):
            agent.chat("Scoped turn during outage")
            agent.chat("Second scoped turn")
        stored = [m["content"] for m in store.get_chat_history("DeferredResumer-sess")]
        assert "Scoped turn during outage" in stored and "Second scoped turn" in stored, stored
        # The scope still continues its own conversation.
        assert any("Scoped turn during outage" in m for m in recorded[1][1]), recorded[1][1]

        outage["on"] = False
        with _history_scope([agent]):
            agent.chat("Later run")

        later_prior = recorded[2][1]
        assert sum("Saved fact: pin is 9999" in m for m in later_prior) == 1, later_prior
        assert all("Scoped turn" not in m and "Second scoped" not in m for m in later_prior), later_prior
        baseline = [m["content"] for m in agent.chat_history]
        assert "Saved fact: pin is 9999" in baseline, baseline
        assert all("Scoped" not in c and "reply#" not in c for c in baseline), baseline

    def test_restore_after_outage_keeps_saved_turn_that_matches_an_unsaved_reply(self, recorded, tmp_path):
        from praisonaiagents.agent._branch import _history_scope
        from praisonaiagents.session.store import DefaultSessionStore

        store = DefaultSessionStore(session_dir=str(tmp_path / "same_text_sessions"))
        store.add_user_message("same-text-sess", "Old question")
        # Same text as the reply the scope below gets but fails to save.
        store.add_assistant_message("same-text-sess", "reply#1")
        agent, _ = _resumed_agent("json", "SameText", tmp_path)
        agent._session_id = "same-text-sess"
        agent._session_store = store
        outage, _ = self._store_outage(agent, store, writes_fail=True)

        with _history_scope([agent]):
            agent.chat("New question")
            outage["on"] = False
            agent.chat("Second scoped question")
        agent.chat("After recovery")

        # The saved exchange is restored whole, although its reply has the
        # same text as the scope's reply that never reached the store.
        assert recorded[2][1] == ["Old question"], recorded[2][1]
        restored = [m["content"] for m in agent.chat_history]
        assert restored[:2] == ["Old question", "reply#1"], restored

    def test_restore_after_outage_with_bounded_view_keeps_scope_reply_out(self, recorded, tmp_path):
        from praisonaiagents import Agent, MemoryConfig
        from praisonaiagents.agent._branch import _history_scope
        from praisonaiagents.session.store import DefaultSessionStore

        store = DefaultSessionStore(session_dir=str(tmp_path / "bounded_sessions"))
        store.add_user_message("bounded-sess", "Saved fact: code is 4242")
        store.add_assistant_message("bounded-sess", "Noted.")
        agent = Agent(
            name="BoundedResumer",
            instructions="Be concise",
            model="gpt-4o-mini",
            output="silent",
            memory=MemoryConfig(history=True, session_id="bounded-sess", history_limit=1),
        )
        agent._session_store = store
        outage, real_read = self._store_outage(agent, store)

        with _history_scope([agent]):
            agent.chat("Scoped turn during outage")
        outage["on"] = False
        # A one-message view holds only the scope's reply, not its prompt.
        assert [m["content"] for m in real_read("bounded-sess", max_messages=1)] == ["reply#1"]

        agent.chat("After recovery")

        assert recorded[1][1] == [], recorded[1][1]
        baseline = [m["content"] for m in agent.chat_history]
        assert all(c != "reply#1" and "Scoped turn" not in c for c in baseline), baseline

    def test_auto_save_cursor_isolated_per_scope_and_skips_baseline(self, recorded, tmp_path):
        from praisonaiagents import Agent, MemoryConfig
        from praisonaiagents.agent._branch import _history_scope
        from praisonaiagents.session.store import DefaultSessionStore

        store = DefaultSessionStore(session_dir=str(tmp_path / "auto_sessions"))
        agent = Agent(
            name="AutoSaver",
            instructions="Be concise",
            model="gpt-4o-mini",
            output="silent",
            memory=MemoryConfig(auto_save="auto-sess"),
        )
        agent._session_store = store
        # Pre-seed baseline messages that must NOT be re-saved by scoped runs.
        agent.chat_history = [
            {"role": "user", "content": "baseline-user"},
            {"role": "assistant", "content": "baseline-asst"},
        ]

        # Scope 1: two turns — step 1 saved once, step 2 saved once, baseline skipped.
        with _history_scope([agent]):
            agent.run("Step1 RUN1")
            agent.run("Step2 RUN1")

        # Scope 2: fresh cursor starting at len(baseline) saves both new turns once.
        with _history_scope([agent]):
            agent.run("Step1 RUN2")
            agent.run("Step2 RUN2")

        saved = store.get_chat_history("auto-sess")
        contents = [m["content"] for m in saved]
        assert all("baseline-" not in c for c in contents), contents
        user_contents = [m["content"] for m in saved if m["role"] == "user"]
        assert len(user_contents) == 4, user_contents
        assert sum("Step1 RUN1" in c for c in user_contents) == 1
        assert sum("Step2 RUN1" in c for c in user_contents) == 1
        assert sum("Step1 RUN2" in c for c in user_contents) == 1
        assert sum("Step2 RUN2" in c for c in user_contents) == 1
        assert len(saved) == 8

    def test_fork_gc_does_not_close_original_memory_or_release_approval_scope(self):
        from praisonaiagents.approval import get_approval_registry

        class _FakeMemory:
            def __init__(self):
                self.closed_count = 0

            def close_connections(self):
                self.closed_count += 1

        agent = _agent("ResourceOwner")
        fake_memory = _FakeMemory()
        agent._memory_instance = fake_memory
        registry = get_approval_registry()
        registry.auto_approve_tool("demo_tool", agent._approval_scope_id)
        assert registry.is_auto_approved("demo_tool", agent._approval_scope_id)

        fork = agent._fork_history()
        assert fork._closed is False
        del fork
        gc.collect()

        assert fake_memory.closed_count == 0
        assert registry.is_auto_approved("demo_tool", agent._approval_scope_id)

        # Explicit close() on the original still closes shared resources.
        agent.close()
        assert fake_memory.closed_count == 1
        assert not registry.is_auto_approved("demo_tool", agent._approval_scope_id)


class _RecordingDb:
    """DB adapter that stores persisted turns and returns them on resume."""

    def __init__(self, saved):
        self.messages = list(saved)
        self.start_calls = 0

    def on_agent_start(self, **kwargs):
        self.start_calls += 1
        return [SimpleNamespace(role=r, content=c) for r, c in self.messages]

    def on_user_message(self, session_id, content, **kwargs):
        self.messages.append(("user", content))

    def on_agent_message(self, session_id, content, **kwargs):
        self.messages.append(("assistant", content))

    def on_run_start(self, **kwargs):
        return None

    def on_run_end(self, **kwargs):
        return None

    def on_message(self, **kwargs):
        return None


def _resumed_agent(kind, name, tmp_path):
    from praisonaiagents import Agent, MemoryConfig

    if kind == "json":
        from praisonaiagents.session.store import DefaultSessionStore

        store = DefaultSessionStore(session_dir=str(tmp_path / f"{name}_sessions"))
        store.add_user_message(f"{name}-sess", "Saved fact: pin is 9999")
        store.add_assistant_message(f"{name}-sess", "Noted.")
        agent = Agent(
            name=name,
            instructions="Be concise",
            model="gpt-4o-mini",
            output="silent",
            memory=MemoryConfig(history=True, session_id=f"{name}-sess"),
        )
        agent._session_store = store
        return agent, store
    db = _RecordingDb([("user", "Saved fact: pin is 9999"), ("assistant", "Noted.")])
    agent = _agent(name)
    agent._db = db
    agent._session_id = f"{name}-sess"
    return agent, db


class TestResumedSessionSiblingBranches:
    @pytest.mark.parametrize("kind", ["json", "db"])
    @pytest.mark.parametrize("entry", ["start", "astart"])
    def test_parallel_siblings_start_from_one_restored_baseline(self, recorded, tmp_path, kind, entry):
        from praisonaiagents import Parallel, Task, Workflow

        agent, _ = _resumed_agent(kind, f"Sibling{kind}{entry}", tmp_path)
        wf = Workflow(steps=[
            Parallel(
                steps=[
                    Task(name="branch_a", agent=agent, action="BranchA question"),
                    Task(name="branch_b", agent=agent, action="BranchB question"),
                ],
                max_workers=1,
            )
        ])

        if entry == "start":
            wf.start("go")
        else:
            asyncio.run(wf.astart("go"))

        assert len(recorded) == 2
        for current, prior in recorded:
            assert sum("Saved fact: pin is 9999" in m for m in prior) == 1, (current, prior)
            other = "BranchB" if "BranchA" in current else "BranchA"
            assert all(other not in m for m in prior), (current, prior)

    @pytest.mark.parametrize("kind", ["json", "db"])
    def test_team_runs_restore_once_and_later_runs_skip_earlier_turns(self, recorded, tmp_path, kind):
        from praisonaiagents import AgentTeam, Task

        agent, _ = _resumed_agent(kind, f"TeamResume{kind}", tmp_path)
        team = AgentTeam(
            agents=[agent],
            tasks=[Task(description="Team question", expected_output="answer", agent=agent)],
            output="silent",
        )

        team.start()
        asyncio.run(team.astart())

        assert len(recorded) == 2
        for _, prior in recorded:
            assert sum("Saved fact: pin is 9999" in m for m in prior) == 1, prior
        assert all("Team question" not in m for m in recorded[1][1]), recorded[1][1]
