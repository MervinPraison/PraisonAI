"""A fresh team or workflow run removes only the messages that its own runs added."""
import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.agent.agent import _run_histories
from praisonaiagents.config.feature_configs import GuardrailConfig
from praisonaiagents.guardrails.llm_guardrail import LLMGuardrail


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _say(agent, *texts):
    for text in texts:
        agent.chat_history.append({"role": "user", "content": text})


def _texts(agent):
    return [message["content"] for message in agent.chat_history]


def _run(agents, runs, *texts, fresh=True):
    with _run_histories(lambda: agents, runs, fresh):
        _say(agents[0], *texts)


def test_only_the_messages_of_earlier_runs_are_removed():
    agent, runs = Agent(instructions="x", output="silent"), {}
    _say(agent, "before")
    _run([agent], runs, "run 1")
    _say(agent, "between")
    _run([agent], runs, "run 2")
    assert _texts(agent) == ["before", "between", "run 2"]


def test_pruning_and_another_team_leave_no_earlier_run_behind():
    agent, first, second = Agent(instructions="x", output="silent"), {}, {}
    _run([agent], first, "one a", "one b")
    _run([agent], second, "two")
    agent.prune_history(keep_last=2)
    _run([agent], first, "one c")
    assert _texts(agent) == ["two", "one c"]


def test_a_resumed_run_keeps_and_later_removes_the_messages():
    agent, runs = Agent(instructions="x", output="silent"), {}
    _run([agent], runs, "run 1")
    _run([agent], runs, "resumed", fresh=False)
    assert _texts(agent) == ["run 1", "resumed"]
    _run([agent], runs, "run 2")
    assert _texts(agent) == ["run 2"]


def test_what_compaction_wrote_for_an_older_chat_stays():
    agent, runs = Agent(instructions="x", output="silent"), {}
    _say(agent, "own one", "own two")
    with _run_histories(lambda: [agent], runs):
        agent.chat_history = [{"role": "user", "content": "summary"}, agent.chat_history[1]]
        _say(agent, "run 1")
    _run([agent], runs, "run 2")
    assert _texts(agent) == ["summary", "own two", "run 2"]


@pytest.mark.parametrize("made_by_team, left", [(False, ["own chat", "run 2"]), (True, ["run 2"])])
def test_an_agent_given_to_a_task_during_the_run_keeps_its_own_chat(made_by_team, left):
    agent, agents, runs = Agent(instructions="x", output="silent"), [], {}
    _say(agent, "own chat")
    agent._made_by_team = made_by_team
    with _run_histories(lambda: agents, runs):
        agents.append(agent)  # what a task callback or agent_config does
    _run(agents, runs, "run 2")
    assert _texts(agent) == left


@pytest.mark.parametrize("attribute", ["content", "text"])
def test_a_guardrail_reads_the_text_of_a_reply_object(attribute):
    class Model:
        def get_response(self, prompt, **options):
            return type("Reply", (), {attribute: "PASS"})()

    assert LLMGuardrail("be nice", llm=Model())("hello") == (True, "hello")


def test_a_task_refuses_a_guardrail_setting_that_agent_refuses():
    with pytest.raises(ValueError, match="on_fail"):
        Task(description="d", guardrails=GuardrailConfig(validator=lambda out: (True, out), on_fail="raise"))


def test_git_root_instructions_and_rules_folder_can_share_a_name(tmp_path, monkeypatch):
    from praisonaiagents.memory.rules_manager import RulesManager

    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("from the file", encoding="utf-8")
    (tmp_path / ".praisonai" / "rules").mkdir(parents=True)
    (tmp_path / ".praisonai" / "rules" / "agents.md").write_text("from the folder", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / "nested")
    rules = RulesManager(workspace_path=str(tmp_path / "nested"))._rules
    assert {"from the file", "from the folder"} <= {rule.content.strip() for rule in rules.values()}


def test_direct_agent_chat_between_team_tasks_survives_next_fresh_run(monkeypatch):
    from praisonaiagents import AgentTeam

    agent = Agent(name="worker", instructions="x", output="silent")

    def fake_chat(prompt, **kwargs):
        label = kwargs.get("task_name") or prompt
        agent._append_to_chat_history({"role": "user", "content": label})
        return f"done:{label}"

    monkeypatch.setattr(agent, "chat", fake_chat)

    ran_side_chat = False

    def on_task_complete(task, output):
        nonlocal ran_side_chat
        if task.name == "t1" and not ran_side_chat:
            ran_side_chat = True
            agent.chat("direct-between-tasks")

    t1 = Task(name="t1", description="first", expected_output="out", agent=agent)
    t2 = Task(name="t2", description="second", expected_output="out", agent=agent)
    team = AgentTeam(
        agents=[agent],
        tasks=[t1, t2],
        output="silent",
    )
    team.on_task_complete = on_task_complete

    team.start()
    assert _texts(agent) == ["t1", "direct-between-tasks", "t2"]

    # Second fresh run must drop t1 and t2 from run 1, while keeping the
    # interleaved direct agent.chat() turn intact.
    team.start()
    assert _texts(agent) == ["direct-between-tasks", "t1", "t2"]


def test_direct_agent_achat_between_async_team_tasks_survives_next_fresh_run(monkeypatch):
    import asyncio
    from praisonaiagents import AgentTeam

    agent = Agent(name="worker", instructions="x", output="silent")

    async def fake_achat(prompt, **kwargs):
        label = kwargs.get("task_name") or prompt
        agent._append_to_chat_history({"role": "user", "content": label})
        return f"done:{label}"

    monkeypatch.setattr(agent, "achat", fake_achat)

    ran_side_chat = False

    async def on_task_complete(task, output):
        nonlocal ran_side_chat
        if task.name == "t1" and not ran_side_chat:
            ran_side_chat = True
            await agent.achat("direct-async-between")

    t1 = Task(name="t1", description="first", expected_output="out", agent=agent, async_execution=True)
    t2 = Task(name="t2", description="second", expected_output="out", agent=agent, context=[t1], async_execution=True)
    team = AgentTeam(
        agents=[agent],
        tasks=[t1, t2],
        output="silent",
    )
    team.on_task_complete = on_task_complete

    asyncio.run(team.astart())
    assert _texts(agent) == ["t1", "direct-async-between", "t2"]

    asyncio.run(team.astart())
    assert _texts(agent) == ["direct-async-between", "t1", "t2"]


def test_parallel_async_batch_fork_turns_are_cleaned_while_direct_chat_survives(monkeypatch):
    import asyncio
    from praisonaiagents import AgentTeam

    agent = Agent(name="worker", instructions="x", output="silent")
    _say(agent, "before")

    async def fake_achat(self, prompt, **kwargs):
        label = kwargs.get("task_name") or prompt
        self._append_to_chat_history({"role": "user", "content": label})
        return f"done:{label}"

    monkeypatch.setattr(Agent, "achat", fake_achat)

    t1 = Task(name="p1", description="first parallel", expected_output="out", agent=agent, async_execution=True)
    t2 = Task(name="p2", description="second parallel", expected_output="out", agent=agent, async_execution=True)
    team = AgentTeam(agents=[agent], tasks=[t1, t2], output="silent")

    asyncio.run(team.astart())
    assert _texts(agent) == ["before", "p1", "p2"]

    # Direct chat after run 1 must survive run 2, while p1 & p2 are removed.
    asyncio.run(agent.achat("direct-after"))
    asyncio.run(team.astart())
    assert _texts(agent) == ["before", "direct-after", "p1", "p2"]


def test_direct_chat_history_append_between_team_tasks_survives_next_fresh_run(monkeypatch):
    """Fallback diff path works even when chat() appends directly to chat_history."""
    from praisonaiagents import AgentTeam

    agent = Agent(name="worker", instructions="x", output="silent")

    def fake_chat(prompt, **kwargs):
        label = kwargs.get("task_name") or prompt
        agent.chat_history.append({"role": "user", "content": label})
        return f"done:{label}"

    monkeypatch.setattr(agent, "chat", fake_chat)

    ran_side_chat = False

    def on_task_complete(task, output):
        nonlocal ran_side_chat
        if task.name == "t1" and not ran_side_chat:
            ran_side_chat = True
            agent.chat("direct-append-between")

    t1 = Task(name="t1", description="first", expected_output="out", agent=agent)
    t2 = Task(name="t2", description="second", expected_output="out", agent=agent)
    team = AgentTeam(agents=[agent], tasks=[t1, t2], output="silent")
    team.on_task_complete = on_task_complete

    team.start()
    assert _texts(agent) == ["t1", "direct-append-between", "t2"]

    team.start()
    assert _texts(agent) == ["direct-append-between", "t1", "t2"]


def test_real_scripted_direct_chat_between_team_tasks_survives_next_fresh_run(monkeypatch):
    """End-to-end with real Agent.chat() (ScriptedModel): user+assistant turns of team tasks
    are dropped on next fresh run while an interleaved direct agent.chat() survives."""
    from praisonaiagents import AgentTeam
    from praisonaiagents.model_harness import ScriptedModel

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model = ScriptedModel([
        "reply-t1-run1",
        "reply-direct-side-chat",
        "reply-t2-run1",
        "reply-t1-run2",
        "reply-t2-run2",
    ])
    agent = Agent(name="worker", instructions="x", llm=model, output="silent")

    ran_side_chat = False

    def on_task_complete(task, output):
        nonlocal ran_side_chat
        if task.name == "t1" and not ran_side_chat:
            ran_side_chat = True
            agent.chat("SIDE_QUESTION_KEEP_ME")

    t1 = Task(name="t1", description="FIRST_TASK_PROMPT", expected_output="out", agent=agent)
    t2 = Task(name="t2", description="SECOND_TASK_PROMPT", expected_output="out", agent=agent)
    team = AgentTeam(agents=[agent], tasks=[t1, t2], output="silent")
    team.on_task_complete = on_task_complete

    team.start("RUN_ONE_SECRET")
    team.start("RUN_TWO_INPUT")

    # Request index 3 is t1 of run 2: it must see the direct chat from between
    # run 1's tasks, and must NOT see RUN_ONE_SECRET or reply-t1-run1 / reply-t2-run1.
    run2_t1_messages = " | ".join(
        m["content"] for m in model.requests[3].messages if m["role"] != "system"
    )
    assert "SIDE_QUESTION_KEEP_ME" in run2_t1_messages
    assert "reply-direct-side-chat" in run2_t1_messages
    assert "RUN_ONE_SECRET" not in run2_t1_messages
    assert "reply-t1-run1" not in run2_t1_messages
    assert "reply-t2-run1" not in run2_t1_messages


def test_delegated_agent_user_and_assistant_turns_are_removed_on_next_fresh_run(monkeypatch):
    """When agent_a delegates to team member agent_b during a task, BOTH agent_b's
    user prompt (via _add_to_chat_history_if_not_duplicate) and assistant reply
    are attributed to the run and cleaned on the next fresh run, while an unrelated
    direct agent_b.chat() outside the task survives."""
    from praisonaiagents import AgentTeam
    from praisonaiagents.model_harness import ScriptedModel

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model_b = ScriptedModel([
        "direct-b-reply",
        "delegated-b-reply-run1",
        "delegated-b-reply-run2",
    ])
    agent_a = Agent(name="lead", instructions="x", output="silent")
    agent_b = Agent(name="specialist", instructions="x", llm=model_b, output="silent")

    # Direct chat on agent_b before the team runs must survive fresh team runs.
    agent_b.chat("DIRECT_B_KEEP_ME")

    call_no = 0

    def fake_lead_chat(prompt, **kwargs):
        nonlocal call_no
        call_no += 1
        sub_reply = agent_b.chat(f"DELEGATED_SECRET_RUN_{call_no}")
        agent_a._append_to_chat_history({"role": "user", "content": prompt})
        return f"lead:{sub_reply}"

    monkeypatch.setattr(agent_a, "chat", fake_lead_chat)

    t1 = Task(name="t1", description="lead task", expected_output="out", agent=agent_a)
    team = AgentTeam(agents=[agent_a, agent_b], tasks=[t1], output="silent")

    team.start("run-1")
    team.start("run-2")

    # Request index 2 on model_b is run 2's delegated call: it must see the
    # pre-existing direct chat on agent_b, and must NOT see either the user
    # prompt or assistant reply from run 1's delegated call.
    run2_b_messages = " | ".join(
        m["content"] for m in model_b.requests[2].messages if m["role"] != "system"
    )
    assert "DIRECT_B_KEEP_ME" in run2_b_messages
    assert "direct-b-reply" in run2_b_messages
    assert "DELEGATED_SECRET_RUN_1" not in run2_b_messages
    assert "delegated-b-reply-run1" not in run2_b_messages

    # Also verify agent_b.chat_history itself has no orphaned run-1 user prompt.
    b_contents = [m["content"] for m in agent_b.chat_history]
    assert "DIRECT_B_KEEP_ME" in b_contents
    assert "DELEGATED_SECRET_RUN_1" not in b_contents
    assert "delegated-b-reply-run1" not in b_contents


def test_mid_task_compaction_of_run_messages_is_removed_on_next_fresh_run(monkeypatch):
    """A compaction summary replacing only Run 1's own messages is removed on Run 2 (fresh=True)."""
    from praisonaiagents import AgentTeam

    agent = Agent(name="worker", instructions="x", output="silent")

    def fake_chat(prompt, **kwargs):
        label = kwargs.get("task_name") or prompt
        if label == "t2" and any(m["content"] == "t1-run1" for m in agent.chat_history):
            # Mid-task compaction replaces Task 1's run-owned message with a summary.
            agent._replace_chat_history([{"role": "system", "content": "[Summary] of t1-run1"}])
            agent._append_to_chat_history({"role": "user", "content": "t2-run1"})
            return "done:t2-run1"
        tag = f"{label}-run1" if "RUN_1" in prompt else f"{label}-run2"
        agent._append_to_chat_history({"role": "user", "content": tag})
        return f"done:{tag}"

    monkeypatch.setattr(agent, "chat", fake_chat)

    t1 = Task(name="t1", description="first", expected_output="out", agent=agent)
    t2 = Task(name="t2", description="second", expected_output="out", agent=agent)
    team = AgentTeam(agents=[agent], tasks=[t1, t2], output="silent")

    team.start("RUN_1")
    assert _texts(agent) == ["[Summary] of t1-run1", "t2-run1"]

    # Run 2 (fresh=True) must drop both the compaction summary and t2-run1.
    team.start("RUN_2")
    assert _texts(agent) == ["t1-run2", "t2-run2"]


def test_resumed_run_compaction_of_prior_run_messages_is_removed_on_next_fresh_run():
    """With fresh=False, compacting prior run messages attributes the summary to the run."""
    agent, runs = Agent(name="worker", instructions="x", output="silent"), {}

    with _run_histories(lambda: [agent], runs, fresh=True, per_step=True) as tracker:
        with tracker.step(agent):
            agent._append_to_chat_history({"role": "user", "content": "run1-msg"})

    with _run_histories(lambda: [agent], runs, fresh=False, per_step=True) as tracker:
        with tracker.step(agent):
            agent._replace_chat_history([{"role": "system", "content": "[Summary] of run1"}])
            agent._append_to_chat_history({"role": "user", "content": "resumed-msg"})

    assert _texts(agent) == ["[Summary] of run1", "resumed-msg"]

    with _run_histories(lambda: [agent], runs, fresh=True, per_step=True) as tracker:
        with tracker.step(agent):
            agent._append_to_chat_history({"role": "user", "content": "run3-msg"})

    assert _texts(agent) == ["run3-msg"]


def test_mid_task_compaction_folding_preexisting_direct_chat_keeps_summary(monkeypatch):
    """When compaction folds a pre-existing direct chat message into a summary,
    the summary stays unattributed and survives the next fresh run."""
    from praisonaiagents import AgentTeam

    agent = Agent(name="worker", instructions="x", output="silent")
    _say(agent, "direct-keep", "direct-older")

    def fake_chat(prompt, **kwargs):
        label = kwargs.get("task_name") or prompt
        if label == "t2" and any(m["content"] == "t1-run1" for m in agent.chat_history):
            # Fold pre-existing "direct-older" together with "t1-run1" into [Summary]
            # placed after surviving "direct-keep".
            agent._replace_chat_history([
                agent.chat_history[0],
                {"role": "system", "content": "[Summary] direct-older + t1-run1"},
            ])
            agent._append_to_chat_history({"role": "user", "content": "t2-run1"})
            return "done:t2-run1"
        tag = f"{label}-run1" if "RUN_1" in prompt else f"{label}-run2"
        agent._append_to_chat_history({"role": "user", "content": tag})
        return f"done:{tag}"

    monkeypatch.setattr(agent, "chat", fake_chat)

    t1 = Task(name="t1", description="first", expected_output="out", agent=agent)
    t2 = Task(name="t2", description="second", expected_output="out", agent=agent)
    team = AgentTeam(agents=[agent], tasks=[t1, t2], output="silent")

    team.start("RUN_1")
    assert _texts(agent) == ["direct-keep", "[Summary] direct-older + t1-run1", "t2-run1"]

    # Run 2 (fresh=True) must drop t2-run1 while preserving direct-keep and [Summary].
    team.start("RUN_2")
    assert _texts(agent) == [
        "direct-keep",
        "[Summary] direct-older + t1-run1",
        "t1-run2",
        "t2-run2",
    ]


def test_empty_adopt_fork_marks_seen_keys_so_concurrent_direct_chat_is_not_swept():
    """An empty/rolled-back _adopt_fork must still mark seen_keys so step()'s
    fallback diff does not sweep a concurrent direct agent.chat() message."""
    import threading

    agent, runs = Agent(name="worker", instructions="x", output="silent"), {}
    _say(agent, "before")
    known = {id(m): m for m in agent.chat_history}
    fork = agent._fork_history()  # fork adds zero turns (e.g. rolled-back parallel task)

    with _run_histories(lambda: [agent], runs, fresh=True, per_step=True) as tracker:
        with tracker.step(agent):
            # Simulate a concurrent direct chat on another thread (no _ACTIVE_RUN_STEP).
            t = threading.Thread(
                target=lambda: agent._append_to_chat_history(
                    {"role": "user", "content": "concurrent-direct-chat"}
                )
            )
            t.start()
            t.join()
            agent._adopt_fork(fork, known)

    assert _texts(agent) == ["before", "concurrent-direct-chat"]

    # Next fresh run must NOT drop the concurrent direct chat message.
    with _run_histories(lambda: [agent], runs, fresh=True, per_step=True) as tracker:
        with tracker.step(agent):
            agent._append_to_chat_history({"role": "user", "content": "run2-msg"})

    assert _texts(agent) == ["before", "concurrent-direct-chat", "run2-msg"]


def test_handler_only_team_task_tracks_agent_history_across_sync_and_async_runs():
    """Handler-only team tasks calling agent.chat/achat must be scoped to the run
    so run-1 messages do not leak into run-2 (while pre-existing direct chat stays)."""
    import asyncio
    from praisonaiagents import AgentTeam

    # Sync start() path
    worker = Agent(name="worker", instructions="x", output="silent")
    _say(worker, "direct-keep")
    run_no = {"n": 0}

    def sync_handler(_ctx):
        run_no["n"] += 1
        worker._append_to_chat_history({"role": "user", "content": f"sync-handler-run-{run_no['n']}"})
        return f"ok-{run_no['n']}"

    t_sync = Task(name="h_sync", description="run handler", expected_output="out", handler=sync_handler)
    team_sync = AgentTeam(agents=[worker], tasks=[t_sync], output="silent")
    team_sync.start()
    assert _texts(worker) == ["direct-keep", "sync-handler-run-1"]
    team_sync.start()
    assert _texts(worker) == ["direct-keep", "sync-handler-run-2"]

    # Async astart() path
    async_worker = Agent(name="async_worker", instructions="x", output="silent")
    _say(async_worker, "async-direct-keep")
    async_run_no = {"n": 0}

    async def async_handler(_ctx):
        async_run_no["n"] += 1
        async_worker._append_to_chat_history(
            {"role": "user", "content": f"async-handler-run-{async_run_no['n']}"}
        )
        return f"aok-{async_run_no['n']}"

    t_async = Task(name="h_async", description="run async handler", expected_output="out", handler=async_handler)
    team_async = AgentTeam(agents=[async_worker], tasks=[t_async], output="silent")
    asyncio.run(team_async.astart())
    assert _texts(async_worker) == ["async-direct-keep", "async-handler-run-1"]
    asyncio.run(team_async.astart())
    assert _texts(async_worker) == ["async-direct-keep", "async-handler-run-2"]

