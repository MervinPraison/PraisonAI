from types import SimpleNamespace

import pytest

NAMES = ["Ada", "Bob", "Chip"]


def _make_team():
    from praisonaiagents import Agent, AgentTeam, Task

    writer = Agent(name="Writer", instructions="Write")
    task = Task(
        description="Write a short bio for {{name}}",
        expected_output="A concise bio for {{name}}",
        agent=writer,
    )
    return AgentTeam(agents=[writer], tasks=[task], process="sequential")


def test_start_for_each_maps_inputs(monkeypatch):
    team = _make_team()
    seen = []

    def fake_start(**kwargs):
        # Capture the interpolated variables applied for this item
        seen.append(dict(team.variables))
        return f"bio for {team.variables.get('name')}"

    monkeypatch.setattr(team, "start", fake_start)

    result = team.start_for_each(inputs=[{"name": "Ada"}, {"name": "Bob"}])

    assert result["total"] == 2
    assert result["succeeded"] == 2
    assert result["failed"] == 0
    assert result["outputs"] == ["bio for Ada", "bio for Bob"]
    assert [item["index"] for item in result["items"]] == [0, 1]
    assert seen == [{"name": "Ada"}, {"name": "Bob"}]
    assert result["batch_id"].startswith("batch_")


def test_template_immutability(monkeypatch):
    team = _make_team()
    original = next(iter(team.tasks.values())).description
    monkeypatch.setattr(team, "start", lambda **k: "ok")

    team.start_for_each(inputs=[{"name": "Ada"}, {"name": "Bob"}])

    assert next(iter(team.tasks.values())).description == original
    assert team.variables == {}


def test_continue_on_error(monkeypatch):
    team = _make_team()

    def fake_start(**kwargs):
        if team.variables.get("name") == "Bob":
            raise RuntimeError("boom")
        return "ok"

    monkeypatch.setattr(team, "start", fake_start)

    result = team.start_for_each(
        inputs=[{"name": "Ada"}, {"name": "Bob"}, {"name": "Chip"}],
        on_error="continue",
    )

    assert result["succeeded"] == 2
    assert result["failed"] == 1
    assert result["items"][1]["success"] is False
    assert "boom" in result["items"][1]["error"]
    assert result["items"][2]["success"] is True


def test_fail_fast(monkeypatch):
    team = _make_team()

    def fake_start(**kwargs):
        if team.variables.get("name") == "Bob":
            raise RuntimeError("boom")
        return "ok"

    monkeypatch.setattr(team, "start", fake_start)

    with pytest.raises(RuntimeError):
        team.start_for_each(
            inputs=[{"name": "Ada"}, {"name": "Bob"}, {"name": "Chip"}],
            on_error="fail_fast",
        )


def test_empty_inputs(monkeypatch):
    team = _make_team()
    called = []
    monkeypatch.setattr(team, "start", lambda **k: called.append(1))

    result = team.start_for_each(inputs=[])

    assert result["total"] == 0
    assert result["succeeded"] == 0
    assert result["outputs"] == []
    assert called == []


def test_invalid_on_error():
    team = _make_team()
    with pytest.raises(ValueError):
        team.start_for_each(inputs=[{"name": "Ada"}], on_error="nope")


def test_invalid_input_item_continue(monkeypatch):
    team = _make_team()
    monkeypatch.setattr(team, "start", lambda **k: "ok")

    result = team.start_for_each(inputs=[123, {"name": "Ada"}], on_error="continue")

    assert result["items"][0]["success"] is False
    assert "must be a dict" in result["items"][0]["error"]
    assert result["items"][1]["success"] is True


def test_invalid_input_item_fail_fast():
    team = _make_team()
    with pytest.raises(ValueError):
        team.start_for_each(inputs=[123], on_error="fail_fast")


def test_two_item_lifecycle_reset(monkeypatch):
    """Regression: without resetting task state, item 2 would reuse item 1's
    completed result. Exercise the real task loop by stubbing execute_task."""
    team = _make_team()
    task = next(iter(team.tasks.values()))
    original_status = task.status

    calls = []

    class _Output:
        def __init__(self, raw):
            self.raw = raw
            self.description = task.description

    def fake_execute_task(task_id):
        name = team.tasks[task_id].variables.get("name")
        calls.append(name)
        return _Output(f"bio for {name}")

    monkeypatch.setattr(team, "execute_task", fake_execute_task)
    monkeypatch.setattr(team, "completion_checker", lambda t, r: True)

    result = team.start_for_each(inputs=[{"name": "Ada"}, {"name": "Bob"}])

    # Both items must actually execute (no skip due to stale "completed")
    assert calls == ["Ada", "Bob"]
    assert result["succeeded"] == 2
    # Task run state restored after the batch
    assert task.status == original_status
    assert task.variables in (None, {})


def test_astart_for_each_maps_inputs(monkeypatch):
    import asyncio

    team = _make_team()

    async def fake_astart(**kwargs):
        return f"bio for {team.variables.get('name')}"

    monkeypatch.setattr(team, "astart", fake_astart)

    result = asyncio.run(
        team.astart_for_each(inputs=[{"name": "Ada"}, {"name": "Bob"}])
    )

    assert result["outputs"] == ["bio for Ada", "bio for Bob"]
    assert result["succeeded"] == 2


@pytest.fixture
def model_requests(monkeypatch):
    """A scripted model; the list holds the messages of each request it got."""
    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.types.chat import ChatCompletion

    requests = []

    def reply(self, **kwargs):
        requests.append(str([m for m in kwargs["messages"] if m["role"] != "system"]))
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": f"reply {len(requests)}"}}],
        })

    async def areply(self, **kwargs):
        return reply(self, **kwargs)

    monkeypatch.setattr(Completions, "create", reply)
    monkeypatch.setattr(AsyncCompletions, "create", areply)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")  # chat completions, never reached
    return requests


def _run_batch(team, use_async):
    import asyncio

    items = [{"name": name} for name in NAMES]
    result = asyncio.run(team.astart_for_each(items)) if use_async else team.start_for_each(items)
    assert [item["error"] for item in result["items"]] == [None] * len(NAMES)


@pytest.mark.parametrize("use_async", [False, True])
def test_items_do_not_see_each_others_messages(model_requests, use_async):
    team = _make_team()
    team.agents[0].chat_history = [{"role": "user", "content": "before the batch"}]
    _run_batch(team, use_async)

    assert len(model_requests) == 3
    for name, sent in zip(NAMES, model_requests):
        assert [n for n in NAMES if n in sent] == [name]
        assert "before the batch" in sent
    assert [m["content"] for m in team.agents[0].chat_history] == ["before the batch"]


@pytest.mark.parametrize("use_async", [False, True])
def test_items_are_separate_for_an_agent_the_first_item_creates(model_requests, use_async):
    from praisonaiagents import Agent, AgentTeam, Task

    task = Task(description="Write a short bio for {{name}}", expected_output="A bio",
                agent_config={"name": "Writer", "role": "Writer", "goal": "Write", "backstory": "b"})
    team = AgentTeam(agents=[Agent(name="Editor", instructions="Edit")], tasks=[task])
    team.memory = None  # read for the new agent, and not set by the team itself
    _run_batch(team, use_async)

    assert [[n for n in NAMES if n in sent] for sent in model_requests] == [["Ada"], ["Bob"], ["Chip"]]
    assert task.agent.chat_history == []


@pytest.mark.parametrize("use_async", [False, True])
def test_a_session_saves_the_turns_of_a_batch(model_requests, tmp_path, monkeypatch, use_async):
    from praisonaiagents import AgentTeam, Session, Task
    from praisonaiagents.session import store

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(store, "_default_store", store.DefaultSessionStore(session_dir=str(tmp_path / "s")))
    # Only the session store is asked for saved history, not a vector store.
    monkeypatch.setattr(Session, "memory", property(lambda self: SimpleNamespace(search_short_term=lambda **k: [])))
    session = Session(session_id="batch")
    writer = session.Agent(name="Writer", instructions="Write", memory=False)
    task = Task(description="Write a short bio for {{name}}", expected_output="A bio", agent=writer)
    _run_batch(AgentTeam(agents=[writer], tasks=[task]), use_async)
    session.save_state({"done": True})

    resumed = Session(session_id="batch").Agent(name="Writer", instructions="Write", memory=False)
    history = resumed.chat_history
    assert len(history) == 6
    assert [n for m in history if m["role"] == "user" for n in NAMES if n in m["content"]] == NAMES
    assert [m["content"] for m in history if m["role"] == "assistant"] == ["reply 1", "reply 2", "reply 3"]
