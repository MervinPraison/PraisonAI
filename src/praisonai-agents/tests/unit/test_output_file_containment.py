"""Task and Workflow step output_file writes must stay inside the project root."""

import asyncio
import os
import threading

import pytest
from praisonaiagents import (
    Agent,
    AgentTeam,
    StepResult,
    Task,
    Workflow,
    WorkflowContext,
)
from praisonaiagents.agent.turn_lock import serial_aturn
from praisonaiagents.config import OutputConfig


@pytest.fixture
def root(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("PRAISONAI_PROJECT_ROOT", raising=False)
    return work


def _team(output_file, create_directory=True):
    agent = Agent(name="a", instructions="test")
    task = Task(
        description="d",
        expected_output="e",
        agent=agent,
        output_file=output_file,
        create_directory=create_directory,
    )
    return AgentTeam(agents=[agent], tasks=[task]), task


def _workflow(output_file):
    def generate(ctx: WorkflowContext) -> StepResult:
        return StepResult(output="report")

    return Workflow(steps=[Task(name="gen", handler=generate, output_file=output_file)])


@pytest.fixture
def output_agent(root, monkeypatch):
    home = root.parent / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    return Agent(instructions="test", output=OutputConfig(output_file="report.txt"))


@pytest.mark.asyncio
async def test_agent_astart_writes_final_output_off_loop(root, output_agent, monkeypatch):
    agent = output_agent
    target = root / "report.txt"
    loop_thread = threading.get_ident()
    write = agent._save_output_to_file
    write_threads = []

    async def respond(self, prompt, **kwargs):
        return prompt

    def record_write(text):
        write_threads.append(threading.get_ident())
        return write(text)

    monkeypatch.setattr(Agent, "_achat_impl", respond)
    monkeypatch.setattr(agent, "_save_output_to_file", record_write)
    assert await agent.arun("silent") == "silent"
    assert await agent.astart("streaming", stream=True) == "streaming"
    assert target.read_text(encoding="utf-8") == "streaming"
    assert await agent.astart("héllo 世界", stream=False) == "héllo 世界"
    assert len(write_threads) == 2
    assert loop_thread not in write_threads
    assert target.read_text(encoding="utf-8") == "héllo 世界"


@pytest.mark.asyncio
async def test_agent_astart_cancelled_model_does_not_write_output(root, output_agent, monkeypatch):
    agent = output_agent
    started = asyncio.Event()
    recovered = asyncio.Event()

    async def respond(self, prompt, **kwargs):
        if prompt == "follow-up":
            return None
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            recovered.set()
            return "discarded"

    monkeypatch.setattr(Agent, "achat", respond)
    task = asyncio.create_task(agent.astart("cancel me", stream=False))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(recovered.wait(), timeout=2)
    assert await agent.astart("follow-up", stream=False) is None
    assert not (root / "report.txt").exists()


@pytest.mark.asyncio
async def test_agent_astart_cancelled_before_worker_starts_skips_write(root, output_agent, monkeypatch):
    loop = asyncio.get_running_loop()
    queued = asyncio.Event()
    pending = loop.create_future()
    submissions = []

    async def respond(self, prompt, **kwargs):
        return prompt

    def delay_worker(executor, worker, *args):
        submissions.append((worker, args))
        queued.set()
        return pending

    monkeypatch.setattr(Agent, "achat", respond)
    monkeypatch.setattr(loop, "run_in_executor", delay_worker)
    task = asyncio.create_task(output_agent.astart("discarded", stream=False))
    await asyncio.wait_for(queued.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    ((worker, args),) = submissions
    assert pending.cancelled()
    worker(*args)
    assert not (root / "report.txt").exists()


@pytest.mark.asyncio
async def test_agent_astart_in_flight_write_cannot_overwrite_next_result(root, output_agent, monkeypatch):
    agent = output_agent
    loop = asyncio.get_running_loop()
    writing = asyncio.Event()
    second_started = asyncio.Event()
    release = threading.Event()
    write = agent._save_output_to_file

    async def respond(self, prompt, **kwargs):
        if prompt == "second":
            second_started.set()
        return prompt

    def delay_first_write(text):
        if text == "first":
            loop.call_soon_threadsafe(writing.set)
            assert release.wait(timeout=2)
        return write(text)

    monkeypatch.setattr(Agent, "achat", respond)
    monkeypatch.setattr(agent, "_save_output_to_file", delay_first_write)

    @serial_aturn
    async def enclosing_turn(agent):
        return await agent.astart("first", stream=False)

    first = asyncio.create_task(enclosing_turn(agent))
    try:
        await asyncio.wait_for(writing.wait(), timeout=2)
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        second = asyncio.create_task(agent.astart("second", stream=False))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(second_started.wait(), timeout=0.05)
        assert not first.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert await second == "second"
    assert (root / "report.txt").read_text(encoding="utf-8") == "second"


@pytest.mark.asyncio
async def test_agent_astart_nested_hard_timeout_keeps_write_order(root, output_agent, monkeypatch):
    agent = output_agent
    loop = asyncio.get_running_loop()
    first_writing = asyncio.Event()
    extra_submission = asyncio.Event()
    waiting_answer = asyncio.Event()
    release = threading.Event()
    write = agent._save_output_to_file
    submit = loop.run_in_executor
    submissions = []

    async def respond(self, prompt, **kwargs):
        if prompt == "discarded":
            waiting_answer.set()
        return prompt

    async def expire_after_write(tasks, *, timeout):
        await first_writing.wait()
        return set(), tasks

    def pause_first_write(text):
        if text == "first":
            loop.call_soon_threadsafe(first_writing.set)
            assert release.wait(timeout=5)
        return write(text)

    def record_submit(executor, worker, *args):
        submissions.append(worker)
        if len(submissions) > 1:
            extra_submission.set()
        return submit(executor, worker, *args)

    monkeypatch.setattr(Agent, "achat", respond)
    monkeypatch.setattr(asyncio, "wait", expire_after_write)
    monkeypatch.setattr(agent, "_save_output_to_file", pause_first_write)
    monkeypatch.setattr(loop, "run_in_executor", record_submit)

    @serial_aturn
    async def enclosing_turn(agent):
        return await agent.astart("first", stream=False, return_outcome=True, timeout=1)

    try:
        outcome = await asyncio.wait_for(enclosing_turn(agent), timeout=2)
        assert outcome.reason == "hard_timeout"
        waiting = asyncio.create_task(agent.astart("discarded", stream=False))
        try:
            await asyncio.wait_for(waiting_answer.wait(), timeout=2)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(extra_submission.wait(), timeout=0.1)
        finally:
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiting, timeout=2)

        second = asyncio.create_task(agent.astart("second", stream=False))
    finally:
        release.set()
    assert await second == "second"
    assert len(submissions) == 2
    assert (root / "report.txt").read_text(encoding="utf-8") == "second"


def test_task_output_file_traversal_blocked(root):
    team, task = _team("../escaped/out.txt")
    team.save_output_to_file(task, "PWNED")
    assert not (root.parent / "escaped").exists()


def test_task_output_file_symlink_escape_blocked(root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, root / "link")
    team, task = _team("link/out.txt")
    team.save_output_to_file(task, "PWNED")
    assert not (outside / "out.txt").exists()


def test_task_output_file_inside_root(root):
    team, task = _team("sub/out.txt")
    team.save_output_to_file(task, "héllo 世界")
    assert (root / "sub" / "out.txt").read_text(encoding="utf-8") == "héllo 世界"

    team, task = _team(str(root / "abs.txt"))
    team.save_output_to_file(task, "ok")
    assert (root / "abs.txt").read_text() == "ok"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_task_output_file_overwrite_preserves_permissions(root):
    target = root / "shared.txt"
    target.write_text("old")
    os.chmod(target, 0o644)
    team, task = _team("shared.txt")
    team.save_output_to_file(task, "new")
    assert target.read_text() == "new"
    assert target.stat().st_mode & 0o777 == 0o644


@pytest.mark.skipif(os.name == "nt", reason="POSIX hardlinks")
def test_task_output_file_hardlink_does_not_write_outside(root, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    os.link(outside, root / "linked.txt")
    team, task = _team("linked.txt")
    team.save_output_to_file(task, "PWNED")
    assert (root / "linked.txt").read_text() == "PWNED"
    assert outside.read_text() == "secret"


@pytest.mark.skipif(os.name == "nt", reason="POSIX hardlinks")
def test_task_output_file_hardlink_keeps_mode_under_umask(root, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    os.chmod(outside, 0o664)
    os.link(outside, root / "linked.txt")
    team, task = _team("linked.txt")
    old_umask = os.umask(0o077)
    try:
        team.save_output_to_file(task, "new")
    finally:
        os.umask(old_umask)
    assert (root / "linked.txt").stat().st_mode & 0o777 == 0o664
    assert outside.read_text() == "secret"


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX permission bits")
def test_task_output_file_overwrite_in_readonly_directory(root):
    (root / "ro").mkdir()
    target = root / "ro" / "out.txt"
    target.write_text("old")
    os.chmod(root / "ro", 0o555)
    try:
        team, task = _team("ro/out.txt")
        team.save_output_to_file(task, "new")
    finally:
        os.chmod(root / "ro", 0o755)
    assert target.read_text() == "new"


def test_task_output_file_respects_create_directory(root):
    team, task = _team("missing/out.txt", create_directory=False)
    team.save_output_to_file(task, "ok")
    assert not (root / "missing").exists()


def test_task_output_file_project_root_override(root, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_PROJECT_ROOT", str(tmp_path))
    team, task = _team(str(tmp_path / "shared" / "out.txt"))
    team.save_output_to_file(task, "ok")
    assert (tmp_path / "shared" / "out.txt").read_text() == "ok"


def test_workflow_output_file_input_traversal_blocked(root):
    _workflow("reports/{{input}}.md").start("../../x")
    assert not (root.parent / "x.md").exists()

    _workflow("reports/{{input}}.md").start("ok")
    assert (root / "reports" / "ok.md").read_text() == "report"


def test_workflow_async_output_file_input_traversal_blocked(root):
    asyncio.run(_workflow("reports/{{input}}.md").arun("../../x"))
    assert not (root.parent / "x.md").exists()

    asyncio.run(_workflow("reports/{{input}}.md").arun("ok"))
    assert (root / "reports" / "ok.md").read_text() == "report"


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
def test_task_output_file_traversal_blocked_real_run(root, monkeypatch):
    # Stub the model so the task completes and the save path really runs; a
    # live call against a blocked network failed the task before any save.
    monkeypatch.setattr(Agent, "chat", lambda self, *a, **k: "report")
    team, task = _team("../escaped.txt")
    team.start()
    assert task.result is not None and "report" in str(task.result.raw)
    assert not (root.parent / "escaped.txt").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX hardlinks")
def test_task_output_file_hardlink_group_kept_or_bits_dropped(root, tmp_path, monkeypatch):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    os.chmod(outside, 0o660)
    os.link(outside, root / "linked.txt")

    def deny(*args):
        raise PermissionError

    monkeypatch.setattr(os, "fchown", deny)
    team, task = _team("linked.txt")
    team.save_output_to_file(task, "new")
    assert (root / "linked.txt").read_text() == "new"
    assert (root / "linked.txt").stat().st_mode & 0o777 == 0o600
    assert outside.read_text() == "secret"
