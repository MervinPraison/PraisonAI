"""A finished background job starts one new turn in the chat it came from (#8562)."""

import asyncio
import threading
import time
from contextlib import asynccontextmanager

import pytest

from praisonai_bot.bots._admission import AdmissionRejected
from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.bots.delivery import DeliveryRouter
from praisonaiagents.session.context import clear_gateway_loop, get_outbound_messenger

JOB = {"job_id": "j1", "fallback": "raw result"}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    yield
    clear_gateway_loop()


class _NoLimit:
    async def acquire(self, channel_id):
        pass


class _Bot:
    _rate_limiter = _NoLimit()

    def __init__(self):
        self.sent = []

    async def send_message(self, channel_id, text, thread_id=None):
        self.sent.append((channel_id, text, thread_id))


class _Registry:
    def __init__(self, bot):
        self.bot = bot

    def get_bot(self, platform):
        return self.bot if platform == "telegram" else None

    def list_bots(self):
        return ["telegram"]


def search():
    """A tool that every policy here allows."""


def shell():
    """A tool that ``_SearchOnly`` withholds."""


class _SearchOnly:
    def filter_tools(self, tools):
        return [tool for tool in tools if tool is search]


class _Agent:
    """Answers with ``answers`` in turn, then "ok". ``during`` runs inside each turn."""

    name = "a"

    def __init__(self, *answers, during=None):
        self.answers = list(answers)
        self.during = during
        self.chat_history = []
        self.tools = [search, shell]
        self.prompts, self.seen_tools, self.seen_history, self.messengers = [], [], [], []

    def chat(self, prompt, cancel_token=None):
        self.prompts.append(prompt)
        self.seen_tools.append(list(self.tools))
        self.seen_history.append(list(self.chat_history))
        self.messengers.append(get_outbound_messenger())
        if self.during is not None:
            self.during(prompt, cancel_token)
        answer = self.answers.pop(0) if self.answers else "ok"
        if isinstance(answer, BaseException):
            raise answer
        self.chat_history = [
            *self.chat_history,
            {"role": "user", "content": prompt}, {"role": "assistant", "content": answer},
        ]
        return answer


def _session():
    bot = _Bot()
    return BotSessionManager(platform="telegram", delivery_router=DeliveryRouter(_Registry(bot))), bot


async def _launch(manager, agent, **kwargs):
    """Run the turn that launches the job and return its messenger."""
    kwargs = {"chat_id": "123", "thread_id": "9", **kwargs}
    await manager.chat(agent, "u1", "start the job", **kwargs)
    return agent.messengers[-1]


async def _settle(manager):
    while manager._job_turn_tasks:
        await asyncio.wait_for(asyncio.gather(*manager._job_turn_tasks), 10)


def _continue_once(agent, before=None):
    """One launching turn and one continuation. Returns what the chat was sent."""
    async def run():
        manager, bot = _session()
        messenger = await _launch(manager, agent)
        if before is not None:
            before(manager)
        assert await messenger.continue_turn("job done", **JOB) is True
        await _settle(manager)
        return bot.sent

    return asyncio.run(run())


def test_one_turn_in_the_same_session_with_the_same_policy_and_profile():
    async def run():
        manager, bot = _session()
        agent = _Agent("started", "all done")
        manager.set_profile_namespace("acme", agent)
        messenger = await _launch(manager, agent, tool_policy=_SearchOnly())
        assert await messenger.continue_turn("job done", **JOB) is True
        await _settle(manager)
        return manager, bot, agent

    manager, bot, agent = asyncio.run(run())
    assert agent.prompts == ["start the job", "job done"]
    assert agent.seen_tools == [[search], [search]]
    assert agent.tools == [search, shell]
    assert [m["content"] for m in agent.seen_history[1]] == ["start the job", "started"]
    assert len(manager._histories["profile:acme:u1"]) == 4
    assert "u1" not in manager._histories
    assert bot.sent == [("123", "all done", "9")]


def test_it_waits_behind_a_running_turn():
    entered, release = threading.Event(), threading.Event()

    def during(prompt, _):
        if prompt == "another question":
            entered.set()
            assert release.wait(5)

    async def run():
        manager, bot = _session()
        agent = _Agent(during=during)
        messenger = await _launch(manager, agent)
        running = asyncio.create_task(
            manager.chat(agent, "u1", "another question", chat_id="123", thread_id="9")
        )
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            # Accepted at once, although the turn cannot start yet.
            assert await asyncio.wait_for(messenger.continue_turn("job done", **JOB), 1) is True
            await asyncio.sleep(0.1)
            assert agent.prompts == ["start the job", "another question"]
        finally:
            release.set()
        await running
        await _settle(manager)
        return agent.prompts, bot.sent

    prompts, sent = asyncio.run(run())
    assert prompts == ["start the job", "another question", "job done"]
    assert sent == [("123", "ok", "9")]


def test_a_stopped_turn_sends_nothing():
    running = threading.Event()

    def during(prompt, cancel_token):
        if prompt == "job done":
            running.set()
            deadline = time.monotonic() + 5
            while not cancel_token.is_set():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            raise InterruptedError("stopped")

    async def run():
        manager, bot = _session()
        messenger = await _launch(manager, _Agent(during=during))
        assert await messenger.continue_turn("job done", **JOB) is True
        assert await asyncio.to_thread(running.wait, 5)
        assert manager.cancel_run("u1", chat_id="123") is True
        await _settle(manager)
        return bot.sent

    assert asyncio.run(run()) == []


def test_a_stale_launching_turn_starts_nothing():
    from praisonaiagents.agent.interrupt import InterruptController

    async def run():
        manager, _ = _session()
        agent = _Agent()
        agent.interrupt_controller = InterruptController()
        messenger = await _launch(manager, agent)
        agent.interrupt_controller.request("user_stop_command")
        return await messenger.continue_turn("job done", **JOB), agent.prompts

    assert asyncio.run(run()) == (False, ["start the job"])


def test_a_launching_turn_that_was_stopped_starts_nothing():
    launched = []

    def during(prompt, cancel_token):
        launched.append(get_outbound_messenger())
        cancel_token.request("user_stop_command")  # as ``/stop`` does
        raise InterruptedError("stopped")

    async def run():
        manager, bot = _session()
        agent = _Agent(during=during)
        with pytest.raises(InterruptedError):
            await _launch(manager, agent)
        started = await launched[0].continue_turn("job done", **JOB)
        # The job itself was not stopped: its result may still be sent as text.
        assert (await launched[0].send("origin", "raw result")).ok
        return started, agent.prompts, bot.sent

    assert asyncio.run(run()) == (False, ["start the job"], [("123", "raw result", "9")])


def test_nothing_starts_or_is_sent_for_a_user_without_access():
    async def run():
        manager, bot = _session()
        agent = _Agent()
        messenger = await _launch(manager, agent)
        manager.cancel_runs_where(lambda user, chat: (user, chat) == ("u1", "123"))
        # Handled: with ``False`` the caller would send the result as text.
        assert await messenger.continue_turn("job done", **JOB) is True
        await _settle(manager)
        return agent.prompts, bot.sent

    assert asyncio.run(run()) == (["start the job"], [])


def test_a_failed_turn_is_not_kept_for_a_replay(tmp_path):
    from praisonai_bot.bots._dlq import InboundDLQ

    dlq = InboundDLQ(path=str(tmp_path / "dlq.sqlite"))
    agent = _Agent("started", RuntimeError("provider down"))
    _continue_once(agent, before=lambda manager: setattr(manager, "_dlq", dlq))
    assert len(agent.prompts) == 2
    assert dlq.size() == 0


def test_a_reset_conversation_starts_nothing():
    async def run():
        manager, _ = _session()
        agent = _Agent()
        messenger = await _launch(manager, agent)
        manager.reset("u1")  # /new
        return await messenger.continue_turn("job done", **JOB), agent.prompts, manager._histories

    assert asyncio.run(run()) == (False, ["start the job"], {})


def test_a_reset_during_the_turn_is_not_undone():
    entered, release = threading.Event(), threading.Event()

    def during(prompt, _):
        if prompt == "job done":
            entered.set()
            assert release.wait(5)

    async def run():
        manager, bot = _session()
        messenger = await _launch(manager, _Agent(during=during))
        assert await messenger.continue_turn("job done", **JOB) is True
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert manager.reset("u1") is True
        finally:
            release.set()
        await _settle(manager)
        return manager._histories, bot.sent

    assert asyncio.run(run()) == ({}, [("123", "ok", "9")])


@pytest.mark.parametrize("scope", ["per_user", "per_chat"])
def test_a_reset_while_the_save_runs_is_not_undone(scope):
    async def run():
        manager, _ = _session()
        manager._session_scope = scope
        messenger = await _launch(manager, _Agent(), chat_id="-100123")
        save = manager._save_history

        def reset_then_save(user_id, history, **route):
            manager.reset(user_id, **route)  # /new, between the check and the write
            save(user_id, history, **route)

        manager._save_history = reset_then_save
        assert await messenger.continue_turn("job done", **JOB) is True
        await _settle(manager)
        return manager._histories

    assert asyncio.run(run()) == {}


def _restart(manager):
    manager._delivery_router = None  # as the gateway does when it stops a channel


@pytest.mark.parametrize("end", [lambda manager: manager.reset("u1"), _restart])
def test_a_reset_or_restart_while_the_turn_waits_sends_the_result_as_text(end):
    entered, release = threading.Event(), threading.Event()

    def during(prompt, _):
        if prompt == "a long one":
            entered.set()
            assert release.wait(5)

    async def run():
        manager, bot = _session()
        agent = _Agent(during=during)
        messenger = await _launch(manager, agent)
        running = asyncio.create_task(
            manager.chat(agent, "u1", "a long one", chat_id="123", thread_id="9"))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert await messenger.continue_turn("job done", **JOB) is True
            await asyncio.sleep(0.05)  # it waits for the running turn
            end(manager)
        finally:
            release.set()
        await running
        await _settle(manager)
        return agent.prompts, bot.sent

    prompts, sent = asyncio.run(run())
    assert prompts == ["start the job", "a long one"]
    assert sent == [("123", JOB["fallback"], "9")]


def test_a_stop_while_the_turn_waits_sends_the_result_as_text():
    """The job ends while the turn that launched it still runs; then comes ``/stop``."""
    waiting, release = threading.Event(), threading.Event()

    async def run():
        loop = asyncio.get_running_loop()

        def during(prompt, _):
            if prompt == "job done":
                return
            assert asyncio.run_coroutine_threadsafe(
                get_outbound_messenger().continue_turn("job done", **JOB), loop
            ).result(5)
            waiting.set()
            assert release.wait(5)

        manager, bot = _session()
        agent = _Agent(during=during)
        running = asyncio.create_task(
            manager.chat(agent, "u1", "start the job", chat_id="123", thread_id="9"))
        try:
            assert await asyncio.to_thread(waiting.wait, 5)
            await asyncio.sleep(0.05)  # the job's turn waits for the running one
            assert manager.cancel_run("u1", chat_id="123") is True
        finally:
            release.set()
        await asyncio.gather(running, return_exceptions=True)
        await _settle(manager)
        return agent.prompts, bot.sent

    prompts, sent = asyncio.run(run())
    assert prompts == ["start the job"]
    assert sent == [("123", JOB["fallback"], "9")]


def test_a_reset_and_then_a_message_that_interrupts_the_turn():
    """``busy_mode: interrupt`` keeps the cut turn in the history, but not after ``/new``."""
    entered, release = threading.Event(), threading.Event()

    def during(prompt, _):
        if prompt == "job done":
            entered.set()
            assert release.wait(5)

    async def run():
        manager, bot = _session()
        manager._busy_mode = "interrupt"
        messenger = await _launch(manager, _Agent(during=during))
        assert await messenger.continue_turn("job done", **JOB) is True
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert manager.reset("u1") is True
            assert manager.supersede_run("u1", chat_id="123", message_id="2")
        finally:
            release.set()
        await _settle(manager)
        return manager._histories, bot.sent

    assert asyncio.run(run()) == ({}, [])


def test_a_message_that_interrupts_the_turn_does_not_lose_the_result():
    entered, release = threading.Event(), threading.Event()

    def during(prompt, _):
        if prompt == "job done":
            entered.set()
            assert release.wait(5)

    async def run():
        manager, bot = _session()
        manager._busy_mode = "interrupt"
        messenger = await _launch(manager, _Agent(during=during))
        assert await messenger.continue_turn("job done", **JOB) is True
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert manager.supersede_run("u1", chat_id="123", message_id="2")
        finally:
            release.set()
        await _settle(manager)
        return bot.sent

    assert [text for _, text, _ in asyncio.run(run())] == [JOB["fallback"]]


def test_in_a_shared_chat_the_result_is_not_the_senders_message():
    async def run():
        manager, bot = _session()
        manager._session_scope = "per_chat"
        agent = _Agent()
        messenger = await _launch(manager, agent, chat_id="-100123", user_name="Alice")
        assert await messenger.continue_turn("job done", **JOB) is True
        await _settle(manager)
        return agent, bot.sent

    agent, sent = asyncio.run(run())
    assert agent.prompts == ["[Alice] start the job", "job done"]
    assert len(agent.seen_history[1]) == 2  # the shared conversation goes on
    assert sent == [("-100123", "ok", "9")]


def test_a_draining_session_starts_nothing():
    async def run():
        manager, _ = _session()
        agent = _Agent()
        messenger = await _launch(manager, agent)
        manager._draining = True
        return await messenger.continue_turn("job done", **JOB), agent.prompts

    assert asyncio.run(run()) == (False, ["start the job"])


def test_a_drain_that_begins_before_the_turn_runs_sends_the_fallback():
    async def run():
        manager, bot = _session()
        agent = _Agent()
        messenger = await _launch(manager, agent)
        assert await messenger.continue_turn("job done", **JOB) is True
        manager._draining = True  # the scheduled turn now gets RESTART_NOTICE
        await _settle(manager)
        return agent.prompts, bot.sent

    assert asyncio.run(run()) == (["start the job"], [("123", "raw result", "9")])


def test_a_drain_waits_for_the_turn_and_its_reply():
    entered, release = threading.Event(), threading.Event()

    def during(prompt, _):
        if prompt == "job done":
            entered.set()
            assert release.wait(5)

    async def run():
        manager, bot = _session()
        messenger = await _launch(manager, _Agent(during=during))
        assert await messenger.continue_turn("job done", **JOB) is True
        assert await asyncio.to_thread(entered.wait, 5)
        draining = asyncio.create_task(manager.drain(8))
        await asyncio.sleep(0.2)
        release.set()
        return await draining, bot.sent

    assert asyncio.run(run()) == (0, [("123", "ok", "9")])


@pytest.mark.parametrize("answer", [
    RuntimeError("provider down"), InterruptedError("Task interrupted: timeout"), "", "  ",
])
def test_a_turn_without_an_answer_sends_the_fallback(answer):
    assert _continue_once(_Agent("started", answer)) == [("123", "raw result", "9")]


def test_a_turn_that_is_refused_a_slot_sends_the_fallback():
    class _Full:
        @asynccontextmanager
        async def admit(self, *, session_id=""):
            raise AdmissionRejected()
            yield

    agent = _Agent()
    sent = _continue_once(agent, before=lambda manager: setattr(manager, "_admission_gate", _Full()))
    assert sent == [("123", "raw result", "9")]
    assert agent.prompts == ["start the job"]


def test_an_agent_may_stay_silent():
    assert _continue_once(_Agent("started", "NO_REPLY")) == []


def test_the_chain_limit():
    accepted = []

    async def run():
        loop = asyncio.get_running_loop()

        def during(prompt, _):  # every turn has a job that finishes
            messenger = get_outbound_messenger()
            accepted.append(asyncio.run_coroutine_threadsafe(
                messenger.continue_turn("job done", **JOB), loop
            ).result(5))

        manager, bot = _session()
        agent = _Agent(during=during)
        for _ in range(2):  # a new message starts at 0 again
            await _launch(manager, agent)
            await _settle(manager)
        return bot.sent

    sent = asyncio.run(run())
    assert accepted == ([True] * 5 + [False]) * 2
    assert len(sent) == 10


def test_turns_that_launch_several_jobs_share_the_limit():
    accepted = []

    async def run():
        loop = asyncio.get_running_loop()

        def during(prompt, _):  # every turn has three jobs that finish
            messenger = get_outbound_messenger()
            for _ in range(3):
                accepted.append(asyncio.run_coroutine_threadsafe(
                    messenger.continue_turn("job done", **JOB), loop
                ).result(5))

        manager, bot = _session()
        agent = _Agent(during=during)
        for _ in range(2):  # a new message has a limit of its own
            await _launch(manager, agent)
            await _settle(manager)
        return agent

    agent = asyncio.run(run())
    assert accepted.count(True) == 10
    assert len(agent.prompts) == 12


def test_a_route_staged_for_another_message_is_left_alone():
    """Its adapter may still be waiting between routing and its ``chat()``."""
    policy = _SearchOnly()
    managers = []
    agent = _Agent()

    def stage(manager):
        managers.append(manager)
        manager.set_profile_namespace("other", agent)
        manager.set_pending_tool_policy(agent, policy)

    _continue_once(agent, before=stage)
    [manager] = managers
    assert manager._pending_profile_namespaces == {id(agent): "other"}
    assert manager._staged_profile_namespace == "other"
    assert manager._pending_tool_policies == {id(agent): policy}
    assert set(manager._histories) == {"u1"}
    assert agent.seen_tools[1] == [search, shell]  # as in the turn that launched the job


def test_a_room_with_voices_answers_in_one_message():
    from praisonai_bot.bots._room import REPLY_TARGET, ReplyTarget

    targets = []

    async def run():
        manager, bot = _session()
        agent = _Agent(during=lambda *_: targets.append(REPLY_TARGET.get()))
        agent.voices = {"a": "telegram"}
        token = REPLY_TARGET.set(ReplyTarget("123"))
        try:
            messenger = await _launch(manager, agent)
        finally:
            REPLY_TARGET.reset(token)
        assert await messenger.continue_turn("job done", **JOB) is True
        await _settle(manager)
        return bot.sent

    assert asyncio.run(run()) == [("123", "ok", "9")]
    assert targets[0] is not None and targets[1] is None


def test_without_a_chat_nothing_starts():
    async def run():
        manager, _ = _session()
        messenger = await _launch(manager, _Agent(), chat_id="")
        assert messenger.can_continue_turn is False  # spawn_subagent refuses beforehand
        return await messenger.continue_turn("job done", **JOB)

    assert asyncio.run(run()) is False


def test_spawn_subagent_continues_the_conversation(monkeypatch):
    """The whole way: tool, job, new turn, reply. The turn may also wait for the job."""
    from praisonaiagents.background import job_manager
    from praisonaiagents.tools.subagent_tool import create_subagent_tool

    jobs = job_manager.BackgroundJobManager(max_workers=1)
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: jobs)

    class _Worker:
        def chat(self, prompt):
            return "42 pages read"

    tool = create_subagent_tool(agent_factory=lambda **kw: _Worker())
    waited = []

    def during(prompt, _):
        if prompt == "start the job":
            handle = tool["function"](task="read", background=True, continue_on_complete=True)
            assert handle["success"], handle
            waited.append(tool["result_tool"]["function"](handle["job_id"], wait=True)["status"])

    async def run():
        manager, bot = _session()
        agent = _Agent("started", "I read it", during=during)
        await asyncio.wait_for(_launch(manager, agent), 10)
        await _settle(manager)
        return agent.prompts, bot.sent

    try:
        prompts, sent = asyncio.run(run())
    finally:
        jobs.shutdown()
    assert waited == ["completed"]
    assert len(prompts) == 2 and "42 pages read" in prompts[1]
    assert sent == [("123", "I read it", "9")]


def test_in_a_direct_chat_the_turn_stays_with_the_user():
    """The adapter knows that chat 123 is direct; its id looks like that of a group."""
    async def main():
        manager, bot = _session()
        manager._platform, manager._session_scope = "discord", "per_chat"
        agent = _Agent()
        messenger = await _launch(manager, agent, chat_type="dm", thread_id="")
        assert await messenger.continue_turn("job done", **JOB)
        await _settle(manager)
        assert agent.prompts == ["start the job", "job done"]
        assert len(agent.seen_history[1]) == 2 and list(manager._histories) == ["u1"]

    asyncio.run(main())
