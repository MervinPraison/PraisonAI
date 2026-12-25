"""
Issue #3089: the default file-backed session store must persist tool-call and
tool-result turns so resuming a tool-using agent reconstructs the same message
list the model saw before — not a text-only summary of it.
"""

import functools
import tempfile

import pytest

from praisonaiagents.session.store import DefaultSessionStore, SessionMessage


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    # A failed write is salvaged in PRAISONAI_HOME, not in the store's directory.
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def temp_store():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield DefaultSessionStore(session_dir=tmpdir)


TOOL_CALLS = [
    {
        "id": "call_1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
    }
]


class TestSessionMessageToolFields:
    def test_tool_fields_round_trip(self):
        assistant = SessionMessage(role="assistant", content="", tool_calls=TOOL_CALLS)
        result = SessionMessage(role="tool", content="body", tool_call_id="call_1")

        assert SessionMessage.from_dict(assistant.to_dict()).tool_calls == TOOL_CALLS
        assert SessionMessage.from_dict(result.to_dict()).tool_call_id == "call_1"

    def test_text_turn_keeps_legacy_four_key_shape(self):
        d = SessionMessage(role="user", content="hi").to_dict()
        assert set(d.keys()) == {"role", "content", "timestamp", "metadata"}

    def test_old_format_file_loads_unchanged(self):
        msg = SessionMessage.from_dict({"role": "assistant", "content": "hello"})
        assert msg.tool_calls is None
        assert msg.tool_call_id is None
        assert msg.to_llm_message() == {"role": "assistant", "content": "hello"}


class TestResumeRoundTrip:
    def test_resume_preserves_tool_turns_in_order(self, temp_store):
        temp_store.add_user_message("s1", "read a.txt")
        temp_store.add_message("s1", "assistant", "", tool_calls=TOOL_CALLS)
        temp_store.add_message("s1", "tool", "file body", tool_call_id="call_1")
        temp_store.add_assistant_message("s1", "Here is the file.")

        history = temp_store.get_chat_history("s1")

        assert [m["role"] for m in history] == [
            "user",
            "assistant",
            "tool",
            "assistant",
        ]
        assert history[1]["tool_calls"] == TOOL_CALLS
        assert history[2]["tool_call_id"] == "call_1"
        # Text turns stay minimal — no spurious tool keys.
        assert "tool_calls" not in history[0]
        assert "tool_call_id" not in history[3]

    def test_resume_survives_new_store_instance(self, temp_store):
        temp_store.add_message("s2", "assistant", "", tool_calls=TOOL_CALLS)
        temp_store.add_message("s2", "tool", "ok", tool_call_id="call_1")

        reopened = DefaultSessionStore(session_dir=temp_store.session_dir)
        history = reopened.get_chat_history("s2")
        assert history[0]["tool_calls"] == TOOL_CALLS
        assert history[1]["tool_call_id"] == "call_1"

    def test_set_chat_history_preserves_tool_turns(self, temp_store):
        messages = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": TOOL_CALLS},
            {"role": "tool", "content": "ok", "tool_call_id": "call_1"},
        ]
        temp_store.set_chat_history("s3", messages)

        history = temp_store.get_chat_history("s3")
        assert history[1]["tool_calls"] == TOOL_CALLS
        assert history[2]["tool_call_id"] == "call_1"


class TestPersistMessageForwardsToolTurns:
    def test_persist_message_writes_tool_turns(self, temp_store):
        from praisonaiagents import Agent

        agent = Agent(name="t", instructions="t")
        agent._db = None
        agent._session_store = temp_store
        agent._session_id = "s4"

        agent._persist_message("user", "go")
        agent._persist_message("assistant", "", tool_calls=TOOL_CALLS)
        agent._persist_message("tool", "result", tool_call_id="call_1")

        history = temp_store.get_chat_history("s4")
        assert [m["role"] for m in history] == ["user", "assistant", "tool"]
        assert history[1]["tool_calls"] == TOOL_CALLS
        assert history[2]["tool_call_id"] == "call_1"


def _stores(tmp_path):
    from praisonaiagents.session.hierarchy import HierarchicalSessionStore
    from praisonaiagents.session.sqlite_store import SqliteSessionStore
    from praisonaiagents.session.sqlite_transcript_store import SqliteTranscriptStore

    yield DefaultSessionStore(session_dir=str(tmp_path / "json"))
    yield HierarchicalSessionStore(session_dir=str(tmp_path / "tree"))
    yield SqliteSessionStore(session_dir=str(tmp_path / "indexed"))
    yield SqliteTranscriptStore(session_dir=str(tmp_path / "rows"), db_path=str(tmp_path / "rows.db"))


def _agent_on(store, session_id="turn"):
    from praisonaiagents import Agent

    agent = Agent(name="t", instructions="t")
    agent._db = None
    agent._session_store = store
    agent._session_id = session_id
    return agent


TOOL_TURNS = [
    {"role": "assistant", "content": "", "tool_calls": TOOL_CALLS},
    {"role": "tool", "content": "file body", "tool_call_id": "call_1"},
]


class TestOneWritePerReply:
    """A reply, its tool turns and the run stats are one write of the session."""

    @pytest.mark.parametrize("index", range(4), ids=["json", "hierarchy", "sqlite-index", "sqlite"])
    def test_tool_turns_reply_and_stats_share_a_write(self, tmp_path, monkeypatch, index):
        store = list(_stores(tmp_path))[index]
        agent = _agent_on(store)
        agent._total_tokens_in = 7
        writes = []
        modify = store._modify_session_locked
        monkeypatch.setattr(
            store, "_modify_session_locked", lambda *a, **kw: writes.append(1) or modify(*a, **kw))

        agent._commit_assistant_reply("Here it is.", tool_turns=TOOL_TURNS)

        assert len(writes) == 1
        session = store.get_session("turn")
        assert [(m.role, m.content) for m in session.messages] == [
            ("assistant", ""), ("tool", "file body"), ("assistant", "Here it is."),
        ]
        assert session.messages[0].tool_calls == TOOL_CALLS
        assert session.messages[1].tool_call_id == "call_1"
        assert session.metadata["total_tokens"] == 7
        # Spill recovery and the mirror identify a message by its timestamp.
        assert len({m.timestamp for m in session.messages}) == 3
        # The one write also updates the search index of the stores that keep one.
        assert [len(store.search(text)) for text in ("file body", "Here it is")] == [1, 1]

    @pytest.mark.parametrize("method", ["add_message", "add_assistant_message"])
    def test_subclass_with_its_own_add_method_still_sees_every_message(self, tmp_path, method):
        class Redacting(DefaultSessionStore):
            pass

        def add(self, session_id, *args, **kwargs):
            args = [a.replace("secret", "***") if isinstance(a, str) else a for a in args]
            return getattr(super(Redacting, self), method)(session_id, *args, **kwargs)

        setattr(Redacting, method, add)
        store = Redacting(session_dir=str(tmp_path))
        _agent_on(store)._commit_assistant_reply("a secret", tool_turns=TOOL_TURNS)

        assert [m["content"] for m in store.get_chat_history("turn")] == ["", "file body", "a ***"]

    def test_unwritable_tool_result_does_not_cost_the_reply(self, tmp_path):
        store = DefaultSessionStore(session_dir=str(tmp_path))
        bad = {"role": "tool", "content": "\ud800", "tool_call_id": "call_1"}
        _agent_on(store)._commit_assistant_reply("Done.", tool_turns=[TOOL_TURNS[0], bad])

        assert store.get_chat_history("turn")[-1]["content"] == "Done."

    def test_custom_store_that_refuses_a_tool_result_still_gets_the_reply(self, tmp_path):
        class NoTools(DefaultSessionStore):
            def add_message(self, session_id, role, content, *args, **kwargs):
                if role == "tool":
                    raise ValueError("no tool messages")
                return super().add_message(session_id, role, content, *args, **kwargs)

        store = NoTools(session_dir=str(tmp_path))
        agent = _agent_on(store)
        agent._total_tokens_in = 7
        agent._commit_assistant_reply("Done.", tool_turns=TOOL_TURNS)

        session = store.get_session("turn")
        assert [m.content for m in session.messages] == ["", "Done."]
        assert session.metadata["total_tokens"] == 7

    @pytest.mark.parametrize("refused, kept", [
        ("tool", ["", "Done."]),  # lost for good: a late result would follow the reply
        ("assistant", ["", "file body", "Done."]),  # auto-save writes the missing end
    ])
    def test_auto_save_after_a_refused_message_repeats_nothing(self, tmp_path, refused, kept):
        class RefusesOnce(DefaultSessionStore):
            failures = 1

            def add_message(self, session_id, role, content, *args, **kwargs):
                if role == refused and content and self.failures:
                    self.failures = 0
                    raise OSError("busy")
                return super().add_message(session_id, role, content, *args, **kwargs)

        store = RefusesOnce(session_dir=str(tmp_path))
        agent = _agent_on(store)
        agent.auto_save = "turn"
        agent._commit_assistant_reply("Done.", tool_turns=TOOL_TURNS)
        agent._auto_save_session()

        assert [m.content for m in store.get_session("turn").messages] == kept

    def test_override_made_with_functools_wraps_sees_every_message(self, tmp_path):
        seen = []

        class Watching(DefaultSessionStore):
            @functools.wraps(DefaultSessionStore.add_message)
            def add_message(self, session_id, role, *args, **kwargs):
                seen.append(role)
                return super().add_message(session_id, role, *args, **kwargs)

        _agent_on(Watching(session_dir=str(tmp_path)))._commit_assistant_reply("Done.", tool_turns=TOOL_TURNS)

        assert seen == ["assistant", "tool", "assistant"]

    @pytest.mark.parametrize("failure", ["refused", "raised"])
    def test_a_failed_batch_is_saved_one_by_one_with_the_run_stats(self, tmp_path, monkeypatch, failure):
        store = DefaultSessionStore(session_dir=str(tmp_path))
        agent = _agent_on(store)
        agent._total_tokens_in = 7
        modify, failures = store._modify_session_locked, iter([failure])

        def fail_once(*args, **kwargs):
            problem = next(failures, None)
            if problem == "raised":
                raise TimeoutError("lock held")
            return False if problem else modify(*args, **kwargs)

        monkeypatch.setattr(store, "_modify_session_locked", fail_once)
        agent._commit_assistant_reply("Done.", tool_turns=TOOL_TURNS)

        session = store.get_session("turn")
        assert [m.content for m in session.messages] == ["", "file body", "Done."]
        assert session.metadata["total_tokens"] == 7


class _LegacyStore:
    """A store matching the pre-#3089 SessionStoreProtocol shape: its
    ``add_message`` does not accept tool_calls / tool_call_id kwargs."""

    def __init__(self):
        self.calls = []

    def add_user_message(self, session_id, content):
        self.calls.append(("user", content))

    def add_assistant_message(self, session_id, content):
        self.calls.append(("assistant", content))

    def add_message(self, session_id, role, content, metadata=None):
        self.calls.append((role, content))


class TestLegacyStoreCompatibility:
    """Issue #3089: stores predating the tool fields must not raise and must
    not silently drop the turn — the turn is preserved as plain text."""

    def test_persist_message_falls_back_for_legacy_store(self):
        from praisonaiagents import Agent

        agent = Agent(name="t", instructions="t")
        agent._db = None
        agent._session_store = _LegacyStore()
        agent._session_id = "s5"

        agent._persist_message("assistant", "call", tool_calls=TOOL_CALLS)
        agent._persist_message("tool", "result", tool_call_id="call_1")

        assert agent._session_store.calls == [
            ("assistant", "call"),
            ("tool", "result"),
        ]

    def test_hierarchical_store_accepts_tool_fields(self):
        import tempfile
        from praisonaiagents.session.hierarchy import HierarchicalSessionStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = HierarchicalSessionStore(session_dir=tmpdir)
            store.add_message("h1", "assistant", "", tool_calls=TOOL_CALLS)
            store.add_message("h1", "tool", "ok", tool_call_id="call_1")

            history = store.get_chat_history("h1")
            assert history[0].get("tool_calls") == TOOL_CALLS
            assert history[1].get("tool_call_id") == "call_1"


class TestHistoryLimitPreservesToolExchanges:
    """Issue #3089: a count-based tail must not begin on an orphaned tool
    result whose assistant tool-call was trimmed off."""

    def test_get_chat_history_skips_orphaned_tool_result(self, temp_store):
        temp_store.add_user_message("s6", "go")
        temp_store.add_message("s6", "assistant", "", tool_calls=TOOL_CALLS)
        temp_store.add_message("s6", "tool", "result", tool_call_id="call_1")
        temp_store.add_assistant_message("s6", "done")

        # max_messages=2 would naively slice ["tool", "assistant"], orphaning
        # the tool result. The boundary must skip forward past it.
        history = temp_store.get_chat_history("s6", max_messages=2)
        assert history[0]["role"] != "tool"


def _shape(history):
    """One letter per message: user, assistant, system, Call, Tool result."""
    return "".join("C" if m.get("tool_calls") else "T" if m["role"] == "tool" else m["role"][0] for m in history)


def _rows(*turns):
    """Turns of ``(tool rounds, calls per round)`` as session messages."""
    rows = []
    for t, (rounds, calls) in enumerate(turns):
        rows.append({"role": "user", "content": f"q{t}"})
        for r in range(rounds):
            ids = [f"c{t}.{r}.{n}" for n in range(calls)]
            rows.append({"role": "assistant", "content": "", "tool_calls": [{**TOOL_CALLS[0], "id": i} for i in ids]})
            rows += [{"role": "tool", "content": "x", "tool_call_id": i} for i in ids]
        rows.append({"role": "assistant", "content": f"a{t}"})
    return rows


class TestResumeLimitCountsTheConversation:
    """Tool calls must not push the user's messages out of a resumed session."""

    @pytest.mark.parametrize("index", range(4), ids=["json", "hierarchy", "sqlite-index", "sqlite"])
    def test_every_store_keeps_the_turns(self, tmp_path, index):
        store = list(_stores(tmp_path))[index]
        store.set_chat_history("s", _rows(*[(1, 1)] * 6))

        history = store.get_working_history("s", max_messages=10)

        assert _shape(history) == "uCTa" * 5
        assert history == _rows(*[(1, 1)] * 6)[4:]
        # Reading a transcript still returns at most the number asked for.
        assert len(store.get_chat_history("s", max_messages=10)) <= 10

    @pytest.mark.parametrize("turns, limit, shape", [
        ([(1, 1)] * 3 + [(9, 1)], 10, "uauaua" + "u" + "CT" * 5 + "a"),  # many rounds in one turn
        ([(1, 1)] * 3 + [(1, 9)], 10, "uauaua" + "uC" + "T" * 9 + "a"),
        ([(1, 1)] * 3 + [(1, 12)], 10, "uauauaua"),  # no part of an exchange that does not fit
        ([(1, 1)] * 6, 5, "uCTauCTa"),  # odd: no reply without its question
        ([(3, 1)], 2, "uCTa"),
        ([(1, 1)] * 2, 1, "a"),
        ([(1, 1)] * 2, 8, "uCTa" * 2),
    ])
    def test_tool_messages_are_bounded_and_whole(self, temp_store, turns, limit, shape):
        temp_store.set_chat_history("s", _rows(*turns))
        history = temp_store.get_working_history("s", max_messages=limit)
        assert _shape(history) == shape

    def test_a_session_that_opens_with_a_greeting_keeps_it(self, temp_store):
        temp_store.set_chat_history("s", [{"role": "assistant", "content": "Hi!"}, *_rows((1, 2), (1, 2))])
        assert _shape(temp_store.get_working_history("s", max_messages=5)) == "auauCTTa"

    def test_turns_after_a_compaction_summary(self, temp_store):
        temp_store.set_chat_history("s", _rows((1, 1)))
        temp_store.append_compaction_checkpoint("s", "Summary")
        for row in _rows(*[(2, 1)] * 6):
            temp_store.add_message("s", **row)
        # The summary takes one place, so the cut falls between a question and its reply.
        history = temp_store.get_working_history("s", max_messages=10)
        assert history[0]["content"] == "Summary"
        assert _shape(history) == "s" + "uaua" + "uCTCTa" * 2

    def test_a_view_without_old_tool_calls_cannot_become_a_checkpoint(self, temp_store):
        from praisonaiagents.session.store import CompactionCheckpoint

        temp_store.set_chat_history("s", _rows((3, 1), (3, 1)))
        history, view = temp_store._working_history_view("s", max_messages=6)
        assert _shape(history) == "uauCTCTCTa"
        assert not temp_store._write_compaction_checkpoint(
            "s", CompactionCheckpoint(summary="S"), history[:2], view, None)
        assert temp_store.get_session("s").last_compaction is None


class TestResumeFromAStoreThatLosesToolFields:
    """A resumed request must stay valid when the store could not keep an exchange."""

    @pytest.mark.parametrize("refuses", [False, True], ids=["no-call-ids", "no-tool-rows"])
    @pytest.mark.parametrize("how", ["session_id", "history"])
    def test_broken_exchange_is_left_out(self, refuses, how):
        class Store(_LegacyStore):
            def add_message(self, session_id, role, content, metadata=None):
                self.calls.append({"role": role, "content": content})

            if refuses:
                def add_message(self, session_id, role, content, metadata=None, tool_calls=None, tool_call_id=None):
                    if role == "tool":
                        raise ValueError("no tool messages")
                    self.calls.append({"role": role, "content": content, "tool_calls": tool_calls})

            def add_assistant_message(self, session_id, content):
                self.calls.append({"role": "assistant", "content": content})

            def get_chat_history(self, session_id, max_messages=None):
                return [{"role": "user", "content": "Read a.txt"}, *self.calls]

        store = Store()
        _agent_on(store)._commit_assistant_reply("Done.", tool_turns=TOOL_TURNS)
        assert len(store.calls) == (2 if refuses else 3)

        resumed = _agent_on(store)
        if how == "history":
            resumed._history_enabled, resumed._history_session_id = True, "other"
            history = resumed._load_session_history()
        else:
            resumed._init_session_store()
            history = resumed.chat_history
        assert [(m["role"], m["content"]) for m in history] == [("user", "Read a.txt"), ("assistant", "Done.")]
