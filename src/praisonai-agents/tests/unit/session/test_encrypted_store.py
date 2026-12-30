"""Session transcripts can be encrypted at rest.

Conversation history was written to disk in plaintext and nothing in the package
imported a cryptography primitive, which ruled PraisonAI out wherever the
transcript is regulated data.
"""
import json
import pytest

from praisonaiagents.session.encrypted_store import (
    EncryptedSessionStore,
    SessionEncryptionError,
    generate_session_key,
)


class FakeStore:
    """Stands in for any session store; records exactly what was handed to it."""

    def __init__(self):
        self.rows = []

    def add_message(self, session_id, role, content, metadata=None):
        self.rows.append({"session_id": session_id, "role": role,
                          "content": content, "metadata": metadata})
        return True

    def get_chat_history(self, session_id, max_messages=None):
        rows = [r for r in self.rows if r["session_id"] == session_id]
        return rows[-max_messages:] if max_messages else rows

    def session_exists(self, session_id):
        return any(r["session_id"] == session_id for r in self.rows)


SECRET = "my card is 4111 1111 1111 1111"


@pytest.fixture
def key():
    return generate_session_key()


class TestAtRest:
    def test_the_stored_content_is_not_the_plaintext(self, key):
        inner = FakeStore()
        EncryptedSessionStore(inner, key=key).add_message("s1", "user", SECRET)
        stored = inner.rows[0]["content"]
        assert SECRET not in stored
        assert "4111" not in stored
        assert stored.startswith(EncryptedSessionStore.PREFIX)

    def test_control_an_unwrapped_store_writes_plaintext(self):
        """The control: this is what the wrapper exists to change."""
        inner = FakeStore()
        inner.add_message("s1", "user", SECRET)
        assert inner.rows[0]["content"] == SECRET

    def test_metadata_is_encrypted_too(self, key):
        inner = FakeStore()
        EncryptedSessionStore(inner, key=key).add_message(
            "s1", "user", "hi", metadata={"patient": "Alice"}
        )
        assert "Alice" not in json.dumps(inner.rows[0]["metadata"])

    def test_ids_and_roles_stay_readable_because_the_store_indexes_on_them(self, key):
        inner = FakeStore()
        EncryptedSessionStore(inner, key=key).add_message("s1", "user", SECRET)
        assert inner.rows[0]["session_id"] == "s1"
        assert inner.rows[0]["role"] == "user"


class TestRoundTrip:
    def test_reading_back_returns_the_original(self, key):
        store = EncryptedSessionStore(FakeStore(), key=key)
        store.add_message("s1", "user", SECRET)
        assert store.get_chat_history("s1")[0]["content"] == SECRET

    def test_metadata_round_trips(self, key):
        store = EncryptedSessionStore(FakeStore(), key=key)
        store.add_message("s1", "user", "hi", metadata={"patient": "Alice"})
        assert store.get_chat_history("s1")[0]["metadata"] == {"patient": "Alice"}

    def test_the_wrong_key_fails_loudly_rather_than_returning_gibberish(self, key):
        inner = FakeStore()
        EncryptedSessionStore(inner, key=key).add_message("s1", "user", SECRET)
        other = EncryptedSessionStore(inner, key=generate_session_key())
        with pytest.raises(SessionEncryptionError, match="does not match"):
            other.get_chat_history("s1")

    def test_history_written_before_encryption_is_still_readable(self, key):
        """Switching this on must not make existing transcripts unreadable."""
        inner = FakeStore()
        inner.add_message("s1", "user", "written in plaintext")
        assert EncryptedSessionStore(inner, key=key).get_chat_history("s1")[0][
            "content"
        ] == "written in plaintext"

    def test_legacy_metadata_with_an_enc_key_is_not_corrupted(self, key):
        """A pre-existing __enc__ key is data, not our envelope; keep it intact."""
        inner = FakeStore()
        inner.add_message("s1", "user", "hi", metadata={"__enc__": "external-id", "patient": "Alice"})
        got = EncryptedSessionStore(inner, key=key).get_chat_history("s1")[0]["metadata"]
        assert got == {"__enc__": "external-id", "patient": "Alice"}


class TestRuntimeHelpersAreEncrypted:
    """The normal agent path uses add_user_message / add_assistant_message.

    If the wrapper forwarded these to the inner store they would write
    plaintext, so they must be owned by the wrapper.
    """

    def test_add_user_message_encrypts(self, key):
        inner = FakeStore()
        EncryptedSessionStore(inner, key=key).add_user_message("s1", SECRET)
        assert SECRET not in inner.rows[0]["content"]
        assert inner.rows[0]["content"].startswith(EncryptedSessionStore.PREFIX)

    def test_add_assistant_message_encrypts_and_round_trips(self, key):
        store = EncryptedSessionStore(FakeStore(), key=key)
        store.add_assistant_message("s1", SECRET)
        assert store.get_chat_history("s1")[0]["content"] == SECRET


class TestHonestLimits:
    def test_search_raises_instead_of_returning_an_empty_list(self, key):
        """'No results' and 'search cannot work here' mean opposite things."""
        store = EncryptedSessionStore(FakeStore(), key=key)
        store.add_message("s1", "user", SECRET)
        with pytest.raises(SessionEncryptionError, match="ciphertext"):
            store.search("4111")

    def test_an_empty_key_is_refused(self):
        with pytest.raises(SessionEncryptionError, match="key is required"):
            EncryptedSessionStore(FakeStore(), key="")

    def test_a_malformed_key_is_refused(self):
        with pytest.raises(SessionEncryptionError, match="not a valid Fernet key"):
            EncryptedSessionStore(FakeStore(), key="not-a-real-key")

    def test_unwrapped_methods_are_forwarded(self, key):
        """Wrapping must not silently drop capabilities the inner store has."""
        store = EncryptedSessionStore(FakeStore(), key=key)
        store.add_message("s1", "user", "hi")
        assert store.session_exists("s1") is True


class TestAgainstTheRealStore:
    """The claim that matters is about bytes on disk, not about a fake."""

    def test_plaintext_never_reaches_the_filesystem(self, key, tmp_path):
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        store = EncryptedSessionStore(SqliteSessionStore(str(tmp_path)), key=key)
        store.add_message("s1", "user", SECRET)

        blobs = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
        assert b"4111 1111 1111 1111" not in blobs
        assert EncryptedSessionStore.PREFIX.encode() in blobs
        assert store.get_chat_history("s1")[0]["content"] == SECRET

    def test_control_the_same_store_unwrapped_leaves_plaintext_on_disk(self, tmp_path):
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        SqliteSessionStore(str(tmp_path)).add_message("s1", "user", SECRET)
        blobs = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
        assert b"4111 1111 1111 1111" in blobs

    def test_tool_calls_are_encrypted_and_round_trip(self, key, tmp_path):
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        tool_calls = [{"id": "c1", "type": "function",
                       "function": {"name": "charge", "arguments": SECRET}}]
        store = EncryptedSessionStore(SqliteSessionStore(str(tmp_path)), key=key)
        store.add_message("s1", "assistant", "ok", tool_calls=tool_calls)

        blobs = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
        assert b"4111 1111 1111 1111" not in blobs

        back = store.get_chat_history("s1")[0]
        assert back["tool_calls"] == tool_calls

    def test_an_empty_stream_leaves_no_blank_reply(self, key, tmp_path):
        from praisonaiagents.session.store import DefaultSessionStore

        store = EncryptedSessionStore(DefaultSessionStore(session_dir=str(tmp_path)), key=key)
        store.add_message("s1", "user", SECRET)
        store.upsert_partial_assistant_message("s1", "", finalize=True)
        assert [m["content"] for m in store.get_chat_history("s1")] == [SECRET]

    @pytest.mark.parametrize("strict", [False, True])
    def test_get_session_returns_decrypted_messages(self, key, tmp_path, strict, monkeypatch):
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
        store = EncryptedSessionStore(SqliteSessionStore(str(tmp_path)), key=key)
        store.add_message("s1", "user", SECRET)
        session = (store.get_session_strict("s1") if strict else store.get_session("s1"))
        assert session.messages[0].content == SECRET

    def test_strict_read_propagates_wrapped_store_failure(self, key, tmp_path, monkeypatch):
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
        inner = SqliteSessionStore(str(tmp_path))
        store = EncryptedSessionStore(inner, key=key)
        assert store.add_message("s1", "user", SECRET)
        assert store.get_session("s1").messages[0].content == SECRET

        def unreadable(*args, **kwargs):
            raise OSError("temporary session read error")

        monkeypatch.setattr(inner, "_load_session_from_disk", unreadable)
        with pytest.raises(OSError, match="temporary session read error"):
            store.get_session_strict("s1")


class TestRecapsAndReplacedHistory:
    @pytest.fixture
    def stores(self, tmp_path, key, monkeypatch):
        from praisonaiagents.session import DefaultSessionStore

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
        monkeypatch.chdir(tmp_path)
        inner = DefaultSessionStore(session_dir=str(tmp_path))
        return tmp_path, inner, EncryptedSessionStore(inner, key=key)

    @staticmethod
    def _on_disk(folder):
        return "".join(p.read_text() for p in folder.rglob("*") if p.is_file())

    def test_the_recap_of_a_long_chat_is_encrypted(self, stores):
        folder, _, store = stores
        store.add_message("s1", "user", "hello")
        assert store.append_compaction_checkpoint("s1", SECRET, tokens_before=9, metadata={"note": SECRET})
        store.add_message("s1", "user", "next")

        assert SECRET not in self._on_disk(folder)
        assert [m["content"] for m in store.get_working_history("s1")] == [SECRET, "next"]
        checkpoint = store.get_session("s1").last_compaction
        assert (checkpoint.summary, checkpoint.metadata) == (SECRET, {"note": SECRET})

    def test_an_empty_recap_is_not_written(self, stores):
        _, inner, store = stores
        store.add_message("s1", "user", "hello")
        assert store.append_compaction_checkpoint("s1", "  ") is False
        assert inner.get_session("s1").last_compaction is None

    def test_a_replaced_history_is_encrypted(self, stores):
        folder, _, store = stores
        calls = [{"id": "c1", "type": "function", "function": {"name": "pay", "arguments": SECRET}}]
        history = [
            {"role": "user", "content": SECRET},
            {"role": "assistant", "content": "", "tool_calls": calls},
        ]
        assert store.set_chat_history("s1", history)

        assert SECRET not in self._on_disk(folder)
        rows = store.get_chat_history("s1")
        assert rows[0]["content"] == SECRET
        assert rows[1]["tool_calls"] == calls

    def test_reading_a_session_leaves_the_store_encrypted(self, stores):
        folder, inner, store = stores
        store.add_message("s1", "user", SECRET)
        assert store.get_session("s1").messages[0].content == SECRET
        assert all(SECRET not in m.content for m in inner._cache["s1"].messages)


def test_a_lean_store_looks_as_lean_when_it_is_wrapped(key):
    """Callers check for a method and have another way without it."""
    from praisonaiagents.session import DefaultSessionStore

    class Lean:
        def add_message(self, session_id, role, content, metadata=None):
            return True

        def get_chat_history(self, session_id, max_messages=None):
            return []

    wrapped = EncryptedSessionStore(Lean(), key=key)
    for name in (
        "get_working_history", "set_chat_history", "append_compaction_checkpoint",
        "upsert_partial_assistant_message", "discard_partial_assistant_message",
    ):
        assert not hasattr(wrapped, name), name
        assert callable(getattr(EncryptedSessionStore, name))
        assert hasattr(DefaultSessionStore, name), name
