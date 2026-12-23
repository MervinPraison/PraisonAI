"""
TDD Tests for Session Store.

Tests for DefaultSessionStore with JSON-based persistence.
"""

import json
import os
import tempfile
import threading
import time
import builtins
import importlib
import pytest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from praisonaiagents.session.store import (
    DefaultSessionStore,
    SessionMessage,
    SessionData,
    FileLock,
    DEFAULT_MAX_MESSAGES,
    RETENTION_COMPACT,
    RETENTION_TRUNCATE,
    RETENTION_KEEP_ALL,
)


class TestSessionMessage:
    """Tests for SessionMessage dataclass."""
    
    def test_create_message(self):
        """Test creating a session message."""
        msg = SessionMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.timestamp > 0
        assert msg.metadata == {}
    
    def test_message_to_dict(self):
        """Test converting message to dict."""
        msg = SessionMessage(role="assistant", content="Hi there!")
        d = msg.to_dict()
        assert d["role"] == "assistant"
        assert d["content"] == "Hi there!"
        assert "timestamp" in d
        assert "metadata" in d
    
    def test_message_from_dict(self):
        """Test creating message from dict."""
        d = {"role": "user", "content": "Test", "timestamp": 123.0, "metadata": {"key": "value"}}
        msg = SessionMessage.from_dict(d)
        assert msg.role == "user"
        assert msg.content == "Test"
        assert msg.timestamp == 123.0
        assert msg.metadata == {"key": "value"}


class TestSessionData:
    """Tests for SessionData dataclass."""
    
    def test_create_session(self):
        """Test creating session data."""
        session = SessionData(session_id="test-123")
        assert session.session_id == "test-123"
        assert session.messages == []
        assert session.created_at is not None
        assert session.updated_at is not None
    
    def test_session_to_dict(self):
        """Test converting session to dict."""
        session = SessionData(session_id="test-123", agent_name="Assistant")
        session.messages.append(SessionMessage(role="user", content="Hello"))
        d = session.to_dict()
        assert d["session_id"] == "test-123"
        assert d["agent_name"] == "Assistant"
        assert len(d["messages"]) == 1
    
    def test_session_from_dict(self):
        """Test creating session from dict."""
        d = {
            "session_id": "test-456",
            "messages": [{"role": "user", "content": "Hi"}],
            "agent_name": "Bot",
        }
        session = SessionData.from_dict(d)
        assert session.session_id == "test-456"
        assert session.agent_name == "Bot"
        assert len(session.messages) == 1
    
    def test_get_chat_history(self):
        """Test getting chat history in LLM format."""
        session = SessionData(session_id="test")
        session.messages.append(SessionMessage(role="user", content="Hello"))
        session.messages.append(SessionMessage(role="assistant", content="Hi!"))
        
        history = session.get_chat_history()
        assert len(history) == 2
        assert history[0] == {"role": "user", "content": "Hello"}
        assert history[1] == {"role": "assistant", "content": "Hi!"}
    
    def test_get_chat_history_with_limit(self):
        """Test getting limited chat history."""
        session = SessionData(session_id="test")
        for i in range(10):
            session.messages.append(SessionMessage(role="user", content=f"Message {i}"))
        
        history = session.get_chat_history(max_messages=3)
        assert len(history) == 3
        assert history[0]["content"] == "Message 7"
        assert history[2]["content"] == "Message 9"


class TestFileLock:
    """Tests for FileLock."""
    
    def test_acquire_release(self):
        """Test basic lock acquire and release."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.json")
            lock = FileLock(filepath, timeout=1.0)
            
            assert lock.acquire()
            lock.release()
    
    def test_context_manager(self):
        """Test lock as context manager."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.json")
            
            with FileLock(filepath, timeout=1.0):
                # Lock is held
                pass
            # Lock is released
    
    def test_concurrent_locks(self):
        """Test that concurrent locks are serialized."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.json")
            results = []
            lock_obj = threading.Lock()  # For thread-safe list append
            
            def worker(worker_id):
                with FileLock(filepath, timeout=10.0):
                    with lock_obj:
                        results.append(f"start-{worker_id}")
                    time.sleep(0.05)  # Reduced sleep for faster test
                    with lock_obj:
                        results.append(f"end-{worker_id}")
            
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)  # Add timeout to prevent hanging
            
            # Check that starts and ends are paired (no interleaving)
            for i in range(3):
                start_idx = results.index(f"start-{i}")
                end_idx = results.index(f"end-{i}")
                # No other start should be between this start and end
                for j in range(3):
                    if i != j:
                        other_start = results.index(f"start-{j}")
                        if start_idx < other_start < end_idx:
                            pytest.fail(f"Lock interleaving detected: {results}")

    def test_import_without_fcntl(self):
        """Test module import succeeds when fcntl is unavailable."""
        import praisonaiagents.session.store as store_module
        import importlib.util
        original_import = builtins.__import__

        def import_without_fcntl(name, *args, **kwargs):
            if name == "fcntl":
                raise ImportError("fcntl unavailable")
            return original_import(name, *args, **kwargs)

        try:
            with patch("builtins.__import__", side_effect=import_without_fcntl):
                reloaded_module = importlib.reload(store_module)
                assert reloaded_module._HAS_FCNTL is False
        finally:
            restored_module = importlib.reload(store_module)
        
        assert restored_module._HAS_FCNTL is (importlib.util.find_spec("fcntl") is not None)


class TestDefaultSessionStore:
    """Tests for DefaultSessionStore."""
    
    @pytest.fixture
    def temp_store(self):
        """Create a temporary session store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir)
            yield store
    
    def test_add_message(self, temp_store):
        """Test adding a message."""
        result = temp_store.add_message("session-1", "user", "Hello")
        assert result is True
        
        history = temp_store.get_chat_history("session-1")
        assert len(history) == 1
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "Hello"
    
    def test_add_user_message(self, temp_store):
        """Test adding a user message."""
        temp_store.add_user_message("session-1", "Hello")
        history = temp_store.get_chat_history("session-1")
        assert history[0]["role"] == "user"
    
    def test_add_assistant_message(self, temp_store):
        """Test adding an assistant message."""
        temp_store.add_assistant_message("session-1", "Hi there!")
        history = temp_store.get_chat_history("session-1")
        assert history[0]["role"] == "assistant"
    
    def test_persistence_across_instances(self, temp_store):
        """Test that sessions persist across store instances."""
        session_dir = temp_store.session_dir
        
        # Add messages with first store
        temp_store.add_user_message("session-1", "Hello")
        temp_store.add_assistant_message("session-1", "Hi!")
        
        # Create new store instance
        store2 = DefaultSessionStore(session_dir=session_dir)
        
        # Verify messages are restored
        history = store2.get_chat_history("session-1")
        assert len(history) == 2
        assert history[0]["content"] == "Hello"
        assert history[1]["content"] == "Hi!"
    
    def test_session_file_created(self, temp_store):
        """Test that session file is created on disk."""
        temp_store.add_user_message("test-session", "Hello")
        
        filepath = os.path.join(temp_store.session_dir, "test-session.json")
        assert os.path.exists(filepath)
        
        with open(filepath, "r") as f:
            data = json.load(f)
        assert data["session_id"] == "test-session"
        assert len(data["messages"]) == 1
    
    def test_corrupt_file_quarantined_not_silently_dropped(self, temp_store):
        """A malformed session file is quarantined aside, not silently reset.

        Regression for Issue #3715: previously a corrupt JSON file was read as
        an empty session and then overwritten by the next write, permanently
        destroying recoverable history with only a log line. Now the raw file
        is renamed to ``<file>.corrupt-*`` before starting fresh so the bytes
        survive for recovery and the reset is surfaced, not silent.
        """
        filepath = os.path.join(temp_store.session_dir, "corrupt-session.json")
        corrupt_bytes = b'{"session_id": "corrupt-session", "messages": ['  # truncated
        with open(filepath, "wb") as f:
            f.write(corrupt_bytes)

        # Reading returns a fresh (empty) session so callers keep working ...
        history = temp_store.get_chat_history("corrupt-session")
        assert history == []

        # ... but the corrupt bytes are preserved *byte-for-byte* in a quarantine
        # file and the original path no longer holds the unusable content that a
        # subsequent write would otherwise clobber.
        quarantined = [
            name
            for name in os.listdir(temp_store.session_dir)
            if name.startswith("corrupt-session.json.corrupt-")
        ]
        assert len(quarantined) == 1
        with open(
            os.path.join(temp_store.session_dir, quarantined[0]), "rb"
        ) as f:
            assert f.read() == corrupt_bytes

    def test_corruption_fires_persist_failed_hook(self, temp_store):
        """A corrupt-session read surfaces via SESSION_PERSIST_FAILED (#3715)."""
        from praisonaiagents.hooks.registry import get_default_registry
        from praisonaiagents.hooks.types import HookEvent, HookResult

        registry = get_default_registry()
        captured = {}

        def _hook(event_input):
            captured["session_id"] = event_input.session_id
            captured["spill_path"] = event_input.spill_path
            captured["error"] = event_input.error
            return HookResult.allow()

        hook_id = registry.register_function(
            HookEvent.SESSION_PERSIST_FAILED, _hook
        )
        try:
            filepath = os.path.join(temp_store.session_dir, "bad.json")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write("not json at all }}}")

            temp_store.get_chat_history("bad")
        finally:
            registry.unregister(hook_id)

        assert captured.get("session_id") == "bad"
        assert captured.get("spill_path")
        assert ".corrupt-" in captured["spill_path"]
        assert "corrupt session file" in captured.get("error", "")

    def test_invalid_utf8_file_quarantined(self, temp_store):
        """Invalid-UTF-8 bytes are quarantined, not propagated (#3715).

        ``json.load`` on a non-UTF-8 file raises ``UnicodeDecodeError`` (a
        ``ValueError`` subclass, not ``JSONDecodeError``) *before* JSON parsing.
        It must follow the same quarantine-and-recover path rather than crashing
        the read.
        """
        filepath = os.path.join(temp_store.session_dir, "binary-session.json")
        invalid_utf8 = b"\xff\xfe\x00\x01 not valid utf-8"
        with open(filepath, "wb") as f:
            f.write(invalid_utf8)

        # Read recovers instead of raising UnicodeDecodeError.
        assert temp_store.get_chat_history("binary-session") == []

        quarantined = [
            name
            for name in os.listdir(temp_store.session_dir)
            if name.startswith("binary-session.json.corrupt-")
        ]
        assert len(quarantined) == 1
        with open(
            os.path.join(temp_store.session_dir, quarantined[0]), "rb"
        ) as f:
            assert f.read() == invalid_utf8

    def test_hierarchical_store_quarantines_corrupt_file(self, temp_store):
        """HierarchicalSessionStore inherits the quarantine-and-surface path (#3715).

        The ``ExtendedSessionData`` override is exercised directly to confirm a
        malformed hierarchical session file is quarantined and the corruption is
        reported via ``SESSION_PERSIST_FAILED`` with the session id, quarantine
        path, and error.
        """
        from praisonaiagents.session.hierarchy import HierarchicalSessionStore
        from praisonaiagents.hooks.registry import get_default_registry
        from praisonaiagents.hooks.types import HookEvent, HookResult

        store = HierarchicalSessionStore(session_dir=temp_store.session_dir)
        registry = get_default_registry()
        captured = {}

        def _hook(event_input):
            captured["session_id"] = event_input.session_id
            captured["spill_path"] = event_input.spill_path
            captured["error"] = event_input.error
            return HookResult.allow()

        hook_id = registry.register_function(
            HookEvent.SESSION_PERSIST_FAILED, _hook
        )
        try:
            filepath = os.path.join(store.session_dir, "hier-bad.json")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write('{"session_id": "hier-bad", "messages":')  # truncated

            assert store.get_chat_history("hier-bad") == []
        finally:
            registry.unregister(hook_id)

        quarantined = [
            name
            for name in os.listdir(store.session_dir)
            if name.startswith("hier-bad.json.corrupt-")
        ]
        assert len(quarantined) == 1
        assert captured.get("session_id") == "hier-bad"
        assert ".corrupt-" in (captured.get("spill_path") or "")
        assert "corrupt session file" in captured.get("error", "")

    def test_max_messages_limit(self):
        """Test that messages are trimmed to max limit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, max_messages=5)
            
            for i in range(10):
                store.add_user_message("session-1", f"Message {i}")
            
            history = store.get_chat_history("session-1")
            assert len(history) == 5
            assert history[0]["content"] == "Message 5"
            assert history[4]["content"] == "Message 9"
    
    def test_clear_session(self, temp_store):
        """Test clearing a session."""
        temp_store.add_user_message("session-1", "Hello")
        temp_store.add_assistant_message("session-1", "Hi!")
        
        temp_store.clear_session("session-1")
        
        history = temp_store.get_chat_history("session-1")
        assert len(history) == 0
    
    def test_delete_session(self, temp_store):
        """Test deleting a session."""
        temp_store.add_user_message("session-1", "Hello")
        filepath = os.path.join(temp_store.session_dir, "session-1.json")
        assert os.path.exists(filepath)
        
        temp_store.delete_session("session-1")
        assert not os.path.exists(filepath)
    
    def test_list_sessions(self, temp_store):
        """Test listing sessions."""
        temp_store.add_user_message("session-1", "Hello")
        temp_store.add_user_message("session-2", "Hi")
        temp_store.add_user_message("session-3", "Hey")
        
        sessions = temp_store.list_sessions()
        assert len(sessions) == 3
        session_ids = [s["session_id"] for s in sessions]
        assert "session-1" in session_ids
        assert "session-2" in session_ids
        assert "session-3" in session_ids
    
    def test_session_exists(self, temp_store):
        """Test checking if session exists."""
        assert not temp_store.session_exists("session-1")
        
        temp_store.add_user_message("session-1", "Hello")
        assert temp_store.session_exists("session-1")
    
    def test_set_agent_info(self, temp_store):
        """Test setting agent info."""
        temp_store.add_user_message("session-1", "Hello")
        temp_store.set_agent_info("session-1", agent_name="TestBot", user_id="user-123")
        
        session = temp_store.get_session("session-1")
        assert session.agent_name == "TestBot"
        assert session.user_id == "user-123"

    def test_update_session_metadata_preserves_messages(self, temp_store):
        """Metadata updates must not drop messages added by another store instance."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = DefaultSessionStore(session_dir=tmpdir)
            reader = DefaultSessionStore(session_dir=tmpdir)

            writer.add_user_message("session-1", "first")
            reader._load_session("session-1")
            writer.add_user_message("session-1", "second")

            assert reader.update_session_metadata(
                "session-1", model="gpt-4o-mini", total_tokens=42
            )

            writer.invalidate_cache("session-1")
            history = writer.get_chat_history("session-1")
            assert len(history) == 2
            assert history[1]["content"] == "second"

            session = writer.get_session("session-1")
            assert session.metadata.get("model") == "gpt-4o-mini"
            assert session.metadata.get("total_tokens") == 42

    def test_set_agent_info_preserves_messages(self, temp_store):
        """Agent info updates must not drop messages added by another store instance."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = DefaultSessionStore(session_dir=tmpdir)
            reader = DefaultSessionStore(session_dir=tmpdir)

            writer.add_user_message("session-1", "first")
            reader._load_session("session-1")
            writer.add_user_message("session-1", "second")

            assert reader.set_agent_info("session-1", agent_name="TestBot", user_id="u-1")

            writer.invalidate_cache("session-1")
            history = writer.get_chat_history("session-1")
            assert len(history) == 2
            assert history[1]["content"] == "second"

            session = writer.get_session("session-1")
            assert session.agent_name == "TestBot"
            assert session.user_id == "u-1"

    def test_set_chat_history_replaces_under_lock(self, temp_store):
        """History replace is a single locked write (not clear + N adds)."""
        temp_store.add_user_message("session-1", "old")
        assert temp_store.set_chat_history(
            "session-1",
            [
                {"role": "user", "content": "new"},
                {"role": "assistant", "content": "reply"},
            ],
        )
        assert temp_store.get_chat_history("session-1") == [
            {"role": "user", "content": "new"},
            {"role": "assistant", "content": "reply"},
        ]

    def test_get_chat_history_sees_writes_from_other_store(self, temp_store):
        """Reads must reload from disk, not a stale in-memory cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = DefaultSessionStore(session_dir=tmpdir)
            reader = DefaultSessionStore(session_dir=tmpdir)

            writer.add_user_message("session-1", "first")
            reader._load_session("session-1")
            writer.add_user_message("session-1", "second")
            history = reader.get_chat_history("session-1")
            assert len(history) == 2
            assert history[1]["content"] == "second"
            assert history[1]["content"] == "second"

    def test_clear_session_preserves_new_messages(self, temp_store):
        """Clear must reload from disk so concurrent adds are not lost."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = DefaultSessionStore(session_dir=tmpdir)
            reader = DefaultSessionStore(session_dir=tmpdir)

            writer.add_user_message("session-1", "first")
            reader._load_session("session-1")
            writer.add_user_message("session-1", "second")

            assert reader.clear_session("session-1")

            writer.invalidate_cache("session-1")
            history = writer.get_chat_history("session-1")
            assert len(history) == 0

    def test_set_gateway_info_preserves_messages(self, temp_store):
        """Gateway info updates must not drop messages added by another store instance."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = DefaultSessionStore(session_dir=tmpdir)
            reader = DefaultSessionStore(session_dir=tmpdir)

            writer.add_user_message("session-1", "first")
            reader._load_session("session-1")
            writer.add_user_message("session-1", "second")

            assert reader.set_gateway_info("session-1", gateway_session_id="gw-123", agent_id="agent-456")

            writer.invalidate_cache("session-1")
            history = writer.get_chat_history("session-1")
            assert len(history) == 2
            assert history[1]["content"] == "second"

            session = writer.get_session("session-1")
            assert session.gateway_session_id == "gw-123"
            assert session.agent_id == "agent-456"
    
    def test_concurrent_writes(self, temp_store):
        """Test concurrent writes to same session."""
        def writer(msg_id):
            temp_store.add_user_message("session-1", f"Message {msg_id}")
        
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(writer, i) for i in range(10)]
            for f in futures:
                f.result()
        
        history = temp_store.get_chat_history("session-1")
        assert len(history) == 10
    
    def test_sanitize_session_id(self, temp_store):
        """Test that session IDs are sanitized for filesystem."""
        temp_store.add_user_message("session/with/slashes", "Hello")
        temp_store.add_user_message("session:with:colons", "Hi")
        
        # Should not raise errors
        history1 = temp_store.get_chat_history("session/with/slashes")
        history2 = temp_store.get_chat_history("session:with:colons")
        assert len(history1) == 1
        assert len(history2) == 1
    
    def test_empty_session_returns_empty_history(self, temp_store):
        """Test that non-existent session returns empty history."""
        history = temp_store.get_chat_history("nonexistent")
        assert history == []
    
    def test_invalidate_cache(self, temp_store):
        """Test that reads always see latest disk state."""
        temp_store.add_user_message("session-1", "Hello")
        
        # Modify file directly
        filepath = os.path.join(temp_store.session_dir, "session-1.json")
        with open(filepath, "r") as f:
            data = json.load(f)
        data["messages"].append({"role": "user", "content": "Direct edit", "timestamp": time.time(), "metadata": {}})
        with open(filepath, "w") as f:
            json.dump(data, f)
        
        # Reads always reload from disk (no stale cache)
        history = temp_store.get_chat_history("session-1")
        assert len(history) == 2

        # invalidate_cache still clears in-memory state when a file is missing
        temp_store.invalidate_cache("session-1")
        history = temp_store.get_chat_history("session-1")
        assert len(history) == 2

    def test_get_chat_history_sees_other_store_instance(self):
        """Another store on the same session_dir must see new messages without invalidate_cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = DefaultSessionStore(session_dir=tmpdir)
            reader = DefaultSessionStore(session_dir=tmpdir)

            writer.add_user_message("session-1", "first")
            reader._load_session("session-1")
            writer.add_user_message("session-1", "second")

            history = reader.get_chat_history("session-1")
            assert len(history) == 2
            assert history[1]["content"] == "second"
    
    def test_list_sessions_with_none_updated_at(self, temp_store):
        """Test list_sessions handles None updated_at values without crashing.
        
        Regression test for issue #1445 where sessions with updated_at=None
        caused TypeError in sorting.
        """
        # Create a session with a regular message
        temp_store.add_user_message("session-1", "Hello")
        
        # Create another session and manually set updated_at to None
        temp_store.add_user_message("session-2", "Hi")
        filepath = os.path.join(temp_store.session_dir, "session-2.json")
        
        # Read the session file and set updated_at to None
        with open(filepath, "r") as f:
            data = json.load(f)
        data["updated_at"] = None  # Explicit None value
        with open(filepath, "w") as f:
            json.dump(data, f)
        
        # Clear cache to ensure file is re-read
        temp_store.invalidate_cache("session-2")
        
        # This should not crash with TypeError
        sessions = temp_store.list_sessions(limit=50)
        
        # Should return both sessions
        assert len(sessions) == 2
        session_ids = [s["session_id"] for s in sessions]
        assert "session-1" in session_ids
        assert "session-2" in session_ids
        
        # Session with None updated_at should appear last (empty string sorts before timestamps)
        assert sessions[-1]["session_id"] == "session-2"
        assert sessions[-1]["updated_at"] is None


class TestAgentSessionIntegration:
    """Tests for Agent integration with session store."""
    
    def test_agent_session_persistence(self):
        """Test that Agent persists session with session_id."""
        from praisonaiagents import Agent
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Patch the default session directory
            import praisonaiagents.session.store as store_module
            # Read from __dict__: DEFAULT_SESSION_DIR is resolved lazily via the
            # module __getattr__ unless somebody assigned it, and restoring a
            # resolved value would pin the store root for the whole test session.
            original_dir = store_module.__dict__.get("DEFAULT_SESSION_DIR")
            store_module.DEFAULT_SESSION_DIR = tmpdir
            
            # Reset global store
            store_module._default_store = None
            
            try:
                # Create agent with session_id
                agent = Agent(
                    name="TestAgent",
                    instructions="You are a test agent.",
                    memory=True,  # Enable memory for session
                    output="silent",
                )
                
                # Verify session store is initialized after first chat
                # (We can't actually call chat without API key, so we test init)
                # Agent with memory=True should be created successfully
                assert agent is not None
            finally:
                if original_dir is None:
                    store_module.__dict__.pop("DEFAULT_SESSION_DIR", None)
                else:
                    store_module.DEFAULT_SESSION_DIR = original_dir
                store_module._default_store = None
    
    def test_agent_no_session_id_no_persistence(self):
        """Test that Agent without session_id doesn't use session store."""
        from praisonaiagents import Agent
        
        agent = Agent(
            name="TestAgent",
            instructions="You are a test agent.",
            output="silent",
        )
        
        # Agent without memory enabled should not have session store
        assert agent._session_store is None or not hasattr(agent, '_session_store')
    
    def test_agent_with_db_no_session_store(self):
        """Test that Agent with DB adapter doesn't use session store."""
        from praisonaiagents import Agent
        
        # Mock DB adapter
        class MockDbAdapter:
            def on_agent_start(self, **kwargs):
                return []
        
        agent = Agent(
            name="TestAgent",
            instructions="You are a test agent.",
            memory=True,  # Enable memory
            output="silent",
        )
        
        # Agent should be created successfully
        assert agent is not None


class TestRuntimeStateMirroring:
    """Tests for runtime state mirroring functionality (Issue #1943)."""
    
    @pytest.fixture
    def temp_store(self):
        """Create a temporary session store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir)
            yield store
    
    def test_session_data_runtime_state_field(self):
        """Test that SessionData includes runtime_state field."""
        session = SessionData(session_id="test-123")
        assert hasattr(session, 'runtime_state')
        assert session.runtime_state == {}
        assert isinstance(session.runtime_state, dict)
    
    def test_session_data_runtime_state_serialization(self):
        """Test that runtime_state is included in to_dict/from_dict."""
        session = SessionData(session_id="test-123")
        session.runtime_state = {
            "native": {"turn-1": {"tool_calls": ["call-1", "call-2"]}},
            "plugin": {"turn-1": {"transcript": "some data"}}
        }
        
        # Test to_dict includes runtime_state
        d = session.to_dict()
        assert "runtime_state" in d
        assert d["runtime_state"] == session.runtime_state
        
        # Test from_dict preserves runtime_state
        restored = SessionData.from_dict(d)
        assert restored.runtime_state == session.runtime_state
    
    def test_session_data_runtime_state_backward_compatibility(self):
        """Test that sessions without runtime_state load correctly."""
        # Simulate old session data without runtime_state
        old_data = {
            "session_id": "old-session",
            "messages": [],
            "metadata": {},
            # No runtime_state field
        }
        
        session = SessionData.from_dict(old_data)
        assert session.runtime_state == {}  # Should default to empty dict
    
    def test_set_runtime_state(self, temp_store):
        """Test setting runtime state for a session."""
        session_id = "test-session"
        runtime_id = "native"
        turn_id = "turn-1"
        state = {"tool_calls": ["call-1", "call-2"], "transcript": "some data"}
        
        result = temp_store.set_runtime_state(session_id, runtime_id, turn_id, state)
        assert result is True
        
        # Verify state was saved
        retrieved_state = temp_store.get_runtime_state(session_id, runtime_id, turn_id)
        assert retrieved_state == state
    
    def test_get_runtime_state_single_turn(self, temp_store):
        """Test getting runtime state for a specific turn."""
        session_id = "test-session"
        runtime_id = "native"
        turn_id = "turn-1"
        state = {"tool_calls": ["call-1"]}
        
        temp_store.set_runtime_state(session_id, runtime_id, turn_id, state)
        
        retrieved_state = temp_store.get_runtime_state(session_id, runtime_id, turn_id)
        assert retrieved_state == state
    
    def test_get_runtime_state_all_turns(self, temp_store):
        """Test getting runtime state for all turns of a runtime."""
        session_id = "test-session"
        runtime_id = "native"
        
        # Add multiple turns
        temp_store.set_runtime_state(session_id, runtime_id, "turn-1", {"data": "turn1"})
        temp_store.set_runtime_state(session_id, runtime_id, "turn-2", {"data": "turn2"})
        
        all_turns = temp_store.get_runtime_state(session_id, runtime_id)
        assert len(all_turns) == 2
        assert all_turns["turn-1"] == {"data": "turn1"}
        assert all_turns["turn-2"] == {"data": "turn2"}
    
    def test_get_runtime_state_nonexistent(self, temp_store):
        """Test getting runtime state for nonexistent session/runtime/turn."""
        # Nonexistent session
        state = temp_store.get_runtime_state("nonexistent", "native", "turn-1")
        assert state == {}
        
        # Nonexistent runtime
        temp_store.add_user_message("test-session", "Hello")
        state = temp_store.get_runtime_state("test-session", "nonexistent", "turn-1")
        assert state == {}
        
        # Nonexistent turn
        temp_store.set_runtime_state("test-session", "native", "turn-1", {"data": "test"})
        state = temp_store.get_runtime_state("test-session", "native", "nonexistent")
        assert state == {}
    
    def test_clear_runtime_state_specific_runtime(self, temp_store):
        """Test clearing runtime state for a specific runtime."""
        session_id = "test-session"
        
        # Add state for multiple runtimes
        temp_store.set_runtime_state(session_id, "native", "turn-1", {"data": "native1"})
        temp_store.set_runtime_state(session_id, "plugin", "turn-1", {"data": "plugin1"})
        
        # Clear only native runtime
        result = temp_store.clear_runtime_state(session_id, "native")
        assert result is True
        
        # Verify native is cleared but plugin remains
        native_state = temp_store.get_runtime_state(session_id, "native")
        plugin_state = temp_store.get_runtime_state(session_id, "plugin")
        assert native_state == {}
        assert plugin_state == {"turn-1": {"data": "plugin1"}}
    
    def test_clear_runtime_state_all(self, temp_store):
        """Test clearing all runtime state for a session."""
        session_id = "test-session"
        
        # Add state for multiple runtimes
        temp_store.set_runtime_state(session_id, "native", "turn-1", {"data": "native1"})
        temp_store.set_runtime_state(session_id, "plugin", "turn-1", {"data": "plugin1"})
        
        # Clear all runtime state
        result = temp_store.clear_runtime_state(session_id)
        assert result is True
        
        # Verify all state is cleared
        session = temp_store.get_session(session_id)
        assert session.runtime_state == {}
    
    def test_runtime_state_persistence_across_instances(self, temp_store):
        """Test that runtime state persists across store instances."""
        session_dir = temp_store.session_dir
        session_id = "test-session"
        runtime_id = "native"
        turn_id = "turn-1"
        state = {"tool_calls": ["call-1", "call-2"], "transcript": "data"}
        
        # Set state with first store
        temp_store.set_runtime_state(session_id, runtime_id, turn_id, state)
        
        # Create new store instance
        store2 = DefaultSessionStore(session_dir=session_dir)
        
        # Verify state is restored
        retrieved_state = store2.get_runtime_state(session_id, runtime_id, turn_id)
        assert retrieved_state == state
    
    def test_runtime_state_with_concurrent_operations(self, temp_store):
        """Test runtime state operations don't interfere with messages."""
        session_id = "test-session"
        
        # Add messages
        temp_store.add_user_message(session_id, "Hello")
        temp_store.add_assistant_message(session_id, "Hi!")
        
        # Add runtime state
        temp_store.set_runtime_state(session_id, "native", "turn-1", {"tool_calls": ["call-1"]})
        
        # Verify both messages and runtime state are preserved
        history = temp_store.get_chat_history(session_id)
        assert len(history) == 2
        
        runtime_state = temp_store.get_runtime_state(session_id, "native", "turn-1")
        assert runtime_state == {"tool_calls": ["call-1"]}
    
    def test_runtime_state_file_format(self, temp_store):
        """Test that runtime state is properly saved to session file."""
        session_id = "test-session"
        runtime_id = "native"
        turn_id = "turn-1"
        state = {"tool_calls": ["call-1"], "metadata": {"timestamp": 123}}
        
        temp_store.set_runtime_state(session_id, runtime_id, turn_id, state)
        
        # Check file contents
        filepath = os.path.join(temp_store.session_dir, "test-session.json")
        assert os.path.exists(filepath)
        
        with open(filepath, "r") as f:
            data = json.load(f)
        
        assert "runtime_state" in data
        assert data["runtime_state"][runtime_id][turn_id] == state
    
    def test_multiple_runtimes_and_turns(self, temp_store):
        """Test complex scenario with multiple runtimes and turns."""
        session_id = "complex-session"
        
        # Add state for multiple runtimes and turns
        states = {
            ("native", "turn-1"): {"tool_calls": ["call-1"], "status": "completed"},
            ("native", "turn-2"): {"tool_calls": ["call-2", "call-3"], "status": "completed"},
            ("plugin", "turn-1"): {"transcript": "plugin data", "version": "1.0"},
            ("plugin", "turn-2"): {"transcript": "more plugin data", "version": "1.1"},
        }
        
        for (runtime_id, turn_id), state in states.items():
            temp_store.set_runtime_state(session_id, runtime_id, turn_id, state)
        
        # Verify all states can be retrieved
        for (runtime_id, turn_id), expected_state in states.items():
            retrieved_state = temp_store.get_runtime_state(session_id, runtime_id, turn_id)
            assert retrieved_state == expected_state
        
        # Verify runtime-level retrieval
        native_states = temp_store.get_runtime_state(session_id, "native")
        plugin_states = temp_store.get_runtime_state(session_id, "plugin")
        
        assert len(native_states) == 2
        assert len(plugin_states) == 2
        assert native_states["turn-1"]["status"] == "completed"
        assert plugin_states["turn-1"]["version"] == "1.0"
    
    def test_runtime_state_mirror_enabled_flag(self, temp_store):
        """Test that mirror_enabled flag controls whether runtime state is stored."""
        session_id = "test-session"
        runtime_id = "native"
        turn_id = "turn-1"
        state = {"tool_calls": ["call-1", "call-2"]}
        
        # Test with mirror_enabled=False (should not store)
        result = temp_store.set_runtime_state(
            session_id, runtime_id, turn_id, state, mirror_enabled=False
        )
        assert result is True  # Should return True (successfully skipped)
        
        # Verify state was NOT saved
        retrieved_state = temp_store.get_runtime_state(session_id, runtime_id, turn_id)
        assert retrieved_state == {}  # Should be empty
        
        # Test with mirror_enabled=True (should store)
        result = temp_store.set_runtime_state(
            session_id, runtime_id, turn_id, state, mirror_enabled=True
        )
        assert result is True
        
        # Verify state WAS saved
        retrieved_state = temp_store.get_runtime_state(session_id, runtime_id, turn_id)
        assert retrieved_state == state
    
    def test_runtime_state_deep_copy_protection(self, temp_store):
        """Test that modifications to original state don't affect stored state."""
        session_id = "test-session"
        runtime_id = "native"
        turn_id = "turn-1"
        original_state = {"tool_calls": ["call-1"], "metadata": {"key": "value"}}
        
        # Set runtime state
        temp_store.set_runtime_state(session_id, runtime_id, turn_id, original_state)
        
        # Modify original state
        original_state["tool_calls"].append("call-2")
        original_state["metadata"]["key"] = "modified"
        
        # Verify stored state is unaffected
        retrieved_state = temp_store.get_runtime_state(session_id, runtime_id, turn_id)
        assert retrieved_state == {"tool_calls": ["call-1"], "metadata": {"key": "value"}}
        assert retrieved_state != original_state
    
    def test_runtime_state_null_handling(self, temp_store):
        """Test that null runtime_state in JSON is handled correctly."""
        session_id = "test-session"
        
        # Manually create a session file with null runtime_state
        filepath = os.path.join(temp_store.session_dir, f"{session_id}.json")
        session_data = {
            "session_id": session_id,
            "messages": [],
            "metadata": {},
            "runtime_state": None  # Explicitly null
        }
        
        with open(filepath, "w") as f:
            json.dump(session_data, f)
        
        # Verify that loading handles null correctly
        session = temp_store.get_session(session_id)
        assert session.runtime_state == {}  # Should default to empty dict, not None


class TestSessionArchive:
    """Tests for archived_messages serialization (Issue #2709)."""

    def test_archived_messages_default_empty(self):
        session = SessionData(session_id="a")
        assert session.archived_messages == []

    def test_archived_messages_roundtrip(self):
        session = SessionData(session_id="a")
        session.archived_messages.append(SessionMessage(role="user", content="old"))
        restored = SessionData.from_dict(session.to_dict())
        assert len(restored.archived_messages) == 1
        assert restored.archived_messages[0].content == "old"

    def test_archived_messages_backward_compatible(self):
        # Old files without archived_messages must load cleanly.
        session = SessionData.from_dict({"session_id": "a", "messages": []})
        assert session.archived_messages == []


class TestRetentionPolicy:
    """Tests for the non-destructive retention policy (Issue #2709)."""

    def test_default_rollup_is_bounded_and_retains_recent_archive_content(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            monkeypatch.setattr(DefaultSessionStore, "_spill_dir", lambda self: tmpdir + "/spill")
            store = DefaultSessionStore(session_dir=tmpdir)
            for i in range(220):
                store.add_user_message("s", f"archived marker {i} " + "x" * 300)
            reloaded = DefaultSessionStore(session_dir=tmpdir)
            session = reloaded.get_session("s")
            row = reloaded.get_chat_history("s")[0]
            summary = row["content"]
            assert len(summary) < 3000
            assert row["role"] == "user"
            assert "archived marker 119" in summary
            assert "archived marker 109 " not in summary
            assert reloaded.get_working_history("s")[0] == row
            assert reloaded._working_history_view("s")[0][0] == row
            assert len(reloaded.get_working_history("s", max_messages=2)) == 2
            excerpts = session.messages[0].metadata["recent_excerpts"]
            assert len(excerpts) == 10
            assert excerpts[-1]["content"].startswith("archived marker 119")
            assert len(excerpts[-1]["content"]) == 200
            assert session.messages[0].metadata["compacted_count"] == 120
            assert len(session.archived_messages) == 120

    def test_bulk_rollup_counts_empty_turns_without_displacing_excerpts(self, tmp_path, monkeypatch):
        monkeypatch.setattr(DefaultSessionStore, "_spill_dir", lambda self: str(tmp_path / "spill"))
        store = DefaultSessionStore(session_dir=str(tmp_path), active_window=4)
        history = [{"role": "user", "content": "keep this"}]
        history.extend({"role": "assistant", "content": ""} for _ in range(10))
        history.extend({"role": "user", "content": f"fresh {i}"} for i in range(4))
        assert store.set_chat_history("s", history)
        summary = store.get_session("s").messages[0]
        assert summary.metadata["compacted_count"] == 11
        assert summary.metadata["recent_excerpts"] == [history[0]]

    def test_rollup_after_clear_with_null_content(self, tmp_path, monkeypatch):
        monkeypatch.setattr(DefaultSessionStore, "_spill_dir", lambda self: str(tmp_path / "spill"))
        store = DefaultSessionStore(session_dir=str(tmp_path), active_window=4)
        for i in range(6):
            store.add_user_message("s", f"old {i}")
        assert store.clear_session("s")
        restored = store.get_session("s")
        restored.messages.append(SessionMessage(role="assistant", content=None))
        assert store._save_session(restored)
        store = DefaultSessionStore(session_dir=str(tmp_path), active_window=4)
        assert store.get_session("s").messages[0].content is None
        for i in range(5):
            store.add_user_message("s", f"fresh {i}")
        session = store.get_session("s")
        assert session.messages[0].metadata["recent_excerpts"] == [
            {"role": "user", "content": "fresh 0"}
        ]
        assert session.messages[-1].content == "fresh 4"

    def test_history_readers_handle_null_metadata(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        session_dir = str(tmp_path)
        store = DefaultSessionStore(session_dir=session_dir)
        assert store.set_chat_history("s", [
            {"role": "user", "content": "hello", "metadata": None}
        ])

        reloaded = DefaultSessionStore(session_dir=session_dir)
        expected = [{"role": "user", "content": "hello"}]
        assert reloaded.get_chat_history("s") == expected
        assert reloaded.get_working_history("s") == expected

    @pytest.mark.parametrize("max_messages", [0, None])
    def test_compact_working_history_preserves_unlimited_store_limit(
        self, tmp_path, monkeypatch, max_messages
    ):
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        options = {
            "session_dir": str(tmp_path),
            "max_messages": max_messages,
            "active_window": 2,
            "retention": RETENTION_COMPACT,
        }
        store = DefaultSessionStore(**options)
        for content in ("archived detail", "still active", "newest"):
            assert store.add_user_message("s", content)

        reloaded = DefaultSessionStore(**options)
        history = reloaded.get_working_history("s")
        assert len(history) == 3
        assert "archived detail" in history[0]["content"]
        assert [row["content"] for row in history[1:]] == ["still active", "newest"]

    def test_compact_is_default_and_non_destructive(self):
        """Default retention summarises + archives overflow instead of dropping it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=4)
            assert store.retention == RETENTION_COMPACT

            for i in range(10):
                store.add_user_message("s", f"Message {i}")

            session = store.get_session("s")
            # Active window: 1 summary + last 4 recent turns
            assert session.messages[0].metadata.get("compaction") is True
            assert session.messages[0].role == "system"
            recent = [m.content for m in session.messages[1:]]
            assert recent == ["Message 6", "Message 7", "Message 8", "Message 9"]

            # Nothing silently dropped — early turns preserved in the archive.
            archived = [m.content for m in session.archived_messages]
            assert "Message 0" in archived
            assert "Message 5" in archived

    def test_compact_summary_survives_reload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=3)
            for i in range(8):
                store.add_user_message("s", f"m{i}")

            store2 = DefaultSessionStore(session_dir=tmpdir, active_window=3)
            history = store2.get_chat_history("s")
            assert history[0]["role"] == "user"
            assert "Summary" in history[0]["content"] or "summary" in history[0]["content"].lower()
            assert history[-1]["content"] == "m7"

    def test_compact_does_not_nest_summaries(self):
        """Repeated overflow must not stack multiple summary messages."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=3)
            for i in range(20):
                store.add_user_message("s", f"m{i}")

            session = store.get_session("s")
            summaries = [m for m in session.messages if m.metadata.get("compaction")]
            assert len(summaries) == 1
            assert session.messages[0] is not None

    def test_truncate_retention_is_destructive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(
                session_dir=tmpdir, active_window=4, retention=RETENTION_TRUNCATE
            )
            for i in range(10):
                store.add_user_message("s", f"m{i}")

            session = store.get_session("s")
            assert len(session.messages) == 4
            assert [m.content for m in session.messages] == ["m6", "m7", "m8", "m9"]
            # Truncate does not archive.
            assert session.archived_messages == []

    def test_legacy_max_messages_stays_truncate(self):
        """Explicit non-default max_messages keeps old truncate behaviour."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, max_messages=5)
            assert store.retention == RETENTION_TRUNCATE
            for i in range(10):
                store.add_user_message("s", f"m{i}")
            history = store.get_chat_history("s")
            assert len(history) == 5
            assert history[0]["content"] == "m5"
            assert history[4]["content"] == "m9"

    def test_keep_all_retention_never_trims(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(
                session_dir=tmpdir, active_window=3, retention=RETENTION_KEEP_ALL
            )
            for i in range(10):
                store.add_user_message("s", f"m{i}")

            history = store.get_chat_history("s")
            assert len(history) == 10
            assert history[0]["content"] == "m0"
            assert history[9]["content"] == "m9"

    def test_invalid_retention_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError):
                DefaultSessionStore(session_dir=tmpdir, retention="bogus")

    def test_compact_logs_once_per_rollup(self, caplog):
        import logging
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=2)
            with caplog.at_level(logging.INFO):
                for i in range(5):
                    store.add_user_message("s", f"m{i}")
            compaction_logs = [
                r for r in caplog.records if "compacted" in r.getMessage()
            ]
            # active_window=2 with 5 adds overflows exactly once per add past the
            # window (adds 3, 4, 5 -> 3 rollups). Each rollup logs exactly once;
            # a "compacted 0" spam regression would break this count.
            assert len(compaction_logs) == 3
            assert all(
                "compacted 0" not in r.getMessage() for r in compaction_logs
            )

    def test_compact_preserves_true_count_across_rollups(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=2)
            for i in range(10):
                store.add_user_message("s", f"m{i}")
            session = store.get_session("s")
            summary = session.messages[0]
            assert summary.metadata.get("compaction") is True
            # 10 messages, window=2 -> 8 raw turns archived; the running
            # compacted_count must reflect all of them, not just the last batch.
            assert summary.metadata.get("compacted_count") == 8
            assert len(session.archived_messages) == 8


class TestDefaultStoreEnvConfig:
    """Env-var driven retention config for the global default store (Issue #2709)."""

    def _reset_store(self, store_module):
        store_module._default_store = None

    def test_env_sets_retention_and_window(self):
        import praisonaiagents.session.store as store_module
        self._reset_store(store_module)
        with patch.dict(os.environ, {
            "PRAISONAI_SESSION_RETENTION": "keep_all",
            "PRAISONAI_SESSION_ACTIVE_WINDOW": "7",
        }):
            try:
                store = store_module.get_default_session_store()
                assert store.retention == RETENTION_KEEP_ALL
                assert store.active_window == 7
            finally:
                self._reset_store(store_module)

    def test_invalid_env_retention_falls_back(self):
        import praisonaiagents.session.store as store_module
        self._reset_store(store_module)
        with patch.dict(os.environ, {"PRAISONAI_SESSION_RETENTION": "bogus"}):
            try:
                store = store_module.get_default_session_store()
                assert store.retention == RETENTION_COMPACT
            finally:
                self._reset_store(store_module)

    def test_default_store_is_compact(self):
        import praisonaiagents.session.store as store_module
        self._reset_store(store_module)
        env_without = {
            k: v for k, v in os.environ.items()
            if k not in ("PRAISONAI_SESSION_RETENTION", "PRAISONAI_SESSION_ACTIVE_WINDOW")
        }
        with patch.dict(os.environ, env_without, clear=True):
            try:
                store = store_module.get_default_session_store()
                assert store.retention == RETENTION_COMPACT
            finally:
                self._reset_store(store_module)


class TestCompactionCheckpoint:
    """Tests for compaction checkpoint persistence (Issue #2741)."""

    @pytest.fixture
    def temp_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir)
            yield store

    @staticmethod
    def _append_prefix(store, summary, messages, view=None):
        from praisonaiagents.session.store import CompactionCheckpoint

        if view is None:
            _, view = store._working_history_view("s1")
        return store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint(summary), messages, view, view.checkpoint,
        )

    def test_checkpoint_dataclass_roundtrip(self):
        """CompactionCheckpoint serializes and deserializes losslessly."""
        from praisonaiagents.session.store import CompactionCheckpoint

        cp = CompactionCheckpoint(
            summary="condensed history",
            message_index=3,
            tokens_before=1000,
            tokens_after=200,
        )
        restored = CompactionCheckpoint.from_dict(cp.to_dict())
        assert restored.summary == "condensed history"
        assert restored.message_index == 3
        assert restored.tokens_before == 1000
        assert restored.tokens_after == 200
        assert restored.as_message() == {"role": "system", "content": "condensed history"}

    @pytest.mark.parametrize("system_refs", [5, [[]]])
    def test_malformed_system_references_do_not_break_resume(self, system_refs):
        restored = SessionData.from_dict({
            "session_id": "s1",
            "messages": [{"role": "user", "content": "old"}, {"role": "user", "content": "recent"}],
            "last_compaction": {"summary": "recap", "message_index": 1, "system_refs": system_refs},
        })
        assert [m["content"] for m in restored.get_working_history()] == ["recap", "recent"]

    def test_append_checkpoint_persists(self, temp_store):
        """append_compaction_checkpoint writes a durable checkpoint."""
        temp_store.add_user_message("s1", "m1")
        temp_store.add_assistant_message("s1", "m2")

        ok = temp_store.append_compaction_checkpoint(
            "s1", "SUMMARY", tokens_before=500, tokens_after=100
        )
        assert ok is True

        session = temp_store.get_session("s1")
        assert session.last_compaction is not None
        assert session.last_compaction.summary == "SUMMARY"
        assert session.last_compaction.message_index == 2

    def test_retained_system_rows_after_recompaction_trim_and_rewind(self, temp_store):
        for role, text in [("system", "first rule"), ("user", "old"), ("system", "second rule"),
                           ("user", "older"), ("assistant", "recent"), ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        assert self._append_prefix(temp_store, "first", original[:4])
        working = temp_store.get_working_history("s1")
        assert self._append_prefix(temp_store, "second", working[:-1])
        recap = temp_store.get_session("s1").last_compaction.summary
        assert "first" in recap and "second" in recap
        assert [m["content"] for m in temp_store.get_working_history("s1")] == [
            "first rule", "second rule", recap, "last"
        ]

        # An unreadable covered row shifts both the summary anchor and a
        # referenced system row. Recent turns and instructions still align.
        data = temp_store.get_session("s1").to_dict()
        data["messages"][1] = None
        restored = SessionData.from_dict(data)
        assert [m["content"] for m in restored.get_working_history(3)] == [
            "second rule", recap, "last"
        ]
        restored.trim_messages(3)
        assert [m["content"] for m in restored.get_working_history()] == [recap, "last"]
        restored._truncate_messages(1)
        assert restored.last_compaction is None
        assert [m["content"] for m in restored.get_working_history()] == ["older"]

    @pytest.mark.parametrize("retained", [True, False])
    def test_developer_row_replays_only_when_compactor_retained_it(
            self, temp_store, retained):
        # The compactor keeps developer instructions verbatim and out
        # of the recap; the checkpoint must replay a retained
        # developer row on resume, and must not resurrect one the
        # compactor dropped.
        from praisonaiagents.session.store import CompactionCheckpoint

        for role, text in [("developer", "dev rule"), ("user", "old"),
                           ("assistant", "older"), ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap"), original[:3], view,
            view.checkpoint,
            retained_messages=[original[0]] if retained else [],
        )
        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working] == (
            ["dev rule", "recap", "last"] if retained else ["recap", "last"])

    def test_dropped_developer_row_not_resurrected_by_prior_checkpoint(
            self, temp_store):
        # First checkpoint retains the developer row (embedded in the
        # persisted summary for older readers, replayed once here);
        # a later pass that drops it must not resurrect it from the
        # prior checkpoint's references or embedded copy.
        from praisonaiagents.session.store import CompactionCheckpoint

        for role, text in [("developer", "dev rule"), ("user", "old"),
                           ("assistant", "older"), ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap"), original[:3], view,
            view.checkpoint, retained_messages=[original[0]])
        session = temp_store._read_session_fresh("s1")
        assert "dev rule" in session.last_compaction.summary
        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working] == ["dev rule", "recap", "last"]

        for role, text in [("user", "newer"), ("assistant", "newer reply"),
                           ("user", "latest")]:
            temp_store.add_message("s1", role, text)
        messages = working + [
            {"role": "user", "content": "newer"},
            {"role": "assistant", "content": "newer reply"},
            {"role": "user", "content": "latest"},
        ]
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap two"), messages[:5], view,
            view.checkpoint, retained_messages=[])
        working = temp_store.get_working_history("s1")
        assert all("dev rule" not in m["content"] for m in working)
        assert working[-1]["content"] == "latest"

    def test_summary_fits_checks_rendered_summary_not_embedded_developer(
            self, temp_store):
        # compacted_tokens already counts the retained developer row,
        # and as_message() strips its embedded compatibility copy, so
        # the budget check must see the rendered summary only --
        # otherwise large developer instructions count twice and a
        # checkpoint whose replay fits is rejected.
        from praisonaiagents.session.store import CompactionCheckpoint

        for role, text in [("developer", "dev rule " * 50), ("user", "old"),
                           ("assistant", "older"), ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        seen = []
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap"), original[:3], view,
            view.checkpoint, retained_messages=[original[0]],
            summary_fits=lambda combined, prior: seen.append(combined) or True)
        assert seen == ["recap"]
        # The stored copy still embeds it for older readers.
        session = temp_store._read_session_fresh("s1")
        assert "dev rule" in session.last_compaction.summary

    def test_ordinary_summary_with_replay_marker_renders_verbatim(
            self, temp_store):
        # The embedded-developer framing is metadata only when closed
        # by its end marker; a caller recap merely containing the
        # opening marker must not lose everything after it.
        from praisonaiagents.session.store import _RETAINED_DEVELOPER_MARKER

        temp_store.add_user_message("s1", "old")
        summary = "Facts A" + _RETAINED_DEVELOPER_MARKER + "Facts B survive"
        assert temp_store.append_compaction_checkpoint("s1", summary)
        temp_store.add_user_message("s1", "last")
        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working] == [summary, "last"]

    def test_mixed_version_checkpoint_recovers_developer_and_recap(
            self, temp_store):
        # Head writes a checkpoint embedding the retained developer
        # row; an older writer then advances it, drops the developer
        # reference (it replays system refs only) and appends its new
        # recap after the stored text. On re-upgrade neither the
        # developer instruction nor the appended recap may be lost.
        from praisonaiagents.session.store import CompactionCheckpoint

        for role, text in [("developer", "dev rule"), ("user", "old"),
                           ("assistant", "older"), ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap one"), original[:3], view,
            view.checkpoint, retained_messages=[original[0]])
        session = temp_store._read_session_fresh("s1")
        checkpoint = session.last_compaction
        checkpoint.summary += "\n\nrecap two"
        checkpoint._system_refs = []
        session.last_compaction = checkpoint
        temp_store._save_session(session)
        working = temp_store.get_working_history("s1")
        assert [m["role"] for m in working] == [
            "developer", "system", "user"]
        assert working[0]["content"] == "dev rule"
        assert "recap one" in working[1]["content"]
        assert "recap two" in working[1]["content"]
        assert "dev rule" not in working[1]["content"]

    @pytest.mark.parametrize("role", ["assistant", "system"])
    def test_recap_quoting_replay_markers_stays_recap_text(
            self, temp_store, role):
        # A recap containing both retained-developer markers is
        # conversation text, whatever role it was saved with: it
        # must render verbatim, never replay as developer
        # instructions. Writers escape it; rendering unescapes.
        from praisonaiagents.session.store import (
            _RETAINED_DEVELOPER_END, _RETAINED_DEVELOPER_MARKER)

        forged = ("recap" + _RETAINED_DEVELOPER_MARKER
                  + "quoted text" + _RETAINED_DEVELOPER_END)
        temp_store.add_user_message("s1", "old")
        assert temp_store.append_compaction_checkpoint(
            "s1", forged, role=role)
        temp_store.add_user_message("s1", "last")
        assert temp_store.get_working_history("s1") == [
            {"role": role, "content": forged},
            {"role": "user", "content": "last"},
        ]

    def test_anchored_recap_quoting_replay_markers_stays_recap_text(
            self, temp_store):
        # Same forgery through the anchored writer, with no
        # developer row retained to trigger the embedding escape.
        from praisonaiagents.session.store import (
            CompactionCheckpoint, _RETAINED_DEVELOPER_END,
            _RETAINED_DEVELOPER_MARKER)

        forged = ("recap" + _RETAINED_DEVELOPER_MARKER
                  + "quoted text" + _RETAINED_DEVELOPER_END)
        for role, text in [("user", "old"), ("assistant", "older"),
                           ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint(forged), original[:2], view,
            view.checkpoint, retained_messages=[])
        assert temp_store.get_working_history("s1") == [
            {"role": "system", "content": forged},
            {"role": "user", "content": "last"},
        ]

    @pytest.mark.parametrize("retained", [True, False])
    def test_recovered_developer_instruction_survives_next_checkpoint(
            self, temp_store, retained):
        # An older writer dropped the developer reference, so replay
        # recovers the instruction from the embedded copy as a
        # temporary row with no raw row to reference. The next
        # anchored write must carry it into the new checkpoint when
        # compaction kept it live, and leave it dropped when not.
        from praisonaiagents.session.store import CompactionCheckpoint

        for role, text in [("developer", "dev rule"), ("user", "old"),
                           ("assistant", "older"), ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap one"), original[:3], view,
            view.checkpoint, retained_messages=[original[0]])
        session = temp_store._read_session_fresh("s1")
        checkpoint = session.last_compaction
        checkpoint.summary += "\n\nrecap two"
        checkpoint._system_refs = []
        session.last_compaction = checkpoint
        temp_store._save_session(session)
        working = temp_store.get_working_history("s1")
        assert working[0] == {"role": "developer", "content": "dev rule"}

        for role, text in [("user", "newer"), ("assistant", "reply"),
                           ("user", "latest")]:
            temp_store.add_message("s1", role, text)
        messages = working + [
            {"role": "user", "content": "newer"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "latest"},
        ]
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap three"), messages[:5], view,
            view.checkpoint,
            retained_messages=[working[0]] if retained else [])
        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working].count("dev rule") == (
            1 if retained else 0)
        assert working[-1]["content"] == "latest"

    def test_partially_referenced_embedded_developer_recovers_rest(
            self, temp_store):
        # References resolve only one of two embedded developer
        # rows: replay recovers the other from the embedded copy
        # without duplicating the referenced one, and the next
        # anchored write carries both.
        from praisonaiagents.session.store import CompactionCheckpoint

        for role, text in [("developer", "dev A"), ("developer", "dev B"),
                           ("user", "old"), ("assistant", "older"),
                           ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap"), original[:4], view,
            view.checkpoint, retained_messages=original[:2])
        session = temp_store._read_session_fresh("s1")
        checkpoint = session.last_compaction
        checkpoint._system_refs = [session.messages[1]._checkpoint_key()]
        session.last_compaction = checkpoint
        temp_store._save_session(session)
        working = temp_store.get_working_history("s1")
        # The recovered older row replays ahead of the referenced
        # newer one, in embedded order -- appending it after the
        # surviving reference would reverse their priority.
        assert [m["content"] for m in working[:2]] == ["dev A", "dev B"]

        for role, text in [("user", "newer"), ("assistant", "reply"),
                           ("user", "latest")]:
            temp_store.add_message("s1", role, text)
        messages = working + [
            {"role": "user", "content": "newer"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "latest"},
        ]
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap two"), messages[:-1], view,
            view.checkpoint,
            retained_messages=[m for m in working
                               if m["role"] == "developer"])
        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working[:2]] == ["dev A", "dev B"]
        assert working[-1]["content"] == "latest"

    def test_recovered_developer_chunks_keep_embedded_order(
            self, temp_store):
        # References resolve only the second and fourth embedded
        # developer rows: both recovered chunks replay in place,
        # and the next checkpoint carries the chunks compaction
        # kept (in order) while leaving a dropped chunk dropped.
        from praisonaiagents.session.store import CompactionCheckpoint

        for text in ["dev A", "dev B", "dev C", "dev D"]:
            temp_store.add_message("s1", "developer", text)
        for role, text in [("user", "old"), ("assistant", "older"),
                           ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap"), original[:6], view,
            view.checkpoint, retained_messages=original[:4])
        session = temp_store._read_session_fresh("s1")
        checkpoint = session.last_compaction
        checkpoint._system_refs = [
            session.messages[1]._checkpoint_key(),
            session.messages[3]._checkpoint_key(),
        ]
        session.last_compaction = checkpoint
        temp_store._save_session(session)
        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working[:4]] == [
            "dev A", "dev B", "dev C", "dev D"]

        for role, text in [("user", "newer"), ("assistant", "reply"),
                           ("user", "latest")]:
            temp_store.add_message("s1", role, text)
        messages = working + [
            {"role": "user", "content": "newer"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "latest"},
        ]
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap two"), messages[:-1], view,
            view.checkpoint,
            retained_messages=[m for m in working
                               if m["role"] == "developer"
                               and m["content"] != "dev C"])
        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working[:3]] == [
            "dev A", "dev B", "dev D"]
        assert "dev C" not in [m["content"] for m in working]

    def test_identical_tail_instruction_does_not_duplicate_replay(
            self, temp_store):
        # First checkpoint retains the developer row; a later pass
        # drops that occurrence while an identical instruction sits
        # in the retained tail. The tail row replays raw, so the old
        # reference must not also replay: exactly one copy on resume.
        from praisonaiagents.session.store import CompactionCheckpoint

        for role, text in [("developer", "dev rule"), ("user", "old"),
                           ("assistant", "older"), ("user", "last")]:
            temp_store.add_message("s1", role, text)
        original = temp_store.get_chat_history("s1")
        _, view = temp_store._working_history_view("s1")
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap"), original[:3], view,
            view.checkpoint, retained_messages=[original[0]])
        for role, text in [("user", "newer"), ("assistant", "reply"),
                           ("developer", "dev rule"), ("user", "latest")]:
            temp_store.add_message("s1", role, text)
        working = temp_store.get_working_history("s1")
        messages = working
        _, view = temp_store._working_history_view("s1")
        # Summarize through "reply"; the identical tail developer row
        # is outside the summarized prefix, so ChatMixin passes no
        # retained survivor for it.
        assert temp_store._write_compaction_checkpoint(
            "s1", CompactionCheckpoint("recap two"), messages[:4], view,
            view.checkpoint, retained_messages=[])
        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working].count("dev rule") == 1
        assert working[-1]["content"] == "latest"

    def test_legacy_assistant_summary_is_an_input_not_a_raw_turn(self, temp_store):
        temp_store.add_user_message("s1", "original")
        temp_store.append_compaction_checkpoint("s1", "old recap", role="assistant")
        temp_store.add_assistant_message("s1", "old recap")  # same content, actually persisted
        temp_store.add_user_message("s1", "latest")
        history, window = temp_store._working_history_view("s1")
        assert self._append_prefix(temp_store, "new recap", history[:-1], window)
        working = temp_store.get_working_history("s1")
        assert len(working) == 2
        assert working[0]["content"] == "new recap"
        assert working[1]["content"] == "latest"

    def test_summarized_prefix_starts_at_previous_checkpoint(self, temp_store):
        for text in ("same", "same", "same", "same", "latest"):
            temp_store.add_user_message("s1", text)
        first_two = temp_store.get_chat_history("s1")[:2]
        assert self._append_prefix(temp_store, "first summary", first_two)
        working, view = temp_store._working_history_view("s1")
        assert [m["content"] for m in working] == ["first summary", "same", "same", "latest"]

        # A separate writer appends after the second compactor reads its input.
        temp_store.add_assistant_message("s1", "concurrent append")
        assert self._append_prefix(temp_store, "next summary", working[:3], view)
        reopened = DefaultSessionStore(session_dir=temp_store.session_dir)
        resumed = reopened.get_working_history("s1")
        assert "first summary" in resumed[0]["content"]
        assert [m["content"] for m in resumed[1:]] == ["latest", "concurrent append"]

    def test_checkpoint_preserves_both_recaps_verbatim(self, temp_store):
        temp_store.add_user_message("s1", "previous turn")
        prior = "Earlier activity. " * 300 + "Prior authorization expires Monday."
        temp_store.append_compaction_checkpoint("s1", prior)
        temp_store.add_user_message("s1", "new turn")
        temp_store.add_assistant_message("s1", "still recent")
        working = temp_store.get_working_history("s1")
        current = "New activity. " * 200 + "Replacement key confirmed."
        assert self._append_prefix(temp_store, current, working[:-1])
        assert [m["content"] for m in temp_store.get_working_history("s1")] == [
            f"{prior}\n\n{current}", "still recent",
        ]

    @pytest.mark.parametrize("current_template", [
        "[Previous conversation summary]\n{prior}\n[user]: new turn...",
        "[Iterative conversation summary]\n[Previous Summary]: {prior}\n[New Activity]:\n[user]: new turn...",
        "{prior}",
    ])
    def test_checkpoint_does_not_duplicate_carried_prior_recap(
            self, temp_store, current_template):
        # preserve_system=False summarizers carry the prior recap
        # whole into the new summary; the anchored write must not
        # prepend it a second time.
        temp_store.add_user_message("s1", "previous turn")
        prior = "Facts A: authorization expires Monday."
        temp_store.append_compaction_checkpoint("s1", prior)
        temp_store.add_user_message("s1", "new turn")
        temp_store.add_assistant_message("s1", "still recent")
        working = temp_store.get_working_history("s1")
        current = current_template.format(prior=prior)
        assert self._append_prefix(temp_store, current, working[:-1])
        resumed = temp_store.get_working_history("s1")
        assert resumed[0]["content"].count(prior) == 1
        assert resumed[0]["content"] == current

    def test_checkpoint_prepends_prior_quoted_only_as_substring(self, temp_store):
        # A recap merely quoting the prior text inside a sentence is
        # not coverage: the verbatim prior copy must still prepend.
        temp_store.add_user_message("s1", "previous turn")
        prior = "Facts A: authorization expires Monday."
        temp_store.append_compaction_checkpoint("s1", prior)
        temp_store.add_user_message("s1", "new turn")
        temp_store.add_assistant_message("s1", "still recent")
        working = temp_store.get_working_history("s1")
        current = f"The note '{prior}' was superseded by Facts B."
        assert self._append_prefix(temp_store, current, working[:-1])
        assert temp_store.get_working_history("s1")[0]["content"] == (
            f"{prior}\n\n{current}")

    def test_bounded_view_cannot_skip_repeated_turns(self, temp_store):
        for text in ("same", "kept", "same", "kept"):
            temp_store.add_user_message("s1", text)
        history, window = temp_store._working_history_view("s1", max_messages=2)
        temp_store.add_user_message("s1", "new")
        assert not self._append_prefix(temp_store, "bounded summary", history[:1], window)
        assert [m["content"] for m in temp_store.get_working_history("s1")] == ["same", "kept", "same", "kept", "new"]

    @pytest.mark.parametrize("backend", ["json", "hierarchy", "sqlite_transcript", "sqlite_index"])
    def test_limited_history_cannot_cover_a_gap(self, tmp_path, backend):
        from praisonaiagents.session.hierarchy import HierarchicalSessionStore
        from praisonaiagents.session.sqlite_store import SqliteSessionStore
        from praisonaiagents.session.sqlite_transcript_store import SqliteTranscriptStore

        store_type = {"json": DefaultSessionStore, "hierarchy": HierarchicalSessionStore,
                      "sqlite_transcript": SqliteTranscriptStore, "sqlite_index": SqliteSessionStore}[backend]
        temp_store = store_type(session_dir=str(tmp_path))
        for text in ("older", "gap", "visible", "latest"):
            temp_store.add_user_message("s1", text)
        older = temp_store.get_chat_history("s1")[:1]
        assert self._append_prefix(temp_store, "previous", older)
        before = temp_store.get_session("s1").to_dict()
        limited, window = temp_store._working_history_view("s1", max_messages=3)
        assert [m["content"] for m in limited] == ["previous", "visible", "latest"]
        assert not self._append_prefix(temp_store, "limited", limited[:2], window)
        assert temp_store.get_session("s1").to_dict() == before

    def test_stale_view_cannot_replace_a_newer_checkpoint(self, temp_store):
        for text in ("same", "same", "same", "same", "same", "latest"):
            temp_store.add_user_message("s1", text)
        raw = temp_store.get_chat_history("s1")
        assert self._append_prefix(temp_store, "original recap", raw[:1])
        history, window = temp_store._working_history_view("s1")
        assert self._append_prefix(temp_store, "new recap", history[:2], window)
        expected = temp_store.get_session("s1").last_compaction
        assert not self._append_prefix(temp_store, "stale recap", history[:-1], window)
        assert temp_store.get_session("s1").last_compaction == expected

    def test_working_history_uses_checkpoint(self, temp_store):
        """Resume reconstructs summary + tail, not the raw transcript."""
        temp_store.add_user_message("s1", "old-1")
        temp_store.add_assistant_message("s1", "old-2")
        temp_store.append_compaction_checkpoint("s1", "SUMMARY OF OLD")
        # New messages after the checkpoint form the retained tail.
        temp_store.add_user_message("s1", "new-1")
        temp_store.add_assistant_message("s1", "new-2")

        working = temp_store.get_working_history("s1")
        assert working[0] == {"role": "system", "content": "SUMMARY OF OLD"}
        assert [m["content"] for m in working[1:]] == ["new-1", "new-2"]
        # Raw history is still fully available for audit/replay.
        raw = temp_store.get_chat_history("s1")
        assert [m["content"] for m in raw] == ["old-1", "old-2", "new-1", "new-2"]

    def test_working_history_backward_compat_no_checkpoint(self, temp_store):
        """Sessions without a checkpoint resume from raw messages unchanged."""
        temp_store.add_user_message("s1", "a")
        temp_store.add_assistant_message("s1", "b")

        working = temp_store.get_working_history("s1")
        assert [m["content"] for m in working] == ["a", "b"]

    def test_checkpoint_persists_across_instances(self, temp_store):
        """Checkpoint survives being reloaded by a fresh store instance."""
        session_dir = temp_store.session_dir
        temp_store.add_user_message("s1", "old")
        temp_store.append_compaction_checkpoint("s1", "SUMMARY")
        temp_store.add_user_message("s1", "tail")

        store2 = DefaultSessionStore(session_dir=session_dir)
        working = store2.get_working_history("s1")
        assert working[0]["content"] == "SUMMARY"
        assert working[-1]["content"] == "tail"

    def test_trim_shifts_checkpoint_index(self):
        """Trimming the transcript head keeps the checkpoint anchor aligned."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, max_messages=4)
            for i in range(3):
                store.add_user_message("s1", f"pre-{i}")
            store.append_compaction_checkpoint("s1", "SUMMARY")  # index == 3
            for i in range(3):
                store.add_user_message("s1", f"post-{i}")

            # Only the last 4 raw messages remain after trimming.
            raw = store.get_chat_history("s1")
            assert len(raw) == 4
            # Working history = summary + whatever tail survived the trim.
            working = store.get_working_history("s1")
            assert working[0]["content"] == "SUMMARY"
            # Tail should be the post-compaction messages that survived.
            assert working[-1]["content"] == "post-2"

    def test_empty_summary_not_persisted(self, temp_store):
        """A blank/whitespace summary is a no-op and never writes a checkpoint.

        This prevents replaying an empty ``{"role": "system", "content": ""}``
        message into the LLM context on resume.
        """
        temp_store.add_user_message("s1", "a")
        assert temp_store.append_compaction_checkpoint("s1", "") is False
        assert temp_store.append_compaction_checkpoint("s1", "   ") is False
        session = temp_store.get_session("s1")
        # No checkpoint written; resume falls back to raw history.
        assert session.last_compaction is None
        working = temp_store.get_working_history("s1")
        assert working == [{"role": "user", "content": "a"}]

    def test_set_chat_history_clears_stale_checkpoint(self, temp_store):
        """Replacing the transcript invalidates the compaction anchor.

        Regression for the stale-checkpoint data-loss path: without clearing
        ``last_compaction``, a smaller replacement transcript would clamp the
        tail to empty and silently drop every replaced message on resume.
        """
        temp_store.add_user_message("s1", "old-1")
        temp_store.add_assistant_message("s1", "old-2")
        temp_store.append_compaction_checkpoint("s1", "SUMMARY")

        # Simulate api.save_state(): replace with a fresh, smaller transcript.
        temp_store.set_chat_history(
            "s1", [{"role": "user", "content": "fresh"}]
        )

        session = temp_store.get_session("s1")
        assert session.last_compaction is None
        # Working history returns the full new transcript, nothing dropped.
        working = temp_store.get_working_history("s1")
        assert working == [{"role": "user", "content": "fresh"}]

    def test_clear_session_clears_checkpoint(self, temp_store):
        """clear_session drops the compaction anchor along with messages."""
        temp_store.add_user_message("s1", "old-1")
        temp_store.append_compaction_checkpoint("s1", "SUMMARY")
        temp_store.clear_session("s1")

        session = temp_store.get_session("s1")
        assert session.last_compaction is None
        assert temp_store.get_working_history("s1") == []


class TestSpillOnWriteFailure:
    """Issue #3597: durable-write failure spills + signals + recovers."""

    @pytest.fixture
    def env(self, tmp_path, monkeypatch):
        """Isolate PRAISONAI_HOME so the spill dir is under a temp path."""
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("PRAISONAI_HOME", str(home))
        # paths.get_data_dir() caches; clear it so PRAISONAI_HOME is honoured.
        from praisonaiagents import paths
        paths._clear_cache()
        sessions = tmp_path / "sessions"
        sessions.mkdir()
        store = DefaultSessionStore(session_dir=str(sessions))
        yield store, home
        paths._clear_cache()

    def _spill_dir(self, home):
        return home / "state" / "session_spill"

    def test_write_failure_spills_message(self, env):
        """A failed atomic write salvages the turn to a spill file."""
        store, home = env
        with patch.object(store, "_atomic_write_json", return_value=False):
            ok = store.add_user_message("s1", "hello-durable")
        assert ok is False

        spill_dir = self._spill_dir(home)
        files = list(spill_dir.glob("s1.*.json"))
        assert len(files) == 1
        data = json.loads(files[0].read_text())
        assert data["session_id"] == "s1"
        assert data["messages"][0]["content"] == "hello-durable"

    def test_spill_file_permissions_0600(self, env):
        """Spill files are written with restrictive 0600 permissions."""
        store, home = env
        with patch.object(store, "_atomic_write_json", return_value=False):
            store.add_user_message("s1", "secret")
        files = list(self._spill_dir(home).glob("s1.*.json"))
        assert files
        mode = os.stat(files[0]).st_mode & 0o777
        assert mode == 0o600

    def test_persist_failed_hook_fires(self, env):
        """SESSION_PERSIST_FAILED is emitted on a durable-write failure."""
        store, home = env
        from praisonaiagents.hooks.registry import get_default_registry
        from praisonaiagents.hooks.types import HookEvent, HookResult

        registry = get_default_registry()
        captured = {}

        def _hook(event_input):
            captured["role"] = event_input.role
            captured["content"] = event_input.content
            captured["spilled"] = event_input.spilled
            return HookResult.allow()

        hook_id = registry.register_function(HookEvent.SESSION_PERSIST_FAILED, _hook)
        try:
            with patch.object(store, "_atomic_write_json", return_value=False):
                store.add_assistant_message("s1", "reply-content")
        finally:
            registry.unregister(hook_id)

        assert captured.get("role") == "assistant"
        assert captured.get("content") == "reply-content"
        assert captured.get("spilled") is True

    def test_reingest_on_load(self, env):
        """A spilled turn is folded back into the session on next load."""
        store, home = env
        # First a real message persists normally.
        store.add_user_message("s1", "first")
        # Then a write failure spills the second turn.
        with patch.object(store, "_atomic_write_json", return_value=False):
            store.add_user_message("s1", "spilled-turn")

        # A fresh store instance re-ingests on load.
        store2 = DefaultSessionStore(session_dir=store.session_dir)
        history = store2.get_chat_history("s1")
        contents = [m["content"] for m in history]
        assert "first" in contents
        assert "spilled-turn" in contents

        # Spill file is consumed after successful re-ingest.
        assert not list(self._spill_dir(home).glob("s1.*.json"))

    def test_reingest_no_duplicate(self, env):
        """Re-ingest does not duplicate a turn already present on disk."""
        store, home = env
        store.add_user_message("s1", "first")
        with patch.object(store, "_atomic_write_json", return_value=False):
            store.add_user_message("s1", "spilled-turn")

        # Load twice; the second load must not re-add the same turn.
        store2 = DefaultSessionStore(session_dir=store.session_dir)
        store2.get_chat_history("s1")
        history = store2.get_chat_history("s1")
        contents = [m["content"] for m in history]
        assert contents.count("spilled-turn") == 1

    def test_no_spill_on_success(self, env):
        """Happy path writes nothing to the spill dir."""
        store, home = env
        store.add_user_message("s1", "ok")
        assert not self._spill_dir(home).exists() or not list(
            self._spill_dir(home).glob("s1.*.json")
        )

    def test_rapid_failures_do_not_overwrite_spills(self, env):
        """Consecutive failures in the same ms keep distinct spill files."""
        store, home = env
        fixed_ms = 1_700_000_000.0
        with patch.object(store, "_atomic_write_json", return_value=False):
            with patch("praisonaiagents.session.store.time.time", return_value=fixed_ms):
                store.add_user_message("s1", "turn-a")
                store.add_user_message("s1", "turn-b")

        files = list(self._spill_dir(home).glob("s1.*.json"))
        assert len(files) == 2
        contents = set()
        for f in files:
            data = json.loads(f.read_text())
            contents.add(data["messages"][0]["content"])
        assert contents == {"turn-a", "turn-b"}

    def test_reingest_enforces_retention_window(self, env):
        """Recovered turns go through the retention window like normal writes."""
        store, home = env
        store = DefaultSessionStore(
            session_dir=store.session_dir,
            max_messages=2,
            retention=RETENTION_TRUNCATE,
            active_window=2,
        )
        store.add_user_message("s1", "m1")
        store.add_user_message("s1", "m2")
        # Spill two more turns beyond the window.
        with patch.object(store, "_atomic_write_json", return_value=False):
            store.add_user_message("s1", "m3")
            store.add_user_message("s1", "m4")

        store2 = DefaultSessionStore(
            session_dir=store.session_dir,
            max_messages=2,
            retention=RETENTION_TRUNCATE,
            active_window=2,
        )
        session = store2.get_session("s1")
        assert len(session.messages) == 2

    def test_reingest_skips_malformed_spill(self, env):
        """A malformed spill payload never blocks recovery of valid ones."""
        store, home = env
        spill_dir = self._spill_dir(home)
        spill_dir.mkdir(parents=True, exist_ok=True)
        # Valid-JSON but wrong-shape spills (list root, non-list messages).
        (spill_dir / "s1.1.1.aa.json").write_text(json.dumps([1, 2, 3]))
        (spill_dir / "s1.2.1.bb.json").write_text(
            json.dumps({"session_id": "s1", "messages": "not-a-list"})
        )
        (spill_dir / "s1.3.1.cc.json").write_text(
            json.dumps({"session_id": "s1", "messages": [{"role": "user", "content": "good"}]})
        )

        store2 = DefaultSessionStore(session_dir=store.session_dir)
        history = store2.get_chat_history("s1")
        contents = [m["content"] for m in history]
        assert "good" in contents


class TestRenameSession:
    """Tests for human-readable session titles (Issue #3737)."""

    def test_rename_persists_and_lists(self):
        """A renamed session persists its title and surfaces it in listings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir)
            store.add_user_message("sess-1", "how do I fix auth?")

            assert store.rename_session("sess-1", "fix-auth-bug") is True

            # Persists in metadata across a fresh store instance.
            reloaded = DefaultSessionStore(session_dir=tmpdir)
            assert reloaded.get_session("sess-1").metadata["title"] == "fix-auth-bug"

            # Surfaces in the listing rows.
            rows = {r["session_id"]: r for r in reloaded.list_sessions()}
            assert rows["sess-1"]["title"] == "fix-auth-bug"

    def test_resume_by_unrenamed_still_works(self):
        """Sessions without a title keep resolving by id (backward compatible)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir)
            store.add_user_message("sess-2", "hello there")

            row = {r["session_id"]: r for r in store.list_sessions()}["sess-2"]
            assert row["title"] is None
            # Full history still resumable by the opaque id.
            history = store.get_chat_history("sess-2")
            assert history[0]["content"] == "hello there"

    def test_rename_empty_clears_title(self):
        """An empty title clears a previously set one, falling back to snippet."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir)
            store.add_user_message("sess-3", "first user message here")
            store.rename_session("sess-3", "temp-name")
            assert store.get_session("sess-3").metadata.get("title") == "temp-name"

            assert store.rename_session("sess-3", "   ") is True
            assert "title" not in store.get_session("sess-3").metadata
            # _session_title falls back to the first user message snippet.
            data = store.get_session("sess-3").to_dict()
            assert store._session_title(data) == "first user message here"

    def test_session_title_prefers_explicit_title(self):
        """_session_title prefers an explicit title over agent name / snippet."""
        data = {
            "session_id": "s",
            "agent_name": "Assistant",
            "metadata": {"title": "my-conversation"},
            "messages": [{"role": "user", "content": "hi"}],
        }
        assert DefaultSessionStore._session_title(data) == "my-conversation"


class TestCompactedHistoryRecall:
    """Recall must span compacted (archived) turns, not just the active
    window (Issue #5031). A token that survives only in ``archived_messages``
    after compaction must still be findable, in both built-in stores."""

    @staticmethod
    def _seed_compacted_session(store):
        # A low-salience specific detail set up early, then buried by
        # compaction so it lives only in archived_messages.
        store.add_user_message("s", "the deploy token is XZ99-SECRETVALUE")
        for i in range(16):
            store.add_user_message("s", f"later chatter turn {i}")
        session = store.get_session("s")
        active = " ".join(m.content for m in session.messages)
        archived = " ".join(m.content for m in session.archived_messages)
        # Precondition: the detail was compacted out of the active window.
        assert "XZ99-SECRETVALUE" not in active
        assert "XZ99-SECRETVALUE" in archived

    def test_default_store_recalls_archived_turn(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=4)
            self._seed_compacted_session(store)

            hits = store.search("XZ99-SECRETVALUE")
            assert len(hits) == 1
            hit = hits[0]
            # Anchor points at an archived turn, flagged as such in context.
            anchored = next(
                m for m in hit.messages if m["index"] == hit.anchor_index
            )
            assert anchored["archived"] is True
            assert "XZ99-SECRETVALUE" in anchored["content"]

    def test_sqlite_store_recalls_archived_turn(self):
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SqliteSessionStore(
                session_dir=tmpdir, db_path=":memory:", active_window=4
            )
            self._seed_compacted_session(store)

            hits = store.search("XZ99-SECRETVALUE")
            assert len(hits) == 1
            hit = hits[0]
            anchored = next(
                m for m in hit.messages if m["index"] == hit.anchor_index
            )
            assert anchored["archived"] is True
            assert "XZ99-SECRETVALUE" in anchored["content"]

    def test_both_stores_agree_on_archived_query(self):
        """Both stores must return the same session for an archived-only query
        (they share one projection, so results cannot drift)."""
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            default_store = DefaultSessionStore(session_dir=d1, active_window=4)
            sqlite_store = SqliteSessionStore(
                session_dir=d2, db_path=":memory:", active_window=4
            )
            self._seed_compacted_session(default_store)
            self._seed_compacted_session(sqlite_store)

            d_ids = {h.session_id for h in default_store.search("XZ99-SECRETVALUE")}
            s_ids = {h.session_id for h in sqlite_store.search("XZ99-SECRETVALUE")}
            assert d_ids == s_ids == {"s"}

    def test_bookends_tag_archived_turns(self):
        """Bookends read the same archived-plus-active projection as search
        context and ``window``, so an opening bookend that is a compacted turn
        must carry the ``archived`` marker too — otherwise the boundary is
        invisible in exactly one of the three projections (Issue #5031)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=4)
            self._seed_compacted_session(store)

            bookends = store.search("XZ99-SECRETVALUE")[0].bookends
            opening, closing = bookends["opening"], bookends["closing"]
            # Precondition: the earliest turn was compacted out of the window.
            assert "XZ99-SECRETVALUE" in opening[0]["content"]
            assert opening[0]["archived"] is True
            # Active-window bookends carry the key too, set to False.
            assert closing[-1]["archived"] is False

    def test_window_resolves_archived_anchor(self):
        """A discovery hit whose anchor lands on an archived turn must resolve
        to that same archived message when scrolled via ``window`` — search and
        window share one archived-plus-active coordinate space (Issue #5031)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=4)
            self._seed_compacted_session(store)

            hit = store.search("XZ99-SECRETVALUE")[0]
            # Precondition: the hit anchors on an archived turn.
            anchored = next(
                m for m in hit.messages if m["index"] == hit.anchor_index
            )
            assert anchored["archived"] is True

            scrolled = store.window("s", str(hit.anchor_index), window=0)
            assert len(scrolled) == 1
            assert scrolled[0]["index"] == hit.anchor_index
            assert scrolled[0]["archived"] is True
            assert "XZ99-SECRETVALUE" in scrolled[0]["content"]

    def test_malformed_message_fields_do_not_abort_search(self):
        """A session whose ``messages``/``archived_messages`` are non-list
        scalars must be skipped, not raise and abort search across all
        sessions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=4)
            # A valid, findable session…
            store.add_user_message("good", "the deploy token is XZ99-SECRETVALUE")
            # …plus a structurally malformed one written directly to disk.
            with open(os.path.join(tmpdir, "bad.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"session_id": "bad", "messages": 5, "archived_messages": 7},
                    f,
                )

            hits = store.search("XZ99-SECRETVALUE")
            assert {h.session_id for h in hits} == {"good"}

    def test_invalid_utf8_transcript_does_not_abort_search(self):
        """A transcript with invalid UTF-8 bytes must be skipped during the
        direct JSON scan, not raise ``UnicodeDecodeError`` and abort search
        across the remaining valid sessions (Issue #5556)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir, active_window=4)
            store.add_user_message("good", "the deploy token is XZ99-SECRETVALUE")
            store.add_user_message("bad", "the deploy token is XZ99-SECRETVALUE")
            # Corrupt one transcript with bytes that are not valid UTF-8.
            with open(os.path.join(tmpdir, "bad.json"), "wb") as f:
                f.write(b"\xff\xfe")

            hits = store.search("XZ99-SECRETVALUE")
            assert {h.session_id for h in hits} == {"good"}

    def test_sqlite_invalid_utf8_candidate_does_not_abort_search(self):
        """An indexed candidate whose transcript is invalid UTF-8 must be
        skipped during candidate loading, not raise ``UnicodeDecodeError``
        (Issue #5556). Deterministically exercises both the FTS5 and the LIKE
        fallback candidate branches: ``force_like`` patches ``_init_schema`` to
        report FTS5 unavailable so the LIKE path is covered even on a SQLite
        build that ships FTS5."""
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        for force_like in (False, True):
            with tempfile.TemporaryDirectory() as tmpdir:
                store = SqliteSessionStore(session_dir=tmpdir, active_window=4)
                if force_like:
                    original_init = store._init_schema

                    def _like_only(conn, _orig=original_init):
                        _orig(conn)
                        return False

                    store._init_schema = _like_only
                store.add_user_message("good", "the deploy token is XZ99-SECRETVALUE")
                store.add_user_message("bad", "the deploy token is XZ99-SECRETVALUE")
                # Confirm we are really exercising the intended candidate branch.
                assert store._fts_available is (not force_like)
                # Warm the index so both ids are indexed candidates.
                store.search("XZ99-SECRETVALUE")
                # Corrupt one candidate's transcript on disk.
                with open(store._get_session_path("bad"), "wb") as f:
                    f.write(b"\xff\xfe")

                hits = store.search("XZ99-SECRETVALUE")
                assert {h.session_id for h in hits} == {"good"}

    def test_sqlite_upgrade_rebuilds_stale_archived_index(self):
        """An index built by a pre-#5031 release (archived turns absent) must be
        rebuilt once on upgrade so archived-only queries work immediately,
        without waiting for the next write to the session."""
        from praisonaiagents.session.sqlite_store import SqliteSessionStore

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "sessions.db")
            store = SqliteSessionStore(
                session_dir=tmpdir, db_path=db_path, active_window=4
            )
            self._seed_compacted_session(store)

            # Simulate a legacy index: strip archived content from the FTS row
            # and mark the persisted content version as the old (active-only) v1.
            conn = store._connect()
            with store._db_lock:
                active = " ".join(
                    m.content for m in store.get_session("s").messages
                )
                conn.execute("DELETE FROM session_fts WHERE session_id = 's'")
                conn.execute(
                    "INSERT INTO session_fts (session_id, content) VALUES ('s', ?)",
                    (active,),
                )
                store._set_index_content_version(conn, 1)
                store._backfilled = False

            # Fresh candidate lookup must trigger the one-time rebuild.
            hits = store.search("XZ99-SECRETVALUE")
            assert {h.session_id for h in hits} == {"s"}

    def test_sqlite_transcript_store_recalls_archived_turn(self):
        """The exported ``SqliteTranscriptStore`` must also recall archived
        turns via the shared projection (Issue #5031)."""
        from praisonaiagents.session.sqlite_transcript_store import (
            SqliteTranscriptStore,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SqliteTranscriptStore(
                db_path=os.path.join(tmpdir, "sessions.db"), active_window=4
            )
            self._seed_compacted_session(store)

            hits = store.search("XZ99-SECRETVALUE")
            assert len(hits) == 1
            hit = hits[0]
            anchored = next(
                m for m in hit.messages if m["index"] == hit.anchor_index
            )
            assert anchored["archived"] is True
            assert "XZ99-SECRETVALUE" in anchored["content"]
