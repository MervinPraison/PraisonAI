"""Issue #7862: a turn-bound memory user scope overrides MemoryConfig.user_id."""

from types import SimpleNamespace

from praisonaiagents.agent.chat_mixin import ChatMixin
from praisonaiagents.agent.memory_mixin import _memory_write_metadata
from praisonaiagents.memory.scope import get_memory_user_id, memory_user_scope


def _config():
    return SimpleNamespace(user_id="agent-scope", session_id=None)


def test_unbound_uses_config_user_id():
    assert get_memory_user_id(_config()) == "agent-scope"
    assert _memory_write_metadata(_config(), None) == {"user_id": "agent-scope"}


def test_bound_scope_applies_to_writes_and_reads_then_resets():
    holder = SimpleNamespace(_memory_config=_config())
    with memory_user_scope("alice-global"):
        assert _memory_write_metadata(_config(), {"a": 1}) == {
            "a": 1,
            "user_id": "alice-global",
        }
        assert ChatMixin._memory_prefetch_scope(holder) == {"user_id": "alice-global"}
    assert ChatMixin._memory_prefetch_scope(holder) == {"user_id": "agent-scope"}


def test_empty_scope_is_noop():
    with memory_user_scope(None):
        assert get_memory_user_id(_config()) == "agent-scope"
    with memory_user_scope("u"):
        assert get_memory_user_id(None) == "u"
