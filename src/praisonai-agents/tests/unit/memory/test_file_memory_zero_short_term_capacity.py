"""A zero-sized short-term buffer should retain no records."""

import time

import pytest

from praisonaiagents.memory.file_memory import FileMemory


@pytest.mark.parametrize("auto_promote", [False, True])
def test_zero_capacity_discards_short_term_but_still_promotes(tmp_path, auto_promote):
    memory = FileMemory(
        user_id="zero-capacity",
        base_path=str(tmp_path),
        config={"short_term_limit": 0, "auto_promote": auto_promote},
    )
    memory.add_short_term("important", importance=1.0)
    memory.add_short_term("ordinary", importance=0.1)

    assert memory.get_short_term() == []
    reopened = FileMemory(user_id="zero-capacity", base_path=str(tmp_path))
    assert reopened.get_short_term() == []
    expected = ["important"] if auto_promote else []
    assert [item.content for item in reopened.get_long_term()] == expected


def test_zero_capacity_discards_atomic_batch(tmp_path):
    class CommitGuard:
        cancelled = False

        def commit(self, callback, *, deadline):
            callback()
            return True

    memory = FileMemory(
        user_id="zero-batch",
        base_path=str(tmp_path),
        config={"short_term_limit": 0, "auto_promote": False},
    )
    memory.commit_memory_batch(
        [("add_short_term", ("first",), {}), ("add_short_term", ("second",), {})],
        deadline=time.monotonic() + 30,
        commit_guard=CommitGuard(),
    )
    assert memory.get_short_term() == []
    assert FileMemory(user_id="zero-batch", base_path=str(tmp_path)).get_short_term() == []



def test_failed_promotion_preserves_source_for_retry(tmp_path, monkeypatch):
    from pathlib import Path

    memory = FileMemory(
        user_id="promotion-retry",
        base_path=str(tmp_path),
        config={"short_term_limit": 0, "auto_promote": True},
    )
    from praisonaiagents.memory import file_memory

    replace = file_memory.os.replace

    def fail_long_term_replace(source, destination):
        if Path(destination) == memory.long_term_file:
            raise OSError("injected long-term write failure")
        return replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(file_memory.os, "replace", fail_long_term_replace)
        with pytest.raises(OSError, match="auto-promoted long-term memory"):
            memory.add_short_term("important", importance=1.0)
        assert memory.get_long_term() == []

    reopened = FileMemory(user_id="promotion-retry", base_path=str(tmp_path))
    assert [item.content for item in reopened.get_short_term()] == ["important"]
    assert reopened.get_long_term() == []
    reopened.add_short_term("ordinary", importance=0.1)
    assert reopened.get_short_term() == []
    assert [item.content for item in reopened.get_long_term()] == ["important"]
