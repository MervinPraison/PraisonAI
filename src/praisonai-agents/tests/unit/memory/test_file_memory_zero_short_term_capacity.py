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
