"""A zero-sized short-term buffer should retain no records."""

from pathlib import Path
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


@pytest.mark.parametrize("limit", [0, 2])
def test_failed_promotion_leaves_both_stores_unchanged_until_retry(tmp_path, monkeypatch, limit):
    from praisonaiagents.memory import file_memory

    memory = FileMemory(
        user_id="promotion-retry",
        base_path=str(tmp_path),
        config={"short_term_limit": limit, "auto_promote": True},
    )
    long_id = memory.add_long_term("existing long-term item")
    eligible_id = None
    if limit:
        eligible_id = memory.add_short_term("older important item", importance=0.9)
        memory.add_short_term("older ordinary item", importance=0.1)

    old_short_ids = [item.id for item in memory.get_short_term()]
    old_short_bytes = memory.short_term_file.read_bytes() if limit else None
    old_long_bytes = memory.long_term_file.read_bytes()
    replace = file_memory.os.replace

    def fail_long_term_replace(source, destination):
        if Path(destination) == memory.long_term_file:
            raise OSError("injected long-term write failure")
        return replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(file_memory.os, "replace", fail_long_term_replace)
        for _ in range(2):
            with pytest.raises(OSError, match="auto-promoted long-term memory"):
                memory.add_short_term("important new item", importance=1.0)

            assert [item.id for item in memory.get_short_term()] == old_short_ids
            assert [item.id for item in memory.get_long_term()] == [long_id]
            actual = memory.short_term_file.read_bytes() if memory.short_term_file.exists() else None
            assert actual == old_short_bytes
            assert memory.long_term_file.read_bytes() == old_long_bytes

            reopened = FileMemory(user_id="promotion-retry", base_path=str(tmp_path))
            assert [item.id for item in reopened.get_short_term()] == old_short_ids
            assert [item.id for item in reopened.get_long_term()] == [long_id]

    retried_id = reopened.add_short_term("important new item", importance=1.0)
    saved = FileMemory(user_id="promotion-retry", base_path=str(tmp_path))
    expected_short = [retried_id, old_short_ids[0]] if limit else []
    expected_long = [retried_id, eligible_id, long_id] if limit else [retried_id, long_id]
    assert [item.id for item in saved.get_short_term()] == expected_short
    assert [item.id for item in saved.get_long_term()] == expected_long
