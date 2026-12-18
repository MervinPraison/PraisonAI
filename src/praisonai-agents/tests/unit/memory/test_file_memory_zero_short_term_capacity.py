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
    if auto_promote:
        promoted_id = memory.add_short_term("important", importance=1.0)
    else:
        with pytest.raises(ValueError, match="no capacity"):
            memory.add_short_term("important", importance=1.0)
    with pytest.raises(ValueError, match="no capacity"):
        memory.add_short_term("ordinary", importance=0.1)

    assert memory.get_short_term() == []
    reopened = FileMemory(user_id="zero-capacity", base_path=str(tmp_path))
    assert reopened.get_short_term() == []
    expected = ["important"] if auto_promote else []
    assert [item.content for item in reopened.get_long_term()] == expected
    if auto_promote:
        assert reopened.get_long_term()[0].id == promoted_id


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
    with pytest.raises(ValueError, match="no capacity"):
        memory.commit_memory_batch(
            [("add_short_term", ("first",), {}), ("add_short_term", ("second",), {})],
            deadline=time.monotonic() + 30,
            commit_guard=CommitGuard(),
        )
    assert memory.get_short_term() == []
    assert FileMemory(user_id="zero-batch", base_path=str(tmp_path)).get_short_term() == []


def _fail_promotion(memory, patch):
    from praisonaiagents.memory import file_memory

    replace = file_memory.os.replace

    def fail_long_term_replace(source, destination):
        if Path(destination) == memory.long_term_file:
            raise OSError("injected long-term write failure")
        return replace(source, destination)

    patch.setattr(file_memory.os, "replace", fail_long_term_replace)


def test_zero_capacity_failed_promotion_rolls_back_until_retry(tmp_path, monkeypatch):
    memory = FileMemory(
        user_id="promotion-retry",
        base_path=str(tmp_path),
        config={"short_term_limit": 0, "auto_promote": True},
    )
    long_id = memory.add_long_term("existing long-term item")
    old_long_bytes = memory.long_term_file.read_bytes()

    with monkeypatch.context() as patch:
        _fail_promotion(memory, patch)
        for _ in range(2):
            with pytest.raises(OSError, match="auto-promoted long-term memory"):
                memory.add_short_term("important new item", importance=1.0)
            assert memory.get_short_term() == []
            assert [item.id for item in memory.get_long_term()] == [long_id]
            assert not memory.short_term_file.exists()
            assert memory.long_term_file.read_bytes() == old_long_bytes

    reopened = FileMemory(user_id=memory.user_id, base_path=str(tmp_path))
    assert reopened.get_short_term() == []
    assert [item.id for item in reopened.get_long_term()] == [long_id]
    retried_id = reopened.add_short_term("important new item", importance=1.0)
    saved = FileMemory(user_id=memory.user_id, base_path=str(tmp_path))
    assert saved.get_short_term() == []
    assert [item.id for item in saved.get_long_term()] == [retried_id, long_id]


@pytest.mark.parametrize("eligible_is_oldest", [False, True])
def test_positive_capacity_still_commits_bounded_insert_after_failed_promotion(
    tmp_path, monkeypatch, eligible_is_oldest,
):
    memory = FileMemory(
        user_id="positive-capacity",
        base_path=str(tmp_path),
        config={"short_term_limit": 2, "auto_promote": True},
    )
    long_id = memory.add_long_term("existing long-term item")
    old_long_bytes = memory.long_term_file.read_bytes()
    oldest_id = memory.add_short_term("oldest item", importance=0.9 if eligible_is_oldest else 0.1)
    retained_id = memory.add_short_term(
        "newer item", importance=0.1 if eligible_is_oldest else 0.9
    )

    with monkeypatch.context() as patch:
        _fail_promotion(memory, patch)
        new_id = memory.add_short_term("new ordinary item", importance=0.1)

    expected_retained = oldest_id if eligible_is_oldest else retained_id
    assert [item.id for item in memory.get_short_term()] == [new_id, expected_retained]
    assert [item.id for item in memory.get_long_term()] == [long_id]
    assert memory.long_term_file.read_bytes() == old_long_bytes

    reopened = FileMemory(user_id=memory.user_id, base_path=str(tmp_path))
    assert [item.id for item in reopened.get_short_term()] == [new_id, expected_retained]
    reopened.add_short_term("ordinary write after recovery", importance=0.1)
    assert [item.id for item in reopened.get_long_term()] == [expected_retained, long_id]


def test_unexpected_promotion_error_does_not_commit_positive_capacity_insert(
    tmp_path, monkeypatch,
):
    memory = FileMemory(
        user_id="unexpected-promotion-failure",
        base_path=str(tmp_path),
        config={"short_term_limit": 1, "auto_promote": True},
    )
    prior_id = memory.add_short_term("prior item", importance=0.9)
    previous_bytes = memory.short_term_file.read_bytes()

    def fail():
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(memory, "_save_long_term", fail)
    with pytest.raises(RuntimeError, match="unexpected failure"):
        memory.add_short_term("new ordinary item", importance=0.1)
    assert [item.id for item in memory.get_short_term()] == [prior_id]
    assert memory.short_term_file.read_bytes() == previous_bytes
    assert memory.get_long_term() == []


def test_short_term_write_failure_never_reports_stored(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from praisonaiagents.tools.memory import store_memory

    memory = FileMemory(user_id="short-save-failure", base_path=tmp_path)
    prior_id = memory.add_short_term("prior item")
    from praisonaiagents.memory import file_memory

    replace = file_memory.os.replace

    def fail_short_term_replace(source, destination):
        if Path(destination) == memory.short_term_file:
            raise OSError("injected short-term write failure")
        return replace(source, destination)

    monkeypatch.setattr(file_memory.os, "replace", fail_short_term_replace)

    with pytest.raises(OSError, match="Failed to persist"):
        memory.store_short_term("next item")
    result = store_memory("new tool item", "short_term", state=SimpleNamespace(memory=memory))
    assert result.startswith("Error storing memory:")
    assert [item.id for item in memory.get_short_term()] == [prior_id]
    saved = FileMemory(user_id=memory.user_id, base_path=tmp_path)
    assert [item.id for item in saved.get_short_term()] == [prior_id]


def test_zero_capacity_long_term_rejection_does_not_claim_a_write(tmp_path):
    memory = FileMemory(
        user_id="no-capacity",
        base_path=tmp_path,
        config={"short_term_limit": 0, "auto_promote": True, "long_term_limit": 0},
    )
    with pytest.raises(ValueError, match="Long-term memory has no capacity"):
        memory.store_short_term("important item", importance=1.0)
    assert memory.get_short_term() == []
    assert memory.get_long_term() == []


def test_zero_capacity_promotes_and_clears_reopened_records(tmp_path):
    memory = FileMemory(user_id="migration", base_path=tmp_path)
    prior_id = memory.add_short_term("previous important item", importance=1.0)
    zero = FileMemory(
        user_id="migration", base_path=tmp_path,
        config={"short_term_limit": 0, "auto_promote": True},
    )
    new_id = zero.add_short_term("new important item", importance=1.0)
    reopened = FileMemory(user_id="migration", base_path=tmp_path)
    assert reopened.get_short_term() == []
    assert {item.id for item in reopened.get_long_term()} == {prior_id, new_id}


def test_failed_promotion_preserves_eligible_records_in_a_full_buffer(tmp_path, monkeypatch):
    memory = FileMemory(
        user_id="no-safe-eviction",
        base_path=tmp_path,
        config={"short_term_limit": 1, "auto_promote": True},
    )
    prior_id = memory.add_short_term("prior important item", importance=1.0)
    _fail_promotion(memory, monkeypatch)
    with pytest.raises(OSError, match="auto-promoted long-term memory"):
        memory.add_short_term("ordinary addition", importance=0.1)
    reopened = FileMemory(user_id=memory.user_id, base_path=tmp_path)
    assert [item.id for item in reopened.get_short_term()] == [prior_id]
    assert reopened.get_long_term() == []


def test_zero_capacity_cleanup_failure_returns_the_durable_id(tmp_path, monkeypatch):
    from praisonaiagents.memory import file_memory

    memory = FileMemory(user_id="cleanup", base_path=tmp_path)
    prior_id = memory.add_short_term("previous item", importance=1.0)
    zero = FileMemory(
        user_id="cleanup", base_path=tmp_path,
        config={"short_term_limit": 0, "auto_promote": True},
    )
    replace = file_memory.os.replace

    def fail_short_term_replace(source, destination):
        if Path(destination) == zero.short_term_file:
            raise OSError("injected short-term cleanup failure")
        return replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(file_memory.os, "replace", fail_short_term_replace)
        durable_id = zero.add_short_term("durable addition", importance=1.0)

    reopened = FileMemory(user_id="cleanup", base_path=tmp_path)
    assert [item.id for item in reopened.get_short_term()] == [prior_id]
    assert sum(item.id == durable_id for item in reopened.get_long_term()) == 1
    reopened.add_short_term("next addition", importance=1.0)
    assert reopened.get_short_term() == []
    assert sum(item.id == durable_id for item in reopened.get_long_term()) == 1
