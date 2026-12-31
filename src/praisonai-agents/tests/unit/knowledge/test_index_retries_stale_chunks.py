"""A chunk that could not be deleted is tried again on the next run (PY-B28)."""
import pytest

from tests.unit.knowledge.test_index_state import docs, open_store, texts  # noqa: F401


@pytest.fixture
def knowledge(docs, tmp_path):  # noqa: F811
    return open_store(tmp_path / "one.db")


def _fail_once(knowledge, how):
    """Make the store's next delete fail, by ``False`` or by raising."""
    delete, calls = knowledge.memory.delete, []

    def once(memory_id):
        calls.append(memory_id)
        if len(calls) > 1:
            return delete(memory_id)
        if how == "raises":
            raise RuntimeError("database is locked")
        return False

    knowledge.memory.delete = once
    return calls


@pytest.mark.parametrize("how", ["False", "raises"])
def test_the_old_chunk_goes_on_the_next_run_of_an_unchanged_folder(knowledge, docs, how):  # noqa: F811
    knowledge.index("docs", user_id="alice")
    (docs / "a.md").write_text("Refunds take 30 days.\n")
    calls = _fail_once(knowledge, how)
    knowledge.index("docs", user_id="alice")
    assert "Refunds take 14 days." in texts(knowledge)

    assert knowledge.index("docs", user_id="alice").files_skipped == 2
    assert texts(knowledge) == ["Refunds take 30 days.", "Shipping takes 3 days."]
    knowledge.index("docs", user_id="alice")
    assert len(calls) == 2  # a chunk that is gone is not tried again


def test_a_merging_store_also_tries_the_old_chunk_again(knowledge, docs):  # noqa: F811
    knowledge.memory.merges_entries = True
    knowledge.index("docs", user_id="alice")
    (docs / "a.md").write_text("Refunds take 30 days.\n")
    _fail_once(knowledge, "False")
    knowledge.index("docs", user_id="alice")
    assert "Refunds take 14 days." in texts(knowledge)

    assert knowledge.index("docs", user_id="alice").files_skipped == 2
    assert texts(knowledge) == ["Refunds take 30 days.", "Shipping takes 3 days."]


def test_shared_chunks_that_stay_are_not_reported_as_removed(knowledge, docs):  # noqa: F811
    knowledge.memory.merges_entries = True
    knowledge.index("docs", user_id="alice")
    (docs / "a.md").write_text("Refunds take 30 days.\n")
    knowledge._unshared_chunks = lambda tracker, filepath, ids: []  # another file has them too

    def refuse(*args, **kwargs):
        raise RuntimeError("store is down")

    knowledge.add = refuse
    errors = knowledge.index("docs", user_id="alice").errors
    assert errors and not any("already removed" in error for error in errors)
