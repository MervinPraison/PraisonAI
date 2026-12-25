"""Knowledge.index(): one set of chunks per file and scope, however often it runs."""
import json

import pytest

from praisonaiagents.knowledge import Knowledge
from praisonaiagents.knowledge.models import SearchResult, SearchResultItem


class LineChunker:
    def chunk(self, text):
        return text.splitlines()


@pytest.fixture
def knowledge(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    store = Knowledge({"vector_store": {"provider": "sqlite", "config": {"db_path": str(tmp_path / "k.db")}}})
    store.__dict__["chunker"] = LineChunker()  # chonkie is optional
    return store


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.txt").write_text("alpha one\nalpha two\n")
    return folder


def texts(knowledge, **scope):
    return sorted(item.text for item in knowledge.get_all(**scope).results)


BOTH = ["alpha one", "alpha two"]


@pytest.mark.parametrize("options", [{"force": True}, {"incremental": False}, {"incremental": False, "force": True}])
def test_indexing_again_replaces_the_chunks(knowledge, docs, options):
    knowledge.index(str(docs), user_id="u1")
    for _ in range(2):
        assert knowledge.index(str(docs), user_id="u1", **options).files_indexed == 1
        assert texts(knowledge, user_id="u1") == BOTH
    assert knowledge.index(str(docs), user_id="u1").files_skipped == 1


def test_each_scope_gets_and_keeps_its_own_chunks(knowledge, docs):
    scopes = [{"user_id": "u1"}, {"user_id": "u2"}, {"agent_id": "u1"}, {"run_id": "u1"}]
    for scope in scopes:
        assert knowledge.index(str(docs), **scope).files_indexed == 1
        assert knowledge.index(str(docs), **scope).files_skipped == 1
    (docs / "a.txt").write_text("beta\n")
    knowledge.index(str(docs), user_id="u2")
    assert texts(knowledge, user_id="u2") == ["beta"]
    assert all(texts(knowledge, **scope) == BOTH for scope in scopes if scope != {"user_id": "u2"})


def test_a_failed_forced_run_keeps_the_old_chunks(knowledge, docs, monkeypatch):
    knowledge.index(str(docs), user_id="u1")
    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "add", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no key")))
        assert not knowledge.index(str(docs), user_id="u1", force=True).success
    assert texts(knowledge, user_id="u1") == BOTH
    assert knowledge.index(str(docs), user_id="u1").files_skipped == 1


def test_a_chunk_stored_without_its_embedding_does_not_replace_the_old_ones(knowledge, docs, monkeypatch):
    """MongoDB stores such a chunk and counts it, but a vector search does not find it."""
    knowledge.index(str(docs), user_id="u1")
    add = knowledge.memory.add

    def without_embedding(*args, **kwargs):
        knowledge.memory.unembedded = getattr(knowledge.memory, "unembedded", 0) + 1
        return add(*args, **kwargs)

    (docs / "a.txt").write_text("beta\n")
    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "add", without_embedding)
        run = knowledge.index(str(docs), user_id="u1")
    assert not run.success and "failed to index" in run.errors[0]
    assert set(BOTH) < set(texts(knowledge, user_id="u1"))
    run = knowledge.index(str(docs), user_id="u1")
    assert run.success and run.files_indexed == 1
    assert texts(knowledge, user_id="u1") == ["beta"]


def test_a_failed_run_is_repeated_when_the_old_chunks_had_to_go_first(knowledge, docs, monkeypatch):
    """mem0 can merge new text into an old entry, so old entries are deleted first."""
    knowledge.memory.merges_entries = True
    knowledge.index(str(docs), user_id="u1")
    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "add", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no key")))
        assert not knowledge.index(str(docs), user_id="u1", force=True).success
    assert knowledge.index(str(docs), user_id="u1").files_indexed == 1
    assert texts(knowledge, user_id="u1") == BOTH


def test_state_of_an_older_version_counts_for_the_scope_that_holds_the_chunks(knowledge, docs):
    knowledge.index(str(docs), user_id="u1")
    (state,) = (docs / ".praisonai").glob(".index_state*.json")
    state.rename(state.with_name(".index_state.json"))  # one file for all scopes
    assert knowledge.index(str(docs), user_id="u2").files_indexed == 1
    assert knowledge.index(str(docs), user_id="u1").files_skipped == 1
    assert texts(knowledge, user_id="u1") == texts(knowledge, user_id="u2") == BOTH


def test_smart_retriever_reads_the_results_of_a_built_in_store(knowledge, docs):
    from praisonaiagents.rag.retriever import SmartRetriever

    knowledge.index(str(docs), user_id="u1")
    found = SmartRetriever(knowledge=knowledge).retrieve("alpha", user_id="u1", include_glob=["a.*"])
    assert sorted(chunk["text"] for chunk in found.chunks) == BOTH
    assert found.total_found == 2 and not found.retrieval_failed


def test_smart_retriever_reports_an_error_that_the_store_returned():
    from praisonaiagents.rag.retriever import SmartRetriever

    class Store:
        result = SearchResult(metadata={"error": "no connection"})

        def search(self, query, **kwargs):
            return self.result

    store = Store()
    found = SmartRetriever(knowledge=store).retrieve("q")
    assert found.retrieval_failed and found.error == "no connection"
    store.result = SearchResult(metadata={"error": ""})
    found = SmartRetriever(knowledge=store).retrieve("q")
    assert found.retrieval_failed and found.error
    store.result = [SearchResultItem(text="typed item in a list", score=0.5)]
    assert [c["text"] for c in SmartRetriever(knowledge=store).retrieve("q").chunks] == ["typed item in a list"]


def older_state(docs, edit=lambda record: None):
    """Turn the only state file into the one an older version kept for all scopes."""
    (state,) = (docs / ".praisonai").glob(".index_state*.json")
    records = json.loads(state.read_text())
    for record in records.values():
        edit(record)
    state.unlink()
    (docs / ".praisonai" / ".index_state.json").write_text(json.dumps(records))


@pytest.mark.parametrize("wider", [{"user_id": "u1"}, {"agent_id": "a"}])
def test_older_state_of_a_narrower_scope_is_not_taken_over(knowledge, docs, wider):
    """A search for u1 finds the chunks of (u1, a) too, but they are not u1's to replace."""
    narrow = {"user_id": "u1", "agent_id": "a"}
    knowledge.index(str(docs), **narrow)
    owned = {item.id for item in knowledge.get_all(**narrow).results}
    older_state(docs)
    assert knowledge.index(str(docs), force=True, **wider).files_indexed == 1
    assert owned <= {item.id for item in knowledge.get_all(**narrow).results}


def test_older_state_that_also_names_chunks_of_another_user_leaves_those(knowledge, docs):
    knowledge.index(str(docs), user_id="u2")
    other = [item.id for item in knowledge.get_all(user_id="u2").results]
    for state in (docs / ".praisonai").glob(".index_state*.json"):
        state.unlink()
    knowledge.index(str(docs), user_id="u1")
    older_state(docs, lambda record: record["memory_ids"].extend(other))
    assert knowledge.index(str(docs), user_id="u1", force=True).success
    assert texts(knowledge, user_id="u1") == texts(knowledge, user_id="u2") == BOTH


def test_older_state_without_ids_does_not_store_twice(knowledge, docs):
    """What MongoDB's records look like: its ids were not kept."""
    knowledge.index(str(docs), user_id="u1")
    older_state(docs, lambda record: record.pop("memory_ids"))
    assert knowledge.index(str(docs), user_id="u1").files_skipped == 1
    assert knowledge.index(str(docs), user_id="u2").files_indexed == 1
    assert texts(knowledge, user_id="u1") == texts(knowledge, user_id="u2") == BOTH
    knowledge.index(str(docs), user_id="u1", force=True)
    assert set(texts(knowledge, user_id="u1")) == set(BOTH)  # the old ones stay: no proof whose they are
    assert texts(knowledge, user_id="u2") == BOTH


def test_older_state_without_ids_never_deletes_chunks_of_another_folder(knowledge, docs, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.txt").write_text("alpha\n")  # this text also stands in docs/a.txt
    knowledge.index(str(other), user_id="u1")
    knowledge.index(str(docs), user_id="u1")
    older_state(docs, lambda record: record.pop("memory_ids"))
    assert knowledge.index(str(docs), user_id="u1", force=True).files_indexed == 1
    assert "alpha" in texts(knowledge, user_id="u1")


def test_older_state_without_ids_needs_more_than_the_name_of_a_text_file(knowledge, docs, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.txt").write_text("unrelated\n")
    knowledge.index(str(docs), user_id="u1")
    knowledge.index(str(other), user_id="u2")
    older_state(docs, lambda record: record.pop("memory_ids"))
    assert knowledge.index(str(docs), user_id="u2").files_indexed == 1
    assert texts(knowledge, user_id="u2") == [*BOTH, "unrelated"]


def test_nothing_is_indexed_when_the_store_cannot_tell_what_an_older_state_means(knowledge, docs, monkeypatch):
    knowledge.index(str(docs), user_id="u1")
    older_state(docs)
    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "get_all", lambda **k: (_ for _ in ()).throw(RuntimeError("busy")))
        failed = knowledge.index(str(docs), user_id="u1")
    assert not failed.success and failed.errors and failed.files_indexed == 0
    assert knowledge.index(str(docs), user_id="u1").files_skipped == 1
    assert texts(knowledge, user_id="u1") == BOTH


def test_a_store_that_returns_the_id_of_an_unchanged_chunk_keeps_it(knowledge, docs, monkeypatch):
    """Ids made from the text: an unchanged chunk is stored under its old id again."""
    rows = {}
    monkeypatch.setattr(knowledge.memory, "add", lambda content=None, messages=None, **k:
                        rows.setdefault(messages[0]["content"], messages[0]["content"]))
    monkeypatch.setattr(knowledge.memory, "delete", lambda item_id: bool(rows.pop(item_id, None)))
    knowledge.index(str(docs), user_id="u1")
    (docs / "a.txt").write_text("alpha one\nalpha three\n")
    assert knowledge.index(str(docs), user_id="u1").chunks_created == 2
    assert sorted(rows) == ["alpha one", "alpha three"]


def test_a_partly_failed_run_does_not_make_an_unchanged_chunk_incomplete(knowledge, docs, monkeypatch):
    rows, failing = {}, []

    def add(content=None, messages=None, **kwargs):
        text = messages[0]["content"]
        if text in failing:
            raise RuntimeError("busy")
        return rows.setdefault(text, text)

    monkeypatch.setattr(knowledge.memory, "add", add)
    monkeypatch.setattr(knowledge.memory, "delete", lambda item_id: bool(rows.pop(item_id, None)))
    knowledge.index(str(docs), user_id="u1")
    for text in reversed(BOTH):
        failing[:] = [text]
        knowledge.index(str(docs), user_id="u1", force=True)
        assert sorted(rows) == BOTH


@pytest.mark.parametrize("wrap", [list, lambda items: SearchResult(results=items)], ids=["list", "result"])
def test_smart_retriever_filters_typed_items_by_their_source(wrap):
    from praisonaiagents.rag.retriever import SmartRetriever

    class Store:
        def search(self, query, **kwargs):
            return wrap([SearchResultItem(text=s, source=s, score=0.5) for s in ("docs/a.md", "docs/b.txt")])

    def found(**options):
        return [c["text"] for c in SmartRetriever(knowledge=Store()).retrieve("q", **options).chunks]

    assert found(exclude_glob=["*.md"]) == ["docs/b.txt"]
    assert found(include_glob=["*.md"]) == ["docs/a.md"]


def test_a_partly_failed_run_keeps_the_old_chunks_and_is_repeated(knowledge, docs, monkeypatch):
    knowledge.index(str(docs), user_id="u1")
    add = knowledge.memory.add

    def fails_for_two(*args, **kwargs):
        if "two" in str((args, kwargs)):
            raise RuntimeError("rate limit")
        return add(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "add", fails_for_two)
        assert not knowledge.index(str(docs), user_id="u1", force=True).success
    assert set(texts(knowledge, user_id="u1")) == set(BOTH)
    assert knowledge.index(str(docs), user_id="u1").files_indexed == 1
    assert texts(knowledge, user_id="u1") == BOTH


def test_smart_retriever_accepts_the_graph_relations_of_mem0():
    from praisonaiagents.rag.retriever import SmartRetriever

    class Store:
        def search(self, query, **kwargs):
            return SearchResult(results=[SearchResultItem(text="x")], metadata=[{"source": "a"}])

    found = SmartRetriever(knowledge=Store()).retrieve("q")
    assert not found.retrieval_failed and [c["text"] for c in found.chunks] == ["x"]


def test_older_state_without_ids_tells_files_of_one_name_apart(knowledge, docs):
    """The store names only README.md, so its text shows which of the two is stored."""
    for name in "xy":
        (docs / name).mkdir()
        (docs / name / "README.md").write_text(f"licence\nabout {name}\n")
    knowledge.index(str(docs), user_id="u1")
    knowledge.index(str(docs / "y"), user_id="u2")
    for state in (docs / "y" / ".praisonai").iterdir():
        state.unlink()
    older_state(docs, lambda record: record.pop("memory_ids"))

    result = knowledge.index(str(docs), user_id="u2")

    assert (result.files_skipped, result.files_indexed) == (1, 2)  # y was there; a.txt and x were not
    assert set(texts(knowledge, user_id="u2")) == {*BOTH, "licence", "about x", "about y"}
    assert knowledge.index(str(docs), user_id="u1").files_skipped == 3
    (docs / "y" / "README.md").write_text("new y\n")
    knowledge.index(str(docs), user_id="u1")
    stored = texts(knowledge, user_id="u1")
    assert "new y" in stored and "about x" in stored


def test_a_chunk_that_keeps_failing_does_not_pile_up_the_others(knowledge, docs, monkeypatch):
    add = knowledge.memory.add

    def fails_for_two(*args, **kwargs):
        if "two" in str((args, kwargs)):
            raise RuntimeError("too long")
        return add(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "add", fails_for_two)
        for _ in range(3):
            assert not knowledge.index(str(docs), user_id="u1").success
            assert texts(knowledge, user_id="u1") == ["alpha one"]
    knowledge.index(str(docs), user_id="u1")
    assert texts(knowledge, user_id="u1") == BOTH
    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "add", fails_for_two)
        for _ in range(3):  # the complete older set stays, next to one incomplete set
            knowledge.index(str(docs), user_id="u1", force=True)
            assert texts(knowledge, user_id="u1") == ["alpha one", *BOTH]
    knowledge.index(str(docs), user_id="u1")
    assert texts(knowledge, user_id="u1") == BOTH


def test_mem0_entries_are_replaced(knowledge, docs):
    """mem0 returns its ids in a list, and one chunk can add or change several entries."""
    from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter

    class Memory:
        rows = {"other": "of another file"}
        count = 0

        def add(self, messages, **kwargs):
            events = [{"id": "other", "event": "UPDATE"}]
            for word in messages[0]["content"].split():
                self.count += 1
                self.rows[str(self.count)] = word
                events.append({"id": str(self.count), "event": "ADD"})
            return {"results": events}

        def delete(self, item_id):
            del self.rows[item_id]

    adapter = Mem0Adapter()
    adapter._memory = Memory()
    knowledge.__dict__["memory"] = adapter
    for _ in range(3):
        result = knowledge.index(str(docs), user_id="u1", force=True)
        assert result.success and result.chunks_created == 2
        assert sorted(Memory.rows.values()) == ["alpha", "alpha", "of another file", "one", "two"]
