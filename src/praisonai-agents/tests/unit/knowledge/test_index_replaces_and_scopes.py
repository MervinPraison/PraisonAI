"""Knowledge.index(): one set of chunks per file and scope, however often it runs."""
import pytest

from praisonaiagents.knowledge import Knowledge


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
    from praisonaiagents.knowledge.models import SearchResult, SearchResultItem
    from praisonaiagents.rag.retriever import SmartRetriever

    class Store:
        result = SearchResult(metadata={"error": "no connection"})

        def search(self, query, **kwargs):
            return self.result

    store = Store()
    found = SmartRetriever(knowledge=store).retrieve("q")
    assert found.retrieval_failed and found.error == "no connection"
    store.result = [SearchResultItem(text="typed item in a list", score=0.5)]
    assert [c["text"] for c in SmartRetriever(knowledge=store).retrieve("q").chunks] == ["typed item in a list"]
