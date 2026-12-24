"""One HierarchicalSummarizer can hold several corpora without mixing them."""

import os

import pytest

from praisonaiagents.rag.summarizer import HierarchicalSummarizer


@pytest.fixture
def corpora(tmp_path):
    # "docs" is also a prefix of "docs-old", which must not count as inside it
    for name in ("docs", "docs-old"):
        (tmp_path / name / "sub").mkdir(parents=True)
        (tmp_path / name / "root.md").write_text(f"alpha root of {name}")
        (tmp_path / name / "sub" / "page.md").write_text(f"alpha page of {name}")
    return str(tmp_path / "docs"), str(tmp_path / "docs-old")


@pytest.fixture
def summarizer(tmp_path):
    return HierarchicalSummarizer(persist_path=str(tmp_path / "summaries"))


def _query(summarizer, corpus):
    return sorted(r["path"] for r in summarizer.query_hierarchy("alpha", corpus))


def _files(corpus):
    return [os.path.join(corpus, "root.md"), os.path.join(corpus, "sub", "page.md")]


def test_query_returns_only_files_of_the_queried_corpus(summarizer, corpora):
    for corpus in corpora:
        summarizer.build_hierarchy(corpus)

    for corpus in corpora:
        assert _query(summarizer, corpus) == _files(corpus)


def test_query_of_cached_corpora_does_not_mix(summarizer, corpora, tmp_path):
    for corpus in corpora:
        summarizer.build_hierarchy(corpus)

    reopened = HierarchicalSummarizer(persist_path=str(tmp_path / "summaries"))
    for corpus in corpora:
        assert _query(reopened, corpus) == _files(corpus)


def test_project_summary_lists_only_its_own_folders(summarizer, corpora):
    summarizer.build_hierarchy(corpora[1])
    docs = corpora[0]
    project = summarizer.build_hierarchy(docs).nodes[docs]

    assert project.children == [os.path.join(docs, "sub"), os.path.join(docs, "root.md")]
    assert "docs-old" not in project.summary


def test_rebuild_forgets_deleted_files(summarizer, corpora):
    for corpus in corpora:
        summarizer.build_hierarchy(corpus)
    docs, other = corpora
    os.remove(os.path.join(docs, "root.md"))
    summarizer.build_hierarchy(docs, force=True)

    assert _query(summarizer, docs) == [os.path.join(docs, "sub", "page.md")]
    assert _query(summarizer, other) == _files(other)


def test_nested_corpus_and_trailing_separator(summarizer, corpora):
    docs = corpora[0]
    sub = os.path.join(docs, "sub")
    summarizer.build_hierarchy(sub)
    summarizer.build_hierarchy(docs + os.sep)

    assert _query(summarizer, docs + os.sep) == _files(docs)
    assert _query(summarizer, sub) == [os.path.join(sub, "page.md")]


def test_parent_rebuild_is_not_undone_by_a_nested_snapshot(summarizer, tmp_path):
    page = tmp_path / "docs" / "guide" / "intro" / "page.md"
    page.parent.mkdir(parents=True)
    page.write_text("alpha")
    guide = str(tmp_path / "docs" / "guide")
    summarizer.build_hierarchy(guide)

    page.write_text("beta")
    summarizer.build_hierarchy(str(tmp_path / "docs"), force=True)

    assert _query(summarizer, guide) == []
    assert [r["path"] for r in summarizer.query_hierarchy("beta", guide)] == [str(page)]


def test_deleted_file_stays_gone_from_a_nested_corpus(summarizer, tmp_path):
    guide = tmp_path / "docs" / "guide"
    guide.mkdir(parents=True)
    (tmp_path / "docs" / "root.md").write_text("alpha")
    page = guide / "page.md"
    page.write_text("alpha")
    docs = str(tmp_path / "docs")
    summarizer.build_hierarchy(str(guide))
    summarizer.build_hierarchy(docs, force=True)
    page.unlink()
    summarizer.build_hierarchy(docs, force=True)
    summarizer.build_hierarchy(docs, force=True)

    assert _query(summarizer, str(guide)) == []


def test_nested_query_ignores_an_older_snapshot_from_another_run(corpora, tmp_path):
    docs = corpora[0]
    sub = os.path.join(docs, "sub", "deep")
    os.mkdir(sub)
    page = os.path.join(sub, "page.md")
    with open(page, "w") as f:
        f.write("alpha")
    persist = str(tmp_path / "summaries")
    HierarchicalSummarizer(persist_path=persist).build_hierarchy(sub)
    os.remove(page)

    later = HierarchicalSummarizer(persist_path=persist)
    later.build_hierarchy(docs, force=True)
    assert _query(later, sub) == []


@pytest.mark.parametrize("same_run", [True, False])
def test_hidden_corpus_is_not_covered_by_its_parent(summarizer, corpora, tmp_path, same_run):
    docs = corpora[0]
    notes = os.path.join(docs, ".notes")
    os.mkdir(notes)
    page = os.path.join(notes, "page.md")
    with open(page, "w") as f:
        f.write("alpha")
    summarizer.build_hierarchy(notes)
    if not same_run:
        summarizer = HierarchicalSummarizer(persist_path=str(tmp_path / "summaries"))
    summarizer.build_hierarchy(docs, force=True)

    assert _query(summarizer, notes) == [page]
    assert _query(summarizer, docs) == _files(docs)


@pytest.mark.parametrize("spelling", ["docs", "docs//", ".", "./"])
def test_corpus_path_spelling_does_not_hide_files(summarizer, corpora, monkeypatch, spelling):
    monkeypatch.chdir(corpora[0] if spelling.startswith(".") else os.path.dirname(corpora[0]))
    summarizer.build_hierarchy(spelling)

    assert _query(summarizer, spelling) == _files(spelling)
