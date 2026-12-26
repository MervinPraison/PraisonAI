"""merge_adjacent_chunks must not merge chunks it cannot attribute to a document."""

import pytest

from praisonaiagents.knowledge import (
    RetrievalResult,
    merge_adjacent_chunks,
    reciprocal_rank_fusion,
)


def test_chunks_without_doc_id_are_not_merged():
    results = [
        RetrievalResult(text="Invoices are due in 30 days.", score=0.9, chunk_index=0),
        RetrievalResult(text="The office closes at 6pm.", score=0.8, chunk_index=1),
    ]

    merged = merge_adjacent_chunks(results, max_gap=1)

    assert [r.text for r in merged] == [
        "Invoices are due in 30 days.",
        "The office closes at 6pm.",
    ]
    assert [r.score for r in merged] == [0.9, 0.8]


def test_chunks_with_doc_id_are_still_merged():
    results = [
        RetrievalResult(text="Part 1", score=0.9, doc_id="a.md", chunk_index=0),
        RetrievalResult(text="Part 2", score=0.7, doc_id="a.md", chunk_index=1),
        RetrievalResult(text="Loose", score=0.5, chunk_index=2),
    ]

    merged = merge_adjacent_chunks(results, max_gap=1)

    assert [r.text for r in merged] == ["Part 1\nPart 2", "Loose"]
    assert merged[0].doc_id == "a.md"


@pytest.mark.parametrize("doc_id, texts", [(0, ["Part 1\nPart 2"]), ("", ["Part 1", "Part 2"])])
def test_zero_is_a_document_id_and_an_empty_string_is_not(doc_id, texts):
    """doc_id comes from store metadata, where people often number documents from 0."""
    results = [
        RetrievalResult(text="Part 1", score=0.9, doc_id=doc_id, chunk_index=0),
        RetrievalResult(text="Part 2", score=0.7, doc_id=doc_id, chunk_index=1),
    ]

    assert [r.text for r in merge_adjacent_chunks(results)] == texts


def test_fused_results_without_doc_id_stay_apart_when_merged():
    a = RetrievalResult(text="Invoices are due in 30 days.", score=0.9, chunk_index=0)
    b = RetrievalResult(text="The office closes at 6pm.", score=0.8, chunk_index=1)

    merged = merge_adjacent_chunks(reciprocal_rank_fusion([[a, b], [a]]))

    assert [r.text for r in merged] == [a.text, b.text]


def test_equal_scores_keep_the_order_of_the_store():
    results = [
        RetrievalResult(text="First", score=0.9, doc_id="a.md", chunk_index=0),
        RetrievalResult(text="Second", score=0.9, chunk_index=0),
    ]

    assert [r.text for r in merge_adjacent_chunks(results)] == ["First", "Second"]
