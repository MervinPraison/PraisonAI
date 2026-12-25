"""merge_adjacent_chunks must not merge chunks it cannot attribute to a document."""

from praisonaiagents.knowledge import RetrievalResult, merge_adjacent_chunks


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
