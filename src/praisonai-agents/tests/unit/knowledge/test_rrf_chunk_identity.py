"""reciprocal_rank_fusion must keep distinct chunks of the same document apart."""

import pytest

from praisonaiagents.knowledge.retrieval import RetrievalResult, reciprocal_rank_fusion


def test_chunks_of_one_document_are_fused_separately():
    vector = [
        RetrievalResult(text="Refunds take 5 days.", score=0.9, doc_id="policy.md", chunk_index=0),
        RetrievalResult(text="Refunds over $500 need approval.", score=0.8, doc_id="policy.md", chunk_index=3),
    ]
    keyword = [
        RetrievalResult(text="Refunds over $500 need approval.", score=7.1, doc_id="policy.md", chunk_index=3),
    ]

    fused = reciprocal_rank_fusion([vector, keyword], k=60)

    assert [r.chunk_index for r in fused] == [3, 0]
    assert fused[0].text == "Refunds over $500 need approval."
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-9
    assert abs(fused[1].score - 1 / 61) < 1e-9


def test_same_chunk_is_still_merged_across_lists():
    a = RetrievalResult(text="A", score=0.9, doc_id="doc", chunk_index=1)
    b = RetrievalResult(text="A", score=0.5, doc_id="doc", chunk_index=1)

    fused = reciprocal_rank_fusion([[a], [b]], k=60)

    assert len(fused) == 1
    assert abs(fused[0].score - 2 / 61) < 1e-9


@pytest.mark.parametrize("indexed_first", [True, False])
def test_chunk_without_index_merges_with_the_same_indexed_chunk(indexed_first):
    """A vector hit carries chunk_index from metadata; a keyword hit may not."""
    vector = [
        RetrievalResult(text="A", score=0.9, doc_id="doc", chunk_index=0),
        RetrievalResult(text="B", score=0.8, doc_id="doc", chunk_index=1),
    ]
    keyword = [
        RetrievalResult(text="B", score=7.1, doc_id="doc"),
        RetrievalResult(text="A", score=3.2, doc_id="doc"),
    ]
    lists = [vector, keyword] if indexed_first else [keyword, vector]

    fused = reciprocal_rank_fusion(lists, k=60)

    assert sorted((r.text, r.chunk_index) for r in fused) == [("A", 0), ("B", 1)]
    assert all(abs(r.score - (1 / 61 + 1 / 62)) < 1e-9 for r in fused)


def test_chunks_that_no_retriever_indexed_stay_apart():
    a, b = (RetrievalResult(text=text, score=1.0, doc_id="doc") for text in "AB")

    fused = reciprocal_rank_fusion([[a, b], [b]], k=60)

    assert [r.text for r in fused] == ["B", "A"]
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-9


@pytest.mark.parametrize("swapped", [False, True])
def test_a_text_that_occurs_in_two_chunks_gives_no_index(swapped):
    indexed = [RetrievalResult(text="A", score=1.0, doc_id="doc", chunk_index=i) for i in (0, 4)]
    if swapped:
        indexed.reverse()
    plain = [RetrievalResult(text="A", score=1.0, doc_id="doc")]

    fused = reciprocal_rank_fusion([indexed, plain], k=60)

    assert {r.chunk_index for r in fused} == {0, 4, None}
