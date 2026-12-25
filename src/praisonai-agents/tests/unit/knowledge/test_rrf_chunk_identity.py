"""reciprocal_rank_fusion must keep distinct chunks of the same document apart."""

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
