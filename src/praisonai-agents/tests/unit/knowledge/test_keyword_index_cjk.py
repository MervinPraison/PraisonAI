"""KeywordIndex finds words inside Chinese, Japanese and Korean text."""

import re

import pytest

from praisonaiagents.knowledge.index import KeywordIndex
from praisonaiagents.rag.models import RAGConfig
from praisonaiagents.rag.pipeline import RAG

CASES = [
    (["营业时间为九点至五点", "商品通过海运寄送", "七天内可以申请退款"], "退款"),
    (["営業時間は九時から五時です", "商品は船で送ります", "七日以内なら返金できます"], "返金の方法"),
    (["영업 시간은 아홉 시부터입니다", "상품은 배로 보냅니다", "칠일 안에 환불을 신청하세요"], "환불"),
    (["opening hours", "shipping by sea", "错误E42表示墨水不足"], "E42"),
    (["opening hours", "shipping by sea", "错误E42表示墨水不足"], "墨水"),
]


@pytest.mark.parametrize("texts, query", CASES)
def test_only_the_passage_with_the_word_scores(texts, query):
    index = KeywordIndex()
    index.add_documents(texts, ids=["0", "1", "2"])

    assert [hit["id"] for hit in index.query(query) if hit["score"] > 0] == ["2"]


@pytest.mark.parametrize("texts, query", CASES)
def test_hybrid_retrieval_ranks_the_passage_with_the_word_first(texts, query):
    class Store:
        """Ranks the passage that contains the word last."""

        def search(self, query, limit=5, user_id=None):
            return {"results": [{"id": t, "text": t, "metadata": {"source": t}} for t in texts][:limit]}

    pack = RAG(Store(), config=RAGConfig(top_k=1)).retrieve(query, hybrid=True)

    assert [c.source for c in pack.citations] == [texts[2]]


def test_deleting_removes_the_terms():
    index = KeywordIndex()
    index.add_documents(["申请退款", "refund policy"], ids=["zh", "en"])
    index.delete(ids=["zh"])

    assert index._term_doc_freq == {"refund": 1, "policy": 1}


@pytest.mark.parametrize("text", [
    "The low-ink error E42, a C++ bug in snake_case_name.",
    "Don't pay $1,200.50 at 10:30!",
    "Café in Zürich, Привет мир",
    "",
])
def test_other_text_keeps_the_same_terms(text):
    expected = [word for word in re.findall(r"\b\w+\b", text.lower()) if len(word) > 1]

    assert KeywordIndex()._tokenize(text) == expected
