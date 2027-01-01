"""SimpleReranker must count the words a question asks about.

It compared whitespace words, so "deductible?" did not match "deductible" while
"what", "is" and "the" counted. rerank=True then moved the answer out of the
passages that reach the model.
"""

import pytest

from praisonaiagents import Agent, KnowledgeConfig
from praisonaiagents.knowledge.chunking import Chunking
from praisonaiagents.rag.retriever import SimpleReranker


class _OfflineChunk:
    def __init__(self, text: str):
        self.text = text


class _OfflineChunker:
    """Deterministic local chunker so this unit test never touches huggingface.co."""

    def __init__(self, **kwargs):
        pass

    def __call__(self, text):
        if isinstance(text, list):
            return [[_OfflineChunk(item)] for item in text]
        return [_OfflineChunk(text)]


def _overlap(query, text):
    return SimpleReranker().rerank(query, [{"text": text, "score": 0.5}])[0]["_rerank_overlap"]


@pytest.mark.parametrize(
    "query, text",
    [
        ("What is the deductible?", "Deductible: $500."),
        ("What is the deductible?", "**Deductible:** $500"),
        ("What is the deductible?", 'It has a "deductible" of $500'),
        ("What is the deductible?", '{"deductible":"$500"}'),
        ("Who paid $1,200.50?", "Invoice total ($1,200.50)."),
        ("Is it open at 10:30?", "Doors: 10:30, sharp."),
        ("Do you support C++?", "Languages: C++, Rust."),
        ("Do you support node.js?", "Runtimes (Node.js)."),
        ("料金？", "料金：月額です。"),
        ("कटौती क्या है?", "कटौती: ५००।"),
    ],
)
def test_the_word_asked_about_counts_whatever_punctuation_is_next_to_it(query, text):
    assert _overlap(query, text) == 1


@pytest.mark.parametrize(
    "query, text",
    [
        ("Do you support C++?", "Languages: C#, C."),
        ("Who paid $1,200.50?", "Invoice total $1,200 or 200.50."),
        ("की?", "का."),
        ("What is the deductible?", "What is needed is the policy number."),
    ],
)
def test_other_words_and_question_words_do_not_count(query, text):
    assert _overlap(query, text) == 0


def test_a_query_of_only_common_words_still_compares_them():
    assert _overlap("Who is it?", "It is Alice, who called.") == 3


def test_a_word_inside_a_chinese_sentence_lifts_its_passage():
    results = [
        {"text": "营业时间为九点至五点。", "score": 0.52},
        {"text": "商品通过海运寄送。", "score": 0.51},
        {"text": "七天内可以申请退款。", "score": 0.5},
    ]

    assert SimpleReranker().rerank("退款", results, top_k=1)[0]["text"] == "七天内可以申请退款。"


def test_rerank_keeps_the_passage_that_answers_the_question(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        Chunking,
        "SUPPORTED_CHUNKERS",
        {name: _OfflineChunker for name in Chunking.CHUNKER_PARAMS},
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    passages = {
        "1-policy.md": "Home insurance deductible: $500 per claim.",
        "2-claims.md": "What the home insurance desk needs is the policy number.",
        "3-renewal.md": "What is in the home insurance letter is the renewal date.",
        "4-cancel.md": "The home insurance notice period is what the law requires.",
    }
    for name, text in passages.items():
        (docs / name).write_text(text)
    agent = Agent(
        name="helper",
        instructions="Answer from the documents.",
        knowledge=KnowledgeConfig(
            sources=[str(docs / name) for name in passages],
            rerank=True,
            vector_store={"provider": "sqlite", "config": {"db_path": str(tmp_path / "k.db")}},
        ),
    )

    pack = agent.retrieve("What is the home insurance deductible?")

    assert pack.citations[0].source == "1-policy.md"
    assert "$500" in pack.context
