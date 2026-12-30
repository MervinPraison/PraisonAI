"""The knowledge SimpleReranker must compare the words a question asks about.

It compared whitespace words, so "deductible?" did not match "Deductible:" while
"what", "is" and "the" counted, and the passage with the answer ranked last.
"""

import asyncio

import pytest

from praisonaiagents.knowledge.rerankers import SimpleReranker


def _score(query, text):
    return SimpleReranker().rerank(query, [text])[0].score


def test_the_passage_that_answers_the_question_ranks_first():
    documents = ["What is the policy number.", "Deductible: $500."]

    results = SimpleReranker().rerank("What is the deductible?", documents)

    assert [(r.original_index, r.score) for r in results] == [(1, 0.5), (0, 0.0)]
    assert asyncio.run(SimpleReranker().arerank("What is the deductible?", documents)) == results


@pytest.mark.parametrize(
    "query, text, score",
    [
        ("What is the deductible?", "What is the deductible?", 1.0),
        ("Do you support C++?", "Languages: C++, Rust.", 1 / 4),
        ("Do you support C++?", "Languages: C#, C.", 0.0),
        ("Who paid $1,200.50?", "Invoice total ($1,200.50).", 1 / 4),
        ("?!", "?!", 0.0),
    ],
)
def test_words_match_whatever_punctuation_is_next_to_them(query, text, score):
    assert _score(query, text) == pytest.approx(score)


def test_common_words_in_a_passage_do_not_lower_its_score():
    documents = ["Deductible policy number", "The deductible is $500."]

    results = SimpleReranker().rerank("What is the deductible?", documents)

    assert results[0].original_index == 1


def test_a_query_of_only_common_words_still_compares_them():
    assert _score("Who is it?", "It is Alice, who called.") == pytest.approx(3 / 5)
