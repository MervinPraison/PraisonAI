"""The knowledge SimpleReranker must count the words a question asks about.

It compared whitespace words, so "deductible?" did not match "Deductible:"
while "what", "is" and "the" counted. The registered "simple" reranker then
ranked a passage that only repeats the question words above the answer.
"""

import pytest

from praisonaiagents.knowledge.rerankers import SimpleReranker


def _score(query, text):
    return SimpleReranker().rerank(query, [text])[0].score


@pytest.mark.parametrize(
    "query, text",
    [
        ("What is the deductible?", "Deductible: $500."),
        ("What is the deductible?", "**Deductible:** $500"),
        ("What is the deductible?", 'It has a "deductible" of $500'),
        ("Who paid $1,200.50?", "Invoice total ($1,200.50)."),
        ("Is it open at 10:30?", "Doors: 10:30, sharp."),
        ("Do you support C++?", "Languages: C++, Rust."),
        ("Do you support node.js?", "Runtimes (Node.js)."),
        ("Do you support HTTP/2?", "Protocols: HTTP/2, HTTP/1.1."),
        # The name before a version counts in a passage: "Python/3.11"
        # is about Python, and "TLS/1.3" is about TLS.
        ("Python", "Runs on Python/3.11"),
        ("What Python version?", "Runs on Python/3.11"),
        ("TLS", "Requires TLS/1.3 or later."),
        # Curly and straight apostrophes are the same word.
        ("company's deductible", "company’s deductible is $500."),
        ("company’s deductible", "company's deductible is $500."),
        # A route keeps its name without the slash in front.
        ("2fa", "/2fa login"),
        ("2fa", "#/2fa login"),
        ("C#", "Needs C#/12"),
        # An acronym possessive matches however it is capitalised.
        ("NASA's mission", "NASA'S EXPLORATION MISSION"),
        ("WHO's guidelines", "WHO'S GUIDELINES"),
        ("nasa's mission", "NASA'S EXPLORATION MISSION"),
        ("NASA'S mission", "nasa's exploration mission"),
    ],
)
def test_the_word_asked_about_counts_whatever_punctuation_is_next_to_it(query, text):
    assert _score(query, text) > 0


def test_the_answer_ranks_above_a_passage_that_only_repeats_the_question():
    results = SimpleReranker().rerank(
        "What is the deductible?",
        ["Deductible: $500.", "What is the policy number."],
    )
    assert [result.original_index for result in results] == [0, 1]
    assert results[0].score > 0
    assert results[1].score == 0


def test_the_marks_of_a_route_are_no_word():
    assert _score("login", "#/2fa login") == _score("login", "/2fa login") == 0.5
    assert _score("#/users", "#/admin") == 0


@pytest.mark.parametrize(
    "query, text",
    [
        ("Do you support C++?", "Languages: C#, C."),
        # "HTTP/2" is one word: a passage about HTTP/1.1 does not answer it,
        # and neither does one that merely contains the number 2.
        ("Do you support HTTP/2?", "Protocols: HTTP/1.1."),
        ("Do you support HTTP/2?", "Protocols: HTTP/3."),
        ("Do you support HTTP/2?", "There are 2 protocols."),
        ("Who paid $1,200.50?", "Invoice total $1,200 or 200.50."),
        ("What is the deductible?", "What is needed is the policy number."),
        ("What's the deductible?", "What's the policy number."),
        # A fraction is one number, and "can't" is not "can".
        ("1 tablet?", "Take 1/2 daily"),
        ("can't connect", "Can he?"),
        ("C++/20", "C++/23 modules"),
    ],
)
def test_a_different_word_does_not_count(query, text):
    assert _score(query, text) == 0


def test_a_contraction_of_a_common_word_does_not_count():
    # "What's" is as common as "what"; counting it let a short passage that
    # only repeats the question outrank the long passage with the answer.
    long_answer = (
        "Deductible: the amount you pay for covered health care services "
        "before your insurance plan starts to pay, for example five hundred "
        "dollars each year for hospital visits, surgery, laboratory tests, "
        "prescription medicines and specialist appointments combined."
    )
    results = SimpleReranker().rerank(
        "What’s the deductible?",
        [long_answer, "What’s the policy number."],
    )
    assert [result.original_index for result in results] == [0, 1]
    assert results[1].score == 0


def test_common_words_in_the_passage_do_not_dilute_the_score():
    # Common words are left out of the query, so leaving them in the
    # document only enlarged the union: the same answer scored less for
    # being written as a sentence.
    plain = _score("What is the deductible?", "Deductible: $500.")
    sentence = _score(
        "What is the deductible?", "What is the deductible? It is $500."
    )
    assert sentence == plain > 0


def test_a_negation_is_not_a_common_word():
    results = SimpleReranker().rerank("can't connect", ["You can connect.", "You can't connect."])
    assert results[0].original_index == 1


def test_a_versioned_name_does_not_lower_the_score_of_its_passage():
    results = SimpleReranker().rerank("HTTP/2 nginx", ["nginx", "HTTP/2 nginx connection"], top_k=1)
    assert results[0].original_index == 1


def test_a_question_of_only_common_words_still_matches_them():
    assert _score("What is it?", "What it is.") > 0
    assert _score("What’s it?", "What’s it.") > 0


@pytest.mark.asyncio
async def test_arerank_scores_the_same_words():
    results = await SimpleReranker().arerank(
        "What is the deductible?", ["Deductible: $500."]
    )
    assert results[0].score > 0


def test_a_slash_route_adds_no_empty_word():
    # "/2fa login" has no name before the slash, so it must score the
    # same as "login page" for "login", not less for an empty term.
    assert _score("login", "/2fa login") == _score("login", "login page") > 0
    assert _score("login", "*/5s login") == _score("login", "login page")


def test_empty_query_or_document_scores_zero():
    assert _score("", "Deductible: $500.") == 0
    assert _score("What is the deductible?", "") == 0


@pytest.mark.parametrize(
    "query, texts",
    [
        ("退款需要多久？", ["营业时间为九点至五点。", "商品通过海运寄送。", "收到退货后，退款需要五天。"]),
        ("返金の方法は？", ["営業時間は九時からです。", "商品は船で送ります。", "七日以内なら返金できます。"]),
        ("환불", ["영업 시간은 아홉 시부터입니다.", "상품은 배로 보냅니다.", "칠일 안에 환불을 신청하세요."]),
        ("E42", ["Opening hours", "Shipping by sea", "错误E42表示墨水不足。"]),
        ("支持C++吗？", ["支持C#。", "支持Java。", "也支持C++和Rust。"]),
    ],
)
def test_a_word_inside_a_chinese_japanese_or_korean_sentence_counts(query, texts):
    results = SimpleReranker().rerank(query, texts)

    assert results[0].original_index == 2
    assert results[0].score > results[1].score


def test_another_chinese_word_does_not_count():
    assert _score("退款", "付款方式") == 0
