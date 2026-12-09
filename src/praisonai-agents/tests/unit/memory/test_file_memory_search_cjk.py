"""FileMemory.search must find memories written in Korean, Japanese or Chinese.

These scripts either attach particles to words (Korean "서울에") or use no
spaces at all (Japanese, Chinese), so whitespace word overlap alone never
matches a query term that is only part of a written word.
"""

import pytest

from praisonaiagents.memory.file_memory import FileMemory


@pytest.fixture
def memory(tmp_path):
    return FileMemory(user_id="cjk", base_path=str(tmp_path))


@pytest.mark.parametrize(
    "fact, query",
    [
        ("사용자는 서울에 살고 있다", "서울 날씨 알려줘"),
        ("사용자는 매운 음식을 좋아한다", "어떤 음식 좋아해?"),
        ("ユーザーは東京に住んでいる", "東京の天気"),
        ("用户住在北京", "北京天气怎么样"),
        ("차를 샀다", "차 보험 추천해줘"),
        ("猫を飼っている", "猫 名前"),
    ],
)
def test_search_finds_cjk_memory_by_partial_word(memory, fact, query):
    memory.add_long_term(fact, importance=0.9)
    memory.add_long_term("The user's favourite colour is blue", importance=0.9)

    results = memory.search(query, memory_types=["long_term"])

    assert results, query
    assert results[0]["item"]["content"] == fact


def test_get_context_includes_korean_memory(memory):
    memory.add_long_term("사용자는 서울에 살고 있다", importance=0.9)

    context = memory.get_context(query="서울 날씨 알려줘")

    assert "서울에 살고 있다" in context


def test_ascii_word_overlap_unchanged(memory):
    memory.add_long_term("John works at Acme", importance=0.9)
    memory.add_long_term("Mary likes tea", importance=0.9)

    results = memory.search("where does john work", memory_types=["long_term"])

    assert [r["item"]["content"] for r in results] == ["John works at Acme"]
