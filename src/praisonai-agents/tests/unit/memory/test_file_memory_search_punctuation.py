"""FileMemory.search must match words whatever punctuation is written next to them.

A question ends in "?" and a stored fact in ".", so comparing whitespace words
lost the very word that was asked about: "Who is Alice?" did not find
"Alice: head of billing", but did find unrelated facts that contain "is".
"""

import pytest

from praisonaiagents import Agent
from praisonaiagents.memory.file_memory import FileMemory, _match_terms
from praisonaiagents.tools import search_memory


@pytest.fixture
def memory(tmp_path):
    return FileMemory(user_id="punctuation", base_path=str(tmp_path))


def _found(memory, query, **kwargs):
    return [r["item"]["content"] for r in memory.search(query, memory_types=["long_term"], **kwargs)]


@pytest.mark.parametrize(
    "fact, query",
    [
        ("Alice: head of billing", "Who is Alice?"),
        ("Favourite editor: Vim.", "Emacs or Vim?"),
        ("Alice prefers tea", "What is Alice's favourite drink?"),
        ("Alice\u2019s birthday: 3 May", "Tell me about Alice"),
        ("The wifi password is (hunter2)", "hunter2, what was that for?"),
        ("Contact billing/support first", "Who handles support?"),
        ("Moved to plan B.", "Are we on plan B?"),
        ("\u00bfVive en Par\u00eds?", "Par\u00eds, Francia"),
        ("\u732b\u3092\u98fc\u3063\u3066\u3044\u308b", "\u72ac\uff1f \u732b\uff1f"),
    ],
)
def test_punctuation_does_not_hide_a_word(memory, fact, query):
    memory.add_long_term("Colour theme set: dark blue")
    memory.add_long_term(fact)

    assert _found(memory, query, limit=1) == [fact]


def test_question_mark_does_not_change_what_is_found(memory):
    for fact in ("The office is closed on Sunday", "Alice: head of billing"):
        memory.add_long_term(fact)

    assert _found(memory, "who is alice?") == _found(memory, "who is alice")
    assert "Alice: head of billing" in _found(memory, "who is alice?")


def test_entity_attributes_are_found_by_word(memory):
    memory.add_entity("Alice", "person", {"role": "engineer"})

    results = memory.search("any engineer around", memory_types=["entity"])

    assert [r["item"]["name"] for r in results] == ["Alice"]


def test_word_as_written_ranks_first(memory):
    memory.add_long_term("Bob writes C# daily")
    memory.add_long_term("Eve writes C++ daily")

    assert _found(memory, "likes C++ most", limit=1) == ["Eve writes C++ daily"]


@pytest.mark.parametrize(
    "fact, query",
    [("Bob's car", "Alice's birthday"), ("She'll call Bob", "They'll visit Eve"), ("We\u2019re closed", "You\u2019re late")],
)
def test_letters_cut_off_by_an_apostrophe_do_not_match(memory, fact, query):
    memory.add_long_term(fact)

    assert _found(memory, query) == []


def test_delete_matches_words_as_written(memory):
    for fact in ("Alice: head of billing", "Eve's birthday is in May"):
        memory.add_long_term(fact)

    assert memory.delete_memories_matching("Alice's birthday") == 1
    assert _found(memory, "Alice") == ["Alice: head of billing"]


def test_text_without_punctuation_keeps_its_terms():
    assert _match_terms("where does john work") == {"where", "does", "john", "work"}


def test_search_memory_tool_finds_the_fact_of_a_question(tmp_path):
    agent = Agent(
        name="recall", instructions="Answer from memory.", output="silent",
        memory=FileMemory(user_id="tool", base_path=str(tmp_path)), tools=[search_memory],
    )
    agent.store_memory("Alice: head of billing", memory_type="long_term")

    answer = agent.execute_tool("search_memory", {"query": "Who is Alice?"})

    assert "Alice: head of billing" in str(answer)
