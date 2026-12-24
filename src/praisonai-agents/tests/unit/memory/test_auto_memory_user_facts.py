"""``auto_memory`` keeps what the user said about themselves, on every backend (#7949)."""

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.memory.auto_memory import AutoMemory, AutoMemoryExtractor
from praisonaiagents.model_harness import ScriptedModel


@pytest.fixture(autouse=True)
def _isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)  # the SQLite backend writes under the cwd


@pytest.fixture(params=["file", "sqlite"])
def talk(request):
    """Run one turn of a new agent for the same user; returns the agent and what it sent."""

    def run(message: str, reply: str = "(answer)", *, learn: bool = False):
        model = ScriptedModel([reply])
        agent = Agent(
            name="notes",
            instructions="You are a helpful assistant.",
            llm=model,
            memory=MemoryConfig(backend=request.param, user_id="maria", auto_memory=learn),
            output="silent",
        )
        agent.chat(message)
        sent = model.requests[0]
        return agent, "\n".join([sent.system_prompt or "", *(str(m.get("content")) for m in sent.messages)])

    return run


@pytest.mark.parametrize(
    "text, expected",
    [
        ("My name is Maria and I live in New York.", {"name": "Maria", "location": "New York"}),
        ("my name is José", {"name": "José"}),
        ("Please call me Al.", {"name": "Al"}),
        ("I'm new here. NAME: Maria", {"name": "Maria"}),
        ("I'm from Berlin, and I'm late", {"location": "Berlin"}),
        ("I live in the UK.", {"location": "UK"}),
        ("I live at Baker Street", {"location": "Baker Street"}),
        ("I'm based in São Paulo", {"location": "São Paulo"}),
        ("I live in Rio de Janeiro and work a lot", {"location": "Rio de Janeiro"}),
        ("I'm from Frankfurt am Main.", {"location": "Frankfurt am Main"}),
        ("I'm from Stoke-on-Trent", {"location": "Stoke-on-Trent"}),
        ("I live in Bradford on Avon.", {"location": "Bradford on Avon"}),
        ("I live in Berlin on Monday.", {"location": "Berlin"}),
        ("I live in Berlin on MONDAY", {"location": "Berlin"}),
        ("I live in Berlin on Mon.", {"location": "Berlin"}),
        ("My name is Sunday.", {"name": "Sunday"}),
        ("Please call me ASAP.", {}),
        ("I'm building an image. File name: Dockerfile", {}),
        ("I'm tired of this", {}),
        ("I am Senior now", {}),
        ("I work in IT, at Contoso", {}),
        ("username: Admin", {}),
        ("Can you summarise the report from the finance team?", {}),
        ("My name is on the list from last week", {}),
    ],
)
def test_names_and_places_start_with_a_capital_letter(text, expected):
    extractor = AutoMemoryExtractor()
    memories = extractor.extract(text) if extractor.should_remember(text) else []
    found = {m["type"]: m["content"] for m in memories}

    assert {kind: found[kind] for kind in ("name", "location") if kind in found} == expected


@pytest.mark.parametrize("text", ["I love jazz.", "I enjoy jazz.", "My role is editor.", "My job is editing."])
def test_quick_filter_knows_the_words_the_patterns_look_for(text):
    extractor = AutoMemoryExtractor()

    assert extractor.extract(text) and extractor.should_remember(text)


def test_a_fact_can_be_stated_again_later():
    class Store:
        facts = []

        def store_long_term(self, text, **_):
            self.facts.append(text)

    auto = AutoMemory(Store())
    for place, reply in [("Paris", "Nice!"), ("Rome", "Oh!"), ("Paris", "Welcome back!")]:
        auto.process_interaction(f"I live in {place}.", reply)

    assert [fact.split()[-1] for fact in Store.facts] == ["Paris", "Rome", "Paris"]


def test_the_reply_of_the_assistant_is_not_a_fact_about_the_user(talk):
    talk(
        "I'm tired today. Can you summarise the report from the finance team?",
        "I am an AI assistant. I use Bing for lookups. I live in the Cloud.",
        learn=True,
    )

    _, prompt = talk("Who am I, an AI assistant? Do I use Bing? Do I live in the Cloud?")

    # The turn itself is remembered as a turn. Only the made-up facts must not exist.
    assert "User's role" not in prompt
    assert "User's location" not in prompt
    assert "person)" not in prompt


def test_facts_reach_the_next_agent_of_the_same_user(talk):
    talk("My name is Maria. I live in Lisbon. I prefer Rust.", "Nice to meet you!", learn=True)

    _, prompt = talk("Which location, name and language of the user do you know?")

    assert "User's location: Lisbon" in prompt
    assert "Maria (person)" in prompt or "User's name: Maria" in prompt
