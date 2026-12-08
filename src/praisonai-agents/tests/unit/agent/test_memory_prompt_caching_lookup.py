"""The prompt-caching capability lookup runs only when its answer is used.

``_build_system_prompt`` asks ``_model_supports_prompt_caching()`` to choose
between a cache-optimized memory context and the standard one. The lookup goes
through litellm, so the first one imports the whole package. Only a memory
with ``build_cache_optimized_context`` can use the answer; the default
``FileMemory`` cannot, so it must not trigger the lookup.
"""

import pytest

from praisonaiagents import Agent


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


def _agent(monkeypatch, supports):
    agent = Agent(instructions="Be brief", llm="gpt-4o-mini", memory=True, output="silent")
    lookups = []

    def _lookup():
        lookups.append(1)
        return supports

    monkeypatch.setattr(agent, "_model_supports_prompt_caching", _lookup)
    return agent, lookups


class _CacheAwareMemory:
    def build_cache_optimized_context(self, task_descr, include_cache_boundary=True):
        return {"stable_prefix": "CACHE-OPTIMIZED", "cache_boundary": ""}

    def get_context(self, query=None):
        return "STANDARD"


def test_default_file_memory_skips_the_capability_lookup(isolated_home, monkeypatch):
    agent, lookups = _agent(monkeypatch, supports=True)
    assert not hasattr(agent._memory_instance, "build_cache_optimized_context")

    prompt = agent._build_system_prompt()

    assert lookups == []
    assert "Be brief" in prompt


@pytest.mark.parametrize("supports,expected,absent", [
    (True, "CACHE-OPTIMIZED", "STANDARD"),
    (False, "STANDARD", "CACHE-OPTIMIZED"),
])
def test_cache_aware_memory_still_follows_the_capability(isolated_home, monkeypatch, supports, expected, absent):
    agent, lookups = _agent(monkeypatch, supports=supports)
    agent._memory_instance = _CacheAwareMemory()

    prompt = agent._build_system_prompt()

    assert lookups == [1]
    assert expected in prompt
    assert absent not in prompt
