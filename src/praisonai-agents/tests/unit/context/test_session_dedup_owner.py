"""The workflow de-dup cache must not drop an agent's own earlier messages."""

from praisonaiagents.context.manager import ContextManager, SessionDeduplicationCache


def test_same_agent_rehash_is_not_duplicate():
    cache = SessionDeduplicationCache()
    assert cache.check_and_add("h", "a", 10) is False
    assert cache.check_and_add("h", "a", 10) is False
    assert cache.check_and_add("h", "b", 10) is True
    assert cache.get_stats()["duplicates_prevented"] == 1


def _blob(tag, n):
    return f"{tag}: " + " ".join(f"{tag}-fact-{i}" for i in range(n))


def test_shared_cache_still_compacts_on_second_call(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    hist = []
    for i in range(6):
        hist += [
            {"role": "user", "content": _blob(f"Q{i}", 4000)},
            {"role": "assistant", "content": _blob(f"A{i}", 4000)},
        ]
    cm = ContextManager(model="gpt-4o-mini", agent_name="a",
                        session_cache=SessionDeduplicationCache())
    for call in (1, 2):
        msgs = hist + [{"role": "user", "content": f"follow-up {call}"}]
        r = cm.process(messages=msgs, system_prompt="sys", tools=[])
        assert r["optimized"] is True, f"call {call} was not compacted"
