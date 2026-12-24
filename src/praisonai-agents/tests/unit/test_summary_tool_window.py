"""Summary windows must not start with results from an evicted call."""

from praisonaiagents.agent.summarization import SummarizationManager


def test_summary_window_drops_orphans_but_keeps_complete_parallel_turn():
    system = {"role": "system", "content": "Help"}
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}, {"id": "b"}]}
    messages = [
        system,
        call,
        {"role": "tool", "tool_call_id": "a", "content": "A"},
        {"role": "tool", "tool_call_id": "b", "content": "B"},
        {"role": "user", "content": "Compare"},
    ]
    summary = {"role": "assistant", "content": "[Previous conversation summary]\nDone"}
    for pairs, tail in [(1, messages[-1:]), (2, messages[1:]), (0, [])]:
        manager = SummarizationManager(preserve_recent=pairs)
        assert manager.prepare_summarized_history(messages, "Done") == [system, summary, *tail]
