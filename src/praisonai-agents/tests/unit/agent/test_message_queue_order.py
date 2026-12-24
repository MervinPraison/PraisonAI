"""Ordering guarantees for prompts sent to an agent during execution."""


def test_equal_priority_prompts_keep_fifo_after_urgent_message(monkeypatch):
    from praisonaiagents.agent import message_queue

    queue = message_queue.AgentMessageQueue()
    # Timestamps can tie, and prompt payloads need not be orderable.
    with monkeypatch.context() as patch:
        patch.setattr(message_queue.time, "time", lambda: 100.0)
        for i in range(5):
            queue.enqueue({"index": i})
        queue.enqueue("interrupt", priority=20)

    expected = ["interrupt", *({"index": i} for i in range(5))]
    assert queue.peek() == "interrupt"
    assert queue.get_all() == expected
    assert [queue.dequeue() for _ in expected] == expected
