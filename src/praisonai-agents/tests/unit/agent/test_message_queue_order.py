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


def test_priorities_can_be_given_by_name():
    from praisonaiagents import Agent
    from praisonaiagents.agent.message_queue import AgentMessageQueue, MessagePriority
    from praisonaiagents.agent.protocols import SteeringPriority

    agent = Agent(instructions="x", message_steering=True)
    for level in SteeringPriority:  # LOW first
        assert agent.steer(f"note {level.name}", priority=level)
    notes = agent._drain_steering_messages()
    wanted = ["INTERRUPT", "URGENT", "HIGH", "NORMAL", "LOW"]
    assert [name for note in notes for name in wanted if f"note {name}" in note] == wanted

    queue = AgentMessageQueue()
    queue.enqueue("normal", MessagePriority.NORMAL)
    queue.enqueue("urgent", MessagePriority.URGENT)
    assert queue.dequeue() == "urgent"
