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


def test_steering_preflight_releases_capacity_after_consumption():
    from praisonaiagents.agent.message_queue import AgentMessageQueue

    queue = AgentMessageQueue(max_size=2)
    assert queue.enqueue("first")
    assert queue.enqueue("second")
    with queue._reserve_pending() as pending:
        assert pending == ["first", "second"]
        assert not queue.enqueue("blocked")
    assert queue.enqueue("next")
    assert queue.get_all() == ["next"]


def test_reserved_outside_notes_count_towards_the_outside_quota(tmp_path, monkeypatch):
    from praisonaiagents import Agent
    from praisonaiagents.agent.message_steering import MessageSteering

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(instructions="x", model="gpt-4o-mini", message_steering=True, output="silent")
    agent._message_steering = MessageSteering(max_messages=4)
    assert agent.steer("one", source="ci")
    assert agent.steer("two", source="ci")
    with agent._preflight_steering() as drain:
        assert len(drain()) == 2
        assert not agent.steer("three", source="ci")
        assert agent.steer("user note")
    assert agent.steer("four", source="ci")
