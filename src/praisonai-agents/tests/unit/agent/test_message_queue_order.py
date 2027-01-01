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


def test_requeue_steering_messages_preserves_notes_when_queue_refilled(tmp_path, monkeypatch):
    """Drained steering notes are restored at the front even if the bounded queue refilled."""
    from praisonaiagents import Agent
    from praisonaiagents.agent.message_steering import MessageSteering

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(instructions="x", message_steering=True)
    agent._message_steering = MessageSteering(max_messages=2)

    assert agent.steer("first-accepted")
    assert agent.steer("second-accepted")

    raw = []
    drained = agent._drain_steering_messages(_raw=raw)
    assert len(drained) == 2

    # Queue refills to its cap while BEFORE_LLM is running.
    assert agent.steer("newer-1")
    assert agent.steer("newer-2")
    assert agent._message_steering._message_queue.size() == 2

    # Gate refuses turn and requeues the already-accepted messages.
    agent._requeue_steering_messages(raw)

    # All 4 messages must survive, with the restored messages ahead of newer equal-priority notes.
    all_notes = agent._drain_steering_messages()
    assert len(all_notes) == 4
    extracted = [
        next(tok for tok in ("first-accepted", "second-accepted", "newer-1", "newer-2") if tok in note)
        for note in all_notes
    ]
    assert extracted == ["first-accepted", "second-accepted", "newer-1", "newer-2"]
