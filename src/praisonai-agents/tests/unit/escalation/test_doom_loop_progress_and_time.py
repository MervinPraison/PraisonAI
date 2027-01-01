"""Regression tests for Issue #9099 P0 Bug 1: DoomLoop false-positive kills on healthy progress."""

from praisonaiagents.agent.autonomy import DoomLoopTracker
from praisonaiagents.escalation.doom_loop import (
    DoomLoopConfig,
    DoomLoopDetector,
    DoomLoopType,
)


def test_repeated_similar_does_not_flag_distinct_chat_progress():
    """Healthy multi-turn 'chat' progress at turns 5, 10, 15 must never be falsely killed."""
    tracker = DoomLoopTracker(threshold=3)
    for turn in range(1, 16):
        tracker.record(
            "chat",
            {"prompt": f"continue step {turn}"},
            f"completed milestone {turn}",
            True,
        )
        assert tracker.is_doom_loop() is False, f"false doom loop at turn {turn}"


def test_repeated_similar_still_flags_identical_outcomes():
    """Repeated same action_type producing the exact same outcome is still a doom loop."""
    detector = DoomLoopDetector(DoomLoopConfig(max_similar_actions=5, max_no_progress_steps=20))
    for i in range(5):
        detector.record_action("chat", {"prompt": f"variant {i}"}, "same stuck output", True)
    assert detector._check_repeated_similar() is True
    assert detector.is_doom_loop() is True
    assert detector.get_loop_type() == DoomLoopType.REPEATED_ACTION


def test_doom_loop_tracker_does_not_trip_hidden_300s_timeout(monkeypatch):
    """Healthy autonomous runs lasting >300s must not be killed by DoomLoopConfig.max_total_time."""
    now = [1000.0]
    monkeypatch.setattr("praisonaiagents.escalation.doom_loop.time.time", lambda: now[0])

    tracker = DoomLoopTracker(threshold=3)
    tracker.record("chat", {"prompt": "step 1"}, "result 1", True)
    now[0] += 600.0
    tracker.record("chat", {"prompt": "step 2"}, "result 2", True)

    assert tracker.is_doom_loop() is False
    assert tracker._delegate.config.max_total_time == float("inf")



def test_autonomous_run_reaches_promise_after_repeated_report_headers(tmp_path, monkeypatch):
    from praisonaiagents import Agent
    from praisonaiagents.model_harness import ScriptedModel

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    header = " ".join(f"column{i}" for i in range(80))
    replies = [f"{header}\nCompleted milestone {i}." for i in range(1, 17)]
    replies[-1] += " <promise>SHIPPED</promise>"
    model = ScriptedModel(replies)
    agent = Agent(
        name="worker", instructions="Migrate files", model=model, output="silent",
        autonomy={"level": "full_auto", "mode": "iterative", "max_iterations": 16},
    )
    result = agent.run_autonomous("Migrate one at a time", completion_promise="SHIPPED")
    assert result.completion_reason == "promise"
    assert result.success and model.request_count == 16


def test_autonomous_tracker_still_detects_repetition_inside_a_response():
    tracker = DoomLoopTracker()
    chunk = "x" * tracker._delegate.config.content_chunk_size
    tracker.record_response(chunk * tracker._delegate.config.max_repeated_chunks)
    assert tracker.is_doom_loop()
