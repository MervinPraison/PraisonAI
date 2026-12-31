"""
TDD tests for PraisonAI tool loop detection.

Tests are written BEFORE implementation (TDD).
Port of OpenClaw's tool-loop-detection.ts patterns to Python.
"""

import hashlib
import json
import sys

import pytest
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Helper: compute expected hash the same way the module will
# ---------------------------------------------------------------------------

def _hash(tool_name: str, args: dict) -> str:
    stable = json.dumps({"t": tool_name, "a": args}, sort_keys=True, default=str)
    return hashlib.sha256(stable.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Import the module under test (will fail until implemented — that's TDD)
# ---------------------------------------------------------------------------

class TestLoopDetectionImport:
    """The module must be importable with zero side-effects."""

    def test_module_importable(self):
        from praisonaiagents.agent.loop_detection import (
            LoopDetectionConfig,
            LoopDetectionResult,
            detect_tool_loop,
            record_tool_call,
            record_tool_outcome,
            hash_tool_call,
        )
        assert LoopDetectionConfig is not None
        assert detect_tool_loop is not None

    def test_no_side_effects_on_import(self):
        """Importing must not change global state or call LLM."""
        import praisonaiagents.agent.loop_detection  # noqa


class TestLoopDetectionConfig:
    def setup_method(self):
        from praisonaiagents.agent.loop_detection import LoopDetectionConfig
        self.Config = LoopDetectionConfig

    def test_default_disabled(self):
        cfg = self.Config()
        assert cfg.enabled is False  # safe default: opt-in only

    def test_custom_thresholds(self):
        cfg = self.Config(enabled=True, warn_threshold=3, critical_threshold=5)
        assert cfg.warn_threshold == 3
        assert cfg.critical_threshold == 5

    def test_critical_must_be_greater_than_warn(self):
        """If critical <= warn, it should be auto-corrected."""
        cfg = self.Config(enabled=True, warn_threshold=10, critical_threshold=5)
        assert cfg.critical_threshold > cfg.warn_threshold


class TestHashToolCall:
    def test_hash_is_deterministic(self):
        from praisonaiagents.agent.loop_detection import hash_tool_call
        h1 = hash_tool_call("search", {"query": "foo"})
        h2 = hash_tool_call("search", {"query": "foo"})
        assert h1 == h2

    def test_different_args_produce_different_hashes(self):
        from praisonaiagents.agent.loop_detection import hash_tool_call
        h1 = hash_tool_call("search", {"query": "foo"})
        h2 = hash_tool_call("search", {"query": "bar"})
        assert h1 != h2

    def test_different_tools_produce_different_hashes(self):
        from praisonaiagents.agent.loop_detection import hash_tool_call
        h1 = hash_tool_call("search", {"query": "foo"})
        h2 = hash_tool_call("fetch", {"query": "foo"})
        assert h1 != h2

    def test_arg_order_does_not_matter(self):
        """Stable JSON sort keys: {'a':1,'b':2} == {'b':2,'a':1}"""
        from praisonaiagents.agent.loop_detection import hash_tool_call
        h1 = hash_tool_call("t", {"b": 2, "a": 1})
        h2 = hash_tool_call("t", {"a": 1, "b": 2})
        assert h1 == h2


class TestDetectToolLoop:
    def setup_method(self):
        from praisonaiagents.agent.loop_detection import (
            LoopDetectionConfig,
            detect_tool_loop,
            record_tool_call,
        )
        self.Config = LoopDetectionConfig
        self.detect = detect_tool_loop
        self.record = record_tool_call

    # --- disabled ---

    def test_disabled_always_returns_not_stuck(self):
        cfg = self.Config(enabled=False)
        history = []
        # Fill history with many identical calls
        for _ in range(50):
            self.record(history, "search", {"q": "x"}, cfg)
        result = self.detect(history, "search", {"q": "x"}, cfg)
        assert result["stuck"] is False

    @pytest.mark.parametrize(("calls", "level"), [
        ("ABA", None), ("ABAB", "warning"), ("ABABA", "critical"),
        ("ABABB", None), ("ABABC", None),
    ])
    def test_ping_pong_counts_the_already_recorded_call_once(self, calls, level):
        cfg = self.Config(enabled=True, warn_threshold=4, critical_threshold=5)
        history = []
        for arg in calls:
            self.record(history, "search", {"q": arg}, cfg)
        result = self.detect(history, "search", {"q": calls[-1]}, cfg)
        if level is None:
            assert not result["stuck"]
        else:
            assert result["detector"] == "ping_pong"
            assert result["level"] == level
            assert result["count"] == len(calls)

    @pytest.mark.parametrize("calls", ["AAAACABABA", "AAAACBABABA"])
    def test_repeat_critical_outranks_ping_pong_warning(self, calls):
        cfg = self.Config(enabled=True, warn_threshold=4, critical_threshold=7)
        history = []
        for arg in calls:
            self.record(history, "search", {"q": arg}, cfg)
        result = self.detect(history, "search", {"q": "A"}, cfg)
        assert (result["level"], result["detector"], result["count"]) == ("critical", "generic_repeat", 7)

    def test_ping_pong_critical_outranks_poll_warning(self):
        from praisonaiagents.agent.loop_detection import record_tool_outcome
        cfg = self.Config(enabled=True, warn_threshold=2, critical_threshold=6)
        history = []
        for arg in "ABABA":
            self.record(history, "job_status", {"id": arg}, cfg)
            record_tool_outcome(history, "job_status", {"id": arg}, "pending", cfg)
        self.record(history, "job_status", {"id": "B"}, cfg)
        result = self.detect(history, "job_status", {"id": "B"}, cfg)
        assert (result["level"], result["detector"], result["count"]) == ("critical", "ping_pong", 6)

    # --- generic_repeat ---

    def test_below_warn_threshold_not_stuck(self):
        cfg = self.Config(enabled=True, warn_threshold=5, critical_threshold=10)
        history = []
        for _ in range(4):
            self.record(history, "search", {"q": "foo"}, cfg)
        result = self.detect(history, "search", {"q": "foo"}, cfg)
        assert result["stuck"] is False

    def test_at_warn_threshold_warning(self):
        cfg = self.Config(enabled=True, warn_threshold=5, critical_threshold=10)
        history = []
        for _ in range(5):
            self.record(history, "search", {"q": "foo"}, cfg)
        result = self.detect(history, "search", {"q": "foo"}, cfg)
        assert result["stuck"] is True
        assert result["level"] == "warning"
        assert result["detector"] == "generic_repeat"

    def test_at_critical_threshold_critical(self):
        cfg = self.Config(enabled=True, warn_threshold=5, critical_threshold=10)
        history = []
        for _ in range(10):
            self.record(history, "search", {"q": "foo"}, cfg)
        result = self.detect(history, "search", {"q": "foo"}, cfg)
        assert result["stuck"] is True
        assert result["level"] == "critical"

    @pytest.mark.parametrize(("total", "level"), [
        (2, None), (3, "warning"), (5, "critical"),
    ])
    def test_generic_repeat_counts_current_call_recorded_or_not(self, total, level):
        """The plugin detects before recording; the agent paths detect after.

        The same (total-th) identical call must get the same verdict either
        way, so the unrecorded current call counts toward the repeat total.
        """
        cfg = self.Config(enabled=True, warn_threshold=3, critical_threshold=5)
        recorded, unrecorded = [], []
        for _ in range(total):
            self.record(recorded, "search", {"q": "foo"}, cfg)
        for _ in range(total - 1):
            self.record(unrecorded, "search", {"q": "foo"}, cfg)
        results = [
            self.detect(recorded, "search", {"q": "foo"}, cfg),
            self.detect(unrecorded, "search", {"q": "foo"}, cfg, call_recorded=False),
        ]
        for result in results:
            if level is None:
                assert not result["stuck"]
            else:
                assert (result["level"], result["detector"], result["count"]) == (
                    level, "generic_repeat", total,
                )

    @pytest.mark.parametrize(("streak", "level"), [(3, "warning"), (5, "critical")])
    def test_poll_no_progress_same_recorded_or_not(self, streak, level):
        """Poll counts identical results; the current call has none yet, so
        recording it first must not change the verdict or count."""
        from praisonaiagents.agent.loop_detection import record_tool_outcome
        cfg = self.Config(enabled=True, warn_threshold=3, critical_threshold=5)
        histories = []
        for recorded in (True, False):
            history = []
            for _ in range(streak):
                self.record(history, "job_status", {"id": 1}, cfg)
                record_tool_outcome(history, "job_status", {"id": 1}, "pending", cfg)
            if recorded:
                self.record(history, "job_status", {"id": 1}, cfg)
            histories.append((history, recorded))
        for history, recorded in histories:
            result = self.detect(
                history, "job_status", {"id": 1}, cfg, call_recorded=recorded,
            )
            assert (result["level"], result["detector"], result["count"]) == (
                level, "poll_no_progress", streak,
            )

    def _full_window_parity(self, cfg, calls, tool_name, args, outcome=None):
        """Detect the same call recorded and unrecorded on a full window."""
        from praisonaiagents.agent.loop_detection import record_tool_outcome
        results = []
        for recorded in (True, False):
            history = []
            for call in calls:
                self.record(history, tool_name, call, cfg)
                if outcome is not None:
                    record_tool_outcome(history, tool_name, call, outcome, cfg)
            if recorded:
                self.record(history, tool_name, args, cfg)
            before = len(history)
            results.append(
                self.detect(history, tool_name, args, cfg, call_recorded=recorded)
            )
            assert len(history) == before  # detection never records
        return results

    def test_generic_repeat_full_window_evicts_before_counting(self):
        """A full window evicts its oldest entry when the call is recorded,
        so detecting first must not count that entry (defaults: 30/10/20)."""
        cfg = self.Config(enabled=True)
        calls = [{"q": q} for q in "A" + "B" * 11 + "A" * 18]
        for result in self._full_window_parity(cfg, calls, "search", {"q": "A"}):
            assert (result["level"], result["detector"], result["count"]) == (
                "warning", "generic_repeat", 19,
            )

    def test_ping_pong_full_window_evicts_before_counting(self):
        cfg = self.Config(
            enabled=True, history_size=5, warn_threshold=4, critical_threshold=6,
        )
        calls = [{"q": q} for q in "ABABA"]
        for result in self._full_window_parity(cfg, calls, "search", {"q": "B"}):
            assert (result["level"], result["detector"], result["count"]) == (
                "warning", "ping_pong", 5,
            )

    def test_poll_full_window_evicts_before_counting(self):
        """Recording evicts the oldest identical result from a full window,
        shortening the no-progress streak by one either way."""
        cfg = self.Config(
            enabled=True, history_size=5, warn_threshold=3, critical_threshold=5,
        )
        calls = [{"id": 1}] * 5
        results = self._full_window_parity(
            cfg, calls, "job_status", {"id": 1}, outcome="pending",
        )
        for result in results:
            assert (result["level"], result["detector"], result["count"]) == (
                "warning", "poll_no_progress", 4,
            )

    def test_overfull_window_evicts_down_to_history_size(self):
        """History longer than history_size (config shrank): recording trims
        it to size, so detecting first must trim the same entries."""
        cfg = self.Config(
            enabled=True, history_size=5, warn_threshold=3, critical_threshold=4,
        )
        wide = self.Config(enabled=True, history_size=30)
        results = []
        for recorded in (True, False):
            history = []
            for q in "AAABBBBB":
                self.record(history, "search", {"q": q}, wide)
            if recorded:
                self.record(history, "search", {"q": "A"}, cfg)
            results.append(self.detect(
                history, "search", {"q": "A"}, cfg, call_recorded=recorded,
            ))
        for result in results:
            assert not result["stuck"]

    def test_different_tools_no_false_positive(self):
        """Alternating different tools should NOT trigger generic_repeat."""
        cfg = self.Config(enabled=True, warn_threshold=3, critical_threshold=6)
        history = []
        for i in range(6):
            self.record(history, "search", {"q": str(i)}, cfg)  # different args each time
        result = self.detect(history, "search", {"q": "0"}, cfg)
        # Only 1 occurrence of {"q": "0"} — not stuck
        assert result["stuck"] is False

    # --- message content ---

    def test_warning_message_contains_tool_name(self):
        cfg = self.Config(enabled=True, warn_threshold=3, critical_threshold=10)
        history = []
        for _ in range(3):
            self.record(history, "my_tool", {"x": 1}, cfg)
        result = self.detect(history, "my_tool", {"x": 1}, cfg)
        if result["stuck"]:
            assert "my_tool" in result["message"]

    def test_result_has_count_field(self):
        cfg = self.Config(enabled=True, warn_threshold=3, critical_threshold=10)
        history = []
        for _ in range(3):
            self.record(history, "t", {}, cfg)
        result = self.detect(history, "t", {}, cfg)
        assert "count" in result


class TestRecordToolCall:
    def test_record_appends_to_history(self):
        from praisonaiagents.agent.loop_detection import (
            LoopDetectionConfig, record_tool_call
        )
        cfg = LoopDetectionConfig(enabled=True)
        history = []
        record_tool_call(history, "search", {"q": "test"}, cfg)
        assert len(history) == 1
        assert history[0]["tool_name"] == "search"

    def test_history_respects_max_size(self):
        from praisonaiagents.agent.loop_detection import (
            LoopDetectionConfig, record_tool_call
        )
        cfg = LoopDetectionConfig(enabled=True, history_size=5)
        history = []
        for i in range(10):
            record_tool_call(history, "t", {"i": i}, cfg)
        assert len(history) <= 5


class TestRecordToolOutcome:
    def test_outcome_updates_result_hash(self):
        from praisonaiagents.agent.loop_detection import (
            LoopDetectionConfig, record_tool_call, record_tool_outcome
        )
        cfg = LoopDetectionConfig(enabled=True)
        history = []
        record_tool_call(history, "search", {"q": "x"}, cfg)
        assert history[0].get("result_hash") is None
        record_tool_outcome(history, "search", {"q": "x"}, "some result", cfg)
        assert history[0].get("result_hash") is not None


class TestLoopDetectionPlugin:
    """Tests for the plugin interface (hooks integration)."""

    @pytest.fixture(autouse=True)
    def _own_registry(self, monkeypatch):
        """Importing the plugin adds a global hook, which must not reach the tests that run later."""
        from praisonaiagents import plugins
        from praisonaiagents.hooks import registry

        monkeypatch.setattr(registry, "_default_registry", registry.HookRegistry())
        # Set, then remove: a removal alone would leave the first import behind,
        # and a later test would find the plugin loaded but without its hook.
        name = "praisonaiagents.plugins.loop_detection_plugin"
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
        monkeypatch.setattr(plugins, "loop_detection_plugin", None, raising=False)
        monkeypatch.delattr(plugins, "loop_detection_plugin")

    def test_plugin_importable(self):
        from praisonaiagents.plugins import loop_detection_plugin  # noqa
        assert loop_detection_plugin is not None

    def test_plugin_registers_hook(self):
        """Plugin import should register a BEFORE_TOOL hook."""
        from praisonaiagents.hooks.registry import get_default_registry
        from praisonaiagents.hooks.types import HookEvent
        import praisonaiagents.plugins.loop_detection_plugin  # noqa ensure imported
        hooks = get_default_registry().get_hooks(HookEvent.BEFORE_TOOL)
        assert len(hooks) >= 1


    def test_shell_poll_without_outcomes_still_warns_and_blocks(self, tmp_path, monkeypatch):
        from praisonaiagents.agent.loop_detection import LoopDetectionConfig
        from praisonaiagents.hooks.events import BeforeToolInput
        from praisonaiagents.hooks.registry import get_default_registry
        from praisonaiagents.hooks.types import HookEvent
        from praisonaiagents.plugins import loop_detection_plugin as plugin

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
        history = []
        monkeypatch.setattr(plugin, "_get_history", lambda: history)
        monkeypatch.setattr(plugin, "DEFAULT_CONFIG", LoopDetectionConfig(
            enabled=True, warn_threshold=2, critical_threshold=3,
        ))
        hook = next(
            hook for hook in get_default_registry().get_hooks(HookEvent.BEFORE_TOOL)
            if hook.id == plugin._hook_id
        )
        event = BeforeToolInput(
            session_id="test", cwd=str(tmp_path), event_name="before_tool", timestamp="",
            tool_name="get_command_output", tool_input={"process_id": "cmd_1"},
        )
        assert hook.func(event).decision == "allow"
        # warn_threshold=2: the second identical call already warns, even
        # though the plugin detects before recording it.
        warning = hook.func(event)
        assert warning.decision == "allow"
        assert warning.reason and "called 2 times with identical args" in warning.reason
        # critical_threshold=3: the third identical call blocks.
        assert hook.func(event).decision == "block"

    def test_plugin_blocks_the_twentieth_alternating_call(self, tmp_path, monkeypatch):
        from praisonaiagents.hooks.events import BeforeToolInput
        from praisonaiagents.plugins import loop_detection_plugin as plugin

        history = []
        monkeypatch.setattr(plugin, "_get_history", lambda: history)
        results = [
            plugin._loop_detection_hook(BeforeToolInput(
                session_id="test", cwd=str(tmp_path), event_name="before_tool", timestamp="",
                tool_name="search", tool_input={"q": "AB"[i % 2]},
            ))
            for i in range(20)
        ]
        assert [r.decision for r in results] == ["allow"] * 19 + ["block"]
        assert "10 calls" in results[9].reason
        assert "20 alternating calls" in results[19].reason


@pytest.mark.parametrize(
    "tool_name,changing,detector",
    [
        ("get_command_output", True, None),
        ("get_command_output", False, "poll_no_progress"),
        ("write_command_output", True, "generic_repeat"),
    ],
)
def test_shell_output_poll_distinguishes_progress(tool_name, changing, detector, tmp_path, monkeypatch):
    from praisonaiagents.agent.loop_detection import (
        LoopDetectionConfig,
        detect_tool_loop,
        record_tool_call,
        record_tool_outcome,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    args = {"process_id": "cmd_1", "wait": 2}
    config = LoopDetectionConfig(enabled=True, warn_threshold=3, critical_threshold=5)
    history = []
    for step in range(4):
        record_tool_call(history, tool_name, args, config)
        output = f"line {step}" if changing else "still running"
        record_tool_outcome(history, tool_name, args, {"status": "running", "output": output}, config)

    result = detect_tool_loop(history, tool_name, args, config)
    assert result["stuck"] is (detector is not None)
    if detector:
        assert result["detector"] == detector
