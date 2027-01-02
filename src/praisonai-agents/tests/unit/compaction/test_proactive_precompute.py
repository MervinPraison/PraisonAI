"""Unit tests for proactive, cache-aware background compaction precomputation (Issue #9104).

Covers:
- CompactionConfig lead-margin / cache-margin defaults and validation
- Off-critical-path background precomputation (sync thread & async task paths)
- Zero-stall swap on exact boundary match AND on multi-turn prefix growth
- Stale / diverged prefix discard and synchronous fallback
- Non-blocking fallback when background precompute is still in flight
- Single in-flight cap and consecutive failure cap (anti-thrashing)
- Cooperative cancellation via InterruptController and cancel_precompute()
- Prompt-cache lifetime awareness (deferring prefix rewrites while cache is fresh,
  proactive swap at cache expiry, and LLM._collect_token_metrics integration)
- Run-loop integration in LLM._manage_context_in_loop and Agent._apply_context_compaction
  preserving BEFORE_COMPACTION / AFTER_COMPACTION hooks
"""

import asyncio
import contextvars
import copy
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.compaction.compactor import ContextCompactor
from praisonaiagents.compaction.config import CompactionConfig
from praisonaiagents.compaction.strategy import CompactionStrategy


def _make_messages(n_turns: int, body_repeat: int = 25):
    """Build a conversation with deterministic, compressible turns."""
    messages = [{"role": "system", "content": "You are a coding assistant."}]
    for i in range(n_turns):
        messages.append({
            "role": "user",
            "content": f"Turn {i}: update module_{i}.py " + ("context " * body_repeat),
        })
        messages.append({
            "role": "assistant",
            "content": f"Updated module_{i}.py " + ("details " * body_repeat),
        })
    return messages


def _make_llm():
    """Construct an LLM instance without invoking heavy __init__."""
    from praisonaiagents.llm.llm import LLM

    llm = LLM.__new__(LLM)
    llm.model = "gpt-4o"
    llm._in_loop_compaction = True
    llm._clear_threshold_pct = 0.5
    llm._compact_threshold_pct = 0.8
    llm._loop_compactor = None
    llm._loop_compactor_model = None
    llm._loop_managed_tokens = {}
    llm._last_prompt_cache_at = None
    return llm


# =============================================================================
# Config defaults & validation
# =============================================================================


class TestProactiveConfig:
    def test_defaults_are_backward_compatible_and_enabled(self):
        cfg = CompactionConfig()
        assert cfg.proactive_precompute is True
        assert cfg.precompute_lead_pct == pytest.approx(0.10)
        assert cfg.prompt_cache_ttl_seconds == pytest.approx(300.0)
        assert cfg.cache_margin_seconds == pytest.approx(60.0)
        assert cfg.max_precompute_failures == 2

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"precompute_lead_pct": -0.1},
            {"precompute_lead_pct": 1.0},
            {"precompute_lead_pct": 1.5},
            {"prompt_cache_ttl_seconds": -1.0},
            {"cache_margin_seconds": -5.0},
            {"max_precompute_failures": -1},
        ],
    )
    def test_invalid_proactive_config_raises(self, kwargs):
        with pytest.raises(ValueError):
            CompactionConfig(**kwargs)


# =============================================================================
# Background precompute & zero-stall swap
# =============================================================================


class TestBackgroundPrecompute:
    @pytest.mark.asyncio
    async def test_async_precompute_runs_off_critical_path_and_swaps_with_zero_stall(self):
        """Approaching ceiling precomputes in background; crossing ceiling swaps with no extra LLM call."""
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def slow_summarizer(prompt: str) -> str:
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return "Precomputed summary of older turns."

        messages_lead = _make_messages(6, body_repeat=20)
        probe = ContextCompactor()
        lead_tokens = probe.count_total_tokens(messages_lead)
        # Set ceiling slightly above lead_tokens so messages_lead sits in the 10% lead zone
        max_tokens = int(lead_tokens / 0.94)

        cfg = CompactionConfig(
            max_tokens=max_tokens,
            target_tokens=int(max_tokens * 0.6),
            preserve_recent=2,
            precompute_lead_pct=0.10,
        )
        compactor = ContextCompactor(
            config=cfg,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )

        # Below ceiling, inside lead zone: precompute launches immediately without blocking
        assert not compactor.needs_compaction(messages_lead)
        assert compactor.should_precompute(messages_lead)
        scheduled = compactor.precompute(messages_lead)
        assert scheduled is True
        # Returned before the blocked summarizer was released
        assert not release.is_set()
        assert not compactor.has_ready_precomputed(messages_lead)

        await asyncio.wait_for(started.wait(), timeout=2.0)
        # Second precompute while first is in flight is capped (no duplicate call)
        assert compactor.precompute(messages_lead) is False
        assert calls == 1

        release.set()
        assert await compactor.wait_for_precompute_async(timeout=2.0)
        assert compactor.has_ready_precomputed(messages_lead)

        # Next turn appends new messages crossing the ceiling -> prefix match swaps with zero stall!
        messages_over = list(messages_lead) + [
            {"role": "user", "content": "Next turn crossing ceiling " + ("extra " * 30)},
            {"role": "assistant", "content": "Working on it."},
        ]
        assert compactor.count_total_tokens(messages_over) > max_tokens

        compacted, result = await compactor.compact_async(messages_over)
        assert calls == 1  # Zero additional summarisation call!
        assert result.used_precomputed is True
        assert "Precomputed summary of older turns." in result.summary
        # Newly appended turns are preserved verbatim
        assert compacted[-1] == messages_over[-1]
        assert compacted[-2] == messages_over[-2]

    def test_sync_precompute_runs_in_background_thread_and_swaps(self):
        """Synchronous callers get thread-based precomputation and zero-stall swap."""
        calls = 0

        async def summarizer(prompt: str) -> str:
            nonlocal calls
            calls += 1
            return "Sync-path precomputed summary."

        messages = _make_messages(6, body_repeat=20)
        probe = ContextCompactor()
        max_tokens = int(probe.count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens,
                target_tokens=int(max_tokens * 0.6),
                preserve_recent=2,
                precompute_lead_pct=0.10,
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarizer,
        )

        assert compactor.precompute(messages) is True
        assert compactor.wait_for_precompute(timeout=3.0)
        assert calls == 1

        messages_over = list(messages) + [
            {"role": "user", "content": "Cross ceiling " + ("word " * 35)},
        ]
        compacted, result = compactor.compact(messages_over)
        assert calls == 1
        assert result.used_precomputed is True
        assert "Sync-path precomputed summary." in result.summary
        assert compacted[-1] == messages_over[-1]

    def test_below_lead_threshold_does_not_precompute(self):
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=10000, precompute_lead_pct=0.10),
            strategy=CompactionStrategy.SUMMARIZE,
        )
        small = _make_messages(2, body_repeat=2)
        assert not compactor.should_precompute(small)
        assert compactor.precompute(small) is False

    @pytest.mark.asyncio
    async def test_in_flight_precompute_not_ready_falls_back_synchronously(self):
        """If ceiling is reached before background summary finishes, fall back without blocking on it."""
        bg_started = asyncio.Event()
        bg_hang = asyncio.Event()
        call_num = 0

        async def summarizer(prompt: str) -> str:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                bg_started.set()
                await bg_hang.wait()
                return "never-finishes"
            return "Synchronous fallback summary."

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarizer,
        )

        assert compactor.precompute(messages) is True
        await asyncio.wait_for(bg_started.wait(), timeout=2.0)

        # Ceiling crossed while call #1 is still blocked -> falls back immediately to call #2
        messages_over = list(messages) + [
            {"role": "user", "content": "Overflow turn " + ("tok " * 40)},
        ]
        compacted, result = await asyncio.wait_for(
            compactor.compact_async(messages_over), timeout=2.0
        )
        assert result.used_precomputed is False
        assert "Synchronous fallback summary." in result.summary
        assert call_num == 2

    @pytest.mark.asyncio
    async def test_diverged_prefix_discards_stale_precomputed_and_falls_back(self):
        """If the older prefix mutated after precompute, stale summary is discarded."""
        calls = 0

        async def summarizer(prompt: str) -> str:
            nonlocal calls
            calls += 1
            return f"Summary #{calls}"

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarizer,
        )

        assert compactor.precompute(messages) is True
        assert await compactor.wait_for_precompute_async(timeout=2.0)
        assert calls == 1

        # Mutate an older message (keeping size >= original so diverged still crosses ceiling)
        diverged = [dict(m) for m in messages] + [
            {"role": "user", "content": "Overflow " + ("word " * 40)},
        ]
        diverged[1]["content"] = "COMPLETELY DIFFERENT FIRST TURN " + ("changed " * 25)
        assert compactor.count_total_tokens(diverged) > max_tokens

        _, result = await compactor.compact_async(diverged)
        assert calls == 2
        assert result.used_precomputed is False
        assert "Summary #2" in result.summary


# =============================================================================
# Failure capping & cancellation
# =============================================================================


class TestFailureCapAndCancellation:
    @pytest.mark.asyncio
    async def test_failed_precomputes_are_capped_and_do_not_cache_degraded_summary(self):
        attempts = 0

        async def failing_summarizer(prompt: str) -> str:
            nonlocal attempts
            attempts += 1
            raise RuntimeError("transient LLM outage")

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens,
                preserve_recent=2,
                max_precompute_failures=2,
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=failing_summarizer,
        )

        for expected in (1, 2):
            assert compactor.precompute(messages) is True
            assert await compactor.wait_for_precompute_async(timeout=2.0)
            assert attempts == expected
            assert not compactor.has_ready_precomputed(messages)

        # Third attempt is suppressed by max_precompute_failures=2
        assert compactor.should_precompute(messages) is False
        assert compactor.precompute(messages) is False
        assert attempts == 2

    @pytest.mark.asyncio
    async def test_interrupt_controller_cancels_in_flight_precompute_cleanly(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow_summarizer(prompt: str) -> str:
            started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return "should not complete"

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )
        controller = InterruptController()

        assert compactor.precompute(messages, cancel_token=controller) is True
        await asyncio.wait_for(started.wait(), timeout=2.0)

        controller.request("user_stop")
        await asyncio.wait_for(cancelled.wait(), timeout=2.0)
        await compactor.wait_for_precompute_async(timeout=2.0)

        # Cancellation drops the result cleanly without penalizing the failure counter
        assert not compactor.has_ready_precomputed(messages)
        assert compactor._precompute_failures == 0

    def test_already_cancelled_token_skips_precompute(self):
        controller = InterruptController()
        controller.request("already_stopped")
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=50, preserve_recent=1),
            strategy=CompactionStrategy.SUMMARIZE,
        )
        assert compactor.precompute(_make_messages(6), cancel_token=controller) is False


# =============================================================================
# Prompt-cache awareness
# =============================================================================


class TestCacheAwareCompaction:
    def test_fresh_cache_defers_compaction_until_hard_ceiling_or_expiry(self):
        messages = _make_messages(6, body_repeat=20)
        tokens = ContextCompactor().count_total_tokens(messages)
        cfg = CompactionConfig(
            max_tokens=tokens - 20,  # soft ceiling crossed
            target_tokens=tokens // 2,
            preserve_recent=2,
            prompt_cache_ttl_seconds=300.0,
            cache_margin_seconds=60.0,
        )
        compactor = ContextCompactor(config=cfg, strategy=CompactionStrategy.SUMMARIZE)
        hard_ceiling = tokens + 200

        # Active fresh cache (250s left > 60s margin) + headroom below hard_ceiling -> defer!
        compactor.note_cache_activity(now=1000.0)
        assert compactor.is_prompt_cache_fresh(now=1050.0) is True
        assert compactor.needs_compaction(messages, hard_ceiling=hard_ceiling, now=1050.0) is False

        # Cache nears expiry (40s left <= 60s margin) -> compact now!
        assert compactor.is_prompt_cache_fresh(now=1260.0) is False
        assert compactor.needs_compaction(messages, hard_ceiling=hard_ceiling, now=1260.0) is True

        # Even with fresh cache, hitting hard_ceiling forces compaction
        assert compactor.needs_compaction(messages, hard_ceiling=tokens, now=1050.0) is True

    def test_expiring_cache_triggers_proactive_zero_stall_swap_in_lead_zone(self):
        messages = _make_messages(6, body_repeat=20)
        tokens = ContextCompactor().count_total_tokens(messages)
        max_tokens = int(tokens / 0.94)  # inside 10% lead zone, below ceiling
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens,
                target_tokens=int(max_tokens * 0.6),
                preserve_recent=2,
                precompute_lead_pct=0.10,
                prompt_cache_ttl_seconds=300.0,
                cache_margin_seconds=60.0,
            ),
            strategy=CompactionStrategy.SUMMARIZE,
        )
        assert compactor.precompute(messages) is True
        assert compactor.wait_for_precompute(timeout=2.0)

        compactor.note_cache_activity(now=1000.0)
        # Fresh cache (200s remaining): do not compact early
        assert compactor.needs_compaction(messages, now=1100.0) is False
        # Expiring cache (30s remaining <= 60s margin) with ready summary: compact proactively!
        assert compactor.needs_compaction(messages, now=1270.0) is True

        compacted, result = compactor.compact(messages, proactive=True)
        assert result.used_precomputed is True
        assert result.was_compacted is True
        assert len(compacted) < len(messages)
        # Rewriting prefix clears stale cache activity
        assert compactor.remaining_cache_lifetime() is None


# =============================================================================
# Run-loop & hook integration
# =============================================================================


class TestRunLoopIntegration:
    def test_in_loop_defers_prefix_rewrite_while_cache_fresh_and_precomputes(self, monkeypatch):
        """LLM._manage_context_in_loop precomputes in lead zone without busting a fresh cache."""
        llm = _make_llm()
        llm.model = "gpt-4"
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        # Simulate a fresh prompt cache from the previous provider response
        llm._last_prompt_cache_at = time.monotonic()

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}]
        i = 0
        # Build dialogue messages into [1620, 1760]: above soft compact_at (1600)
        # and lead_at (1440), but still below hard_compact_at (1800).
        while probe.count_total_tokens(messages) < 1620:
            messages.append({
                "role": "user",
                "content": f"Step {i}: analyze module_{i}.py " + ("context " * 22),
            })
            messages.append({
                "role": "assistant",
                "content": f"Completed module_{i}.py " + ("details " * 22),
            })
            i += 1
        assert 1600 <= probe.count_total_tokens(messages) < 1800

        snapshot = [dict(m) for m in messages]
        out = llm._manage_context_in_loop(messages)

        # Fresh prompt cache was NOT invalidated
        assert out == snapshot
        # Background precompute was launched and completes cleanly
        compactor = llm._loop_compactor
        assert compactor is not None
        assert compactor.wait_for_precompute(timeout=2.0)
        assert compactor.has_ready_precomputed(messages)

        # Now expire the cache -> next pre-request check swaps in the precomputed summary!
        compactor.note_cache_activity(now=time.monotonic() - 280.0)
        compacted = llm._manage_context_in_loop(messages)
        assert len(compacted) < len(messages)
        assert any(
            m.get("role") == "system" and "[Previous conversation summary]" in str(m.get("content", ""))
            for m in compacted
        )

    def test_in_loop_defers_tier1_clear_while_prompt_cache_is_fresh(self, monkeypatch):
        """Below compact_at, a fresh prompt cache suppresses Tier 1 tool-result clearing."""
        llm = _make_llm()
        llm.model = "gpt-4"
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)
        llm._last_prompt_cache_at = time.monotonic()

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}]
        i = 0
        # Build tool messages into [1050, 1400]: above clear_at (1000) but below compact_at (1600)
        while probe.count_total_tokens(messages) < 1050:
            messages.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{i}", "function": {"name": "f", "arguments": "{}"}}],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": f"c{i}",
                "content": f"tool output {i} " + ("payload " * 20),
            })
            i += 1
        assert 1000 <= probe.count_total_tokens(messages) < 1600

        snapshot = [dict(m) for m in messages]
        assert llm._manage_context_in_loop(messages) == snapshot

        # Once the cache nears expiry, Tier 1 clearing runs normally
        llm._loop_compactor.note_cache_activity(now=time.monotonic() - 280.0)
        cleared = llm._manage_context_in_loop(messages)
        assert cleared != snapshot

    def test_collect_token_metrics_records_prompt_cache_activity(self):
        llm = _make_llm()
        llm.last_token_metrics = None
        llm.session_token_metrics = None
        llm._current_agent_name_var = SimpleNamespace(get=lambda: "agent")
        llm._current_agent_id_var = SimpleNamespace(get=lambda: "id")
        llm._loop_compactor = ContextCompactor()

        response = {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 800},
            }
        }
        metrics = llm._collect_token_metrics(response, "openai/gpt-4o")
        assert metrics is not None
        assert metrics.cached_tokens == 800
        assert llm._last_prompt_cache_at is not None
        assert llm._loop_compactor.is_prompt_cache_fresh() is True

    @pytest.mark.asyncio
    async def test_agent_apply_context_compaction_async_precomputes_and_preserves_hooks(self):
        """Agent turn loop precomputes in lead zone, fires hooks only at swap, zero extra LLM call."""
        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.hooks import HookEvent

        calls = 0

        async def fake_llm_summarize(prompt: str) -> str:
            nonlocal calls
            calls += 1
            return "Agent precomputed summary."

        events = []

        class FakeHookRunner:
            async def execute(self, event, payload):
                events.append((event, payload))

        messages_lead = _make_messages(6, body_repeat=20)
        lead_tokens = ContextCompactor().count_total_tokens(messages_lead)
        max_tok = int(lead_tokens / 0.94)

        owner = SimpleNamespace(
            name="coder",
            llm="gpt-4o",
            chat_history=[],
            execution=SimpleNamespace(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
            ),
            interrupt_controller=InterruptController(),
            _hook_runner=FakeHookRunner(),
            _strict_hooks=True,
            _resolve_compaction_max_tokens=lambda cfg: max_tok,
            _create_llm_summarize_function=lambda **kw: fake_llm_summarize,
            _compaction_hook_payload=lambda msgs: SimpleNamespace(messages=msgs),
            _after_compaction_hook_payload=lambda res: res,
            _arun_pre_compaction_memory_flush=AsyncMock(return_value=None),
        )
        # Bind the ChatMixin helpers onto our lightweight owner
        owner._get_or_create_compactor = ChatMixin._get_or_create_compactor.__get__(owner)
        owner._active_compaction_cancel_token = (
            ChatMixin._active_compaction_cancel_token.__get__(owner)
        )

        # Turn 1 (lead zone): schedules background precompute, does NOT compact or fire hooks
        did_compact = await ChatMixin._apply_context_compaction_async(
            owner, messages_lead, HookEvent
        )
        assert did_compact is False
        assert events == []
        assert await owner._explicit_compactor.wait_for_precompute_async(timeout=2.0)
        assert calls == 1

        # Turn 2 (crosses ceiling): fires BEFORE/AFTER hooks, swaps precomputed with 0 extra LLM calls
        messages_over = list(messages_lead) + [
            {"role": "user", "content": "Cross ceiling now " + ("detail " * 35)},
            {"role": "assistant", "content": "Working on it."},
        ]
        did_compact = await ChatMixin._apply_context_compaction_async(
            owner, messages_over, HookEvent
        )
        assert did_compact is True
        assert calls == 1  # Zero stall: precomputed summary reused!
        assert [ev for ev, _ in events] == [
            HookEvent.BEFORE_COMPACTION,
            HookEvent.AFTER_COMPACTION,
        ]
        after_payload = events[1][1]
        assert after_payload.used_precomputed is True
        assert "Agent precomputed summary." in after_payload.summary


# =============================================================================
# Review & CI regression coverage (deepcopy, fork, clear_history, scoping, etc.)
# =============================================================================


class TestReviewAndCIRegressions:
    def test_deepcopy_compactor_and_llm_after_in_loop_management(self, monkeypatch):
        """Copying a compactor or an LLM that has initialized _loop_compactor must not fail on Lock."""
        llm = _make_llm()
        llm.model = "gpt-4"
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)
        llm._manage_context_in_loop([{"role": "user", "content": "short"}])
        assert llm._loop_compactor is not None

        copied_compactor = copy.deepcopy(llm._loop_compactor)
        assert copied_compactor is not llm._loop_compactor
        assert copied_compactor._precompute_lock is not llm._loop_compactor._precompute_lock

        copied_llm = copy.deepcopy(llm)
        assert copied_llm._loop_compactor is None

    def test_agent_deepcopy_fork_and_clear_history_isolate_compactors(self):
        """Deepcopy, _fork_history, and clear_history must never share or leak cached compactors."""
        from praisonaiagents import Agent

        agent = Agent(name="worker", instructions="Be concise", llm="gpt-4", output="silent")
        compactor = agent._get_or_create_compactor(
            max_tokens=1000, strategy=CompactionStrategy.LLM_SUMMARIZE, slot="_explicit_compactor"
        )
        compactor._previous_summary = "private summary from conversation A"
        compactor._previous_summary_global_idx = 3

        # deepcopy must succeed and drop cached compactors
        cloned = copy.deepcopy(agent)
        assert getattr(cloned, "_explicit_compactor", None) is None
        assert getattr(agent, "_explicit_compactor", None) is compactor

        # _fork_history must not share cached compactors with branches
        fork = agent._fork_history()
        assert getattr(fork, "_explicit_compactor", None) is None
        assert getattr(agent, "_explicit_compactor", None) is compactor

        # clear_history must reset cached compactors so the next conversation starts clean
        agent.clear_history()
        assert getattr(agent, "_explicit_compactor", None) is None

    def test_sync_precompute_propagates_contextvars_to_worker_thread(self):
        """Background daemon thread inherits scheduling contextvars (e.g. turn model/cancel)."""
        marker: contextvars.ContextVar[str] = contextvars.ContextVar("turn_marker", default="base")
        seen = []

        async def summarizer(prompt: str) -> str:
            seen.append(marker.get())
            return "summary"

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarizer,
        )

        token = marker.set("override-model")
        try:
            assert compactor.precompute(messages) is True
        finally:
            marker.reset(token)

        assert compactor.wait_for_precompute(timeout=3.0)
        assert seen == ["override-model"]

    def test_zero_cache_margin_treats_positive_remaining_ttl_as_fresh(self):
        compactor = ContextCompactor(
            config=CompactionConfig(prompt_cache_ttl_seconds=300.0, cache_margin_seconds=0.0)
        )
        compactor.note_cache_activity(now=1000.0)
        assert compactor.is_prompt_cache_fresh(now=1299.0) is True
        assert compactor.is_prompt_cache_fresh(now=1300.0) is False

    def test_prefix_key_invalidates_when_extra_message_fields_change(self):
        messages = _make_messages(6, body_repeat=20)
        messages[2]["reasoning_content"] = "initial reasoning"
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2),
            strategy=CompactionStrategy.SUMMARIZE,
        )
        assert compactor.precompute(messages) is True
        assert compactor.wait_for_precompute(timeout=2.0)
        assert compactor.has_ready_precomputed(messages) is True

        mutated = [dict(m) for m in messages]
        mutated[2]["reasoning_content"] = "updated reasoning"
        assert compactor.has_ready_precomputed(mutated) is False

    def test_proactive_exact_boundary_swap_rejects_enlarging_summary(self):
        async def bloated_summarizer(prompt: str) -> str:
            return "bloated " * 500

        messages = _make_messages(4, body_repeat=10)
        tokens = ContextCompactor().count_total_tokens(messages)
        max_tokens = int(tokens / 0.94)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=bloated_summarizer,
        )
        assert compactor.precompute(messages) is True
        assert compactor.wait_for_precompute(timeout=3.0)
        assert compactor.has_ready_precomputed(messages, proactive=True) is False
        compacted, result = compactor.compact(messages, proactive=True)
        assert compacted == messages
        assert result.used_precomputed is False

    @pytest.mark.asyncio
    async def test_foreground_summary_success_releases_failure_cap(self):
        should_fail = True

        async def flaky_summarizer(prompt: str) -> str:
            if should_fail:
                raise RuntimeError("temporary outage")
            return "Recovered summary."

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens, preserve_recent=2, max_precompute_failures=2
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=flaky_summarizer,
        )
        for _ in range(2):
            assert compactor.precompute(messages) is True
            assert await compactor.wait_for_precompute_async(timeout=2.0)
        assert compactor.should_precompute(messages) is False

        # Foreground compaction recovers -> failure cap is released
        should_fail = False
        messages_over = list(messages) + [{"role": "user", "content": "Overflow " + ("word " * 40)}]
        _, result = await compactor.compact_async(messages_over)
        assert "Recovered summary." in result.summary
        assert compactor._precompute_failures == 0

    def test_preflight_prune_clears_cache_activity(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "run tool"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "verbose output " * 200},
            {"role": "user", "content": "continue"},
        ]
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=300, target_tokens=280, preserve_recent=1, max_tool_result_size=100
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
        )
        compactor.note_cache_activity(now=1000.0)
        _, result = compactor.compact(messages)
        assert result.tool_results_pruned > 0
        assert compactor.remaining_cache_lifetime(now=1001.0) is None

    def test_in_loop_cache_deferral_respects_max_tokens_output_cap(self, monkeypatch):
        """When max_tokens leaves no room above compact_at, fresh cache must not defer compaction."""
        llm = _make_llm()
        llm.model = "gpt-4"
        llm.max_tokens = 450  # 2000 - 450 = 1550 < compact_at (1600)
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)
        llm._last_prompt_cache_at = time.monotonic()

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}]
        i = 0
        while probe.count_total_tokens(messages) < 1620:
            messages.append({"role": "user", "content": f"Turn {i}: " + ("context " * 25)})
            messages.append({"role": "assistant", "content": f"Reply {i}: " + ("details " * 25)})
            i += 1

        compacted = llm._manage_context_in_loop(messages)
        assert len(compacted) < len(messages)

    def test_shared_llm_scopes_cache_activity_per_conversation(self, monkeypatch):
        """Cache activity recorded for conversation A must not defer clearing for conversation B."""
        llm = _make_llm()
        llm.model = "gpt-4"
        llm.last_token_metrics = None
        llm.session_token_metrics = None
        llm._current_agent_name_var = SimpleNamespace(get=lambda: "agent")
        llm._current_agent_id_var = SimpleNamespace(get=lambda: "id")
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))

        def make_tool_conv(tag: str):
            msgs = [{"role": "system", "content": f"sys-{tag}"}, {"role": "user", "content": f"task-{tag}"}]
            i = 0
            while probe.count_total_tokens(msgs) < 1050:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"{tag}{i}", "function": {"name": "f", "arguments": "{}"}}]})
                msgs.append({"role": "tool", "tool_call_id": f"{tag}{i}", "content": f"out {i} " + ("payload " * 20)})
                i += 1
            return msgs

        conv_a = make_tool_conv("A")
        conv_b = make_tool_conv("B")

        # Conversation A runs and records a provider prompt-cache hit
        llm._manage_context_in_loop(conv_a)
        llm._collect_token_metrics(
            {"usage": {"prompt_tokens": 1100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 900}}},
            "openai/gpt-4",
        )

        # Conversation B has NO cache activity of its own -> must still clear old tool results
        snapshot_b = [dict(m) for m in conv_b]
        cleared_b = llm._manage_context_in_loop(conv_b)
        assert cleared_b != snapshot_b

    @pytest.mark.asyncio
    async def test_wait_for_precompute_async_settles_cancelled_task_and_thread(self):
        """wait_for_precompute_async waits for cancelled task finally-cleanup and handles thread workers."""
        started = asyncio.Event()
        cleaned_up = False

        async def slow_summarizer(prompt: str) -> str:
            nonlocal cleaned_up
            started.set()
            try:
                await asyncio.sleep(30.0)
            finally:
                await asyncio.sleep(0.05)
                cleaned_up = True
            return "never"

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(max_tokens=max_tokens, preserve_recent=2),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )
        assert compactor.precompute(messages) is True
        await asyncio.wait_for(started.wait(), timeout=2.0)

        assert compactor.cancel_precompute() is True
        assert await compactor.wait_for_precompute_async(timeout=2.0) is True
        assert cleaned_up is True
