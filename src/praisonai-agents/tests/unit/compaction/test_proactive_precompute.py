"""Unit tests for proactive, cache-aware background compaction precomputation (Issue #9104).

Covers:
- Opt-in defaults on CompactionConfig, ExecutionConfig, Agent, and LLM
- Off-critical-path background precomputation on a dedicated daemon worker thread
- Survival across per-turn asyncio.run() event-loop boundaries
- Zero-stall swap on exact boundary match AND on multi-turn prefix growth
- Stale / diverged prefix discard, history swaps (BotSessionManager), and history replacement
- Non-blocking fallback when background precompute is still in flight
- Single in-flight cap and consecutive failure cap (anti-thrashing)
- Cooperative cancellation via InterruptController and cancel_precompute()
- Opt-in prompt-cache awareness in Compactor and LLM._manage_context_in_loop
  (including reserved output-token limit enforcement before early returns)
- Run-loop integration preserving BEFORE_COMPACTION / AFTER_COMPACTION hooks
"""

import asyncio
import contextvars
import copy
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.compaction.compactor import ContextCompactor
from praisonaiagents.compaction.config import CompactionConfig
from praisonaiagents.compaction.strategy import CompactionStrategy
from praisonaiagents.config.feature_configs import ExecutionConfig


def _make_messages(n_turns: int, body_repeat: int = 25, prefix: str = "Turn"):
    """Build a conversation with deterministic, compressible turns."""
    messages = [{"role": "system", "content": "You are a coding assistant."}]
    for i in range(n_turns):
        messages.append({
            "role": "user",
            "content": f"{prefix} {i}: update module_{i}.py " + ("context " * body_repeat),
        })
        messages.append({
            "role": "assistant",
            "content": f"Updated module_{i}.py " + ("details " * body_repeat),
        })
    return messages


def _make_llm(*, cache_aware: bool = False):
    """Construct an LLM instance without invoking heavy __init__."""
    from praisonaiagents.llm.llm import LLM

    llm = LLM.__new__(LLM)
    llm.model = "gpt-4"
    llm._in_loop_compaction = True
    llm._cache_aware_compaction = cache_aware
    llm._clear_threshold_pct = 0.5
    llm._compact_threshold_pct = 0.8
    llm._loop_compactor = None
    llm._loop_compactor_model = None
    llm._loop_managed_tokens = {}
    llm._loop_cache_activity = {}
    llm._active_loop_conv_key_var = contextvars.ContextVar(
        "test_llm_loop_conv_key", default=None
    )
    return llm


# =============================================================================
# Config defaults, opt-in switch & validation
# =============================================================================


class TestProactiveConfig:
    def test_defaults_are_opt_in_and_backward_compatible(self):
        cfg = CompactionConfig()
        assert cfg.proactive_precompute is False
        assert cfg.precompute_lead_pct == pytest.approx(0.10)
        assert cfg.prompt_cache_ttl_seconds == pytest.approx(300.0)
        assert cfg.cache_margin_seconds == pytest.approx(60.0)
        assert cfg.max_precompute_failures == 2

        exec_cfg = ExecutionConfig()
        assert exec_cfg.proactive_compaction is False

    def test_execution_config_proactive_compaction_roundtrip(self):
        custom = CompactionConfig(
            proactive_precompute=True,
            precompute_lead_pct=0.15,
            prompt_cache_ttl_seconds=240.0,
            cache_margin_seconds=45.0,
            max_precompute_failures=3,
        )
        cfg = ExecutionConfig(
            context_compaction=True,
            compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
            proactive_compaction=custom,
        )
        restored = ExecutionConfig.from_dict(cfg.to_dict())
        assert isinstance(restored.proactive_compaction, CompactionConfig)
        assert restored.proactive_compaction.precompute_lead_pct == pytest.approx(0.15)
        assert restored.proactive_compaction.prompt_cache_ttl_seconds == pytest.approx(240.0)
        assert restored.proactive_compaction.cache_margin_seconds == pytest.approx(45.0)
        assert restored.proactive_compaction.max_precompute_failures == 3

        bool_cfg = ExecutionConfig(proactive_compaction=True)
        assert ExecutionConfig.from_dict(bool_cfg.to_dict()).proactive_compaction is True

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

    def test_agent_proactive_compaction_opt_in_switch(self):
        from praisonaiagents import Agent

        default_agent = Agent(
            name="default-agent",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
        )
        assert default_agent.execution.proactive_compaction is False
        assert default_agent._proactive_compaction_config() is None
        c1 = default_agent._get_or_create_compactor(
            max_tokens=1000,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            slot="_explicit_compactor",
        )
        c2 = default_agent._get_or_create_compactor(
            max_tokens=1000,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            slot="_explicit_compactor",
        )
        # Default (opt-in off) returns a fresh compactor every time with precompute disabled
        assert c1 is not c2
        assert c1.config.proactive_precompute is False
        assert getattr(default_agent, "_explicit_compactor", None) is None

        opt_in_agent = Agent(
            name="proactive-agent",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=True,
            ),
        )
        assert opt_in_agent.execution.proactive_compaction is True
        assert opt_in_agent._proactive_compaction_config() is True
        p1 = opt_in_agent._get_or_create_compactor(
            max_tokens=1000,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            slot="_explicit_compactor",
        )
        p2 = opt_in_agent._get_or_create_compactor(
            max_tokens=1000,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            slot="_explicit_compactor",
        )
        assert p1 is p2
        assert p1.config.proactive_precompute is True
        assert p1.config.enable_iterative_summary is False

        # Passing a custom CompactionConfig also enables proactive compaction with its margins
        custom_agent = Agent(
            name="custom-proactive-agent",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=CompactionConfig(precompute_lead_pct=0.20),
            ),
        )
        pc = custom_agent._get_or_create_compactor(
            max_tokens=1000,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            slot="_explicit_compactor",
        )
        assert pc.config.proactive_precompute is True
        assert pc.config.precompute_lead_pct == pytest.approx(0.20)
        assert pc.config.enable_iterative_summary is False

        # Opt-in propagates cache_aware_compaction=True to lazy-built LLM instances
        opt_in_agent._llm_init_params = {"model": "gpt-4"}
        opt_in_agent._llm_instance = None
        assert opt_in_agent._ensure_llm_instance()._cache_aware_compaction is True

        default_agent._llm_init_params = {"model": "gpt-4"}
        default_agent._llm_instance = None
        assert default_agent._ensure_llm_instance()._cache_aware_compaction is False


# =============================================================================
# Background precompute, asyncio.run survival & zero-stall swap
# =============================================================================


class TestBackgroundPrecompute:
    @pytest.mark.asyncio
    async def test_async_precompute_runs_off_critical_path_and_swaps_with_zero_stall(self):
        """Approaching ceiling precomputes in background; crossing ceiling swaps with no extra LLM call."""
        started = threading.Event()
        release = threading.Event()
        calls = 0

        async def slow_summarizer(prompt: str) -> str:
            nonlocal calls
            calls += 1
            started.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            return "Precomputed summary of older turns."

        messages_lead = _make_messages(6, body_repeat=20)
        probe = ContextCompactor()
        lead_tokens = probe.count_total_tokens(messages_lead)
        max_tokens = int(lead_tokens / 0.94)

        cfg = CompactionConfig(
            max_tokens=max_tokens,
            target_tokens=int(max_tokens * 0.6),
            preserve_recent=2,
            proactive_precompute=True,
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
        assert not release.is_set()
        assert not compactor.has_ready_precomputed(messages_lead)

        assert await asyncio.to_thread(started.wait, 2.0)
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
        assert calls == 1
        assert result.used_precomputed is True
        assert "Precomputed summary of older turns." in result.summary
        assert compacted[-1] == messages_over[-1]
        assert compacted[-2] == messages_over[-2]

    def test_background_precompute_survives_separate_asyncio_run_turns(self):
        """With one asyncio.run() per turn, Turn 1's background summary is NOT cancelled on loop exit."""
        calls = 0
        cancelled = False

        async def slow_summarizer(prompt: str) -> str:
            nonlocal calls, cancelled
            calls += 1
            try:
                await asyncio.sleep(0.08)
            except asyncio.CancelledError:
                cancelled = True
                raise
            return "Survived across asyncio.run turns."

        messages_lead = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages_lead) / 0.94)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens,
                target_tokens=int(max_tokens * 0.6),
                preserve_recent=2,
                proactive_precompute=True,
                precompute_lead_pct=0.10,
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )

        async def turn_1():
            assert compactor.precompute(messages_lead) is True
            # Return immediately while summarizer is still sleeping -> asyncio.run closes this loop!

        asyncio.run(turn_1())

        # Turn 1's event loop is now closed; worker thread must finish cleanly without cancellation
        assert compactor.wait_for_precompute(timeout=3.0)
        assert cancelled is False
        assert calls == 1
        assert compactor.has_ready_precomputed(messages_lead)

        messages_over = list(messages_lead) + [
            {"role": "user", "content": "Turn 2 crossing ceiling " + ("extra " * 35)},
        ]

        async def turn_2():
            return await compactor.compact_async(messages_over)

        compacted, result = asyncio.run(turn_2())
        assert calls == 1  # Zero wasted or repeated LLM calls!
        assert result.used_precomputed is True
        assert "Survived across asyncio.run turns." in result.summary
        assert compacted[-1] == messages_over[-1]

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
                proactive_precompute=True,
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
            config=CompactionConfig(
                max_tokens=10000, proactive_precompute=True, precompute_lead_pct=0.10
            ),
            strategy=CompactionStrategy.SUMMARIZE,
        )
        small = _make_messages(2, body_repeat=2)
        assert not compactor.should_precompute(small)
        assert compactor.precompute(small) is False

    @pytest.mark.asyncio
    async def test_in_flight_precompute_not_ready_falls_back_synchronously(self):
        """If ceiling is reached before background summary finishes, fall back without blocking on it."""
        bg_started = threading.Event()
        bg_hang = threading.Event()
        call_num = 0

        async def summarizer(prompt: str) -> str:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                bg_started.set()
                while not bg_hang.is_set():
                    await asyncio.sleep(0.01)
                return "never-finishes"
            return "Synchronous fallback summary."

        messages = _make_messages(6, body_repeat=20)
        max_tokens = int(ContextCompactor().count_total_tokens(messages) / 0.95)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarizer,
        )

        assert compactor.precompute(messages) is True
        assert await asyncio.to_thread(bg_started.wait, 2.0)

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
        bg_hang.set()
        await compactor.wait_for_precompute_async(timeout=2.0)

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
            config=CompactionConfig(
                max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True
            ),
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
# History isolation across swaps & replacements (BotSessionManager regression)
# =============================================================================


class TestHistoryIsolation:
    @pytest.mark.asyncio
    async def test_cached_compactor_does_not_leak_summary_across_history_swaps_or_replacements(self):
        """Swapping chat_history between users (BotSessionManager) or replacing history never leaks summaries."""
        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.hooks import HookEvent

        seen_prompts = []

        async def fake_llm_summarize(prompt: str) -> str:
            seen_prompts.append(prompt)
            if "ALICE_SECRET_TOKEN" in prompt:
                return "Summary for Alice (contains ALICE_SECRET_TOKEN)."
            if "BOB_FIRST_MESSAGE" in prompt:
                return "Summary for Bob (includes BOB_FIRST_MESSAGE)."
            if "CHARLIE_FRESH_MESSAGE" in prompt:
                return "Summary for Charlie (includes CHARLIE_FRESH_MESSAGE)."
            return "Generic summary."

        class FakeHookRunner:
            async def execute(self, event, payload):
                return []

        alice_history = _make_messages(6, body_repeat=22, prefix="ALICE")
        alice_history[1]["content"] = "ALICE_SECRET_TOKEN initial request " + ("alpha " * 25)
        max_tok = int(ContextCompactor().count_total_tokens(alice_history) * 0.75)

        owner = SimpleNamespace(
            name="bot-agent",
            llm="gpt-4",
            chat_history=[],
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=True,
                max_context_tokens=max_tok,
            ),
            interrupt_controller=InterruptController(),
            _hook_runner=FakeHookRunner(),
            _strict_hooks=True,
            _resolve_compaction_max_tokens=lambda cfg: max_tok,
            _create_llm_summarize_function=lambda **kw: fake_llm_summarize,
            _compaction_hook_payload=lambda msgs: SimpleNamespace(messages=msgs),
            _after_compaction_hook_payload=lambda res: res,
            _arun_pre_compaction_memory_flush=AsyncMock(return_value=None),
            _replace_chat_history=lambda msgs: None,
        )
        owner._proactive_compaction_config = (
            ChatMixin._proactive_compaction_config.__get__(owner)
        )
        owner._get_or_create_compactor = (
            ChatMixin._get_or_create_compactor.__get__(owner)
        )
        owner._active_compaction_cancel_token = (
            ChatMixin._active_compaction_cancel_token.__get__(owner)
        )

        # 1. User Alice compacts on the shared cached compactor
        assert await ChatMixin._apply_context_compaction_async(
            owner, alice_history, HookEvent
        ) is True
        assert any("ALICE_SECRET_TOKEN" in str(m.get("content", "")) for m in alice_history)
        assert owner._explicit_compactor._previous_summary is None
        assert owner._explicit_compactor._previous_summary_global_idx == 0

        # 2. BotSessionManager swaps in User Bob's history directly (without clear_history)
        bob_history = _make_messages(6, body_repeat=22, prefix="BOB")
        bob_history[1]["content"] = "BOB_FIRST_MESSAGE unique request " + ("beta " * 25)
        assert await ChatMixin._apply_context_compaction_async(
            owner, bob_history, HookEvent
        ) is True

        # Bob must NOT receive Alice's summary, and Bob's own first message must NOT be dropped!
        bob_prompt = seen_prompts[-1]
        assert "ALICE_SECRET_TOKEN" not in bob_prompt
        assert "BOB_FIRST_MESSAGE" in bob_prompt
        assert all("ALICE_SECRET_TOKEN" not in str(m.get("content", "")) for m in bob_history)
        assert any("BOB_FIRST_MESSAGE" in str(m.get("content", "")) for m in bob_history)

        # 3. History deleted and replaced with Charlie's fresh history -> old summaries never return
        charlie_history = _make_messages(6, body_repeat=22, prefix="CHARLIE")
        charlie_history[1]["content"] = "CHARLIE_FRESH_MESSAGE new session " + ("gamma " * 25)
        assert await ChatMixin._apply_context_compaction_async(
            owner, charlie_history, HookEvent
        ) is True

        charlie_prompt = seen_prompts[-1]
        assert "ALICE_SECRET_TOKEN" not in charlie_prompt
        assert "BOB_FIRST_MESSAGE" not in charlie_prompt
        assert "CHARLIE_FRESH_MESSAGE" in charlie_prompt
        assert all("ALICE" not in str(m.get("content", "")) for m in charlie_history)
        assert all("BOB" not in str(m.get("content", "")) for m in charlie_history)
        assert any("CHARLIE_FRESH_MESSAGE" in str(m.get("content", "")) for m in charlie_history)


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
                proactive_precompute=True,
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
        started = threading.Event()
        cancelled = threading.Event()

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
            config=CompactionConfig(
                max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )
        controller = InterruptController()

        assert compactor.precompute(messages, cancel_token=controller) is True
        assert await asyncio.to_thread(started.wait, 2.0)

        controller.request("user_stop")
        assert await asyncio.to_thread(cancelled.wait, 2.0)
        await compactor.wait_for_precompute_async(timeout=2.0)

        # Cancellation drops the result cleanly without penalizing the failure counter
        assert not compactor.has_ready_precomputed(messages)
        assert compactor._precompute_failures == 0

    def test_already_cancelled_token_skips_precompute(self):
        controller = InterruptController()
        controller.request("already_stopped")
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=50, preserve_recent=1, proactive_precompute=True
            ),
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
            max_tokens=tokens - 20,
            target_tokens=tokens // 2,
            preserve_recent=2,
            proactive_precompute=True,
            prompt_cache_ttl_seconds=300.0,
            cache_margin_seconds=60.0,
        )
        compactor = ContextCompactor(config=cfg, strategy=CompactionStrategy.SUMMARIZE)
        hard_ceiling = tokens + 200

        compactor.note_cache_activity(now=1000.0)
        assert compactor.is_prompt_cache_fresh(now=1050.0) is True
        assert compactor.needs_compaction(messages, hard_ceiling=hard_ceiling, now=1050.0) is False

        assert compactor.is_prompt_cache_fresh(now=1260.0) is False
        assert compactor.needs_compaction(messages, hard_ceiling=hard_ceiling, now=1260.0) is True

        assert compactor.needs_compaction(messages, hard_ceiling=tokens, now=1050.0) is True

    def test_expiring_cache_triggers_proactive_zero_stall_swap_in_lead_zone(self):
        messages = _make_messages(6, body_repeat=20)
        tokens = ContextCompactor().count_total_tokens(messages)
        max_tokens = int(tokens / 0.94)
        compactor = ContextCompactor(
            config=CompactionConfig(
                max_tokens=max_tokens,
                target_tokens=int(max_tokens * 0.6),
                preserve_recent=2,
                proactive_precompute=True,
                precompute_lead_pct=0.10,
                prompt_cache_ttl_seconds=300.0,
                cache_margin_seconds=60.0,
            ),
            strategy=CompactionStrategy.SUMMARIZE,
        )
        assert compactor.precompute(messages) is True
        assert compactor.wait_for_precompute(timeout=2.0)

        compactor.note_cache_activity(now=1000.0)
        assert compactor.needs_compaction(messages, now=1100.0) is False
        assert compactor.needs_compaction(messages, now=1270.0) is True

        compacted, result = compactor.compact(messages, proactive=True)
        assert result.used_precomputed is True
        assert result.was_compacted is True
        assert len(compacted) < len(messages)
        assert compactor.remaining_cache_lifetime() is None


# =============================================================================
# Run-loop & hook integration
# =============================================================================


class TestRunLoopIntegration:
    def test_default_in_loop_keeps_existing_thresholds_even_with_cached_tokens(self, monkeypatch):
        """Without opt-in, a fresh prompt cache must NOT postpone Tier 1 tool-result clearing."""
        llm = _make_llm(cache_aware=False)
        llm.last_token_metrics = None
        llm.session_token_metrics = None
        llm._current_agent_name_var = SimpleNamespace(get=lambda: "agent")
        llm._current_agent_id_var = SimpleNamespace(get=lambda: "id")
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}]
        i = 0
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

        # Provider reports a prompt-cache hit
        llm._collect_token_metrics(
            {
                "usage": {
                    "prompt_tokens": 1100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 900},
                }
            },
            "openai/gpt-4",
        )
        assert llm._loop_cache_activity == {}

        # Default behavior clears tool results immediately at clear_at (50%) without deferral
        snapshot = [dict(m) for m in messages]
        cleared = llm._manage_context_in_loop(messages)
        assert cleared != snapshot

    def test_opt_in_in_loop_defers_tier1_clear_while_prompt_cache_is_fresh(self, monkeypatch):
        """With cache_aware_compaction=True, a fresh prompt cache defers Tier 1 clearing until expiry."""
        llm = _make_llm(cache_aware=True)
        llm.last_token_metrics = None
        llm.session_token_metrics = None
        llm._current_agent_name_var = SimpleNamespace(get=lambda: "agent")
        llm._current_agent_id_var = SimpleNamespace(get=lambda: "id")
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
        # First pass below clear_at binds conversation key so _collect_token_metrics tracks it
        assert llm._manage_context_in_loop(messages) == messages
        llm._collect_token_metrics(
            {
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 400},
                }
            },
            "openai/gpt-4",
        )

        i = 0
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
        conv_key = llm._loop_conversation_key(messages)
        llm._loop_cache_activity[(conv_key, llm.model)] = time.monotonic() - 280.0
        cleared = llm._manage_context_in_loop(messages)
        assert cleared != snapshot

    def test_opt_in_in_loop_enforces_reserved_output_limit_before_early_returns(self, monkeypatch):
        """CodeRabbit llm.py:4488 fix: apply reserved output limit before clear_at/hysteresis/cache returns."""
        # Case 1: budget=2000, compact_at=1600, max_tokens=450 -> reserved_limit=1550.
        # At tokens in [1555, 1595] (below compact_at, inside hysteresis band, AND fresh cache),
        # compaction MUST still run so input + max_tokens <= budget.
        llm = _make_llm(cache_aware=True)
        llm.max_tokens = 450
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}]
        i = 0
        while probe.count_total_tokens(messages) < 1555:
            messages.append({"role": "user", "content": f"Turn {i}: " + ("ctx " * 12)})
            messages.append({"role": "assistant", "content": f"Reply {i}: " + ("det " * 12)})
            i += 1
        tokens = probe.count_total_tokens(messages)
        assert 1550 <= tokens < 1600

        conv_key = llm._loop_conversation_key(messages)
        llm._loop_cache_activity[(conv_key, llm.model)] = time.monotonic()
        llm._loop_managed_tokens[conv_key] = tokens - 20  # would otherwise trigger hysteresis

        compacted = llm._manage_context_in_loop(messages)
        assert len(compacted) < len(messages)
        assert probe.count_total_tokens(compacted) < 1550

        # Case 2: budget=2000, clear_at=1000, max_tokens=1200 -> reserved_limit=800 (< clear_at!).
        # At tokens in [820, 950] (below clear_at=1000), reserved_limit must still trigger compaction.
        llm2 = _make_llm(cache_aware=True)
        llm2.max_tokens = 1200
        monkeypatch.setattr(llm2, "_resolve_context_window", lambda: 2000)

        msgs2 = [{"role": "system", "content": "sys"}]
        j = 0
        while probe.count_total_tokens(msgs2) < 820:
            msgs2.append({"role": "user", "content": f"Turn {j}: " + ("ctx " * 12)})
            msgs2.append({"role": "assistant", "content": f"Reply {j}: " + ("det " * 12)})
            j += 1
        assert 800 <= probe.count_total_tokens(msgs2) < 1000

        compacted2 = llm2._manage_context_in_loop(msgs2)
        assert len(compacted2) < len(msgs2)
        assert probe.count_total_tokens(compacted2) < 800

    def test_in_loop_compaction_rebinds_conversation_key_after_rewrite(self, monkeypatch):
        """After compaction rewrites messages[:2], _active_loop_conv_key_var points at the new key."""
        llm = _make_llm(cache_aware=True)
        llm.last_token_metrics = None
        llm.session_token_metrics = None
        llm._current_agent_name_var = SimpleNamespace(get=lambda: "agent")
        llm._current_agent_id_var = SimpleNamespace(get=lambda: "id")
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)

        probe = ContextCompactor(config=CompactionConfig(max_tokens=1600, model="gpt-4"))
        messages = [{"role": "system", "content": "sys"}]
        i = 0
        while probe.count_total_tokens(messages) < 1650:
            messages.append({"role": "user", "content": f"Turn {i}: " + ("ctx " * 25)})
            messages.append({"role": "assistant", "content": f"Reply {i}: " + ("det " * 25)})
            i += 1

        old_key = llm._loop_conversation_key(messages)
        compacted = llm._manage_context_in_loop(messages)
        new_key = llm._loop_conversation_key(compacted)
        assert new_key != old_key
        assert llm._active_loop_conv_key_var.get() == new_key

        llm._collect_token_metrics(
            {
                "usage": {
                    "prompt_tokens": 600,
                    "completion_tokens": 10,
                    "cache_read_input_tokens": 500,
                }
            },
            "anthropic/claude",
        )
        assert (new_key, llm.model) in llm._loop_cache_activity

    @pytest.mark.asyncio
    async def test_agent_apply_context_compaction_async_precomputes_and_preserves_hooks(self):
        """Agent turn loop precomputes in lead zone when opted in, fires hooks only at swap, 0 extra LLM calls."""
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
            llm="gpt-4",
            chat_history=[],
            execution=ExecutionConfig(
                context_compaction=True,
                compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
                proactive_compaction=True,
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
        owner._proactive_compaction_config = (
            ChatMixin._proactive_compaction_config.__get__(owner)
        )
        owner._get_or_create_compactor = (
            ChatMixin._get_or_create_compactor.__get__(owner)
        )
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
        assert calls == 1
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
        llm = _make_llm(cache_aware=True)
        monkeypatch.setattr(llm, "_resolve_context_window", lambda: 2000)
        llm._manage_context_in_loop([{"role": "user", "content": "short"}])
        assert llm._loop_compactor is not None

        copied_compactor = copy.deepcopy(llm._loop_compactor)
        assert copied_compactor is not llm._loop_compactor
        assert copied_compactor._precompute_lock is not llm._loop_compactor._precompute_lock

        copied_llm = copy.deepcopy(llm)
        assert copied_llm._loop_compactor is None
        assert copied_llm._loop_cache_activity == {}

    def test_agent_deepcopy_fork_and_clear_history_isolate_compactors(self):
        """Deepcopy, _fork_history, and clear_history must never share or leak cached compactors."""
        from praisonaiagents import Agent

        agent = Agent(
            name="worker",
            instructions="Be concise",
            llm="gpt-4",
            output="silent",
            execution=ExecutionConfig(proactive_compaction=True),
        )
        compactor = agent._get_or_create_compactor(
            max_tokens=1000,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            slot="_explicit_compactor",
        )
        assert compactor.config.enable_iterative_summary is False

        cloned = copy.deepcopy(agent)
        assert getattr(cloned, "_explicit_compactor", None) is None
        assert getattr(agent, "_explicit_compactor", None) is compactor

        fork = agent._fork_history()
        assert getattr(fork, "_explicit_compactor", None) is None
        assert getattr(agent, "_explicit_compactor", None) is compactor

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
            config=CompactionConfig(
                max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True
            ),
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
            config=CompactionConfig(
                max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True
            ),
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
            config=CompactionConfig(
                max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True
            ),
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
                max_tokens=max_tokens,
                preserve_recent=2,
                proactive_precompute=True,
                max_precompute_failures=2,
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=flaky_summarizer,
        )
        for _ in range(2):
            assert compactor.precompute(messages) is True
            assert await compactor.wait_for_precompute_async(timeout=2.0)
        assert compactor.should_precompute(messages) is False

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

    def test_shared_llm_scopes_cache_activity_per_conversation(self, monkeypatch):
        """Cache activity recorded for conversation A must not defer clearing for conversation B."""
        llm = _make_llm(cache_aware=True)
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
    async def test_wait_for_precompute_async_settles_cancelled_worker(self):
        """wait_for_precompute_async waits for cancelled worker thread finally-cleanup to complete."""
        started = threading.Event()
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
            config=CompactionConfig(
                max_tokens=max_tokens, preserve_recent=2, proactive_precompute=True
            ),
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=slow_summarizer,
        )
        assert compactor.precompute(messages) is True
        assert await asyncio.to_thread(started.wait, 2.0)

        assert compactor.cancel_precompute() is True
        assert await compactor.wait_for_precompute_async(timeout=2.0) is True
        assert cleaned_up is True
