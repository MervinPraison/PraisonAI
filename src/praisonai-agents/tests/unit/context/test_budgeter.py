"""Tests for context budgeter module."""


class TestContextBudgeter:
    """Tests for ContextBudgeter class."""
    
    def test_default_initialization(self):
        """Test default budgeter initialization."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter()
        assert budgeter.model == "gpt-6-luna"
        assert budgeter.model_limit > 0
        assert budgeter.output_reserve > 0
        assert budgeter.usable == budgeter.model_limit - budgeter.output_reserve
    
    def test_model_limit_lookup(self):
        """Test model limit lookup."""
        from praisonaiagents.context.budgeter import get_model_limit
        
        assert get_model_limit("gpt-4o") == 128000
        assert get_model_limit("gpt-4") == 8192
        assert get_model_limit("claude-3-5-sonnet") == 200000
        assert get_model_limit("gemini-1.5-pro") == 2097152
    
    def test_model_limit_partial_match(self):
        """Test partial model name matching."""
        from praisonaiagents.context.budgeter import get_model_limit
        
        # Should match gpt-4o
        assert get_model_limit("gpt-4o-2024-05-13") == 128000
    
    def test_model_limit_unknown(self):
        """Test unknown model uses default."""
        from praisonaiagents.context.budgeter import get_model_limit
        
        limit = get_model_limit("unknown-model-xyz")
        assert limit == 128000  # Default
    
    def test_output_reserve_lookup(self):
        """Test output reserve lookup."""
        from praisonaiagents.context.budgeter import get_output_reserve
        
        assert get_output_reserve("gpt-4o") == 16384
        assert get_output_reserve("claude-3-opus") == 8192
    
    def test_allocate_returns_budget(self):
        """Test allocate returns BudgetAllocation."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        from praisonaiagents.context.models import BudgetAllocation
        
        budgeter = ContextBudgeter(model="gpt-4o")
        allocation = budgeter.allocate()
        
        assert isinstance(allocation, BudgetAllocation)
        assert allocation.model_limit == budgeter.model_limit
        assert allocation.output_reserve == budgeter.output_reserve
    
    def test_allocate_segment_budgets(self):
        """Test segment budgets in allocation."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter(
            system_prompt_budget=3000,
            rules_budget=1000,
        )
        allocation = budgeter.allocate()
        
        assert allocation.system_prompt == 3000
        assert allocation.rules == 1000
    
    def test_history_budget_dynamic(self):
        """Test history budget is computed dynamically."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter(model="gpt-4o")
        allocation = budgeter.allocate()
        
        # History budget should be remainder after fixed segments
        assert allocation.history_budget > 0
        assert allocation.history_budget < allocation.usable
    
    def test_history_ratio_override(self):
        """Test history_ratio overrides dynamic calculation."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter(
            model="gpt-4o",
            history_ratio=0.5,
        )
        allocation = budgeter.allocate()
        
        expected = int(budgeter.usable * 0.5)
        assert allocation.history == expected
    
    def test_check_overflow_under_threshold(self):
        """Test overflow check when under threshold."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter(model="gpt-4o")
        
        # 50% of usable should not trigger at 80% threshold
        current = int(budgeter.usable * 0.5)
        assert not budgeter.check_overflow(current, threshold=0.8)
    
    def test_check_overflow_over_threshold(self):
        """Test overflow check when over threshold."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter(model="gpt-4o")
        
        # 90% of usable should trigger at 80% threshold
        current = int(budgeter.usable * 0.9)
        assert budgeter.check_overflow(current, threshold=0.8)
    
    def test_get_remaining(self):
        """Test remaining tokens calculation."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter(model="gpt-4o")
        
        current = 50000
        remaining = budgeter.get_remaining(current)
        assert remaining == budgeter.usable - current
    
    def test_get_utilization(self):
        """Test utilization calculation."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter(model="gpt-4o")
        
        current = budgeter.usable // 2
        util = budgeter.get_utilization(current)
        assert 0.49 <= util <= 0.51
    
    def test_to_dict(self):
        """Test dictionary conversion."""
        from praisonaiagents.context.budgeter import ContextBudgeter
        
        budgeter = ContextBudgeter(model="gpt-4o")
        data = budgeter.to_dict()
        
        assert "model" in data
        assert "model_limit" in data
        assert "usable" in data
        assert "allocation" in data


class TestModelInfoResolution:
    """Tests for data-driven model-info resolution (litellm first)."""

    def test_litellm_lookup_preferred(self, monkeypatch):
        """Known model window comes from litellm model_cost, not the static table."""
        import praisonaiagents.context.budgeter as budgeter

        fake_cost = {
            "some-1m-model": {"max_input_tokens": 1000000, "max_output_tokens": 32768},
        }
        monkeypatch.setitem(
            __import__("sys").modules, "litellm", type("m", (), {"model_cost": fake_cost})
        )

        assert budgeter.get_model_limit("some-1m-model") == 1000000
        assert budgeter.get_output_reserve("some-1m-model") == 32768

    def test_litellm_provider_prefix(self, monkeypatch):
        """Provider-prefixed model ids resolve via base model name."""
        import praisonaiagents.context.budgeter as budgeter

        fake_cost = {"tiny-32k": {"max_input_tokens": 32768}}
        monkeypatch.setitem(
            __import__("sys").modules, "litellm", type("m", (), {"model_cost": fake_cost})
        )

        assert budgeter.get_model_limit("someprovider/tiny-32k") == 32768

    def test_output_reserve_leaves_room_when_it_fills_window(self, monkeypatch):
        """A reserve as large as the window is capped so usable stays positive."""
        import praisonaiagents.context.budgeter as budgeter
        from praisonaiagents.context.policy import CompactionRoute, get_default_policy

        fake_cost = {
            "local-8k": {"max_input_tokens": 8192, "max_output_tokens": 8192},
            "big-out": {"max_input_tokens": 200000, "max_output_tokens": 128000},
            # No output limit listed, so the 8000 default applies.
            "unlisted-8k": {"max_input_tokens": 8192},
        }
        monkeypatch.setitem(
            __import__("sys").modules, "litellm", type("m", (), {"model_cost": fake_cost})
        )

        assert budgeter.get_output_reserve("local-8k") == 2048
        assert budgeter.ContextBudgeter(model="local-8k").usable == 6144
        # A reserve just below the window is treated the same way.
        assert budgeter.get_output_reserve("unlisted-8k") == 2048
        # A reserve below the window is left alone.
        assert budgeter.get_output_reserve("big-out") == 128000

        result = get_default_policy().compute_context_budget(
            messages=[{"role": "user", "content": "hi"}], model="local-8k"
        )
        assert result.route == CompactionRoute.FITS
        result = get_default_policy().compute_context_budget(
            messages=[{"role": "user", "content": "hi"}], model="unlisted-8k"
        )
        assert result.route == CompactionRoute.FITS

    def test_output_reserve_uses_the_budgeters_effective_window(self, monkeypatch):
        import sys
        from types import SimpleNamespace

        from praisonaiagents.context.budgeter import ContextBudgeter

        model_cost = {"local-8k": {"max_input_tokens": 8192, "max_output_tokens": 8192}}
        monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(model_cost=model_cost))

        larger = ContextBudgeter(model="local-8k", model_limit=16384)
        assert larger.output_reserve == 8192
        assert larger.usable == 8192

        smaller = ContextBudgeter(model="local-8k", model_limit=1024)
        assert smaller.output_reserve == 256
        assert smaller.usable == 768

        explicit = ContextBudgeter(model="local-8k", model_limit=8192, output_reserve=7000)
        assert explicit.output_reserve == 7000

    def test_falls_back_to_static_when_litellm_absent(self, monkeypatch):
        """When litellm is unavailable, the static table is used."""
        import praisonaiagents.context.budgeter as budgeter

        monkeypatch.setattr(budgeter, "_litellm_model_info", lambda model: None)

        assert budgeter.get_model_limit("gpt-4o") == 128000
        assert budgeter.get_model_limit("unknown-model-xyz") == 128000
        assert budgeter.get_output_reserve("gpt-4o") == 16384


class TestBudgetAllocation:
    """Tests for BudgetAllocation dataclass."""
    
    def test_usable_property(self):
        """Test usable property calculation."""
        from praisonaiagents.context.models import BudgetAllocation
        
        allocation = BudgetAllocation(
            model_limit=128000,
            output_reserve=8000,
        )
        assert allocation.usable == 120000
    
    def test_fixed_total(self):
        """Test fixed total calculation."""
        from praisonaiagents.context.models import BudgetAllocation
        
        allocation = BudgetAllocation(
            system_prompt=2000,
            rules=500,
            skills=500,
            memory=1000,
            tools_schema=2000,
            tool_outputs=20000,
            buffer=1000,
        )
        
        expected = 2000 + 500 + 500 + 1000 + 2000 + 20000 + 1000
        assert allocation.fixed_total == expected
    
    def test_history_budget_computed(self):
        """Test history budget is computed from remainder."""
        from praisonaiagents.context.models import BudgetAllocation
        
        allocation = BudgetAllocation(
            model_limit=128000,
            output_reserve=8000,
            history=-1,  # Dynamic
        )
        
        expected = allocation.usable - allocation.fixed_total
        assert allocation.history_budget == expected
    
    def test_to_dict(self):
        """Test dictionary conversion."""
        from praisonaiagents.context.models import BudgetAllocation
        
        allocation = BudgetAllocation()
        data = allocation.to_dict()
        
        assert "model_limit" in data
        assert "usable" in data
        assert "history_budget" in data
