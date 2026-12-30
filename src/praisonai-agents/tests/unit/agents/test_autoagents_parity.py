"""
TDD Tests for AutoAgents SDK Parity.

Tests that AutoAgents correctly maps legacy params to consolidated params
and passes them through to Agent instances.
"""
import pytest


class TestAutoAgentsLegacyParamMapping:
    """Test that AutoAgents maps legacy params to consolidated params."""
    
    def test_autoagents_accepts_legacy_verbose_param(self):
        """AutoAgents should accept verbose param (legacy)."""
        from praisonaiagents.agents.autoagents import AutoAgents
        import inspect
        sig = inspect.signature(AutoAgents.__init__)
        params = list(sig.parameters.keys())
        assert 'verbose' in params
    
    def test_autoagents_accepts_legacy_markdown_param(self):
        """AutoAgents should accept markdown param (legacy)."""
        from praisonaiagents.agents.autoagents import AutoAgents
        import inspect
        sig = inspect.signature(AutoAgents.__init__)
        params = list(sig.parameters.keys())
        assert 'markdown' in params
    
    def test_autoagents_accepts_legacy_self_reflect_param(self):
        """AutoAgents should accept self_reflect param (legacy)."""
        from praisonaiagents.agents.autoagents import AutoAgents
        import inspect
        sig = inspect.signature(AutoAgents.__init__)
        params = list(sig.parameters.keys())
        assert 'self_reflect' in params
    
    def test_autoagents_accepts_legacy_cache_param(self):
        """AutoAgents should accept cache param (legacy)."""
        from praisonaiagents.agents.autoagents import AutoAgents
        import inspect
        sig = inspect.signature(AutoAgents.__init__)
        params = list(sig.parameters.keys())
        assert 'cache' in params
    
    def test_autoagents_accepts_consolidated_output_param(self):
        """AutoAgents should accept consolidated output param."""
        from praisonaiagents.agents.autoagents import AutoAgents
        import inspect
        sig = inspect.signature(AutoAgents.__init__)
        params = list(sig.parameters.keys())
        # This test will FAIL initially - AutoAgents doesn't have output param yet
        assert 'output' in params, "AutoAgents should accept consolidated 'output' param"
    
    def test_autoagents_accepts_consolidated_reflection_param(self):
        """AutoAgents should accept consolidated reflection param."""
        from praisonaiagents.agents.autoagents import AutoAgents
        import inspect
        sig = inspect.signature(AutoAgents.__init__)
        params = list(sig.parameters.keys())
        # This test will FAIL initially - AutoAgents doesn't have reflection param yet
        assert 'reflection' in params, "AutoAgents should accept consolidated 'reflection' param"
    
    def test_autoagents_accepts_consolidated_caching_param(self):
        """AutoAgents should accept consolidated caching param."""
        from praisonaiagents.agents.autoagents import AutoAgents
        import inspect
        sig = inspect.signature(AutoAgents.__init__)
        params = list(sig.parameters.keys())
        # This test will FAIL initially - AutoAgents doesn't have caching param yet
        assert 'caching' in params, "AutoAgents should accept consolidated 'caching' param"
    
    def test_autoagents_accepts_consolidated_knowledge_param(self):
        """AutoAgents should accept consolidated knowledge param."""
        from praisonaiagents.agents.autoagents import AutoAgents
        import inspect
        sig = inspect.signature(AutoAgents.__init__)
        params = list(sig.parameters.keys())
        # This test will FAIL initially - AutoAgents doesn't have knowledge param yet
        assert 'knowledge' in params, "AutoAgents should accept consolidated 'knowledge' param"


class TestAutoAgentsParamPrecedence:
    """Test that consolidated params take precedence over legacy params."""
    
    def test_consolidated_output_overrides_legacy_verbose(self):
        """Consolidated output param should override legacy verbose."""
        # This tests the mapping logic once implemented
        pass  # Placeholder - will be implemented after AutoAgents is updated
    
    def test_consolidated_caching_overrides_legacy_cache(self):
        """Consolidated caching param should override legacy cache."""
        pass  # Placeholder


class TestAutoAgentsAgentCreation:
    """Test that AutoAgents creates Agent instances with correct params."""

    @pytest.fixture
    def build(self, monkeypatch, tmp_path):
        from praisonaiagents.agents.autoagents import AutoAgents, AutoAgentsConfig
        from praisonaiagents.config.loader import clear_config_cache

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        plan = AutoAgentsConfig(
            main_instruction="Prepare an article",
            process_type="sequential",
            agents=[
                dict(
                    name=name, role=name, goal="Write", backstory="Writes", tools=[],
                    tasks=[dict(name=name, description="Write", expected_output="Text", tools=[])],
                )
                for name in ("Writer", "Editor")
            ],
        )
        monkeypatch.setattr(AutoAgents, "_generate_config", lambda self: plan)

        def create(**kwargs):
            return AutoAgents(instructions=plan.main_instruction, memory=False, llm="gpt-4o", **kwargs)

        clear_config_cache()
        yield create
        clear_config_cache()

    @pytest.mark.parametrize("options, expected", [
        ({}, (False, 1, 3, "gpt-4o")),
        ({"self_reflect": "false"}, (False, 1, 3, "gpt-4o")),
        ({"self_reflect": True}, (True, 2, 4, "gpt-4o-mini")),
        ({"self_reflect": True, "reflection": False}, (False, 1, 3, "gpt-4o")),
        ({"self_reflect": True, "reflection": {"max_iterations": 1}}, (True, 1, 1, "gpt-4o")),
    ])
    def test_member_reflection_settings(self, build, options, expected):
        team = build(min_reflect=2, max_reflect=4, reflect_llm="gpt-4o-mini", **options)
        for agent in team.agents:
            assert (agent.self_reflect, agent.min_reflect, agent.max_reflect, agent.reflect_llm) == expected

    @pytest.mark.parametrize("options, expected", [
        ({}, (2, 5, "gpt-4o-mini")),
        ({"min_reflect": 1, "max_reflect": 3}, (1, 3, "gpt-4o-mini")),
        ({"reflect_llm": "gpt-4o"}, (2, 5, "gpt-4o")),
    ])
    @pytest.mark.parametrize("activation", ["", "enabled = false\n", "enabled = true\n"])
    def test_self_reflect_keeps_unspecified_project_settings(
        self, build, tmp_path, options, expected, activation,
    ):
        (tmp_path / "praisonai.toml").write_text(
            f"[defaults.reflection]\n{activation}"
            'llm = "gpt-4o-mini"\nprompt = "Check the sources"\n'
            "min_iterations = 2\nmax_iterations = 5\n"
        )
        for agent in build(self_reflect=True, **options).agents:
            assert agent.self_reflect
            assert (agent.min_reflect, agent.max_reflect, agent.reflect_llm) == expected
            assert agent.reflect_prompt == "Check the sources"

    @pytest.mark.parametrize("value", ["true", "false"])
    def test_explicit_reflection_accepts_boolean_file_defaults(self, build, tmp_path, value):
        (tmp_path / "praisonai.toml").write_text(f"[defaults]\nreflection = {value}\n")
        for agent in build(self_reflect=True, max_reflect=4).agents:
            assert agent.self_reflect
            assert (agent.min_reflect, agent.max_reflect) == (1, 4)

    def test_explicit_reflection_respects_file_aliases(self, build, tmp_path):
        (tmp_path / "praisonai.toml").write_text(
            "[defaults.reflection]\nenabled = false\nmin_reflect = 2\nmax_reflect = 5\n"
        )
        for agent in build(self_reflect=True, max_reflect=4).agents:
            assert agent.self_reflect
            assert (agent.min_reflect, agent.max_reflect) == (2, 4)

    def test_legacy_limits_apply_to_each_member(self, build):
        team = build(max_iter=3, max_rpm=5, max_execution_time=9)
        assert len(team.agents) == 2
        for agent in team.agents:
            assert agent.max_iter == 3
            assert agent._rate_limiter.requests_per_minute == 5
            assert agent._ensure_loop_guard().config.max_time_per_turn == 9

    @pytest.mark.parametrize("options, expected", [
        ({}, (3, 5, 9, True)),
        ({"self_reflect": False}, (3, 5, 9, False)),
        ({"max_iter": 20}, (20, 5, 9, True)),
        ({"max_execution_time": 0}, (3, 5, 0, True)),
        ({"execution": False, "reflection": False}, (20, None, None, False)),
    ])
    def test_member_file_defaults(self, build, tmp_path, options, expected):
        (tmp_path / "praisonai.toml").write_text(
            "[defaults.execution]\nenabled = true\nmax_iter = 3\nmax_rpm = 5\nmax_execution_time = 9\n"
            "[defaults.reflection]\nenabled = true\n"
        )
        agent = build(**options).agents[0]
        assert (agent.max_iter, agent.max_rpm, agent.max_execution_time, agent.self_reflect) == expected

    def test_member_iteration_limit_overrides_file_step_budget(self, build, tmp_path):
        (tmp_path / "praisonai.toml").write_text(
            "[defaults.execution]\nenabled = true\nmax_steps = 12\nmax_rpm = 5\n"
        )
        agent = build(max_iter=3).agents[0]
        assert agent.max_iter == 3
        assert agent.execution.resolved_max_steps() == 3
        assert agent.max_rpm == 5

    def test_legacy_code_mode_does_not_opt_into_project_code_tools(self, build, tmp_path):
        (tmp_path / "praisonai.toml").write_text(
            '[defaults.execution]\nenabled = true\ncode_tools = true\ncode_tools_allow = ["lookup"]\n'
        )
        agent = build(allow_code_execution=True, code_execution_mode="isolated").agents[0]
        assert agent.execution.code_execution
        assert not agent.execution.code_tools
        assert not agent.execution.code_tools_allow

    def test_defaults_are_unchanged(self, build):
        agent = build().agents[0]
        assert (agent.max_iter, agent.max_rpm, agent.max_execution_time) == (20, None, None)

    @pytest.mark.parametrize("execution, expected", [({"max_iter": 7}, 7), (False, 20)])
    def test_agent_receives_consolidated_params(self, build, execution, expected):
        agent = build(execution=execution, max_iter=3, max_rpm=5, max_execution_time=9).agents[0]
        assert (agent.max_iter, agent.max_rpm, agent.max_execution_time) == (expected, None, None)

    def test_zero_timeout_preserves_legacy_code_settings(self, build):
        agent = build(max_execution_time=0, allow_code_execution=True, code_execution_mode="isolated").agents[0]
        assert agent._ensure_loop_guard().config.max_time_per_turn == float("inf")
        assert agent.execution.code_execution
        assert agent.execution.code_mode == "isolated"

    def test_zero_rpm_uses_agent_validation(self, build):
        with pytest.raises(ValueError, match="max_rpm"):
            build(max_rpm=0)

    def test_legacy_templates_and_cache_reach_each_member(self, build):
        team = build(system_template="SYS", prompt_template="P {input}", response_template="R", cache=False)
        for agent in team.agents:
            assert (agent.system_template, agent.prompt_template, agent.response_template) == ("SYS", "P {input}", "R")
            assert agent.use_system_prompt and agent.cache is False
        assert not any(agent.use_system_prompt for agent in build(use_system_prompt=False).agents)

    def test_legacy_step_callback_is_called_for_each_member(self, build, monkeypatch):
        from openai.resources.chat.completions import AsyncCompletions, Completions
        from openai.types.chat import ChatCompletion

        def reply(self, **kwargs):
            return ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            })

        async def areply(self, **kwargs):
            return reply(self)

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")  # chat completions, never reached
        monkeypatch.setattr(Completions, "create", reply)
        monkeypatch.setattr(AsyncCompletions, "create", areply)
        steps = []
        for agent in build(step_callback=steps.append).agents:
            agent.chat("go")
        assert len(steps) == 2

    def test_consolidated_caching_and_hooks_win(self, build):
        from praisonaiagents.config import HooksConfig

        for agent in build(cache=False, caching=True, step_callback=print, hooks=HooksConfig()).agents:
            assert agent.cache is True
            assert agent.step_callback is None

    def test_default_cache_keeps_the_project_setting(self, build, tmp_path):
        (tmp_path / "praisonai.toml").write_text("[defaults.caching]\nenabled = true\nprompt_caching = true\n")
        assert build().agents[0].prompt_caching is True
        assert build(cache=False).agents[0].cache is False

    def test_allow_delegation_says_what_to_use(self, build):
        with pytest.warns(UserWarning, match="handoffs"):
            build(allow_delegation=True)
