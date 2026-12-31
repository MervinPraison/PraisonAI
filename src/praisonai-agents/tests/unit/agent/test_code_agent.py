"""Tests for CodeAgent - Code generation and execution with sandboxing."""

import unittest


class TestCodeAgentInit(unittest.TestCase):
    """Test CodeAgent initialization."""
    
    def test_import_code_agent(self):
        """CodeAgent should be importable from praisonaiagents."""
        from praisonaiagents import CodeAgent
        assert CodeAgent is not None
    
    def test_import_code_config(self):
        """CodeConfig should be importable."""
        from praisonaiagents.agent.code_agent import CodeConfig
        assert CodeConfig is not None
    
    def test_default_initialization(self):
        """CodeAgent should initialize with defaults."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent()
        assert agent is not None
        assert agent.name == "CodeAgent"
    
    def test_custom_name(self):
        """CodeAgent should accept custom name."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(name="MyCodeAgent")
        assert agent.name == "MyCodeAgent"
    
    def test_custom_model(self):
        """CodeAgent should accept custom model."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(llm="gpt-4o")
        assert agent.llm == "gpt-4o"
    
    def test_default_model(self):
        """CodeAgent should have appropriate default model."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent()
        assert agent.llm is not None


class TestCodeConfig(unittest.TestCase):
    """Test CodeConfig dataclass."""
    
    def test_default_config(self):
        """CodeConfig should have sensible defaults."""
        from praisonaiagents.agent.code_agent import CodeConfig
        config = CodeConfig()
        assert config.sandbox is not None
        assert config.timeout > 0
    
    def test_custom_config(self):
        """CodeConfig should accept custom values."""
        from praisonaiagents.agent.code_agent import CodeConfig
        config = CodeConfig(
            sandbox=True,
            timeout=60,
            allowed_languages=["python", "javascript"]
        )
        assert config.sandbox is True
        assert config.timeout == 60
        assert "python" in config.allowed_languages
    
    def test_config_to_dict(self):
        """CodeConfig should convert to dict."""
        from praisonaiagents.agent.code_agent import CodeConfig
        config = CodeConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert "sandbox" in d


class TestCodeAgentGenerate(unittest.TestCase):
    """Test CodeAgent.generate() method."""
    
    def test_generate_method_exists(self):
        """generate() method should exist."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'generate')
        assert callable(agent.generate)
    
    def test_generate_code_method_exists(self):
        """generate_code() method should exist."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'generate_code')
        assert callable(agent.generate_code)


class TestCodeAgentExecute(unittest.TestCase):
    """Test CodeAgent.execute() method."""
    
    def test_execute_method_exists(self):
        """execute() method should exist."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'execute')
        assert callable(agent.execute)
    
    def test_execute_code_method_exists(self):
        """execute_code() method should exist."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'execute_code')
        assert callable(agent.execute_code)


class TestCodeAgentReview(unittest.TestCase):
    """Test CodeAgent.review() method."""
    
    def test_review_method_exists(self):
        """review() method should exist for code review."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'review')
        assert callable(agent.review)
    
    def test_explain_method_exists(self):
        """explain() method should exist for code explanation."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'explain')
        assert callable(agent.explain)


class TestCodeAgentRefactor(unittest.TestCase):
    """Test CodeAgent.refactor() method."""
    
    def test_refactor_method_exists(self):
        """refactor() method should exist."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'refactor')
        assert callable(agent.refactor)
    
    def test_fix_method_exists(self):
        """fix() method should exist for bug fixing."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'fix')
        assert callable(agent.fix)


class TestCodeAgentAsync(unittest.TestCase):
    """Test async methods of CodeAgent."""
    
    def test_agenerate_exists(self):
        """agenerate() should exist as async method."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'agenerate')
        assert callable(agent.agenerate)
    
    def test_aexecute_exists(self):
        """aexecute() should exist as async method."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(verbose=False)
        assert hasattr(agent, 'aexecute')
        assert callable(agent.aexecute)


class TestCodeAgentLazyLoading(unittest.TestCase):
    """Test lazy loading behavior."""
    
    def test_litellm_not_imported_at_init(self):
        """litellm should not be imported until needed."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent()
        assert agent._litellm is None
    
    def test_console_lazy_loaded(self):
        """Rich console should be lazy loaded."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent()
        assert agent._console is None


class TestCodeAgentConfigResolution(unittest.TestCase):
    """Test configuration resolution (Precedence Ladder)."""
    
    def test_bool_config(self):
        """code=True should use defaults."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(code=True)
        assert agent._code_config is not None
    
    def test_dict_config(self):
        """code=dict should create CodeConfig."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(code={"timeout": 120})
        assert agent._code_config.timeout == 120
    
    def test_config_instance(self):
        """code=CodeConfig should use directly."""
        from praisonaiagents.agent.code_agent import CodeConfig
        from praisonaiagents import CodeAgent
        config = CodeConfig(sandbox=False)
        agent = CodeAgent(code=config)
        assert agent._code_config.sandbox is False


class TestCodeAgentSandbox(unittest.TestCase):
    """Test sandbox functionality."""
    
    def test_sandbox_enabled_by_default(self):
        """Sandbox should be enabled by default for safety."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent()
        assert agent._code_config.sandbox is True
    
    def test_sandbox_can_be_disabled(self):
        """Sandbox can be disabled explicitly."""
        from praisonaiagents import CodeAgent
        agent = CodeAgent(code={"sandbox": False})
        assert agent._code_config.sandbox is False


class TestCodeAgentSharedAskMethod(unittest.TestCase):
    """Verify every CodeAgent question method routes through _ask and preserves behavior."""

    def _make_fake_litellm(self, content="ok"):
        import types

        calls = []

        def _completion(**kwargs):
            calls.append(("sync", kwargs))
            msg = types.SimpleNamespace(content=content)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        async def _acompletion(**kwargs):
            calls.append(("async", kwargs))
            msg = types.SimpleNamespace(content=content)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        return types.SimpleNamespace(completion=_completion, acompletion=_acompletion), calls

    def test_all_question_methods_route_through_ask_without_bypassing(self):
        """Mocking _ask should intercept every LLM question method without touching litellm."""
        import asyncio
        from unittest.mock import patch
        from praisonaiagents import CodeAgent

        agent = CodeAgent(verbose=False)
        recorded = []

        def fake_ask(system_prompt, user_prompt, **opts):
            recorded.append((system_prompt, user_prompt, opts))
            if opts.get("is_async"):
                async def _coro():
                    return "async-reply"
                return _coro()
            return "sync-reply"

        with patch.object(agent, "_ask", side_effect=fake_ask):
            assert agent.generate("hello") == "sync-reply"
            assert agent.generate_code("hello2") == "sync-reply"
            assert asyncio.run(agent.agenerate("hello3")) == "async-reply"
            assert agent.review("x = 1") == "sync-reply"
            assert agent.explain("x = 1") == "sync-reply"
            assert agent.refactor("x = 1", instructions="clean") == "sync-reply"
            assert agent.fix("x = 1/0", error="ZeroDivisionError") == "sync-reply"

        assert len(recorded) == 7
        assert agent._litellm is None
        assert [call[2].get("is_async", False) for call in recorded] == [
            False, False, True, False, False, False, False
        ]

    def test_single_litellm_callsite_in_code_agent(self):
        """Only _ask should call litellm.completion / litellm.acompletion."""
        import ast
        import inspect
        from praisonaiagents.agent import code_agent

        tree = ast.parse(inspect.getsource(code_agent.CodeAgent))
        callers = []
        for node in tree.body[0].body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(node):
                    if (
                        isinstance(child, ast.Call)
                        and isinstance(child.func, ast.Attribute)
                        and child.func.attr in {"completion", "acompletion"}
                    ):
                        callers.append((node.name, child.func.attr))
        assert sorted(callers) == [("_ask", "acompletion"), ("_ask", "completion")]

    def test_generate_and_agenerate_exact_prompts_instructions_and_logs(self):
        """generate(), generate_code(), and agenerate() preserve prompts, instructions, and logs."""
        import asyncio
        from unittest.mock import patch
        from praisonaiagents import CodeAgent

        fake_litellm, calls = self._make_fake_litellm("console.log(1);")
        agent = CodeAgent(llm="gpt-4o", instructions="Use strict mode", verbose=False)
        agent._litellm = fake_litellm
        logs = []

        with patch.object(agent, "_log", side_effect=lambda msg, style="": logs.append((msg, style))):
            r1 = agent.generate("print 1", language="javascript", temperature=0.2)
            r2 = agent.generate_code("print 1", language="javascript", temperature=0.2)
            r3 = asyncio.run(agent.agenerate("print 1", language="javascript", model="gpt-4o-mini"))

        assert r1 == r2 == r3 == "console.log(1);"
        expected_sys = (
            "You are an expert javascript programmer.\n"
            "Generate clean, well-documented, production-ready code.\n"
            "Only output the code, no explanations unless asked.\n"
            "Follow best practices and coding standards.\n\n"
            "Additional instructions: Use strict mode"
        )
        assert [c[0] for c in calls] == ["sync", "sync", "async"]
        for _, params in calls:
            assert params["messages"] == [
                {"role": "system", "content": expected_sys},
                {"role": "user", "content": "print 1"},
            ]
        assert calls[0][1]["model"] == "gpt-4o"
        assert calls[0][1]["temperature"] == 0.2
        assert calls[2][1]["model"] == "gpt-4o-mini"
        assert logs == [
            ("Generating javascript code...", "cyan"),
            ("Code generated successfully", "green"),
            ("Generating javascript code...", "cyan"),
            ("Code generated successfully", "green"),
            ("Generating javascript code (async)...", "cyan"),
            ("Code generated successfully", "green"),
        ]

    def test_review_explain_refactor_fix_exact_prompts_and_logs(self):
        """review(), explain(), refactor(), and fix() preserve exact prompts and logs."""
        from unittest.mock import patch
        from praisonaiagents import CodeAgent

        fake_litellm, calls = self._make_fake_litellm("result")
        agent = CodeAgent(llm="gpt-4o", instructions="ignored outside generate", verbose=False)
        agent._litellm = fake_litellm
        logs = []

        with patch.object(agent, "_log", side_effect=lambda msg, style="": logs.append((msg, style))):
            assert agent.review("x = 1", language="python") == "result"
            assert agent.explain("x = 1", language="python") == "result"
            assert agent.refactor("x = 1", language="python") == "result"
            assert agent.refactor("x = 1", instructions="use const", language="js") == "result"
            assert agent.fix("x = 1/0", language="python") == "result"
            assert agent.fix("x = 1/0", error="ZeroDivisionError", language="python") == "result"

        assert len(calls) == 6
        # None of review/explain/refactor/fix append self.instructions
        for _, params in calls:
            assert "ignored outside generate" not in params["messages"][0]["content"]

        # Exact user prompts
        assert calls[0][1]["messages"][1]["content"] == "Review this python code:\n\n```python\nx = 1\n```"
        assert calls[1][1]["messages"][1]["content"] == "Explain this python code:\n\n```python\nx = 1\n```"
        assert calls[2][1]["messages"][1]["content"] == "Refactor this python code:\n\n```python\nx = 1\n```"
        assert calls[3][1]["messages"][1]["content"] == (
            "Refactor this js code:\n\n```js\nx = 1\n```\n\nSpecific instructions: use const"
        )
        assert calls[4][1]["messages"][1]["content"] == "Fix this python code:\n\n```python\nx = 1/0\n```"
        assert calls[5][1]["messages"][1]["content"] == (
            "Fix this python code:\n\n```python\nx = 1/0\n```\n\nError/Bug description: ZeroDivisionError"
        )

        # Exact system prompt roles
        assert "expert python code reviewer" in calls[0][1]["messages"][0]["content"]
        assert "expert python programmer and teacher" in calls[1][1]["messages"][0]["content"]
        assert "Only output the refactored code." in calls[2][1]["messages"][0]["content"]
        assert "expert python debugger" in calls[4][1]["messages"][0]["content"]

        assert logs == [
            ("Reviewing code...", "cyan"),
            ("Review completed", "green"),
            ("Explaining code...", "cyan"),
            ("Explanation completed", "green"),
            ("Refactoring code...", "cyan"),
            ("Refactoring completed", "green"),
            ("Refactoring code...", "cyan"),
            ("Refactoring completed", "green"),
            ("Fixing code...", "cyan"),
            ("Fix completed", "green"),
            ("Fixing code...", "cyan"),
            ("Fix completed", "green"),
        ]

    def test_empty_or_filtered_response_raises_value_error(self):
        """Empty choices or None message raises ValueError for both sync and async."""
        import asyncio
        import types
        from unittest.mock import patch
        from praisonaiagents import CodeAgent

        for bad_response in (
            types.SimpleNamespace(choices=[]),
            types.SimpleNamespace(choices=[types.SimpleNamespace(message=None)]),
        ):
            async def _bad_acompletion(**kwargs):
                return bad_response

            agent = CodeAgent(llm="gpt-4o", verbose=False)
            agent._litellm = types.SimpleNamespace(
                completion=lambda **kwargs: bad_response,
                acompletion=_bad_acompletion,
            )
            logs = []
            with patch.object(agent, "_log", side_effect=lambda msg, style="": logs.append((msg, style))):
                for fn in (
                    lambda: agent.generate("hi"),
                    lambda: agent.review("x = 1"),
                    lambda: agent.explain("x = 1"),
                    lambda: agent.refactor("x = 1"),
                    lambda: agent.fix("x = 1"),
                ):
                    with self.assertRaisesRegex(ValueError, "LLM returned empty or filtered response"):
                        fn()
                with self.assertRaisesRegex(ValueError, "LLM returned empty or filtered response"):
                    asyncio.run(agent.agenerate("hi"))
            # No green completion log emitted on failure
            assert all(style != "green" for _, style in logs)


if __name__ == "__main__":
    unittest.main()
