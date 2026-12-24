"""Tests for browser agent."""

import pytest
from unittest.mock import Mock, patch, MagicMock

from praisonai_browser.agent import BrowserAgent, BROWSER_AGENT_SYSTEM_PROMPT


class TestBrowserAgent:
    """Tests for BrowserAgent class."""
    
    def test_agent_initialization(self):
        """Test agent initialization with defaults."""
        agent = BrowserAgent()
        
        assert agent.model == "gpt-6-luna"
        assert agent.max_steps == 20
        assert agent.verbose is False
        assert agent._agent is None  # Lazy initialization
    
    def test_agent_custom_model(self):
        """Test agent with custom model."""
        agent = BrowserAgent(model="gpt-4o", max_steps=10, verbose=True)
        
        assert agent.model == "gpt-4o"
        assert agent.max_steps == 10
        assert agent.verbose is True
    
    def test_system_prompt_exists(self):
        """Test that system prompt is defined."""
        assert BROWSER_AGENT_SYSTEM_PROMPT is not None
        assert "browser automation" in BROWSER_AGENT_SYSTEM_PROMPT.lower()
        assert "click" in BROWSER_AGENT_SYSTEM_PROMPT
        assert "type" in BROWSER_AGENT_SYSTEM_PROMPT
    
    def test_build_prompt(self):
        """Test building prompt from observation."""
        agent = BrowserAgent()
        
        observation = {
            "task": "Search for Python tutorials",
            "url": "https://google.com",
            "title": "Google",
            "step_number": 1,
            "elements": [
                {"selector": "#search", "tag": "input", "text": ""},
                {"selector": "#submit", "tag": "button", "text": "Search"},
            ],
        }
        
        prompt = agent._build_prompt(observation)
        
        assert "Search for Python tutorials" in prompt
        assert "https://google.com" in prompt
        assert "Google" in prompt
        assert "#search" in prompt
        assert "#submit" in prompt
    
    def test_build_prompt_with_error(self):
        """Test prompt includes error when present."""
        agent = BrowserAgent()
        
        observation = {
            "task": "Test",
            "url": "https://test.com",
            "title": "Test",
            "step_number": 1,
            "elements": [],
            "error": "Element not found",
        }
        
        prompt = agent._build_prompt(observation)
        
        assert "Element not found" in prompt
        assert "Error" in prompt
    
    def test_build_prompt_limits_elements(self):
        """Test that prompt limits number of elements."""
        agent = BrowserAgent()
        
        # Create 30 elements
        elements = [
            {"selector": f"#elem{i}", "tag": "div", "text": f"Element {i}"}
            for i in range(30)
        ]
        
        observation = {
            "task": "Test",
            "url": "https://test.com",
            "title": "Test",
            "step_number": 1,
            "elements": elements,
        }
        
        prompt = agent._build_prompt(observation)
        
        # Should include only first 20
        assert "#elem0" in prompt
        assert "#elem19" in prompt
        assert "#elem20" not in prompt
    
    def test_parse_response_json(self):
        """Test parsing JSON response."""
        agent = BrowserAgent()
        
        response = '{"action": "click", "selector": "#btn", "thought": "Clicking button", "done": false}'
        action = agent._parse_response(response)
        
        assert action["action"] == "click"
        assert action["selector"] == "#btn"
        assert action["thought"] == "Clicking button"
        assert action["done"] is False
    
    def test_parse_response_json_in_code_block(self):
        """Test parsing JSON in markdown code block."""
        agent = BrowserAgent()
        
        response = '''Let me click the button.
        
```json
{"action": "click", "selector": "#submit", "thought": "Submitting form"}
```

This will submit the form.'''
        
        action = agent._parse_response(response)
        
        assert action["action"] == "click"
        assert action["selector"] == "#submit"
    
    def test_parse_response_done(self):
        """Test parsing done response."""
        agent = BrowserAgent()
        
        response = '{"action": "done", "thought": "Task completed", "done": true}'
        action = agent._parse_response(response)
        
        assert action["done"] is True
        assert action["action"] == "done"
    
    def test_parse_response_fallback(self):
        """Test fallback parsing when JSON is invalid."""
        agent = BrowserAgent()
        
        response = 'I think we should click the button with id "submit"'
        action = agent._parse_response(response)
        
        # Should return a wait action with the response as thought
        assert action["action"] == "wait"
        assert action["done"] is False
    
    def test_parse_response_regex_extraction(self):
        """Test regex-based extraction from malformed JSON."""
        agent = BrowserAgent()
        
        # Malformed but has extractable parts
        response = 'Here is my plan: "action": "click", "selector": "#btn", "done": true'
        action = agent._parse_response(response)
        
        assert action["action"] == "click"
        assert action["selector"] == "#btn"
        assert action["done"] is True
    
    def test_reset_state(self):
        """Test resetting agent state."""
        agent = BrowserAgent()
        agent._current_goal = "Some goal"
        
        agent.reset()
        
        assert agent._current_goal is None


class TestBrowserAgentWithMock:
    """Tests for BrowserAgent with mocked PraisonAI agent."""
    
    @patch("praisonai_browser.agent.BrowserAgent._ensure_agent")
    def test_process_observation(self, mock_ensure):
        """Test processing observation with mocked agent."""
        agent = BrowserAgent()
        
        # Mock the internal agent
        mock_inner_agent = Mock()
        mock_inner_agent.chat.return_value = '{"action": "click", "selector": "#search", "thought": "Clicking search"}'
        agent._agent = mock_inner_agent
        
        observation = {
            "task": "Search for AI",
            "url": "https://google.com",
            "title": "Google",
            "step_number": 1,
            "elements": [{"selector": "#search", "tag": "input", "text": ""}],
        }
        
        action = agent.process_observation(observation)
        
        assert action["action"] == "click"
        assert action["selector"] == "#search"
        mock_inner_agent.chat.assert_called_once()
    
    @patch("praisonai_browser.agent.BrowserAgent._ensure_agent")
    def test_process_observation_error_handling(self, mock_ensure):
        """Test error handling in process_observation."""
        agent = BrowserAgent()
        
        # Mock agent that raises exception
        mock_inner_agent = Mock()
        mock_inner_agent.chat.side_effect = Exception("API error")
        agent._agent = mock_inner_agent
        
        observation = {
            "task": "Test",
            "url": "https://test.com",
            "title": "Test",
            "step_number": 1,
            "elements": [],
        }
        
        action = agent.process_observation(observation)
        
        assert action["action"] == "wait"
        assert "error" in action
        assert action["done"] is False


class TestBrowserAgentAsync:
    """Tests for async methods."""
    
    @pytest.mark.asyncio
    async def test_aprocess_observation(self):
        """Test async observation processing."""
        agent = BrowserAgent()
        
        # Mock the sync method
        with patch.object(agent, "process_observation") as mock_process:
            mock_process.return_value = {"action": "click", "done": False}
            
            observation = {
                "task": "Test",
                "url": "https://test.com",
                "title": "Test",
                "step_number": 1,
                "elements": [],
            }
            
            action = await agent.aprocess_observation(observation)
            
            assert action["action"] == "click"
            mock_process.assert_called_once_with(observation)


class TestConsentDialogHandling:
    """Tests for cookie consent dialog detection and handling."""
    
    def test_build_prompt_with_overlay_info(self):
        """Test that overlay info is included in prompt when detected."""
        agent = BrowserAgent()
        
        observation = {
            "task": "Search for AI on Google",
            "url": "https://google.com",
            "title": "Google",
            "step_number": 1,
            "elements": [
                {"selector": "button.accept", "tag": "button", "text": "Accept all", "type": "consent_button"},
                {"selector": "#search", "tag": "input", "text": ""},
            ],
            "overlay_info": {
                "detected": True,
                "type": "consent_dialog",
                "selector": '[role="dialog"]',
            },
        }
        
        prompt = agent._build_prompt(observation)
        
        # Should contain overlay warning
        assert "COOKIE CONSENT" in prompt or "OVERLAY" in prompt
        assert "consent_dialog" in prompt or "consent" in prompt.lower()
    
    def test_build_prompt_with_action_history(self):
        """Test that action history is included in prompt."""
        agent = BrowserAgent()
        
        observation = {
            "task": "Test",
            "url": "https://test.com",
            "title": "Test",
            "step_number": 3,
            "elements": [],
            "action_history": [
                {"action": "navigate", "selector": "", "success": True},
                {"action": "click", "selector": "#btn", "success": False},
            ],
        }
        
        prompt = agent._build_prompt(observation)
        
        # Should contain action history section
        assert "Recent Actions" in prompt
        assert "navigate" in prompt
        assert "click" in prompt
    
    def test_build_prompt_with_consent_elements_first(self):
        """Test that consent elements are highlighted when present."""
        agent = BrowserAgent()
        
        observation = {
            "task": "Test",
            "url": "https://google.com",
            "title": "Google",
            "step_number": 1,
            "elements": [
                {"selector": "[jsname='abc']", "tag": "button", "text": "Accept all", "type": "consent_button", "isConsentButton": True},
                {"selector": "#search", "tag": "input", "text": "", "type": ""},
            ],
            "overlay_info": {"detected": True, "type": "consent_dialog"},
        }
        
        prompt = agent._build_prompt(observation)
        
        # Should show consent dialog detected prominently
        assert "🚨" in prompt or "COOKIE" in prompt or "CONSENT" in prompt
    
    def test_system_prompt_contains_consent_instructions(self):
        """Test that system prompt includes consent handling instructions."""
        assert "consent" in BROWSER_AGENT_SYSTEM_PROMPT.lower() or "cookie" in BROWSER_AGENT_SYSTEM_PROMPT.lower()
        assert "Accept" in BROWSER_AGENT_SYSTEM_PROMPT or "accept" in BROWSER_AGENT_SYSTEM_PROMPT.lower()
        assert "overlay" in BROWSER_AGENT_SYSTEM_PROMPT.lower() or "dialog" in BROWSER_AGENT_SYSTEM_PROMPT.lower()
    
    def test_build_prompt_with_last_action_error(self):
        """Test that last action error is shown prominently."""
        agent = BrowserAgent()
        
        observation = {
            "task": "Test",
            "url": "https://test.com",
            "title": "Test",
            "step_number": 2,
            "elements": [],
            "last_action_error": "Element not found: #missing-button",
        }
        
        prompt = agent._build_prompt(observation)
        
        # Should contain the error prominently
        assert "Element not found" in prompt or "FAILED" in prompt


class TestGpt6LunaVisionSupport:
    """Regression tests ensuring default gpt-6-luna retains vision support."""

    def test_diagnostics_recognizes_gpt6_luna_vision(self):
        from praisonai_browser.diagnostics import check_vision_capability, DiagnosticStatus

        res = check_vision_capability("gpt-6-luna")
        assert res.status == DiagnosticStatus.PASS
        assert res.details["vision_capable"] is True

    def test_browser_agent_sends_screenshot_with_gpt6_luna_and_max_completion_tokens(self):
        import sys
        import types

        agent = BrowserAgent()  # default: gpt-6-luna
        captured = {}

        def _fake_completion(**kwargs):
            captured.update(kwargs)
            msg = types.SimpleNamespace(content='{"thought": "done", "action": "done", "done": true}')
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=msg)],
                usage=types.SimpleNamespace(total_tokens=10),
            )

        fake_litellm = types.SimpleNamespace(completion=_fake_completion)
        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            action = agent.process_observation({
                "task": "Verify vision",
                "url": "https://example.com",
                "title": "Example",
                "step_number": 1,
                "elements": [],
                "screenshot": "AAAA",
            })

        assert action["done"] is True
        assert captured["model"] == "gpt-6-luna"
        assert captured.get("max_completion_tokens") == 500
        assert "max_tokens" not in captured
        # Hidden reasoning would be paid from the 500 tokens above.
        assert captured.get("reasoning_effort") == "none"
        assert captured.get("allowed_openai_params") == ["reasoning_effort"]

    @pytest.mark.parametrize(("model", "expected"), [
        ("gpt-4o", {"max_tokens": 200}),
        ("gemini/gemini-3.8-flash", {"max_tokens": 200}),
        ("gpt-6.2-sol", {"max_completion_tokens": 200}),
        ("openai/gpt-6-luna", {"max_completion_tokens": 200, "reasoning_effort": "none",
                               "allowed_openai_params": ["reasoning_effort"]}),
    ])
    def test_action_verification_request(self, model, expected):
        import asyncio
        import sys
        import types
        from praisonai_browser.cdp_agent import CDPBrowserAgent

        captured = {}

        def _fake_completion(**kwargs):
            captured.update(kwargs)
            msg = types.SimpleNamespace(content='{"success": true, "confidence": 0.9}')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        browser = CDPBrowserAgent(model=model, record_session=False)
        with patch.dict(sys.modules, {"litellm": types.SimpleNamespace(completion=_fake_completion)}):
            result = asyncio.run(browser._verify_action_success({"action": "click"}, "AA", "BB"))

        assert result["confidence"] == 0.9
        assert captured.pop("model") == model
        captured.pop("messages")
        assert captured == expected

    @pytest.mark.parametrize("model", ["gpt-4-turbo-preview", "gpt-4"])
    def test_action_verification_sends_images_to_a_model_that_takes_them(self, model):
        import asyncio
        import sys
        import types
        from praisonai_browser.cdp_agent import CDPBrowserAgent

        captured = {}

        def _fake_completion(**kwargs):
            captured.update(kwargs)
            msg = types.SimpleNamespace(content='{"success": true, "confidence": 0.9}')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        browser = CDPBrowserAgent(model=model, record_session=False)
        with patch.dict(sys.modules, {"litellm": types.SimpleNamespace(completion=_fake_completion)}):
            asyncio.run(browser._verify_action_success({"action": "click"}, "AA", "BB"))

        assert captured["model"] == "gpt-6-luna"
        assert captured["max_completion_tokens"] == 200
        assert captured["reasoning_effort"] == "none"

    def test_check_api_key_valid_fallback_when_model_capabilities_missing_helpers(self):
        """Backward-compat: check_api_key_valid works on older praisonaiagents installs."""
        import sys
        import types
        from praisonai_browser.diagnostics import check_api_key_valid, DiagnosticStatus

        calls = []

        def _fake_completion(**kwargs):
            calls.append(kwargs)
            msg = types.SimpleNamespace(content="ok")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

        # Simulate an older praisonaiagents.llm.model_capabilities without is_gpt6_luna_model
        legacy_caps = types.ModuleType("praisonaiagents.llm.model_capabilities")
        fake_litellm = types.SimpleNamespace(completion=_fake_completion)

        with patch.dict(
            sys.modules,
            {
                "litellm": fake_litellm,
                "praisonaiagents.llm.model_capabilities": legacy_caps,
            },
        ):
            res_4o = check_api_key_valid("gpt-4o")
            res_luna = check_api_key_valid("gpt-6-luna")

        assert res_4o.status == DiagnosticStatus.PASS
        assert res_luna.status == DiagnosticStatus.PASS
        assert calls[0]["model"] == "gpt-4o"
        assert calls[0].get("max_tokens") == 5
        assert "max_completion_tokens" not in calls[0]
        assert calls[1]["model"] == "gpt-6-luna"
        assert calls[1].get("max_completion_tokens") == 16
        assert calls[1].get("reasoning_effort") == "none"
        assert calls[1].get("allowed_openai_params") == ["reasoning_effort"]
        assert "max_tokens" not in calls[1]



