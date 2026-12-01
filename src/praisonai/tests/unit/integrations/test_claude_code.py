"""
Tests for ClaudeCodeIntegration.

TDD approach: Write tests first, then implement.
"""

import pytest
import json
from unittest.mock import patch, AsyncMock, MagicMock
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


class TestClaudeCodeIntegration:
    """Tests for ClaudeCodeIntegration class."""
    
    def test_import_claude_code_integration(self):
        """Test that ClaudeCodeIntegration can be imported."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        assert ClaudeCodeIntegration is not None
    
    def test_cli_command_is_claude(self):
        """Test that cli_command returns 'claude'."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        integration = ClaudeCodeIntegration()
        assert integration.cli_command == "claude"
    
    def test_inherits_from_base(self):
        """Test that ClaudeCodeIntegration inherits from BaseCLIIntegration."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        from praisonai.integrations.base import BaseCLIIntegration
        
        integration = ClaudeCodeIntegration()
        assert isinstance(integration, BaseCLIIntegration)
    
    def test_default_options(self):
        """Test default options are set correctly."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        
        integration = ClaudeCodeIntegration()
        assert integration.output_format == "json"
        assert integration.skip_permissions is True
    
    def test_custom_options(self):
        """Test custom options can be set."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        
        integration = ClaudeCodeIntegration(
            output_format="text",
            skip_permissions=False,
            system_prompt="You are a Python expert"
        )
        assert integration.output_format == "text"
        assert integration.skip_permissions is False
        assert integration.system_prompt == "You are a Python expert"
    
    def test_build_command_basic(self):
        """Test building basic command."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        
        integration = ClaudeCodeIntegration()
        cmd = integration._build_command("Hello")
        
        assert cmd[0] == "claude"
        assert "-p" in cmd
        assert "Hello" in cmd
        assert "--output-format" in cmd
        assert "json" in cmd
    
    def test_build_command_with_continue(self):
        """Test building command with continue flag."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        
        integration = ClaudeCodeIntegration()
        cmd = integration._build_command("Hello", continue_session=True)
        
        assert "--continue" in cmd
    
    def test_build_command_with_system_prompt(self):
        """Test building command with system prompt."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        
        integration = ClaudeCodeIntegration(system_prompt="Be helpful")
        cmd = integration._build_command("Hello")
        
        assert "--append-system-prompt" in cmd
        assert "Be helpful" in cmd
    
    def test_build_command_with_allowed_tools(self):
        """Test building command with allowed tools."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration(allowed_tools=["Read", "Write"])
        cmd = integration._build_command("Hello")

        assert "--allowedTools" in cmd

    def test_stream_json_forces_verbose_and_partial_messages(self):
        """`claude -p --output-format stream-json` errors without --verbose, and
        needs --include-partial-messages to emit progress deltas. Both must be
        added automatically so stream() actually works."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration()
        cmd = integration._build_command("Hello", output_format="stream-json")

        assert "--output-format" in cmd
        assert cmd[cmd.index("--output-format") + 1] == "stream-json"
        assert "--verbose" in cmd
        assert "--include-partial-messages" in cmd

    def test_json_format_does_not_add_streaming_flags(self):
        """The default json path must stay a single blocking envelope."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration()
        cmd = integration._build_command("Hello")  # json default

        assert "--include-partial-messages" not in cmd
        assert "--verbose" not in cmd


class TestClaudeCodeIntegrationAsync:
    """Async tests for ClaudeCodeIntegration."""
    
    @pytest.mark.asyncio
    async def test_execute_parses_json_output(self):
        """Test that execute parses JSON output correctly."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        
        integration = ClaudeCodeIntegration()
        
        mock_output = json.dumps({
            "result": "Hello, world!",
            "cost_usd": 0.001
        })
        
        with patch.object(integration, 'execute_async', new_callable=AsyncMock) as mock_exec:
            mock_exec.return_value = mock_output
            result = await integration.execute("Say hello")
            
            assert "Hello, world!" in result
    
    @pytest.mark.asyncio
    async def test_execute_handles_text_output(self):
        """Test that execute handles text output format."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        
        integration = ClaudeCodeIntegration(output_format="text")
        
        with patch.object(integration, 'execute_async', new_callable=AsyncMock) as mock_exec:
            mock_exec.return_value = "Hello, world!"
            result = await integration.execute("Say hello")
            
            assert result == "Hello, world!"
    
    @pytest.mark.asyncio
    async def test_stream_yields_events(self):
        """Test that stream yields parsed events."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration()

        async def mock_stream(*args, **kwargs):
            yield '{"type": "assistant", "content": "Hello"}'
            yield '{"type": "result", "content": "Done"}'

        with patch.object(integration, 'stream_async', side_effect=mock_stream):
            events = []
            async for event in integration.stream("Say hello"):
                events.append(event)

            assert events == [
                {"type": "assistant", "content": "Hello"},
                {"type": "result", "content": "Done"},
            ]

    @pytest.mark.asyncio
    async def test_execute_forwards_progress_events_and_returns_final(self):
        """With on_event, execute streams every event to the callback while the
        run is in flight and still returns the final result text."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration()

        async def mock_stream_async(cmd, *args, **kwargs):
            # stream-json JSONL: init, a tool-use delta, then the result.
            yield json.dumps({"type": "system", "subtype": "init",
                              "session_id": "s1", "model": "claude-opus-5"})
            yield json.dumps({"type": "stream_event", "event": {
                "type": "content_block_start",
                "content_block": {"type": "tool_use", "name": "Read"}}})
            yield json.dumps({"type": "result", "subtype": "success",
                              "result": "All done.", "total_cost_usd": 0.01})

        seen = []
        with patch.object(integration, 'stream_async', side_effect=mock_stream_async):
            result = await integration.execute("Do the thing",
                                               on_event=lambda e: seen.append(e))

        assert result == "All done."
        types = [e.get("type") for e in seen]
        assert "system" in types and "result" in types
        # The tool-use event carries progress the UI can show.
        assert any(e.get("type") == "stream_event" for e in seen)

    @pytest.mark.asyncio
    async def test_progress_sink_errors_do_not_break_the_run(self):
        """A broken on_event callback must not fail the underlying work."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration()

        async def mock_stream_async(cmd, *args, **kwargs):
            yield json.dumps({"type": "result", "result": "ok"})

        def boom(_event):
            raise RuntimeError("sink is down")

        with patch.object(integration, 'stream_async', side_effect=mock_stream_async):
            result = await integration.execute("x", on_event=boom)

        assert result == "ok"

    @pytest.mark.asyncio
    async def test_async_progress_callback_is_awaited(self):
        """An async on_event callback must actually run (its coroutine awaited),
        not be created and discarded."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration()

        async def mock_stream_async(cmd, *args, **kwargs):
            yield json.dumps({"type": "system", "subtype": "init"})
            yield json.dumps({"type": "result", "result": "done"})

        seen = []

        async def async_sink(event):
            seen.append(event)

        with patch.object(integration, 'stream_async', side_effect=mock_stream_async):
            result = await integration.execute("x", on_event=async_sink)

        assert result == "done"
        assert [e.get("type") for e in seen] == ["system", "result"]


class TestClaudeCodeSDKIntegration:
    """Tests for Claude Code SDK integration (when available)."""
    
    def test_sdk_available_property(self):
        """Test sdk_available property."""
        from praisonai.integrations.claude_code import ClaudeCodeIntegration
        
        integration = ClaudeCodeIntegration()
        # Should be a boolean
        assert isinstance(integration.sdk_available, bool)
    
    def test_use_sdk_option(self):
        """Test use_sdk option.
        
        Note: use_sdk is only True if both use_sdk=True AND SDK is available.
        Since SDK is not installed in test environment, use_sdk will be False.
        """
        from praisonai.integrations.claude_code import ClaudeCodeIntegration, CLAUDE_SDK_AVAILABLE
        
        integration = ClaudeCodeIntegration(use_sdk=True)
        # use_sdk is True only if SDK is available
        assert integration.use_sdk == (True and CLAUDE_SDK_AVAILABLE)
        
        integration2 = ClaudeCodeIntegration(use_sdk=False)
        assert integration2.use_sdk is False


class TestClaudeCodeSDKToolRestrictions:
    """The SDK path must forward the same tool restrictions as the CLI path."""

    @staticmethod
    def _run_sdk(monkeypatch, tmp_path, **kwargs):
        import asyncio
        import types

        import praisonai.integrations.claude_code as cc_mod
        from praisonai.integrations.claude_code import ClaudeCodeIntegration

        captured = {}

        class SpyClaudeAgentOptions:
            def __init__(self, **options):
                self.cwd = options.get("cwd")
                self.system_prompt = options.get("system_prompt")
                self.allowed_tools = []
                self.disallowed_tools = []
                self.permission_mode = None

        async def spy_claude_query(prompt, options):
            captured["options"] = dict(vars(options))
            yield types.SimpleNamespace(content=[types.SimpleNamespace(text="ok")])

        monkeypatch.setattr(cc_mod, "CLAUDE_SDK_AVAILABLE", True)
        monkeypatch.setattr(cc_mod, "ClaudeAgentOptions", SpyClaudeAgentOptions, raising=False)
        monkeypatch.setattr(cc_mod, "claude_query", spy_claude_query, raising=False)

        integration = ClaudeCodeIntegration(workspace=str(tmp_path), use_sdk=True, **kwargs)
        result = asyncio.run(integration.execute("inspect repository"))
        return integration, captured["options"], result

    def test_disallowed_tools_forwarded_like_cli(self, monkeypatch, tmp_path):
        integration, options, result = self._run_sdk(
            monkeypatch, tmp_path, allowed_tools=["Read", "Bash"], disallowed_tools=["Bash"]
        )

        cmd = integration._build_command("inspect repository")
        assert cmd[cmd.index("--allowedTools") + 1] == "Read,Bash"
        assert cmd[cmd.index("--disallowedTools") + 1] == "Bash"
        assert options["allowed_tools"] == ["Read", "Bash"]
        assert options["disallowed_tools"] == ["Bash"]
        assert result == "ok"

    def test_no_restrictions_leaves_sdk_defaults(self, monkeypatch, tmp_path):
        integration, options, _ = self._run_sdk(monkeypatch, tmp_path)

        cmd = integration._build_command("inspect repository")
        assert "--allowedTools" not in cmd
        assert "--disallowedTools" not in cmd
        assert options["allowed_tools"] == []
        assert options["disallowed_tools"] == []
