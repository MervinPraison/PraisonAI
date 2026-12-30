"""
Unit tests for EditorOutput module.

Tests the user-friendly editor-style output mode with:
- Step numbering
- Human-readable tool labels
- Multi-agent prefix support
- Markdown export
- Thread safety
"""

import io
import pytest
import threading
from unittest.mock import MagicMock, patch


class TestEditorOutputImports:
    """Test that EditorOutput can be imported correctly."""
    
    def test_import_from_output_module(self):
        """Test lazy import from output module."""
        from praisonaiagents.output import EditorOutput
        assert EditorOutput is not None
    
    def test_import_enable_disable(self):
        """Test enable/disable functions can be imported."""
        from praisonaiagents.output import enable_editor_output, disable_editor_output
        assert callable(enable_editor_output)
        assert callable(disable_editor_output)
    
    def test_import_tool_labels(self):
        """Test TOOL_LABELS can be imported."""
        from praisonaiagents.output import TOOL_LABELS
        assert isinstance(TOOL_LABELS, dict)
        assert 'internet_search' in TOOL_LABELS
    
    def test_import_block_types(self):
        """Test BlockType and DisplayBlock can be imported."""
        from praisonaiagents.output import BlockType, DisplayBlock
        assert BlockType.NARRATIVE.value == "narrative"
        assert BlockType.COMMAND.value == "command"


class TestEditorOutputBasic:
    """Test basic EditorOutput functionality."""
    
    def test_init_default(self):
        """Test default initialization."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        assert editor._step_count == 0
        assert editor._blocks == []
        assert editor._multi_agent_mode is False
    
    def test_init_with_agent_name(self):
        """Test initialization with agent name."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False, agent_name="TestAgent")
        assert editor._agent_name == "TestAgent"
    
    def test_elapsed_time(self):
        """Test elapsed time tracking."""
        from praisonaiagents.output.editor import EditorOutput
        import time
        editor = EditorOutput(use_rich=False)
        time.sleep(0.1)
        elapsed = editor.elapsed_time()
        assert elapsed >= 0.1


class TestAnswerText:
    """The answer of a model is shown as it is, not read as Rich markup."""

    @pytest.mark.parametrize("method", ["output", "narrative"])
    @pytest.mark.parametrize("terminal", [True, False])
    def test_square_brackets_stay(self, method, terminal):
        from rich.console import Console
        from praisonaiagents.output.editor import EditorOutput

        stream = io.StringIO()
        console = Console(file=stream, width=80, force_terminal=terminal, color_system=None)
        getattr(EditorOutput(console=console), method)("Use list[int], a[i] and [/b].")
        assert "Use list[int], a[i] and [/b]." in stream.getvalue()

    @pytest.mark.parametrize("method", ["output", "narrative"])
    def test_long_lines_are_not_broken_in_a_pipe(self, method):
        from rich.console import Console
        from praisonaiagents.output.editor import EditorOutput

        stream, line = io.StringIO(), "word " * 40 + "end"
        getattr(EditorOutput(console=Console(file=stream, width=80)), method)(line)
        assert line in stream.getvalue()


class TestToolCall:
    """Test tool_call method."""
    
    def test_tool_call_increments_step(self):
        """Test that tool_call increments step counter."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        
        editor.tool_call("test_tool")
        assert editor._step_count == 1
        
        editor.tool_call("test_tool")
        assert editor._step_count == 2
    
    def test_tool_call_with_known_tool(self):
        """Test tool_call with a known tool label."""
        from praisonaiagents.output.editor import EditorOutput, TOOL_LABELS
        editor = EditorOutput(use_rich=False)
        
        # internet_search should have a label
        assert 'internet_search' in TOOL_LABELS
        editor.tool_call("internet_search", args={"query": "test"})
        
        blocks = editor.get_blocks()
        assert len(blocks) == 1
        assert "Searching the web" in blocks[0].content
    
    def test_tool_call_with_unknown_tool(self):
        """Test tool_call with an unknown tool."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        
        editor.tool_call("my_custom_tool")
        blocks = editor.get_blocks()
        assert len(blocks) == 1
        assert "my_custom_tool" in blocks[0].content
    
    def test_tool_call_result_formatting(self):
        """Test that JSON results are formatted nicely."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        
        # Test list result
        editor.tool_call("test", result='[{"a": 1}, {"b": 2}]')
        blocks = editor.get_blocks()
        assert "Found 2 items" in blocks[0].output
    
    def test_tool_call_success_result(self):
        """Test success result formatting."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        
        editor.tool_call("test", result='{"success": true}')
        blocks = editor.get_blocks()
        assert "Success" in blocks[0].output


class TestMultiAgentPrefix:
    """Test multi-agent prefix support."""
    
    def test_no_prefix_by_default(self):
        """Test that no prefix is shown by default."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False, agent_name="Agent1")
        
        prefix = editor._get_prefix()
        assert prefix == ""
    
    def test_prefix_when_multi_agent_enabled(self):
        """Test prefix is shown when multi-agent mode is enabled."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False, agent_name="Agent1")
        editor.enable_multi_agent_mode()
        
        prefix = editor._get_prefix()
        assert prefix == "[Agent1] "
    
    def test_set_agent_name(self):
        """Test setting agent name."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        editor.set_agent_name("NewAgent")
        editor.enable_multi_agent_mode()
        
        prefix = editor._get_prefix()
        assert prefix == "[NewAgent] "
    
    def test_prefix_override(self):
        """Test prefix can be overridden per-call."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False, agent_name="Agent1")
        editor.enable_multi_agent_mode()
        
        prefix = editor._get_prefix("Agent2")
        assert prefix == "[Agent2] "


class TestAdditionalMethods:
    """Test additional display methods."""
    
    def test_narrative(self):
        """Test narrative method."""
        from praisonaiagents.output.editor import EditorOutput, BlockType
        editor = EditorOutput(use_rich=False)
        
        editor.narrative("This is a narrative block")
        blocks = editor.get_blocks()
        assert len(blocks) == 1
        assert blocks[0].type == BlockType.NARRATIVE
        assert blocks[0].content == "This is a narrative block"
    
    def test_code(self):
        """Test code method."""
        from praisonaiagents.output.editor import EditorOutput, BlockType
        editor = EditorOutput(use_rich=False)
        
        editor.code("print('hello')", language="python")
        blocks = editor.get_blocks()
        assert len(blocks) == 1
        assert blocks[0].type == BlockType.CODE
        assert blocks[0].metadata["language"] == "python"
    
    def test_action(self):
        """Test action method."""
        from praisonaiagents.output.editor import EditorOutput, BlockType
        editor = EditorOutput(use_rich=False)
        
        editor.action("File created", details=["path: /tmp/test.py"])
        blocks = editor.get_blocks()
        assert len(blocks) == 1
        assert blocks[0].type == BlockType.ACTION
        assert blocks[0].title == "File created"
    
    def test_list_items(self):
        """Test list_items method."""
        from praisonaiagents.output.editor import EditorOutput, BlockType
        editor = EditorOutput(use_rich=False)
        
        editor.list_items(["Item 1", "Item 2"], title="My List")
        blocks = editor.get_blocks()
        assert len(blocks) == 1
        assert blocks[0].type == BlockType.LIST
        assert blocks[0].items == ["Item 1", "Item 2"]
    
    def test_error(self):
        """Test error method."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        
        # Just verify it doesn't crash
        editor.error("Something went wrong")
    
    def test_summary(self):
        """Test summary method."""
        from praisonaiagents.output.editor import EditorOutput, BlockType
        editor = EditorOutput(use_rich=False)
        
        editor.summary("Completed", items=["Duration: 5s", "Steps: 3"])
        blocks = editor.get_blocks()
        assert len(blocks) == 1
        assert blocks[0].type == BlockType.SUMMARY


class TestToMarkdown:
    """Test to_markdown export."""
    
    def test_to_markdown_empty(self):
        """Test to_markdown with no blocks."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        
        md = editor.to_markdown()
        assert md == ""
    
    def test_to_markdown_with_blocks(self):
        """Test to_markdown with various blocks."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        
        editor.narrative("Hello world")
        editor.tool_call("test_tool", result="Done")
        editor.summary("Complete", items=["Step 1"])
        
        md = editor.to_markdown()
        assert "Hello world" in md
        assert "Complete" in md
        assert "Step 1" in md


class TestThreadSafety:
    """Test thread safety of EditorOutput."""
    
    def test_concurrent_tool_calls(self):
        """Test that concurrent tool_call is thread-safe."""
        from praisonaiagents.output.editor import EditorOutput
        editor = EditorOutput(use_rich=False)
        
        def call_tool(n):
            for _ in range(10):
                editor.tool_call(f"tool_{n}")
        
        threads = [threading.Thread(target=call_tool, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # Should have 50 steps total (5 threads * 10 calls)
        assert editor._step_count == 50
        assert len(editor.get_blocks()) == 50


class TestEnableDisable:
    """Test enable/disable functions."""
    
    def test_enable_returns_editor(self):
        """Test that enable_editor_output returns an EditorOutput instance."""
        from praisonaiagents.output.editor import enable_editor_output, disable_editor_output, EditorOutput
        
        editor = enable_editor_output(use_color=False)
        assert isinstance(editor, EditorOutput)
        
        disable_editor_output()
    
    def test_is_enabled(self):
        """Test is_editor_output_enabled function."""
        from praisonaiagents.output.editor import (
            enable_editor_output, disable_editor_output, is_editor_output_enabled
        )
        
        disable_editor_output()
        assert is_editor_output_enabled() is False
        
        enable_editor_output(use_color=False)
        assert is_editor_output_enabled() is True
        
        disable_editor_output()
        assert is_editor_output_enabled() is False
    
    def test_get_editor_output(self):
        """Test get_editor_output function."""
        from praisonaiagents.output.editor import (
            enable_editor_output, disable_editor_output, get_editor_output
        )
        
        disable_editor_output()
        assert get_editor_output() is None
        
        editor = enable_editor_output(use_color=False)
        assert get_editor_output() is editor
        
        disable_editor_output()


class TestLlmContentCallback:
    """Test llm_content callback for intermediate narrative display."""

    def setup_method(self):
        """Clean up callback state before each test."""
        from praisonaiagents.main import sync_display_callbacks
        from praisonaiagents.output.editor import disable_editor_output
        sync_display_callbacks.pop('llm_content', None)
        disable_editor_output()

    def teardown_method(self):
        """Restore state after each test."""
        from praisonaiagents.main import sync_display_callbacks
        from praisonaiagents.output.editor import disable_editor_output
        sync_display_callbacks.pop('llm_content', None)
        disable_editor_output()

    def test_llm_content_in_supported_types(self):
        """llm_content must be a documented supported callback type."""
        from praisonaiagents.main import SUPPORTED_CALLBACK_TYPES
        assert 'llm_content' in SUPPORTED_CALLBACK_TYPES

    def test_enable_editor_output_registers_llm_content(self):
        """enable_editor_output must register a llm_content callback."""
        from praisonaiagents.output.editor import enable_editor_output
        from praisonaiagents.main import sync_display_callbacks

        enable_editor_output(use_color=False)
        assert 'llm_content' in sync_display_callbacks

    def test_llm_content_callback_fires_narrative(self):
        """Firing llm_content callback must create a NARRATIVE block."""
        from praisonaiagents.output.editor import enable_editor_output, get_editor_output, BlockType
        from praisonaiagents.main import execute_sync_callback

        enable_editor_output(use_color=False)
        execute_sync_callback('llm_content', content="Let me analyze this further.")
        
        editor = get_editor_output()
        blocks = editor.get_blocks()
        narrative_blocks = [b for b in blocks if b.type == BlockType.NARRATIVE]
        assert len(narrative_blocks) == 1
        assert narrative_blocks[0].content == "Let me analyze this further."

    def test_llm_content_callback_skips_empty(self):
        """Firing llm_content with empty content must not create a block."""
        from praisonaiagents.output.editor import enable_editor_output, get_editor_output, BlockType
        from praisonaiagents.main import execute_sync_callback

        enable_editor_output(use_color=False)
        execute_sync_callback('llm_content', content="")
        execute_sync_callback('llm_content', content="   ")

        editor = get_editor_output()
        blocks = editor.get_blocks()
        narrative_blocks = [b for b in blocks if b.type == BlockType.NARRATIVE]
        assert len(narrative_blocks) == 0


class TestFormatActionStreamedArgs:
    """A streamed tool call's arguments arrive as a JSON string (DELTA_TOOL_CALL).

    PraisonAIUI formats every tool_call_started through _format_action; a
    string used to pass ``'command' in args`` and raise TypeError on
    ``args['command']``, so the whole chat run ended with "string indices
    must be integers, not 'str'".
    """

    def test_json_string_args_are_parsed(self):
        from praisonaiagents.output.editor import EditorOutput

        out = EditorOutput._format_action("", "⚡", "Running", '{"command": "python3 --version"}')
        assert out == "⚡ Running: python3 --version"

    def test_partial_or_non_mapping_args_fall_back_to_the_label(self):
        from praisonaiagents.output.editor import EditorOutput

        assert EditorOutput._format_action("", "⚡", "Running", '{"comm') == "⚡ Running"
        assert EditorOutput._format_action("", "⚡", "Running", "command") == "⚡ Running"
        assert EditorOutput._format_action("", "⚡", "Running", '["command"]') == "⚡ Running"

    def test_dict_args_unchanged(self):
        from praisonaiagents.output.editor import EditorOutput

        assert EditorOutput._format_action("", "🔍", "Searching", {"query": "x"}) == '🔍 Searching for "x"'
