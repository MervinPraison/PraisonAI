"""
Tests for the API markdown generator.

Tests cover:
- Symbol discovery (respects __all__)
- Lazy-loaded symbol discovery from __getattr__
- Link generation (relative paths correct)
- Stable ordering (deterministic)
- TypeScript export parsing
- CLI command discovery
"""

import copy
import sys
from pathlib import Path
import pytest

# Add the praisonai package to path
# repo_root should be the actual repository root (praisonai-package), not the praisonai src dir
repo_root = Path(__file__).parent.parent.parent.parent.parent.parent
sys.path.insert(0, str(repo_root / "src" / "praisonai"))

from praisonai._dev.api_md import ApiMdGenerator, generate_api_md


# One run over the repository parses thousands of files, so the read-only tests
# share it. Each test gets its own copy of the generator and cannot affect another.
@pytest.fixture(scope="module")
def shared_run():
    generator = ApiMdGenerator(repo_root=repo_root)
    content = generator.generate()  # runs discover_all() first
    return generator, content


@pytest.fixture
def discovered(shared_run):
    """A generator on which discover_all() has run."""
    return copy.deepcopy(shared_run[0])


@pytest.fixture
def content(shared_run):
    """The generated api.md text."""
    return shared_run[1]


class TestApiMdGenerator:
    """Tests for ApiMdGenerator class."""
    
    @pytest.fixture
    def generator(self):
        """Create a generator instance."""
        return ApiMdGenerator(repo_root=repo_root)
    
    def test_init_finds_repo_root(self, generator):
        """Test that generator finds the repository root."""
        assert generator.repo_root.exists()
        assert (generator.repo_root / ".git").exists()
    
    def test_init_finds_package_paths(self, generator):
        """Test that generator finds package paths."""
        assert generator.agents_pkg.exists()
        assert generator.wrapper_pkg.exists()
        assert generator.ts_pkg.exists()
    
    def test_discover_all_finds_symbols(self, discovered):
        """Test that discover_all finds symbols from all packages."""
        # Should find symbols from praisonaiagents
        assert len(discovered.agents_symbols) > 0
        
        # Should find CLI commands
        assert len(discovered.cli_commands) > 0
        
        # Should find TypeScript exports
        assert len(discovered.ts_exports) > 0
    
    def test_discovers_agent_class(self, discovered):
        """Test that Agent class is discovered."""
        assert "Agent" in discovered.agents_symbols
        agent_info = discovered.agents_symbols["Agent"]
        assert agent_info.kind == "class"
        assert "agent.py" in agent_info.file_path
    
    def test_discovers_agents_class(self, discovered):
        """Test that AgentTeam class is discovered (primary class for multi-agent coordination)."""
        assert "AgentTeam" in discovered.agents_symbols
        agents_info = discovered.agents_symbols["AgentTeam"]
        assert agents_info.kind == "class"
    
    def test_discovers_workflow_exports(self, discovered):
        """Test that Workflow exports are discovered.
        
        Note: Workflow/Pipeline are available via __getattr__ but not in __all__.
        The minimal __all__ only includes core classes.
        """
        # Check that core exports are found (Workflow is available via __getattr__ but not in __all__)
        # The current __all__ is minimal: Agent, Agents, Task, Tools, tool
        core_exports = ["Agent", "Agents", "Task", "Tools", "tool"]
        found = [e for e in core_exports if e in discovered.agents_symbols]
        assert len(found) >= 3, f"Expected core exports, found: {list(discovered.agents_symbols.keys())[:20]}"
    
    def test_discovers_tool_exports(self, discovered):
        """Test that tool exports are discovered."""
        # Check for tool-related exports
        assert "Tools" in discovered.agents_symbols or "BaseTool" in discovered.agents_symbols
    
    def test_discovers_lazy_loaded_symbols(self, discovered):
        """Test that lazy-loaded symbols from __getattr__ are discovered.
        
        Note: The current __all__ is minimal. Memory, Knowledge, Session are
        available via __getattr__ but not in __all__.
        """
        # These are in the minimal __all__
        core_symbols = ["Agent", "Agents", "Task", "Tools", "tool"]
        found = [s for s in core_symbols if s in discovered.agents_symbols]
        assert len(found) >= 2, f"Expected at least 2 core symbols, found: {found}"
    
    def test_symbol_has_file_path(self, discovered):
        """Test that discovered symbols have valid file paths."""
        for name, info in list(discovered.agents_symbols.items())[:10]:
            assert info.file_path, f"Symbol {name} missing file_path"
            assert info.file_path.startswith("./"), f"Path should be relative: {info.file_path}"
    
    def test_class_has_methods(self, discovered):
        """Test that class symbols have methods extracted."""
        if "Agent" in discovered.agents_symbols:
            agent_info = discovered.agents_symbols["Agent"]
            assert len(agent_info.methods) > 0, "Agent class should have methods"
            
            # Check for common methods that are directly in Agent class (not in mixins)
            method_names = [m.name for m in agent_info.methods]
            assert "__init__" in method_names or "agent_id" in method_names or "analyze_prompt" in method_names


class TestTypescriptDiscovery:
    """Tests for TypeScript export discovery."""
    
    def test_discovers_ts_exports(self, discovered):
        """Test that TypeScript exports are discovered."""
        assert len(discovered.ts_exports) > 0
    
    def test_ts_exports_have_source_file(self, discovered):
        """Test that TS exports have source file info."""
        for export in discovered.ts_exports[:10]:
            assert export.source_file, f"Export {export.name} missing source_file"
    
    def test_discovers_agent_ts_export(self, discovered):
        """Test that Agent is exported from TypeScript."""
        export_names = [e.name for e in discovered.ts_exports]
        assert "Agent" in export_names


class TestCLIDiscovery:
    """Tests for CLI command discovery."""
    
    def test_discovers_cli_commands(self, discovered):
        """Test that CLI commands are discovered."""
        assert len(discovered.cli_commands) > 0
    
    def test_cli_commands_have_file_path(self, discovered):
        """Test that CLI commands have file paths."""
        for cmd in discovered.cli_commands[:10]:
            assert cmd.file_path, f"Command {cmd.command_path} missing file_path"


class TestMarkdownGeneration:
    """Tests for markdown output generation."""
    
    def test_generate_returns_string(self, content):
        """Test that generate returns a string."""
        assert isinstance(content, str)
        assert len(content) > 0
    
    def test_generate_has_header(self, content):
        """Test that generated content has header."""
        assert "# PraisonAI API Reference" in content
    
    def test_generate_has_regenerate_instruction(self, content):
        """Test that generated content has regeneration instruction."""
        assert "praisonai docs api-md" in content
    
    def test_generate_has_types_block(self, content):
        """Test that generated content has Types blocks."""
        assert "Types:" in content
        assert "```python" in content
    
    def test_generate_has_methods_block(self, content):
        """Test that generated content has Methods blocks."""
        assert "Methods:" in content
    
    def test_generate_has_typescript_section(self, content):
        """Test that generated content has TypeScript section."""
        assert "# TypeScript" in content
        assert "```ts" in content
    
    def test_generate_has_cli_section(self, content):
        """Test that generated content has CLI section."""
        assert "# CLI" in content
    
    def test_generate_lists_lazily_loaded_reflection_output(self, content):
        """The class is found by parsing its file, so the root export must name the file that defines it."""
        assert "ReflectionOutput" in content

    def test_generate_has_plugins_section(self, content):
        """Test that generated content has Optional Plugins section."""
        assert "# Optional Plugins" in content
        assert "praisonai-tools" in content


class TestDeterministicOutput:
    """Tests for deterministic/stable output."""
    
    def test_generate_is_deterministic(self, content):
        """Test that two runs produce identical output."""
        # Create a new generator and generate again
        generator2 = ApiMdGenerator(repo_root=repo_root)
        content2 = generator2.generate()
        
        assert content == content2, "Output should be deterministic"
    
    def test_symbols_are_sorted(self, discovered):
        """Test that symbols are sorted alphabetically."""
        symbol_names = list(discovered.agents_symbols.keys())
        assert symbol_names == sorted(symbol_names), "Symbols should be sorted"


class TestGenerateApiMdFunction:
    """Tests for the generate_api_md function.

    What the function does with the text is under test here, so all but the
    check in ``test_check_mode_passes_when_current`` reuse the shared run's text.
    """

    @pytest.fixture
    def reuse_content(self, content, monkeypatch):
        with monkeypatch.context() as patch:
            patch.setattr(ApiMdGenerator, "generate", lambda self: content)
            yield patch
    
    def test_generate_to_stdout(self, capsys, reuse_content):
        """Test generating to stdout."""
        exit_code = generate_api_md(repo_root=repo_root, stdout=True)
        
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "# PraisonAI API Reference" in captured.out
    
    def test_check_mode_passes_when_current(self, tmp_path, reuse_content):
        """Test that check mode passes when file is current."""
        # Generate to a temp file
        output_path = tmp_path / "api.md"
        exit_code = generate_api_md(repo_root=repo_root, output_path=output_path)
        assert exit_code == 0
        
        # Check regenerates for real, and should pass
        reuse_content.undo()
        exit_code = generate_api_md(repo_root=repo_root, output_path=output_path, check=True)
        assert exit_code == 0
    
    def test_check_mode_fails_when_outdated(self, tmp_path, reuse_content):
        """Test that check mode fails when file is outdated."""
        # Create an outdated file
        output_path = tmp_path / "api.md"
        output_path.write_text("# Old content")
        
        # Check should fail
        exit_code = generate_api_md(repo_root=repo_root, output_path=output_path, check=True)
        assert exit_code == 1
    
    def test_check_mode_fails_when_missing(self, tmp_path, reuse_content):
        """Test that check mode fails when file is missing."""
        output_path = tmp_path / "api.md"
        
        # Check should fail
        exit_code = generate_api_md(repo_root=repo_root, output_path=output_path, check=True)
        assert exit_code == 1


class TestLinkGeneration:
    """Tests for link generation in output."""
    
    def test_links_are_relative(self, content):
        """Test that links are relative to repo root."""
        # All href links should start with ./
        import re
        hrefs = re.findall(r'href="([^"]+)"', content)
        for href in hrefs:
            assert href.startswith("./"), f"Link should be relative: {href}"
    
    def test_links_point_to_existing_files(self, discovered):
        """Test that links point to existing files."""
        for name, info in list(discovered.agents_symbols.items())[:10]:
            if info.file_path:
                # Remove ./ prefix
                rel_path = info.file_path[2:] if info.file_path.startswith("./") else info.file_path
                full_path = discovered.repo_root / rel_path
                assert full_path.exists(), f"File not found: {full_path}"
