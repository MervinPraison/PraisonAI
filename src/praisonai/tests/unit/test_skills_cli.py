"""
Unit tests for Skills CLI feature.

Tests for:
- Skills create command with all arguments
- AI-generated SKILL.md content
- Template fallback when no API key
- scripts/skill.py auto-generation
- Anthropic Skills API integration
"""

import os
import sys
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


@pytest.fixture(autouse=True)
def _no_live_ai(monkeypatch):
    """create_skill() defaults to use_ai=True and calls a model whenever one of
    these keys is set. In CI a key is set but the network is blocked, so the
    call is retried until pytest's 60 s timeout (F-23). Tests that want the AI
    path mock it and set a key themselves."""
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)


class TestSkillsCreateCommand:
    """Tests for skills create command."""
    
    def test_create_skill_basic(self):
        """Test basic skill creation with name and description."""
        from praisonai.cli.features.skills import SkillsHandler
        
        handler = SkillsHandler(verbose=False)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_path = handler.create_skill(
                name="test-skill",
                description="A test skill",
                output_dir=tmpdir
            )
            
            assert Path(skill_path).exists()
            assert (Path(skill_path) / "SKILL.md").exists()
            assert (Path(skill_path) / "scripts").is_dir()
            assert (Path(skill_path) / "references").is_dir()
            assert (Path(skill_path) / "assets").is_dir()
    
    def test_create_skill_with_author(self):
        """Test skill creation with author metadata."""
        from praisonai.cli.features.skills import SkillsHandler
        
        handler = SkillsHandler(verbose=False)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_path = handler.create_skill(
                name="test-skill",
                description="A test skill",
                output_dir=tmpdir,
                author="test-author"
            )
            
            skill_md = (Path(skill_path) / "SKILL.md").read_text()
            assert "author: test-author" in skill_md
    
    def test_create_skill_with_license(self):
        """Test skill creation with license."""
        from praisonai.cli.features.skills import SkillsHandler
        
        handler = SkillsHandler(verbose=False)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_path = handler.create_skill(
                name="test-skill",
                description="A test skill",
                output_dir=tmpdir,
                license="MIT"
            )
            
            skill_md = (Path(skill_path) / "SKILL.md").read_text()
            assert "license: MIT" in skill_md
    
    def test_create_skill_with_compatibility(self):
        """Test skill creation with compatibility info."""
        from praisonai.cli.features.skills import SkillsHandler
        
        handler = SkillsHandler(verbose=False)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_path = handler.create_skill(
                name="test-skill",
                description="A test skill",
                output_dir=tmpdir,
                compatibility="Works with Python 3.8+"
            )
            
            skill_md = (Path(skill_path) / "SKILL.md").read_text()
            assert "compatibility: Works with Python 3.8+" in skill_md
    
    def test_create_skill_template_mode(self):
        """Test skill creation in template-only mode (no AI)."""
        from praisonai.cli.features.skills import SkillsHandler
        
        handler = SkillsHandler(verbose=False)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_path = handler.create_skill(
                name="test-skill",
                description="A test skill",
                output_dir=tmpdir,
                template=True  # Force template mode
            )
            
            skill_md = (Path(skill_path) / "SKILL.md").read_text()
            # Template should have placeholder content
            assert "# Test Skill" in skill_md or "# test-skill" in skill_md.lower()


class TestSkillsAIGeneration:
    """Tests for AI-generated skill content."""
    
    def test_ai_generation_with_api_key(self):
        """Test AI generation when API key is available."""
        from praisonai.cli.features.skills import SkillsHandler
        
        handler = SkillsHandler(verbose=False)
        
        # Mock the LLM call
        with patch.object(handler, '_generate_skill_content_with_ai') as mock_ai:
            mock_ai.return_value = {
                "skill_md": (
                    "---\nname: ai-skill\ndescription: An AI-generated skill\n---\n\n"
                    "# AI Generated\n\nAI content here"
                ),
                "skill_py": "def process():\n    pass"
            }
            
            with tempfile.TemporaryDirectory() as tmpdir:
                # Set API key
                with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
                    skill_path = handler.create_skill(
                        name="ai-skill",
                        description="An AI-generated skill",
                        output_dir=tmpdir,
                        use_ai=True
                    )
                    
                    # Should have called AI generation
                    mock_ai.assert_called_once()
                    assert "AI content here" in (Path(skill_path) / "SKILL.md").read_text()
    
    def test_fallback_to_template_without_api_key(self):
        """Test fallback to template when no API key."""
        from praisonai.cli.features.skills import SkillsHandler
        
        handler = SkillsHandler(verbose=False)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Remove API keys
            env_without_keys = {k: v for k, v in os.environ.items() 
                               if 'API_KEY' not in k.upper()}
            
            with patch.dict(os.environ, env_without_keys, clear=True):
                skill_path = handler.create_skill(
                    name="fallback-skill",
                    description="A fallback skill",
                    output_dir=tmpdir,
                    use_ai=True  # Request AI but no key available
                )
                
                # Should still create skill with template
                assert Path(skill_path).exists()
                assert (Path(skill_path) / "SKILL.md").exists()


class TestSkillsScriptGeneration:
    """Tests for scripts/skill.py auto-generation."""
    
    def test_generate_skill_script(self):
        """Test that scripts/skill.py is generated when requested."""
        from praisonai.cli.features.skills import SkillsHandler
        
        handler = SkillsHandler(verbose=False)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_path = handler.create_skill(
                name="script-skill",
                description="A skill with script",
                output_dir=tmpdir,
                generate_script=True
            )
            
            script_path = Path(skill_path) / "scripts" / "skill.py"
            assert script_path.exists()
            
            script_content = script_path.read_text()
            assert "def " in script_content  # Has at least one function


class TestSkillsCLIArguments:
    """Tests for CLI argument parsing."""
    
    def test_output_dir_argument(self):
        """Test --output-dir argument is recognized."""
        from praisonai.cli.features.skills import add_skills_parser
        import argparse
        
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='skills_command')
        add_skills_parser(subparsers)
        
        # Test with --output-dir
        args = parser.parse_args(['create', '--name', 'test', '--output-dir', '/tmp/test'])
        assert args.output_dir == '/tmp/test'
    
    def test_author_argument(self):
        """Test --author argument is recognized."""
        from praisonai.cli.features.skills import add_skills_parser
        import argparse
        
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='skills_command')
        add_skills_parser(subparsers)
        
        args = parser.parse_args(['create', '--name', 'test', '--author', 'myteam'])
        assert args.author == 'myteam'
    
    def test_license_argument(self):
        """Test --license argument is recognized."""
        from praisonai.cli.features.skills import add_skills_parser
        import argparse
        
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='skills_command')
        add_skills_parser(subparsers)
        
        args = parser.parse_args(['create', '--name', 'test', '--license', 'MIT'])
        assert args.license == 'MIT'
    
    def test_compatibility_argument(self):
        """Test --compatibility argument is recognized."""
        from praisonai.cli.features.skills import add_skills_parser
        import argparse
        
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='skills_command')
        add_skills_parser(subparsers)
        
        args = parser.parse_args(['create', '--name', 'test', '--compatibility', 'Python 3.8+'])
        assert args.compatibility == 'Python 3.8+'
    
    def test_template_argument(self):
        """Test --template argument is recognized."""
        from praisonai.cli.features.skills import add_skills_parser
        import argparse
        
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='skills_command')
        add_skills_parser(subparsers)
        
        args = parser.parse_args(['create', '--name', 'test', '--template'])
        assert args.template == True
    
    def test_prompt_argument_for_ai_generation(self):
        """Test prompt argument for AI generation."""
        from praisonai.cli.features.skills import add_skills_parser
        import argparse
        
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest='skills_command')
        add_skills_parser(subparsers)
        
        # Prompt can be positional or via --description
        args = parser.parse_args(['create', '--name', 'test', '--description', 'Process CSV files'])
        assert args.description == 'Process CSV files'


class TestMultiAgentCLI:
    """Tests for multi-agent CLI command."""
    
    def test_agents_command_exists(self):
        """Test that agents command is recognized."""
        # This will be implemented after skills fixes
        pass
    
    def test_define_multiple_agents(self):
        """Test defining multiple agents with instructions and tools."""
        # This will be implemented after skills fixes
        pass


class TestAnthropicSkillsAPI:
    """Tests for Anthropic Skills API integration."""
    
    def test_upload_skill_command(self):
        """Test uploading skill to Anthropic."""
        # This will be implemented after skills fixes
        pass
    
    def test_list_skills_command(self):
        """Test listing skills from Anthropic."""
        # This will be implemented after skills fixes
        pass


class TestBasicSkillMutatorPending:
    """Tests for BasicSkillMutator pending-skill listing and approval safety."""

    def test_stray_dir_without_skill_md_not_listed_or_approvable(self):
        """A pending dir lacking SKILL.md must not be surfaced or approvable."""
        from praisonai.tools.skill_manage import BasicSkillMutator

        with tempfile.TemporaryDirectory() as tmpdir:
            mutator = BasicSkillMutator(skills_dir=tmpdir)

            stray = Path(tmpdir) / "pending" / "stray"
            stray.mkdir(parents=True)

            assert "stray" not in [p["name"] for p in mutator.list_pending()]

            result = mutator.approve("stray")
            assert "SKILL.md" in result
            assert not (Path(tmpdir) / "stray").exists()

    def test_valid_pending_create_listed_and_approvable(self):
        """A real pending create (with SKILL.md) remains listable and approvable."""
        from praisonai.tools.skill_manage import BasicSkillMutator

        with tempfile.TemporaryDirectory() as tmpdir:
            mutator = BasicSkillMutator(skills_dir=tmpdir)
            mutator.create("good", "hello", propose=True)

            assert "good" in [p["name"] for p in mutator.list_pending()]

            result = mutator.approve("good")
            assert "approved" in result.lower()
            assert (Path(tmpdir) / "good" / "SKILL.md").exists()

    def test_malformed_proposal_treated_as_create(self):
        """Unreadable .proposal.json should not break approve(); fall back to create."""
        from praisonai.tools.skill_manage import BasicSkillMutator

        with tempfile.TemporaryDirectory() as tmpdir:
            mutator = BasicSkillMutator(skills_dir=tmpdir)
            mutator.create("broken", "hi", propose=True)

            (Path(tmpdir) / "pending" / "broken" / ".proposal.json").write_text("{not json")

            assert "broken" in [p["name"] for p in mutator.list_pending()]
            result = mutator.approve("broken")
            assert "approved" in result.lower()

    def test_malformed_proposal_without_skill_md_not_approvable(self):
        """A dir with malformed .proposal.json but no SKILL.md must be rejected."""
        from praisonai.tools.skill_manage import BasicSkillMutator

        with tempfile.TemporaryDirectory() as tmpdir:
            mutator = BasicSkillMutator(skills_dir=tmpdir)

            stray = Path(tmpdir) / "pending" / "stray"
            stray.mkdir(parents=True)
            (stray / ".proposal.json").write_text("{not json")

            assert "stray" not in [p["name"] for p in mutator.list_pending()]

            result = mutator.approve("stray")
            assert "SKILL.md" in result
            assert not (Path(tmpdir) / "stray").exists()
