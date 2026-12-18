"""Tests for Agent Skills parser."""

from pathlib import Path
import tempfile


class TestParseFrontmatter:
    """Tests for parse_frontmatter function."""
    
    def test_parse_valid_frontmatter(self):
        """Test parsing valid YAML frontmatter."""
        from praisonaiagents.skills.parser import parse_frontmatter
        
        content = """---
name: test-skill
description: A test skill for unit testing
---

# Test Skill

Instructions go here.
"""
        metadata, body = parse_frontmatter(content)
        
        assert metadata["name"] == "test-skill"
        assert metadata["description"] == "A test skill for unit testing"
        assert "# Test Skill" in body
    
    def test_parse_frontmatter_with_optional_fields(self):
        """Test parsing frontmatter with all optional fields."""
        from praisonaiagents.skills.parser import parse_frontmatter
        
        content = """---
name: pdf-processing
description: Extract text from PDFs
license: Apache-2.0
compatibility: Requires pypdf
allowed-tools: Read Grep
metadata:
  author: test-org
  version: "1.0"
---

Body content.
"""
        metadata, body = parse_frontmatter(content)
        
        assert metadata["name"] == "pdf-processing"
        assert metadata["license"] == "Apache-2.0"
        assert metadata["compatibility"] == "Requires pypdf"
        assert metadata["allowed-tools"] == "Read Grep"
        assert metadata["metadata"]["author"] == "test-org"
        assert metadata["metadata"]["version"] == "1.0"
    
    def test_parse_frontmatter_missing_opening_delimiter(self):
        """Test error when frontmatter doesn't start with ---."""
        from praisonaiagents.skills.parser import parse_frontmatter
        from praisonaiagents.skills.models import ParseError
        
        content = """name: test-skill
description: Missing opening delimiter
---

Body content.
"""
        try:
            parse_frontmatter(content)
            assert False, "Should have raised ParseError"
        except ParseError as e:
            assert "must start with" in str(e).lower() or "---" in str(e)
    
    def test_parse_frontmatter_missing_closing_delimiter(self):
        """Test error when frontmatter is not closed."""
        from praisonaiagents.skills.parser import parse_frontmatter
        from praisonaiagents.skills.models import ParseError
        
        content = """---
name: test-skill
description: Missing closing delimiter

Body content without closing delimiter.
"""
        try:
            parse_frontmatter(content)
            assert False, "Should have raised ParseError"
        except ParseError as e:
            assert "closed" in str(e).lower() or "---" in str(e)
    
    def test_parse_frontmatter_invalid_yaml(self):
        """Test error when YAML is invalid."""
        from praisonaiagents.skills.parser import parse_frontmatter
        from praisonaiagents.skills.models import ParseError
        
        content = """---
name: test-skill
description: [invalid yaml
  - missing bracket
---

Body content.
"""
        try:
            parse_frontmatter(content)
            assert False, "Should have raised ParseError"
        except ParseError as e:
            assert "yaml" in str(e).lower() or "invalid" in str(e).lower()
    
    def test_parse_frontmatter_empty_body(self):
        """Test parsing when body is empty."""
        from praisonaiagents.skills.parser import parse_frontmatter
        
        content = """---
name: test-skill
description: A skill with no body
---
"""
        metadata, body = parse_frontmatter(content)
        
        assert metadata["name"] == "test-skill"
        assert body.strip() == ""


class TestFindSkillMd:
    """Tests for find_skill_md function."""
    
    def test_find_skill_md_uppercase(self):
        """Test finding SKILL.md (uppercase)."""
        from praisonaiagents.skills.parser import find_skill_md
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            skill_md = skill_dir / "SKILL.md"
            skill_md.write_text("---\nname: test\ndescription: test\n---\n")
            
            result = find_skill_md(skill_dir)
            
            assert result is not None
            assert result.name == "SKILL.md"
    
    def test_find_skill_md_lowercase(self):
        """Test finding skill.md (lowercase) as fallback."""
        from praisonaiagents.skills.parser import find_skill_md
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            skill_md = skill_dir / "skill.md"
            skill_md.write_text("---\nname: test\ndescription: test\n---\n")
            
            result = find_skill_md(skill_dir)
            
            assert result is not None
            # On case-insensitive filesystems (macOS), SKILL.md may match skill.md
            assert result.name.lower() == "skill.md"
    
    def test_find_skill_md_prefers_uppercase(self):
        """Test that SKILL.md is preferred over skill.md."""
        from praisonaiagents.skills.parser import find_skill_md
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            (skill_dir / "SKILL.md").write_text("uppercase")
            (skill_dir / "skill.md").write_text("lowercase")
            
            result = find_skill_md(skill_dir)
            
            assert result is not None
            assert result.name == "SKILL.md"
    
    def test_find_skill_md_not_found(self):
        """Test returning None when no SKILL.md exists."""
        from praisonaiagents.skills.parser import find_skill_md
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir)
            
            result = find_skill_md(skill_dir)
            
            assert result is None


class TestReadProperties:
    """Tests for read_properties function."""
    
    def test_read_properties_valid_skill(self):
        """Test reading properties from a valid skill directory."""
        from praisonaiagents.skills.parser import read_properties
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "test-skill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("""---
name: test-skill
description: A test skill for unit testing
---

# Test Skill
""")
            
            props = read_properties(skill_dir)
            
            assert props.name == "test-skill"
            assert props.description == "A test skill for unit testing"
    
    def test_read_properties_with_all_fields(self):
        """Test reading properties with all optional fields."""
        from praisonaiagents.skills.parser import read_properties
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "pdf-skill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("""---
name: pdf-skill
description: Process PDF files
license: MIT
compatibility: Requires pypdf
allowed-tools: Read Write
metadata:
  author: test
  version: "2.0"
---

Instructions.
""")
            
            props = read_properties(skill_dir)
            
            assert props.name == "pdf-skill"
            assert props.license == "MIT"
            assert props.compatibility == "Requires pypdf"
            assert props.allowed_tools == "Read Write"
            assert props.metadata["author"] == "test"

    def test_read_properties_missing_skill_md(self):
        """Test error when SKILL.md is missing."""
        from praisonaiagents.skills.parser import read_properties
        from praisonaiagents.skills.models import ParseError
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "empty-skill"
            skill_dir.mkdir()
            
            try:
                read_properties(skill_dir)
                assert False, "Should have raised ParseError"
            except ParseError as e:
                assert "not found" in str(e).lower() or "skill.md" in str(e).lower()
    
    def test_read_properties_missing_name(self):
        """Test error when name field is missing."""
        from praisonaiagents.skills.parser import read_properties
        from praisonaiagents.skills.models import ValidationError
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "no-name"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("""---
description: Missing name field
---

Body.
""")
            
            try:
                read_properties(skill_dir)
                assert False, "Should have raised ValidationError"
            except ValidationError as e:
                assert "name" in str(e).lower()
    
    def test_read_properties_missing_description(self):
        """Test error when description field is missing."""
        from praisonaiagents.skills.parser import read_properties
        from praisonaiagents.skills.models import ValidationError
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "no-desc"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("""---
name: no-desc
---

Body.
""")
            
            try:
                read_properties(skill_dir)
                assert False, "Should have raised ValidationError"
            except ValidationError as e:
                assert "description" in str(e).lower()
    
    def test_read_properties_with_automation(self):
        """Test reading an automation block from metadata.praisonai.automation."""
        from praisonaiagents.skills.parser import read_properties

        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "morning-brief"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("""---
name: morning-brief
description: Summarise my day.
metadata:
  praisonai:
    automation:
      schedule: "cron:0 8 * * mon-fri"
      deliver: "origin"
      prompt: "Give me today's brief."
---

Body.
""")

            props = read_properties(skill_dir)

            assert props.automation is not None
            assert props.automation.schedule == "cron:0 8 * * mon-fri"
            assert props.automation.deliver == "origin"
            assert props.automation.prompt == "Give me today's brief."

    def test_read_properties_without_automation(self):
        """Test that automation is None when not declared."""
        from praisonaiagents.skills.parser import read_properties

        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "plain"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("""---
name: plain
description: No automation here.
---

Body.
""")

            props = read_properties(skill_dir)

            assert props.automation is None

    def test_read_properties_utf8_encoding(self):
        """Test reading UTF-8 encoded SKILL.md files.
        
        Regression test for Windows encoding issues (Issue #1695).
        Verifies that skills with non-ASCII characters load correctly.
        """
        from praisonaiagents.skills.parser import read_properties
        
        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "utf8-skill"
            skill_dir.mkdir()
            
            # Create SKILL.md with various UTF-8 characters
            utf8_content = """---
name: utf8-test
description: UTF-8 encoding test — quality — verification
license: MIT
compatibility: Supports café files → résumé processing
metadata:
  author: "José María"
  notes: "Handles naïve input with émphasis"
---

# UTF-8 Test Skill

This skill demonstrates UTF-8 character handling:
- Em dash: —
- Smart quotes: "hello" and 'world' 
- Arrow: →
- Accented chars: café, naïve, résumé
- Emoji: 🔥 📝 ✨

Works with internationalization!
"""
            
            # Explicitly write as UTF-8 to simulate real-world scenario
            with open(skill_dir / "SKILL.md", 'w', encoding='utf-8') as f:
                f.write(utf8_content)
            
            # Test that parsing works without UnicodeDecodeError
            props = read_properties(skill_dir)
            
            # Verify UTF-8 characters are preserved correctly
            assert props.name == "utf8-test"
            assert "—" in props.description  # em dash
            assert "café" in props.compatibility  # accented character
            assert "résumé" in props.compatibility  # accented character
            assert "José María" in props.metadata["author"]  # accented characters
            assert "naïve" in props.metadata["notes"]  # accented character
            assert "émphasis" in props.metadata["notes"]  # accented character

    def test_read_properties_utf8_bom(self):
        """A SKILL.md saved as UTF-8 with a byte order mark (Windows Notepad,
        PowerShell 5 ``Out-File -Encoding utf8``) still loads."""
        from praisonaiagents.skills.parser import read_properties

        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "bom-skill"
            skill_dir.mkdir()
            content = "---\nname: bom-skill\ndescription: Saved with a BOM\n---\n\n# Body\n"
            with open(skill_dir / "SKILL.md", "w", encoding="utf-8-sig") as f:
                f.write(content)

            props = read_properties(skill_dir)

            assert props.name == "bom-skill"
            assert props.description == "Saved with a BOM"


class TestReadPropertiesAutomation:
    """Tests for parsing the optional automation frontmatter block."""

    def test_read_properties_parses_automation(self):
        from praisonaiagents.skills.parser import read_properties

        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "morning-brief"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("""---
name: morning-brief
description: Summarise my calendar and unread priorities for the day.
metadata:
  praisonai:
    automation:
      schedule: "cron:0 8 * * mon-fri"
      deliver: "origin"
      prompt: "Give me today's brief."
---

# Morning Brief
""")

            props = read_properties(skill_dir)

            assert props.automation is not None
            assert props.automation.schedule == "cron:0 8 * * mon-fri"
            assert props.automation.deliver == "origin"
            assert props.automation.prompt == "Give me today's brief."

    def test_read_properties_no_automation_defaults_none(self):
        from praisonaiagents.skills.parser import read_properties

        with tempfile.TemporaryDirectory() as tmpdir:
            skill_dir = Path(tmpdir) / "plain-skill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("""---
name: plain-skill
description: A skill with no automation block.
metadata:
  author: test-org
---

# Plain Skill
""")

            props = read_properties(skill_dir)

            assert props.automation is None
            assert props.metadata["author"] == "test-org"
