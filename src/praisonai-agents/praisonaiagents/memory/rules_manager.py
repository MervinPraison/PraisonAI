"""
Rules Manager for PraisonAI Agents.

Provides persistent rules/instructions support similar to:
- Cursor (.cursor/rules/*.mdc)
- Windsurf (.windsurf/rules/)
- Claude Code (CLAUDE.md, .claude/rules/)
- Codex CLI (AGENTS.md)
- Gemini CLI (GEMINI.md)

Features:
- Auto-discovery of root instruction files (CLAUDE.md, AGENTS.md, etc.)
- Git root discovery for monorepo support
- @Import syntax for including other files
- Local override files (CLAUDE.local.md)
- Multiple activation modes (always, glob, manual, ai_decision)
- Character limits for context window management
- Symlink support for shared rules

Storage Structure:
    .praisonai/rules/
    ├── global.md           # Always applied (global)
    ├── python.md           # Glob: **/*.py
    ├── testing.md          # Glob: **/*.test.*
    └── security.md         # Activation: manual (@security)

Rule File Format (YAML frontmatter + Markdown):
    ---
    description: Python coding guidelines
    globs: ["**/*.py", "**/*.pyx"]
    activation: always  # always, glob, manual, ai_decision
    priority: 10
    ---
    
    # Python Guidelines
    - Use type hints
    - Follow PEP 8
"""

import os
import posixpath
import re
import fnmatch
import logging
from praisonaiagents._logging import get_logger
import subprocess
from pathlib import Path
from ..utils.safe_path import safe_child
from typing import Any, Dict, List, Optional, Literal, Callable, Union
from dataclasses import dataclass, field

logger = get_logger(__name__)


def _is_missing(path: str) -> bool:
    """True only when nothing exists at ``path``.

    Most places a rule could live are empty and every new agent looks at all
    of them. One ``os.stat`` on a string settles that without building
    ``pathlib`` objects. Any other outcome, such as a permission error, returns
    False so the normal loading code decides what to do.
    """
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except (OSError, ValueError):
        pass
    return False


def _resolve(path: Path) -> Path:
    """``path.resolve()``, skipping the walk when ``path`` is the current directory.

    POSIX ``getcwd`` never contains symlinks, and agents default to it.
    """
    try:
        if os.name == "posix" and str(path) == os.getcwd():
            return path
    except OSError:
        pass  # The current directory was deleted; ``path`` may still be fine.
    return path.resolve()


def _class_end(pattern: str, i: int) -> int:
    """Index of the "]" closing the fnmatch class opened at pattern[i], or -1."""
    j = i + 1
    if j < len(pattern) and pattern[j] == "!":
        j += 1
    if j < len(pattern) and pattern[j] == "]":
        j += 1
    return pattern.find("]", j)


def _split_glob(pattern: str) -> List[str]:
    """Split a glob on "/" outside of ``[...]`` classes."""
    parts, current, i = [], [], 0
    while i < len(pattern):
        char = pattern[i]
        end = _class_end(pattern, i) if char == "[" else -1
        if end != -1:
            current.append(pattern[i : end + 1])
            i = end + 1
            continue
        if char == "/":
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        i += 1
    parts.append("".join(current))
    return parts


def _segment_regex(segment: str) -> "re.Pattern[str]":
    """Translate one path segment of a rule glob; nothing in it matches ``/``.

    ``[...]`` classes are translated by ``fnmatch`` itself so ``!`` and
    reversed ranges behave as they do there.
    """
    out = []
    i, n = 0, len(segment)
    while i < n:
        if segment[i] == "*":
            out.append("[^/]*")
            while i < n and segment[i] == "*":
                i += 1
        elif segment[i] == "?":
            out.append("[^/]")
            i += 1
        elif segment[i] == "[":
            j = _class_end(segment, i)
            if j == -1:
                out.append(re.escape("["))
                i += 1
                continue
            translated = re.fullmatch(
                r"\(\?s:(.*)\)\\[Zz]", fnmatch.translate(segment[i : j + 1]), re.S
            )
            out.append("(?!/)" + (translated.group(1) if translated else "(?!)"))
            i = j + 1
        else:
            out.append(re.escape(segment[i]))
            i += 1
    return re.compile("".join(out), re.DOTALL)


def _glob_matches_path(pattern: List[str], path: str, *, allow_suffix: bool) -> bool:
    """Match a recursive rule glob against a path.

    A ``**`` segment spans zero or more directories (one or more when it ends
    the pattern); every other segment matches exactly one path segment. The
    table below is filled once per path, so repeated ``**`` segments cannot
    backtrack exponentially. Callers fold case and separators.
    """
    segments: List[Any] = []
    for part in pattern:
        if part == "**":
            # "**/**/" spans the same directories as "**/".
            if not segments or segments[-1] != "**":
                segments.append("**")
        else:
            segments.append(_segment_regex(part))
    parts = path.split("/")
    k, m = len(segments), len(parts)
    # tail[j]: segments[i:] match parts[j:]; filled for i from k down to 0.
    tail = [j == m for j in range(m + 1)]
    for i in range(k - 1, -1, -1):
        segment = segments[i]
        row = [False] * (m + 1)
        for j in range(m, -1, -1):
            if segment == "**":
                skip = tail[j] and i + 1 < k
                row[j] = skip or (j < m and (row[j + 1] or tail[j + 1]))
            else:
                row[j] = j < m and tail[j + 1] and bool(segment.fullmatch(parts[j]))
        tail = row
    return any(tail) if allow_suffix else tail[0]


def _is_absolute_glob_path(path: str) -> bool:
    return path.startswith("/") or bool(re.match(r"^[A-Za-z]:/", path))

@dataclass
class Rule:
    """A single rule with metadata and content."""
    name: str
    content: str
    description: str = ""
    globs: List[str] = field(default_factory=list)
    activation: Literal["always", "glob", "manual", "ai_decision"] = "always"
    priority: int = 0
    file_path: Optional[str] = None
    
    def matches_file(self, file_path: str) -> bool:
        """Check if this rule applies to a file path."""
        return self._matches_file(file_path)

    def _matches_file(
        self, file_path: str, workspace_path: Optional[Path] = None
    ) -> bool:
        """Check if this rule matches a given file path."""
        if self.activation == "always":
            return True
        if self.activation == "manual":
            return False  # Only activated via @mention
        if self.activation == "glob" and self.globs:
            normalized = file_path.replace("\\", "/")
            for pattern in self.globs:
                if "**" not in pattern:
                    if fnmatch.fnmatch(file_path, pattern):
                        return True
                    continue
                # Fold separators and case the way fnmatch's normcase does,
                # so Windows-style rules keep matching Windows paths.
                recursive = pattern.replace("\\", "/")
                candidate = normalized
                absolute_pattern = _is_absolute_glob_path(recursive)
                absolute_path = _is_absolute_glob_path(candidate)
                if absolute_path and workspace_path is not None and not absolute_pattern:
                    try:
                        candidate = os.path.relpath(file_path, workspace_path).replace("\\", "/")
                    except ValueError:
                        # A Windows file on another drive has no workspace-relative path.
                        continue
                candidate = posixpath.normpath(candidate)
                if os.path.normcase("A") == "a":
                    recursive, candidate = recursive.lower(), candidate.lower()
                # A recursive pattern like "**/*.py" should also match a bare
                # filename ("foo.py"); match the basename against the pattern
                # tail so path-less references still activate the rule. A path
                # with directories must match the directories in the pattern.
                if "**/" in recursive and "/" not in normalized:
                    tail = recursive.split("**/", 1)[1]
                    if fnmatch.fnmatch(candidate, tail):
                        return True
                segments = _split_glob(recursive)
                # "**" inside a segment ("src/**.py") is not a directory
                # wildcard; keep fnmatch's matching for it as before, and
                # still match any standalone "**" segments below.
                if any("**" in part and part != "**" for part in segments):
                    if fnmatch.fnmatch(candidate, recursive):
                        return True
                # Without a workspace, preserve direct matching of absolute
                # references by suffix. Relative paths always have a root.
                if _glob_matches_path(
                    segments,
                    candidate,
                    allow_suffix=absolute_path and workspace_path is None and not absolute_pattern,
                ):
                    return True
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "content": self.content,
            "description": self.description,
            "globs": self.globs,
            "activation": self.activation,
            "priority": self.priority,
            "file_path": self.file_path
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Rule':
        return cls(**data)

class RulesManager:
    """
    Manages rules/instructions for AI agents.
    
    Supports multiple rule sources:
    - Global rules (~/.praisonai/rules/)
    - Workspace rules (.praisonai/rules/)
    - Subdirectory rules (subdir/.praisonai/rules/)
    - Root instruction files (CLAUDE.md, AGENTS.md, GEMINI.md, .cursorrules, .windsurfrules)
    
    Example:
        ```python
        rules = RulesManager(workspace_path="/path/to/project")
        
        # Get all active rules
        active_rules = rules.get_active_rules()
        
        # Get rules for specific file
        python_rules = rules.get_rules_for_file("src/main.py")
        
        # Get manually invoked rule
        security_rule = rules.get_rule_by_name("security")
        
        # Build context string for LLM
        context = rules.build_rules_context(file_path="src/main.py")
        ```
    """
    
    from ..paths import DEFAULT_DIR_NAME as _DIR_NAME
    RULES_DIR_NAME = f"{_DIR_NAME}/rules"
    SUPPORTED_EXTENSIONS = [".md", ".mdc", ".txt"]
    
    # Root-level instruction files (like Claude, Codex, Gemini, Cursor, Windsurf)
    ROOT_INSTRUCTION_FILES = [
        "CLAUDE.md",        # Claude Code memory file
        "CLAUDE.local.md",  # Claude Code local overrides (gitignored)
        "AGENTS.md",        # OpenAI Codex CLI instructions
        "GEMINI.md",        # Gemini CLI memory file
        ".cursorrules",     # Cursor legacy rules (deprecated but supported)
        ".windsurfrules",   # Windsurf legacy rules
        "PRAISON.md",       # PraisonAI native instructions
        "PRAISON.local.md", # PraisonAI local overrides (gitignored)
    ]
    
    # Additional rules directories to discover (like Claude, Windsurf)
    ADDITIONAL_RULES_DIRS = [
        ".claude/rules",     # Claude Code modular rules
        ".windsurf/rules",   # Windsurf rules
        ".cursor/rules",     # Cursor rules
    ]
    
    # Maximum characters per rule (like Windsurf's 12000 limit)
    MAX_RULE_CHARS = 12000
    
    # Import pattern for @path/to/file syntax. "@" comes first, before the
    # backtick check, so the regex engine can jump straight to each "@".
    IMPORT_PATTERN = re.compile(r'@(?<!`@)((?:~/)?[\w./-]+)(?!`)')
    
    def __init__(
        self,
        workspace_path: Optional[str] = None,
        global_rules_path: Optional[str] = None,
        verbose: int = 0
    ):
        """
        Initialize RulesManager.
        
        Args:
            workspace_path: Path to workspace/project root
            global_rules_path: Path to global rules (default: ~/.praisonai/rules)
            verbose: Verbosity level
        """
        self.workspace_path = Path(workspace_path) if workspace_path else Path.cwd()
        if global_rules_path:
            self.global_rules_path = Path(global_rules_path)
        else:
            from ..paths import get_rules_dir
            self.global_rules_path = get_rules_dir()
        self.verbose = verbose
        
        self._rules: Dict[str, Rule] = {}
        self._extra_rule_files: List[str] = []
        # Bumped on every change to the loaded rules so callers that cache a
        # prompt built from them (e.g. Agent) know when to rebuild it.
        self._revision = 0
        self._source_stats: Dict[str, tuple] = {}
        self._import_paths: set = set()
        self._load_all_rules()
    
    def _log(self, msg: str, level: int = logging.INFO):
        """Log message if verbose."""
        if self.verbose >= 1:
            logger.log(level, msg)
    
    def _find_git_root(self, start_path: Optional[Path] = None) -> Optional[Path]:
        """
        Find the git repository root from a starting path.
        
        Uses pure Python (no gitpython dependency) for performance.
        Worktrees and submodules are covered by the walk-up (their ``.git``
        is a file). ``git`` is only invoked when GIT_DIR/GIT_WORK_TREE is set.
        
        Args:
            start_path: Starting path (defaults to workspace_path)
            
        Returns:
            Path to git root, or None if not in a git repo
        """
        start = start_path or self.workspace_path
        
        # Method 1: Walk up looking for .git directory (fastest, no subprocess)
        current = str(_resolve(Path(start)))
        parent = os.path.dirname(current)
        while current != parent:
            git_dir = os.path.join(current, ".git")
            if not _is_missing(git_dir) and Path(git_dir).exists():
                return Path(current)
            current, parent = parent, os.path.dirname(parent)
        
        # Method 2: Only GIT_DIR/GIT_WORK_TREE can locate a repo without a
        # .git on disk; otherwise rev-parse would fail too (~9 ms per agent).
        if not (os.environ.get("GIT_DIR") or os.environ.get("GIT_WORK_TREE")):
            return None
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=str(start),
                capture_output=True,
                text=True,
                timeout=2  # Prevent hanging
            )
            if result.returncode == 0:
                return Path(result.stdout.strip())
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            pass
        
        return None
    
    def _process_imports(self, content: str, base_path: Path, depth: int = 0) -> str:
        """
        Process @import syntax in rule content.
        
        Supports:
        - @path/to/file - Import relative to workspace
        - @~/path/to/file - Import from home directory
        - @./path/to/file - Import relative to current file
        
        Args:
            content: Rule content with potential @imports
            base_path: Base path for relative imports
            depth: Current recursion depth (max 5 to prevent loops)
            
        Returns:
            Content with imports resolved
        """
        if depth > 5:
            self._log("Import depth exceeded (max 5), stopping", logging.WARNING)
            return content
        
        def replace_import(match):
            import_path = match.group(1)
            
            # Skip if it looks like a mention (@username) or package (@org/pkg)
            if "/" not in import_path and "." not in import_path:
                return match.group(0)
            
            # Resolve path
            if import_path.startswith("~/"):
                file_path = Path.home() / import_path[2:]
            elif import_path.startswith("./"):
                file_path = base_path / import_path[2:]
            else:
                file_path = self.workspace_path / import_path
            
            # Try with and without .md extension
            if not file_path.exists() and not file_path.suffix:
                file_path = file_path.with_suffix(".md")
            
            if file_path.exists() and file_path.is_file():
                if not self._import_allowed(file_path, import_path, base_path):
                    logger.warning("Rules @import %r refused: %s is outside the workspace.",
                                   import_path, file_path)
                    return match.group(0)
                try:
                    self._import_paths.add(
                        os.path.normcase(str(file_path.resolve()))
                    )
                    imported_content = file_path.read_text(encoding="utf-8")
                    # Recursively process imports in imported content
                    imported_content = self._process_imports(
                        imported_content, 
                        file_path.parent, 
                        depth + 1
                    )
                    return imported_content
                except Exception as e:
                    self._log(f"Failed to import {file_path}: {e}", logging.WARNING)
                    return match.group(0)
            else:
                # Not a file import, leave as-is (might be @mention)
                return match.group(0)
        
        return self.IMPORT_PATTERN.sub(replace_import, content)
    
    def _import_allowed(self, file_path: Path, import_path: str, base_path: Path) -> bool:
        """Whether an ``@import`` may read ``file_path`` (symlinks resolved).

        Anything in the workspace, its git root or the global rules folder.
        The documented ``@~/...`` form: Markdown files from a project file,
        any file from a user-level rule file, which may also use its own folder.
        """
        from ..tools.path_safety import is_within_root

        project = [str(r) for r in (self.workspace_path, self._find_git_root()) if r]
        roots = project + [str(self.global_rules_path)]
        user_level = not any(is_within_root(str(base_path), r) for r in project)
        if user_level:
            roots.append(str(base_path))
        if import_path.startswith("~/") and (user_level or file_path.suffix == ".md"):
            roots.append(str(Path.home()))
        return any(is_within_root(str(file_path), r) for r in roots)

    def _truncate_rule_content(self, content: str) -> str:
        """Truncate rule content to MAX_RULE_CHARS if needed."""
        if len(content) <= self.MAX_RULE_CHARS:
            return content
        
        truncated = content[:self.MAX_RULE_CHARS - 50]
        return truncated + "\n\n... (truncated, exceeded 12000 char limit)"
    
    def _parse_frontmatter(self, content: str) -> tuple[Dict[str, Any], str]:
        """Parse YAML frontmatter from markdown content."""
        frontmatter = {}
        body = content
        
        # Delimiters are complete lines, not substrings in metadata values.
        lines = content.splitlines(keepends=True)
        if lines and lines[0].rstrip("\r\n \t") == "---":
            import yaml

            for end in range(1, len(lines)):
                if lines[end].rstrip("\r\n \t") != "---":
                    continue
                # Invalid metadata retains text for explicit use, not automatic selection.
                frontmatter = {"activation": "manual"}
                try:
                    yaml_content = "".join(lines[1:end])
                    loader = yaml.SafeLoader(yaml_content)
                    try:
                        node = loader.get_single_node()
                        if isinstance(node, yaml.MappingNode):
                            loader.flatten_mapping(node)
                            for key, value in node.value:
                                # These schema fields preserve scalar spellings,
                                # including leading zeroes and numeric filenames.
                                if (key.value == "priority" and isinstance(value, yaml.ScalarNode)
                                        and re.fullmatch(r"[+-]?[0-9]+", value.value)):
                                    value.tag = "tag:yaml.org,2002:str"
                                elif key.value == "globs" and isinstance(value, yaml.SequenceNode):
                                    for item in value.value:
                                        if isinstance(item, yaml.ScalarNode):
                                            item.tag = "tag:yaml.org,2002:str"
                        parsed = loader.construct_document(node) if node is not None else {}
                    finally:
                        loader.dispose()
                    if isinstance(parsed, dict):
                        if "priority" in parsed:
                            priority = parsed["priority"]
                            if isinstance(priority, str) and re.fullmatch(r"[+-]?[0-9]+", priority):
                                parsed["priority"] = int(priority, 10)
                            elif type(priority) is not int:
                                raise ValueError("Rule priority must be an integer")
                        if "globs" in parsed:
                            globs = parsed["globs"]
                            if not isinstance(globs, list) or not all(isinstance(item, str) for item in globs):
                                raise ValueError("Rule globs must be a list of scalar patterns")
                            parsed["globs"] = globs
                        frontmatter = parsed
                        body = "".join(lines[end + 1:]).strip()
                except (yaml.YAMLError, ValueError):
                    # Preserve the original instruction text when metadata is invalid.
                    pass
                break
        
        return frontmatter, body
    
    def _load_rule_file(self, file_path: Path) -> Optional[Rule]:
        """Load a single rule file with @import processing and truncation."""
        try:
            content = file_path.read_text(encoding="utf-8")
            frontmatter, body = self._parse_frontmatter(content)
            
            # Process @imports in the body
            body = self._process_imports(body, file_path.parent)
            
            # Truncate if exceeds limit
            body = self._truncate_rule_content(body)
            
            # Extract rule name from filename
            name = file_path.stem
            
            # Build Rule object
            rule = Rule(
                name=name,
                content=body,
                description=frontmatter.get("description", ""),
                globs=frontmatter.get("globs", []),
                activation=frontmatter.get("activation", "always"),
                priority=frontmatter.get("priority", 0),
                file_path=str(file_path)
            )
            
            self._log(f"Loaded rule '{name}' from {file_path}")
            return rule
            
        except Exception as e:
            self._log(f"Error loading rule file {file_path}: {e}", logging.WARNING)
            return None
    
    def _discover_rules_in_dir(self, rules_dir: Union[str, Path]) -> List[Rule]:
        """Discover all rule files in a directory."""
        rules = []
        
        if _is_missing(str(rules_dir)):
            return rules
        rules_dir = Path(rules_dir)
        if not rules_dir.exists():
            return rules
        
        for ext in self.SUPPORTED_EXTENSIONS:
            for file_path in rules_dir.glob(f"*{ext}"):
                rule = self._load_rule_file(file_path)
                if rule:
                    rules.append(rule)
        
        return rules
    
    def _load_root_instruction_file(self, file_path: Path) -> Optional[Rule]:
        """Load a root instruction file (CLAUDE.md, AGENTS.md, etc.) with @import processing."""
        try:
            if not file_path.exists():
                return None
            
            # Handle symlinks (like Claude Code supports)
            if file_path.is_symlink():
                file_path = file_path.resolve()
                if not file_path.exists():
                    return None
            
            content = file_path.read_text(encoding="utf-8")
            frontmatter, body = self._parse_frontmatter(content)
            
            # Process @imports in the body
            body_content = body if body else content
            body_content = self._process_imports(body_content, file_path.parent)
            
            # Truncate if exceeds limit
            body_content = self._truncate_rule_content(body_content)
            
            # Use filename (without extension) as rule name
            name = file_path.stem.lower().replace(".", "_")
            
            # Determine description based on file type
            descriptions = {
                "claude": "Claude Code memory instructions",
                "claude_local": "Claude Code local overrides",
                "agents": "OpenAI Codex CLI instructions",
                "gemini": "Gemini CLI memory instructions",
                "cursorrules": "Cursor IDE rules (legacy)",
                "windsurfrules": "Windsurf IDE rules (legacy)",
                "praison": "PraisonAI native instructions",
                "praison_local": "PraisonAI local overrides",
            }
            description = descriptions.get(name, f"Instructions from {file_path.name}")
            
            # Local files get higher priority (override main files)
            base_priority = 600 if "_local" in name else 500
            
            rule = Rule(
                name=name,
                content=body_content,
                description=frontmatter.get("description", description),
                globs=frontmatter.get("globs", []),
                activation=frontmatter.get("activation", "always"),
                priority=frontmatter.get("priority", base_priority),
                file_path=str(file_path)
            )
            
            self._log(f"Loaded root instruction file '{file_path.name}'")
            return rule
            
        except Exception as e:
            self._log(f"Error loading root instruction file {file_path}: {e}", logging.WARNING)
            return None
    
    def _load_all_rules(self):
        """Load rules from all sources including git root and additional directories."""
        previous_rules = self._rules
        self._rules = {}
        self._explicit_rule_keys = set()
        self._import_paths = set()
        
        # Find git root for monorepo support
        workspace = _resolve(self.workspace_path)
        git_root = self._find_git_root()
        if git_root is not None and git_root != workspace:
            git_root = git_root.resolve()
        
        # 1. Load global rules (lowest priority)
        global_rules = self._discover_rules_in_dir(self.global_rules_path)
        for rule in global_rules:
            rule.priority = rule.priority - 1000  # Lower priority for global
            self._rules[f"global:{rule.name}"] = rule
        
        # 2-3. Load instruction files from the workspace through its Git root.
        # For equal base priorities, nearer files render first and get the
        # character budget first. The file type and frontmatter still supply
        # the base priority. Stable insertion order breaks deep-path ties.
        project_chain = [workspace]
        if git_root and git_root != workspace:
            if workspace.is_relative_to(git_root):
                while project_chain[-1] != git_root:
                    project_chain.append(project_chain[-1].parent)
            else:
                # An explicitly selected Git worktree can live elsewhere.
                # Preserve its root instructions without walking unrelated paths.
                project_chain.append(git_root)
        seen_instruction_files = set()
        for depth, directory in enumerate(project_chain):
            offset = (depth * 100) // max(1, len(project_chain) - 1)
            if depth == 0:
                scope = "root"
            elif directory == git_root:
                scope = "gitroot"
            else:
                scope = f"ancestor:{directory.relative_to(git_root).as_posix()}"
            directory_name = str(directory)
            for filename in self.ROOT_INSTRUCTION_FILES:
                if _is_missing(os.path.join(directory_name, filename)):
                    continue
                rule = self._load_root_instruction_file(directory / filename)
                if rule is None:
                    continue
                source = os.path.normcase(rule.file_path)
                if source in seen_instruction_files:
                    continue
                seen_instruction_files.add(source)
                rule.priority -= offset
                self._rules[f"{scope}:{rule.name}"] = rule
        
        # 4. Load workspace rules from .praisonai/rules/
        workspace_rules_dir = os.path.join(self.workspace_path, self.RULES_DIR_NAME.replace("/", os.sep))
        workspace_rules = self._discover_rules_in_dir(workspace_rules_dir)
        for rule in workspace_rules:
            self._rules[f"workspace:{rule.name}"] = rule
        
        # 5. Load additional rules directories (.claude/rules, .windsurf/rules, .cursor/rules)
        for rules_dir_name in self.ADDITIONAL_RULES_DIRS:
            # Check workspace
            rules_dir = os.path.join(self.workspace_path, rules_dir_name.replace("/", os.sep))
            additional_rules = self._discover_rules_in_dir(rules_dir)
            for rule in additional_rules:
                rule.priority = rule.priority + 50  # Slightly higher priority
                dir_prefix = rules_dir_name.split("/")[0].strip(".")
                self._rules[f"{dir_prefix}:{rule.name}"] = rule
            
            # Check git root if different
            if git_root and git_root != self.workspace_path:
                rules_dir = os.path.join(git_root, rules_dir_name.replace("/", os.sep))
                additional_rules = self._discover_rules_in_dir(rules_dir)
                for rule in additional_rules:
                    dir_prefix = rules_dir_name.split("/")[0].strip(".")
                    self._rules[f"gitroot_{dir_prefix}:{rule.name}"] = rule
        
        # 6. Load subdirectory rules (walk up from cwd to workspace/git root).
        # Skipped when cwd is outside that tree, so ancestors such as the
        # user's home directory are never scanned.
        stop_at = git_root if git_root else workspace
        current = _resolve(Path.cwd())
        if not current.is_relative_to(stop_at):
            current = stop_at
        while current != stop_at and current != current.parent:
            # Check .praisonai/rules/
            subdir_rules_dir = os.path.join(current, self.RULES_DIR_NAME.replace("/", os.sep))
            subdir_rules = self._discover_rules_in_dir(subdir_rules_dir)
            for rule in subdir_rules:
                rule.priority = rule.priority + 100  # Higher priority for closer dirs
                self._rules[f"subdir:{rule.name}"] = rule
            
            # Check additional rules directories in subdirs
            for rules_dir_name in self.ADDITIONAL_RULES_DIRS:
                subdir_rules_dir = os.path.join(current, rules_dir_name.replace("/", os.sep))
                subdir_rules = self._discover_rules_in_dir(subdir_rules_dir)
                for rule in subdir_rules:
                    rule.priority = rule.priority + 150  # Even higher for subdir additional
                    dir_prefix = rules_dir_name.split("/")[0].strip(".")
                    self._rules[f"subdir_{dir_prefix}:{rule.name}"] = rule
            
            current = current.parent
        
        for path in self._extra_rule_files:
            self._load_extra_rule_file(path)

        if previous_rules != self._rules:
            self._revision += 1
        # Snapshot only paths we read; full tree scan stays in is_stale().
        self._source_stats = self._snapshot_loaded_source_stats()
        self._log(f"Loaded {len(self._rules)} rules total")

    @staticmethod
    def _stat_key(path: Union[str, Path]) -> Optional[tuple]:
        """Return ``(norm_path, (mtime_ns, size))`` or ``None`` if missing."""
        try:
            resolved = Path(path).resolve()
            st = resolved.stat()
            return os.path.normcase(str(resolved)), (st.st_mtime_ns, st.st_size)
        except (OSError, RuntimeError):
            return None

    def _note_rule_file(self, entries: Dict[str, tuple], path: Union[str, Path]) -> None:
        item = self._stat_key(path)
        if item is not None:
            entries[item[0]] = item[1]

    def _scan_rules_tree(self, entries: Dict[str, tuple], rules_dir: Path) -> None:
        """Record every file under a rules directory (new/deleted files affect staleness)."""
        if not rules_dir.is_dir():
            return
        try:
            children = sorted(rules_dir.rglob("*"))
        except OSError:
            return
        for child in children:
            if child.is_file():
                self._note_rule_file(entries, child)

    def _snapshot_loaded_source_stats(self) -> Dict[str, tuple]:
        """Stats for files actually loaded (no discovery tree walk)."""
        entries: Dict[str, tuple] = {}
        for rule in self._rules.values():
            if rule.file_path:
                self._note_rule_file(entries, rule.file_path)
        for import_path in self._import_paths:
            self._note_rule_file(entries, import_path)
        for path in self._extra_rule_files:
            candidate = Path(path)
            if candidate.is_absolute() and candidate.is_file():
                self._note_rule_file(entries, candidate)
        return entries

    def _collect_source_stats(self) -> Dict[str, tuple]:
        """Cheap snapshot of on-disk rule sources (mtime + size only)."""
        entries = self._snapshot_loaded_source_stats()

        workspace = _resolve(self.workspace_path)
        git_root = self._find_git_root()
        if git_root is not None:
            git_root = git_root.resolve()

        chain = [workspace]
        if git_root and git_root != workspace and workspace.is_relative_to(git_root):
            while chain[-1] != git_root:
                chain.append(chain[-1].parent)
        elif git_root and git_root != workspace:
            chain.append(git_root)

        for directory in chain:
            for filename in self.ROOT_INSTRUCTION_FILES:
                self._note_rule_file(entries, directory / filename)
            self._scan_rules_tree(entries, directory / self.RULES_DIR_NAME.replace("/", os.sep))
            for rules_dir_name in self.ADDITIONAL_RULES_DIRS:
                self._scan_rules_tree(
                    entries, directory / rules_dir_name.replace("/", os.sep)
                )

        stop_at = git_root if git_root else workspace
        current = _resolve(Path.cwd())
        if not current.is_relative_to(stop_at):
            current = stop_at
        while current != stop_at and current != current.parent:
            self._scan_rules_tree(
                entries, current / self.RULES_DIR_NAME.replace("/", os.sep)
            )
            for rules_dir_name in self.ADDITIONAL_RULES_DIRS:
                self._scan_rules_tree(
                    entries, current / rules_dir_name.replace("/", os.sep)
                )
            current = current.parent

        self._scan_rules_tree(entries, self.global_rules_path)

        for path in self._extra_rule_files:
            candidate = Path(path)
            if candidate.is_absolute():
                if candidate.is_file():
                    self._note_rule_file(entries, candidate)
                else:
                    try:
                        for match in candidate.parent.glob(candidate.name):
                            if match.is_file():
                                self._note_rule_file(entries, match)
                    except OSError:
                        pass
            else:
                for base in (workspace, workspace / path):
                    if base.is_file():
                        self._note_rule_file(entries, base)
                try:
                    for match in workspace.glob(path):
                        if match.is_file():
                            self._note_rule_file(entries, match)
                except OSError:
                    pass

        return entries

    def is_stale(self) -> bool:
        """True when a watched rule file changed since the last load/reload."""
        return self._collect_source_stats() != self._source_stats
    
    def add_rule_file(self, path: str) -> int:
        """
        Register extra instruction file(s) beyond auto-discovery.

        Accepts a concrete file path or a glob pattern (relative to the
        workspace or absolute). Each matched file is loaded through the same
        machinery as auto-discovered root instruction files and given a high
        priority so explicit user-supplied files take precedence.

        Args:
            path: File path or glob pattern to include.

        Returns:
            Number of rule files successfully added.
        """
        path = str(path)
        if path in self._extra_rule_files:
            self._extra_rule_files.remove(path)
        self._extra_rule_files.append(path)
        added = self._load_extra_rule_file(path)
        if added:
            self._revision += 1
        return added

    def _load_extra_rule_file(self, path: str) -> int:
        """Load the current matches for a registered instruction file or glob."""
        candidate = Path(path)
        if candidate.is_absolute():
            matches = [candidate] if candidate.exists() else list(
                candidate.parent.glob(candidate.name)
            )
        else:
            matches = [self.workspace_path / candidate]
            if not matches[0].exists():
                matches = list(self.workspace_path.glob(path))

        added = 0
        for file_path in sorted(matches, key=str):
            if not file_path.is_file():
                continue
            rule = self._load_root_instruction_file(file_path)
            if rule:
                rule.priority = rule.priority + 200  # Explicit files win
                source = os.path.normcase(str(file_path.resolve()))
                # Explicit registration replaces any auto-discovered or previous
                # copy of this file, but keeps distinct files with the same name.
                duplicates = [
                    key for key, existing in self._rules.items()
                    if existing.file_path
                    and os.path.normcase(str(Path(existing.file_path).resolve())) == source
                ]
                # Keep a discovered scope key so public name lookup/deletion
                # still addresses this file, without retaining a second copy.
                storage_key = next(
                    (key for key in duplicates if not key.startswith("extra:")),
                    f"extra:{source}",
                )
                for key in duplicates:
                    del self._rules[key]
                    self._explicit_rule_keys.discard(key)
                self._rules[storage_key] = rule
                self._explicit_rule_keys.add(storage_key)
                added += 1
        self._log(f"Added {added} extra rule file(s) from '{path}'")
        return added

    def reload(self, *, force: bool = False) -> bool:
        """Reload all rules from disk.

        Returns:
            ``True`` when the on-disk snapshot changed (always ``True`` when
            *force* is set so callers can refresh injected prompts on demand).
        """
        before = self._source_stats
        self._load_all_rules()
        return force or self._source_stats != before
    
    def get_all_rules(self) -> List[Rule]:
        """Get all loaded rules, sorted by priority."""
        rules = list(self._rules.values())
        rules.sort(key=lambda r: r.priority, reverse=True)
        return rules
    
    def get_active_rules(self, file_path: Optional[str] = None) -> List[Rule]:
        """
        Get rules that are currently active.
        
        Args:
            file_path: Optional file path to filter glob-based rules
            
        Returns:
            List of active rules sorted by priority
        """
        active = []
        
        for rule in self._rules.values():
            if rule.activation == "always":
                active.append(rule)
            elif rule.activation == "glob" and file_path:
                if rule._matches_file(file_path, self.workspace_path):
                    active.append(rule)
            elif rule.activation == "ai_decision":
                # AI will decide - include for context
                active.append(rule)
            # Skip "manual" - only activated via @mention
        
        active.sort(key=lambda r: r.priority, reverse=True)
        return active
    
    def get_rules_for_file(self, file_path: str) -> List[Rule]:
        """Get rules that apply to a specific file."""
        return self.get_active_rules(file_path=file_path)
    
    def get_rule_by_name(self, name: str) -> Optional[Rule]:
        """Get a rule by name (for manual @mention invocation)."""
        # Registration precedence is independent of the retained deletion scope.
        for key, rule in reversed(list(self._rules.items())):
            if key in self._explicit_rule_keys and rule.name == name:
                return rule

        # Check all scopes
        for scope in ["subdir", "workspace", "global", "root"]:
            key = f"{scope}:{name}"
            if key in self._rules:
                return self._rules[key]
        
        # Also check without scope prefix
        for rule in self._rules.values():
            if rule.name == name:
                return rule
        
        return None
    
    def get_manual_rules(self) -> List[Rule]:
        """Get all rules that require manual activation."""
        return [r for r in self._rules.values() if r.activation == "manual"]
    
    def build_rules_context(
        self,
        file_path: Optional[str] = None,
        include_manual: Optional[List[str]] = None,
        max_chars: int = 10000
    ) -> str:
        """
        Build context string from active rules for LLM.
        
        Args:
            file_path: Optional file path for glob matching
            include_manual: List of manual rule names to include
            max_chars: Maximum characters in output
            
        Returns:
            Formatted rules context string
        """
        context, _ = self._build_rules_context(file_path, include_manual, max_chars)
        return context

    def _build_rules_context(
        self,
        file_path: Optional[str] = None,
        include_manual: Optional[List[str]] = None,
        max_chars: int = 10000,
    ) -> tuple[str, List[str]]:
        """Render the context and report the sources represented in it."""
        parts = []
        sources = []
        total_chars = 0
        
        # Get active rules
        active_rules = self.get_active_rules(file_path=file_path)
        
        # Add manually invoked rules
        if include_manual:
            for name in include_manual:
                rule = self.get_rule_by_name(name)
                if rule and rule not in active_rules:
                    active_rules.append(rule)
        
        # Sort by priority
        active_rules.sort(key=lambda r: r.priority, reverse=True)
        
        for rule in active_rules:
            if total_chars >= max_chars:
                break
            
            rule_text = rule.content.strip()
            if not rule_text:
                continue
            
            # Add rule with header
            if rule.description:
                header = f"## {rule.name}: {rule.description}"
            else:
                header = f"## {rule.name}"
            
            section = f"{header}\n{rule_text}\n"
            
            separator_chars = 1 if parts else 0
            remaining = max_chars - total_chars - separator_chars
            if len(section) <= remaining:
                parts.append(section)
                sources.append(rule.file_path or rule.name)
                total_chars += separator_chars + len(section)
            else:
                # Preserve the complete header and truncation notice.
                marker = "\n... (truncated)"
                prefix = f"{header}\n"
                body_budget = remaining - len(prefix) - len(marker)
                if body_budget > 0:
                    parts.append(prefix + rule_text[:body_budget] + marker)
                    sources.append(rule.file_path or rule.name)
                break
        
        return "\n".join(parts), sources
    
    def get_glob_rules_for_paths(
        self,
        file_paths: List[str],
        exclude_names: Optional[set] = None
    ) -> List[Rule]:
        """
        Get glob-activated rules matching any of the given file paths.

        Only rules with ``activation == "glob"`` are considered; ``always``
        rules are handled up front by the system-prompt builder. Results are
        deduplicated by file identity and any name in ``exclude_names`` is skipped
        so already-injected rules are not emitted twice.

        Args:
            file_paths: Paths the agent has read/edited this run.
            exclude_names: Rule names already injected (deduplication).

        Returns:
            Matching glob rules sorted by priority (highest first).
        """
        exclude = exclude_names or set()
        seen: set = set()
        matched: List[Rule] = []
        for rule in self._rules.values():
            if rule.activation != "glob":
                continue
            identity = (
                os.path.normcase(str(Path(rule.file_path).resolve()))
                if rule.file_path else rule.name
            )
            if rule.name in exclude or identity in seen:
                continue
            if any(rule._matches_file(fp, self.workspace_path) for fp in file_paths):
                matched.append(rule)
                seen.add(identity)
        matched.sort(key=lambda r: r.priority, reverse=True)
        return matched

    def has_glob_rules(self) -> bool:
        """Return True if any glob-activated rule is loaded (cheap gate)."""
        return any(r.activation == "glob" for r in self._rules.values())

    def create_rule(
        self,
        name: str,
        content: str,
        description: str = "",
        globs: Optional[List[str]] = None,
        activation: Literal["always", "glob", "manual", "ai_decision"] = "always",
        priority: int = 0,
        scope: Literal["global", "workspace"] = "workspace"
    ) -> Rule:
        """
        Create a new rule file.
        
        Args:
            name: Rule name (used as filename)
            content: Rule content (markdown)
            description: Short description
            globs: Glob patterns for activation
            activation: Activation mode
            priority: Priority (higher = applied first)
            scope: Where to save (global or workspace)
            
        Returns:
            Created Rule object
        """
        # Determine save path
        if scope == "global":
            rules_dir = self.global_rules_path
        else:
            rules_dir = self.workspace_path / self.RULES_DIR_NAME.replace("/", os.sep)
        
        rules_dir.mkdir(parents=True, exist_ok=True)
        file_path = safe_child(rules_dir, name, ".md")
        
        # Build frontmatter
        import yaml

        metadata = {"activation": activation}
        if description:
            metadata["description"] = description
        if globs:
            metadata["globs"] = globs
        if priority != 0:
            metadata["priority"] = priority
        
        # Write file
        full_content = "---\n" + yaml.safe_dump(
            metadata, sort_keys=False, allow_unicode=False
        ) + "---\n" + content
        file_path.write_text(full_content, encoding="utf-8")
        
        # Create and register rule
        rule = Rule(
            name=name,
            content=content,
            description=description,
            globs=globs or [],
            activation=activation,
            priority=priority,
            file_path=str(file_path)
        )
        
        self._rules[f"{scope}:{name}"] = rule
        self._revision += 1
        self._log(f"Created rule '{name}' at {file_path}")
        
        return rule
    
    def delete_rule(self, name: str, scope: Optional[str] = None) -> bool:
        """
        Delete a rule file.
        
        Args:
            name: Rule name
            scope: Scope to delete from (global, workspace, or None for any)
            
        Returns:
            True if deleted, False if not found
        """
        # Find the rule
        rule = None
        key = None
        
        if scope:
            key = f"{scope}:{name}"
            rule = self._rules.get(key)
        else:
            for s in ["subdir", "workspace", "global"]:
                key = f"{s}:{name}"
                if key in self._rules:
                    rule = self._rules[key]
                    break
        
        if not rule or not rule.file_path:
            return False
        
        # Delete file
        try:
            Path(rule.file_path).unlink()
            del self._rules[key]
            self._explicit_rule_keys.discard(key)
            self._revision += 1
            self._log(f"Deleted rule '{name}'")
            return True
        except Exception as e:
            self._log(f"Error deleting rule '{name}': {e}", logging.ERROR)
            return False
    
    def evaluate_ai_decision(
        self,
        rule: Rule,
        context: str,
        llm_func: Optional[Callable[[str], str]] = None
    ) -> bool:
        """
        Evaluate if an ai_decision rule should be applied.
        
        Uses the rule's description to determine relevance to current context.
        
        Args:
            rule: Rule with activation="ai_decision"
            context: Current conversation/task context
            llm_func: Optional LLM function for evaluation (if None, returns True)
            
        Returns:
            True if rule should be applied, False otherwise
        """
        if rule.activation != "ai_decision":
            return rule.activation == "always"
        
        if not llm_func:
            # Without LLM, include ai_decision rules by default
            return True
        
        # Use LLM to decide
        prompt = f"""Determine if the following rule should be applied to the current context.

Rule Name: {rule.name}
Rule Description: {rule.description}

Current Context:
{context[:1000]}

Should this rule be applied? Answer only "yes" or "no"."""

        try:
            response = llm_func(prompt).strip().lower()
            return response.startswith("yes")
        except Exception as e:
            self._log(f"Error evaluating ai_decision for rule '{rule.name}': {e}", logging.WARNING)
            return True  # Default to including the rule
    
    def get_stats(self) -> Dict[str, Any]:
        """Get rules statistics."""
        rules = list(self._rules.values())
        
        # Count rules by source
        source_counts = {}
        for key in self._rules.keys():
            source = key.split(":")[0]
            source_counts[source] = source_counts.get(source, 0) + 1
        
        return {
            "total_rules": len(rules),
            "always_rules": len([r for r in rules if r.activation == "always"]),
            "glob_rules": len([r for r in rules if r.activation == "glob"]),
            "manual_rules": len([r for r in rules if r.activation == "manual"]),
            "ai_decision_rules": len([r for r in rules if r.activation == "ai_decision"]),
            "global_rules": source_counts.get("global", 0),
            "root_rules": source_counts.get("root", 0),
            "gitroot_rules": source_counts.get("gitroot", 0),
            "workspace_rules": source_counts.get("workspace", 0),
            "subdir_rules": source_counts.get("subdir", 0),
            "claude_rules": source_counts.get("claude", 0),
            "windsurf_rules": source_counts.get("windsurf", 0),
            "cursor_rules": source_counts.get("cursor", 0),
            "sources": source_counts
        }

def create_rules_manager(
    workspace_path: Optional[str] = None,
    **kwargs
) -> RulesManager:
    """
    Create a RulesManager instance.
    
    Args:
        workspace_path: Path to workspace
        **kwargs: Additional configuration
        
    Returns:
        RulesManager instance
    """
    return RulesManager(workspace_path=workspace_path, **kwargs)
