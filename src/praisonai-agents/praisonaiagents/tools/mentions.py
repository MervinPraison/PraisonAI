"""
Mentions Parser for PraisonAI Agents.

Provides @mention syntax support similar to Cursor IDE:
- @file:path/to/file.py - Include file content
- @web:query - Search the web
- @doc:name - Include doc from .praisonai/docs/
- @rule:name - Include specific rule

Usage:
    from praisonaiagents.tools.mentions import MentionsParser
    
    parser = MentionsParser()
    context, cleaned_prompt = parser.process("@file:main.py explain this code")
"""

import os
import re
import logging
from praisonaiagents._logging import get_logger
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = get_logger(__name__)

class MentionsParser:
    """
    Parse and process @mentions in prompts.
    
    Supports:
    - @file:path - Include file content
    - @web:query - Web search (requires web search tool)
    - @doc:name - Include doc from .praisonai/docs/
    - @rule:name - Include specific rule
    - @url:https://... - Fetch URL content
    """
    
    # Patterns for different mention types
    PATTERNS = {
        "file": re.compile(r'@file:([^\s]+)'),
        "web": re.compile(r'@web:([^\s]+(?:\s+[^\s@]+)*)'),
        "doc": re.compile(r'@doc:([^\s]+)'),
        "rule": re.compile(r'@rule:([^\s]+)'),
        "url": re.compile(r'@url:(https?://[^\s]+)'),
    }

    # Bare ``@path`` form (e.g. ``@src/app.py``). Interactive chat expanded this
    # via a private regex; sharing it here gives ``run``/YAML/Python the same
    # inline-file behaviour. It is applied last and only inlines a token that
    # actually resolves to a workspace file, so unrelated ``@handle``/``@email``
    # tokens and prefixed forms above are left untouched.
    #
    # ``(?<![^\s])`` anchors the ``@`` to the start of a token (start-of-string
    # or after whitespace) so an embedded ``@`` in ``ops@.env`` is NOT treated
    # as a file reference — otherwise a stray email-like token would leak a
    # workspace file's contents to the model. The path body stops at whitespace;
    # trailing sentence punctuation is trimmed separately so ``@app.py,`` still
    # resolves to ``app.py``.
    BARE_FILE_PATTERN = re.compile(r'(?<![^\s])@([^\s]+)')

    # Sentence punctuation that commonly trails an inline reference and must not
    # be treated as part of the filename (``@app.py,`` / ``@app.py.`` / ``@a)``).
    _TRAILING_PUNCT = ".,;:!?)]}\"'"

    # Prefixed mentions whose value is a name (path, doc or rule), not free
    # text or a URL, get the same trailing-punctuation trim.
    _NAME_MENTIONS = ("file", "doc", "rule")
    
    # Default max file chars: 500K (~125K tokens) - fits GPT-4o (128K), Claude 3.5 (200K)
    DEFAULT_MAX_FILE_CHARS = 500000
    
    def __init__(
        self,
        workspace_path: Optional[str] = None,
        verbose: int = 0,
        max_file_chars: Optional[int] = None
    ):
        """
        Initialize MentionsParser.
        
        Args:
            workspace_path: Path to workspace/project root
            verbose: Verbosity level
            max_file_chars: Maximum characters to include from files.
                           Default: 500000 (500K chars, ~125K tokens).
                           Set to 0 for no limit.
                           Can be overridden via PRAISON_MAX_FILE_CHARS env var.
        """
        self.workspace_path = Path(workspace_path) if workspace_path else Path.cwd()
        self.verbose = verbose
        
        # Configure max file chars: constructor > env var > default
        if max_file_chars is not None:
            self.max_file_chars = max_file_chars
        else:
            env_val = os.environ.get('PRAISON_MAX_FILE_CHARS')
            if env_val is not None:
                self.max_file_chars = int(env_val)
            else:
                self.max_file_chars = self.DEFAULT_MAX_FILE_CHARS
        
        # Lazy-loaded managers
        self._docs_manager = None
        self._rules_manager = None
    
    def _log(self, msg: str, level: int = logging.INFO):
        """Log message if verbose."""
        if self.verbose >= 1:
            logger.log(level, msg)
    
    def _get_docs_manager(self):
        """Lazy load DocsManager."""
        if self._docs_manager is None:
            try:
                from praisonaiagents.memory.docs_manager import DocsManager
                self._docs_manager = DocsManager(workspace_path=str(self.workspace_path))
            except ImportError:
                self._log("DocsManager not available", logging.WARNING)
        return self._docs_manager
    
    def _get_rules_manager(self):
        """Lazy load RulesManager."""
        if self._rules_manager is None:
            try:
                from praisonaiagents.memory.rules_manager import RulesManager
                self._rules_manager = RulesManager(workspace_path=str(self.workspace_path))
            except ImportError:
                self._log("RulesManager not available", logging.WARNING)
        return self._rules_manager
    
    def process(self, prompt: str) -> Tuple[str, str]:
        """
        Process a prompt and extract @mentions.
        
        Args:
            prompt: The input prompt with @mentions
            
        Returns:
            Tuple of (context_string, cleaned_prompt)
        """
        context_parts = []
        # Spans of the original prompt to remove. They are collected from the
        # original text and removed together, so one removal cannot change
        # what another pattern matches (``@web:`` spans following words, and
        # a ``@file:`` can sit inside a ``@url:``).
        spans = []
        
        # Process each mention type
        for mention_type, pattern in self.PATTERNS.items():
            for found in pattern.finditer(prompt):
                value = found.group(1)
                if mention_type in self._NAME_MENTIONS:
                    # ``@file:app.py,`` names ``app.py``: trailing sentence
                    # punctuation is not part of the name (same as bare @path)
                    # and stays in the prompt.
                    name = self._mention_name(mention_type, value)
                    # ``@file:.`` names nothing; do not resolve it as the
                    # workspace itself.
                    context = (
                        self._process_mention(mention_type, name) if name else None
                    )
                    spans.append((found.start(), found.start(1) + len(name)))
                else:
                    context = self._process_mention(mention_type, value)
                    spans.append(found.span())
                if context:
                    context_parts.append(context)
        cleaned_prompt = self._remove_spans(prompt, spans)
        
        # Bare ``@path`` form, applied after the prefixed patterns so their
        # already-consumed tokens are gone. Only tokens that resolve to a real
        # workspace file are inlined; everything else is left in the prompt.
        for raw_match in self.BARE_FILE_PATTERN.findall(cleaned_prompt):
            file_path = raw_match.rstrip(self._TRAILING_PUNCT)
            if not file_path or not self._is_workspace_file(file_path):
                continue
            context = self._process_file_mention(file_path)
            if context:
                context_parts.append(context)
            # Strip only the ``@path`` token (keeping any trimmed trailing
            # punctuation in place) so surrounding text and formatting survive.
            cleaned_prompt = re.sub(
                r'(?<![^\s])@' + re.escape(file_path), '', cleaned_prompt, count=1
            )
        
        # Tidy whitespace left by removed mentions WITHOUT flattening the
        # prompt: collapse runs of spaces/tabs on each line but preserve
        # newlines, indentation-bearing blank lines, and paragraph breaks so a
        # multiline interactive prompt keeps its Markdown / code structure.
        cleaned_prompt = self._tidy_whitespace(cleaned_prompt)
        
        # Build context string
        context_string = ""
        if context_parts:
            context_string = "\n\n".join(context_parts) + "\n\n"
        
        return context_string, cleaned_prompt
    
    def _mention_name(self, mention_type: str, value: str) -> str:
        """The name a ``@file:``/``@doc:``/``@rule:`` mention refers to.

        Trailing sentence punctuation is dropped, except when a file, doc, or
        rule is named exactly as written (``@file:report)`` for a file
        ``report)``).
        """
        trimmed = value.rstrip(self._TRAILING_PUNCT)
        if trimmed != value:
            if mention_type == "file" and self._is_workspace_file(value):
                return value
            if mention_type == "doc" and self._doc_exists(value):
                return value
            if mention_type == "rule":
                rules = self._get_rules_manager()
                if rules and rules.get_rule_by_name(value):
                    return value
        return trimmed

    def _doc_exists(self, name: str) -> bool:
        """True if a doc is stored under exactly ``name``."""
        docs = self._get_docs_manager()
        return bool(docs and docs.get_doc(name))

    @staticmethod
    def _remove_spans(text: str, spans: List[Tuple[int, int]]) -> str:
        """Remove the given ``(start, end)`` spans; overlapping spans merge."""
        pieces = []
        position = 0
        for start, end in sorted(spans):
            if end <= position:
                continue
            pieces.append(text[position:max(start, position)])
            position = max(position, end)
        pieces.append(text[position:])
        return "".join(pieces)

    def _tidy_whitespace(self, text: str) -> str:
        """Collapse whitespace left behind by removed mentions while keeping the
        prompt's line structure intact.

        Historically ``process()`` ran ``' '.join(text.split())`` which flattened
        the entire prompt onto one line — destroying paragraph breaks, Markdown
        structure and code indentation whenever a prompt happened to contain a
        file mention. Here we only collapse repeated spaces/tabs *within* a line
        and trim trailing spaces, preserving newlines and interior indentation.
        """
        lines = text.split("\n")
        cleaned_lines = []
        for line in lines:
            # Collapse internal runs of spaces/tabs to a single space, then trim
            # trailing whitespace. Leading indentation is preserved by capturing
            # it before the collapse.
            stripped_leading = line.lstrip(" \t")
            indent = line[: len(line) - len(stripped_leading)]
            collapsed = re.sub(r"[ \t]+", " ", stripped_leading).rstrip()
            cleaned_lines.append(f"{indent}{collapsed}" if collapsed else "")
        result = "\n".join(cleaned_lines)
        # Trim leading/trailing blank lines but keep interior structure.
        return result.strip("\n")

    def _process_mention(self, mention_type: str, value: str) -> Optional[str]:
        """
        Process a single mention.
        
        Args:
            mention_type: Type of mention (file, web, doc, rule, url)
            value: The mention value
            
        Returns:
            Context string or None
        """
        if mention_type == "file":
            return self._process_file_mention(value)
        elif mention_type == "web":
            return self._process_web_mention(value)
        elif mention_type == "doc":
            return self._process_doc_mention(value)
        elif mention_type == "rule":
            return self._process_rule_mention(value)
        elif mention_type == "url":
            return self._process_url_mention(value)
        return None
    
    def _is_workspace_file(self, file_path: str) -> bool:
        """True only if a bare ``@token`` resolves to a real file inside the
        workspace. Bare tokens are inlined only when this holds, so unrelated
        ``@handle`` / ``@email`` mentions and path-traversal (``@../secret``)
        are left in the prompt untouched.
        """
        if ".." in file_path:
            return False
        try:
            full_path = (self.workspace_path / file_path).resolve()
            workspace_root = self.workspace_path.resolve()
            if not str(full_path).startswith(str(workspace_root) + os.sep):
                return False
            return full_path.is_file()
        except (OSError, ValueError, RuntimeError):
            # RuntimeError: symlink loop on Python < 3.13.
            return False

    def _process_file_mention(self, file_path: str) -> Optional[str]:
        """Process @file:path mention."""
        try:
            if ".." in file_path:
                self._log(f"Rejected path traversal in mention: {file_path}", logging.WARNING)
                return f"# File: {file_path}\n[Path not allowed]"

            # Resolve only within workspace (no arbitrary absolute paths)
            full_path = (self.workspace_path / file_path).resolve()
            workspace_root = self.workspace_path.resolve()
            if not str(full_path).startswith(str(workspace_root) + os.sep) and full_path != workspace_root:
                self._log(f"File outside workspace: {file_path}", logging.WARNING)
                return f"# File: {file_path}\n[Path outside workspace]"

            if not full_path.exists():
                self._log(f"File not found: {file_path}", logging.WARNING)
                return f"# File: {file_path}\n[File not found]"
            
            content = full_path.read_text(encoding="utf-8")
            
            # Limit content size (0 means no limit)
            if self.max_file_chars > 0 and len(content) > self.max_file_chars:
                original_size = len(content)
                content = content[:self.max_file_chars] + "\n... (truncated)"
                self._log(
                    f"File {file_path} truncated from {original_size:,} to {self.max_file_chars:,} chars. "
                    f"Set PRAISON_MAX_FILE_CHARS=0 for no limit.",
                    logging.WARNING
                )
            
            # Detect language for code fence
            ext = full_path.suffix.lower()
            lang_map = {
                ".py": "python",
                ".js": "javascript",
                ".ts": "typescript",
                ".jsx": "jsx",
                ".tsx": "tsx",
                ".java": "java",
                ".cpp": "cpp",
                ".c": "c",
                ".go": "go",
                ".rs": "rust",
                ".rb": "ruby",
                ".php": "php",
                ".swift": "swift",
                ".kt": "kotlin",
                ".md": "markdown",
                ".json": "json",
                ".yaml": "yaml",
                ".yml": "yaml",
                ".xml": "xml",
                ".html": "html",
                ".css": "css",
                ".sql": "sql",
                ".sh": "bash",
            }
            lang = lang_map.get(ext, "")
            
            return f"# File: {file_path}\n```{lang}\n{content}\n```"
            
        except Exception as e:
            self._log(f"Error reading file {file_path}: {e}", logging.ERROR)
            return f"# File: {file_path}\n[Error reading file: {e}]"
    
    def _process_web_mention(self, query: str) -> Optional[str]:
        """Process @web:query mention."""
        try:
            # Try to use web search
            from praisonaiagents.tools import duckduckgo
            
            results = duckduckgo(query, max_results=3)
            if results:
                return f"# Web Search: {query}\n{results}"
            else:
                return f"# Web Search: {query}\n[No results found]"
                
        except ImportError:
            self._log("Web search not available", logging.WARNING)
            return f"# Web Search: {query}\n[Web search not available. Install with: pip install ddgs]"
        except Exception as e:
            self._log(f"Error in web search: {e}", logging.ERROR)
            return f"# Web Search: {query}\n[Error: {e}]"
    
    def _process_doc_mention(self, doc_name: str) -> Optional[str]:
        """Process @doc:name mention."""
        docs = self._get_docs_manager()
        if not docs:
            return f"# Doc: {doc_name}\n[DocsManager not available]"
        
        doc = docs.get_doc(doc_name)
        if doc:
            return f"# Doc: {doc.name}\n{doc.content}"
        else:
            return f"# Doc: {doc_name}\n[Doc not found]"
    
    def _process_rule_mention(self, rule_name: str) -> Optional[str]:
        """Process @rule:name mention."""
        rules = self._get_rules_manager()
        if not rules:
            return f"# Rule: {rule_name}\n[RulesManager not available]"
        
        rule = rules.get_rule_by_name(rule_name)
        if rule:
            return f"# Rule: {rule.name}\n{rule.content}"
        else:
            return f"# Rule: {rule_name}\n[Rule not found]"
    
    def _process_url_mention(self, url: str) -> Optional[str]:
        """Process @url:https://... mention."""
        try:
            from praisonaiagents.tools.spider_tools import SpiderTools

            spider = SpiderTools()
            if not spider._validate_url(url):
                return f"# URL: {url}\n[Blocked: URL is not allowed]"

            from .url_safety import UnsafeURLError, safe_fetch

            # Pinned to the checked address; every redirect hop re-checked.
            try:
                response = safe_fetch(url, headers={'User-Agent': 'Mozilla/5.0 (compatible; PraisonAI/1.0)'}, timeout=10)
            except UnsafeURLError as e:
                return f"# URL: {url}\n[Blocked: {e}]"
            response.raise_for_status()
            content = response.text
            # Limit content size (0 means no limit)
            if self.max_file_chars > 0 and len(content) > self.max_file_chars:
                content = content[:self.max_file_chars] + "\n... (truncated)"
            
            # Try to extract text from HTML
            if '<html' in content.lower():
                # Simple HTML text extraction
                import re
                # Remove scripts and styles
                content = re.sub(r'<script[^>]*>.*?</script>', '', content, flags=re.DOTALL | re.IGNORECASE)
                content = re.sub(r'<style[^>]*>.*?</style>', '', content, flags=re.DOTALL | re.IGNORECASE)
                # Remove tags
                content = re.sub(r'<[^>]+>', ' ', content)
                # Clean whitespace
                content = ' '.join(content.split())
            
            return f"# URL: {url}\n{content[:10000]}"
            
        except Exception as e:
            self._log(f"Error fetching URL {url}: {e}", logging.ERROR)
            return f"# URL: {url}\n[Error fetching URL: {e}]"
    
    def extract_mentions(self, prompt: str) -> Dict[str, List[str]]:
        """
        Extract all mentions from a prompt without processing them.
        
        Args:
            prompt: The input prompt
            
        Returns:
            Dict mapping mention types to lists of values
        """
        mentions = {}
        for mention_type, pattern in self.PATTERNS.items():
            matches = pattern.findall(prompt)
            if matches:
                mentions[mention_type] = matches
        return mentions
    
    def has_mentions(self, prompt: str) -> bool:
        """Check if a prompt contains any @mentions."""
        for pattern in self.PATTERNS.values():
            if pattern.search(prompt):
                return True
        # Bare ``@path`` counts only when it resolves to a workspace file, so a
        # plain ``@handle`` does not trigger mention processing. Trailing
        # sentence punctuation is trimmed to match ``process()``.
        for raw_match in self.BARE_FILE_PATTERN.findall(prompt):
            file_path = raw_match.rstrip(self._TRAILING_PUNCT)
            if file_path and self._is_workspace_file(file_path):
                return True
        return False

def process_mentions(prompt: str, workspace_path: Optional[str] = None) -> Tuple[str, str]:
    """
    Convenience function to process mentions in a prompt.
    
    Args:
        prompt: The input prompt with @mentions
        workspace_path: Optional workspace path
        
    Returns:
        Tuple of (context_string, cleaned_prompt)
    """
    parser = MentionsParser(workspace_path=workspace_path)
    return parser.process(prompt)

# Export
__all__ = ["MentionsParser", "process_mentions"]
