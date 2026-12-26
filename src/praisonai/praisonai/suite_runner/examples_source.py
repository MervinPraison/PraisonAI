"""
Examples Source - Adapter for examples suite.

Discovers and prepares Python example files for execution.
Uses the shared suite_runner engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from .models import RunItem
from .discovery import (  # noqa: F401
    AGENT_PATTERN, AGENTS_PATTERN, DIRECTIVE_PATTERN, INPUT_PATTERN, WORKFLOW_PATTERN,
    FileDiscovery, create_script_item, get_pythonpath_for_dev,
)


class ExamplesSource:
    """
    Discovers and prepares example Python files.
    
    Parses directives from comments:
    - # praisonai: skip=true
    - # praisonai: timeout=120
    - # praisonai: require_env=KEY1,KEY2
    - # praisonai: xfail=reason
    """
    
    def __init__(
        self,
        root: Path,
        include_patterns: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
        groups: Optional[List[str]] = None,
    ):
        """
        Initialize examples source.
        
        Args:
            root: Root examples directory.
            include_patterns: Glob patterns to include.
            exclude_patterns: Glob patterns to exclude.
            groups: Specific groups (subdirs) to include.
        """
        self.root = Path(root).resolve()
        self.include_patterns = include_patterns
        self.exclude_patterns = exclude_patterns
        self.groups = groups
        
        self._discovery = FileDiscovery(
            root=self.root,
            extensions=['.py'],
            include_patterns=include_patterns,
            exclude_patterns=exclude_patterns,
            ignore_underscore=True,
        )
    
    def discover(self) -> List[RunItem]:
        """
        Discover all example files and create RunItems.
        
        Returns:
            List of RunItem objects.
        """
        if self.groups:
            grouped = self._discovery.discover_by_group(self.groups)
            files = []
            for group_files in grouped.values():
                files.extend(group_files)
            files = sorted(files, key=lambda p: p.relative_to(self.root).as_posix())
        else:
            files = self._discovery.discover()
        
        items = []
        for path in files:
            item = self._create_item(path)
            items.append(item)
        
        return items
    
    def _create_item(self, path: Path) -> RunItem:
        """Create RunItem from example file."""
        # Read file content
        try:
            content = path.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            content = ""
        
        return create_script_item(path, self.root, content, "examples", "example")
    
    def get_groups(self) -> List[str]:
        """Get available groups."""
        return self._discovery.get_groups()
    
    def get_pythonpath(self) -> List[str]:
        """Get PYTHONPATH additions for dev mode."""
        return get_pythonpath_for_dev(self.root)
