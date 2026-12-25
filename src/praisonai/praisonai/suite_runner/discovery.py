"""
Unified File Discovery for suite execution.

Provides common file discovery logic with filtering and grouping.
Used by both examples and docs runners.
"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import List, Optional, Set

from .models import RunItem


# Directive parsing regex
DIRECTIVE_PATTERN = re.compile(r'^#\s*praisonai:\s*(\w+)=(.+)$', re.MULTILINE)
INPUT_PATTERN = re.compile(r'\binput\s*\(')

# Agent-centric detection patterns
AGENT_PATTERN = re.compile(r'\bAgent\s*\(')
AGENTS_PATTERN = re.compile(r'\b(?:Agents|PraisonAIAgents)\s*\(')
WORKFLOW_PATTERN = re.compile(r'\bWorkflow\s*\(')


class FileDiscovery:
    """
    Discovers files in a directory with filtering.
    
    Unified discovery for both examples and docs suites.
    """
    
    # Directories to always ignore
    IGNORE_DIRS: Set[str] = {
        '__pycache__', '.git', '.svn', '.hg',
        'venv', '.venv', 'env', '.env',
        'node_modules', '.tox', '.pytest_cache',
        '.mypy_cache', '.ruff_cache', 'dist', 'build',
        'egg-info', '.eggs', '.netlify',
    }
    
    def __init__(
        self,
        root: Path,
        extensions: Optional[List[str]] = None,
        include_patterns: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
        ignore_underscore: bool = True,
    ):
        """
        Initialize discovery.
        
        Args:
            root: Root directory to search.
            extensions: File extensions to include (e.g., ['.py', '.md']).
            include_patterns: Glob patterns to include.
            exclude_patterns: Glob patterns to exclude.
            ignore_underscore: Skip files starting with underscore.
        """
        self.root = Path(root).resolve()
        self.extensions = extensions or ['.py']
        self.include_patterns = include_patterns or []
        self.exclude_patterns = exclude_patterns or []
        self.ignore_underscore = ignore_underscore
    
    def discover(self) -> List[Path]:
        """
        Discover all matching files, sorted deterministically.
        
        Returns:
            List of file paths.
        """
        files = []
        
        for ext in self.extensions:
            pattern = f"*{ext}" if not ext.startswith('*') else ext
            
            for path in self.root.rglob(pattern):
                if not path.is_file():
                    continue
                
                # Skip files starting with underscore
                if self.ignore_underscore and path.name.startswith('_'):
                    continue
                
                # Skip ignored directories
                rel_parts = path.relative_to(self.root).parts
                if any(
                    part in self.IGNORE_DIRS or 
                    part.endswith('.egg-info') or
                    part.startswith('.')
                    for part in rel_parts
                ):
                    continue
                
                # Apply include patterns (if any)
                rel_path = path.relative_to(self.root).as_posix()
                if self.include_patterns:
                    if not any(
                        fnmatch.fnmatch(rel_path, p) or 
                        fnmatch.fnmatch(path.name, p)
                        for p in self.include_patterns
                    ):
                        continue
                
                # Apply exclude patterns
                if self.exclude_patterns:
                    if any(fnmatch.fnmatch(rel_path, p) for p in self.exclude_patterns):
                        continue
                
                files.append(path)
        
        # Sort for deterministic order
        return sorted(files, key=lambda p: p.relative_to(self.root).as_posix())
    
    def discover_by_group(
        self,
        groups: Optional[List[str]] = None,
    ) -> dict:
        """
        Discover files grouped by top-level directory.
        
        Args:
            groups: Specific groups to include (None = all).
            
        Returns:
            Dict mapping group name to list of files.
        """
        all_files = self.discover()
        grouped = {}
        
        for path in all_files:
            rel_path = path.relative_to(self.root)
            
            # Get group (first directory component or 'root')
            if len(rel_path.parts) > 1:
                group = rel_path.parts[0]
            else:
                group = "root"
            
            # Filter by requested groups
            if groups and group not in groups:
                continue
            
            if group not in grouped:
                grouped[group] = []
            grouped[group].append(path)
        
        return grouped
    
    def get_groups(self) -> List[str]:
        """
        Get list of available groups (top-level directories).
        
        Returns:
            Sorted list of group names.
        """
        groups = set()
        
        for path in self.discover():
            rel_path = path.relative_to(self.root)
            if len(rel_path.parts) > 1:
                groups.add(rel_path.parts[0])
            else:
                groups.add("root")
        
        return sorted(groups)
    
    def discover_by_folder(
        self,
        folders: Optional[List[str]] = None,
    ) -> List[Path]:
        """
        Discover files in specific nested folders.
        
        Args:
            folders: Paths like 'examples/agent-recipes' to filter by.
            
        Returns:
            List of files that match any of the folder prefixes.
        """
        all_files = self.discover()
        if not folders:
            return all_files
        
        # Normalize folder paths
        normalized_folders = [f.rstrip('/').rstrip('\\') for f in folders]
        
        result = []
        for path in all_files:
            rel_path = path.relative_to(self.root).as_posix()
            for folder in normalized_folders:
                # Match if rel_path starts with folder/ or equals folder
                if rel_path.startswith(folder + '/') or rel_path == folder:
                    result.append(path)
                    break
        return result
    
    def get_folders(self, max_depth: int = 3) -> List[str]:
        """
        Get list of all available folders (including nested).
        
        Args:
            max_depth: Maximum folder depth to include.
            
        Returns:
            Sorted list of folder paths like 'examples/agent-recipes'.
        """
        folders = set()
        
        for path in self.discover():
            rel_path = path.relative_to(self.root)
            parts = rel_path.parts[:-1]  # Exclude filename
            
            # Add all folder levels up to max_depth
            for depth in range(1, min(len(parts) + 1, max_depth + 1)):
                folder_path = '/'.join(parts[:depth])
                if folder_path:
                    folders.add(folder_path)
        
        return sorted(folders)
    
    @staticmethod
    def get_group_for_path(path: Path, root: Path) -> str:
        """
        Get group name for a file path.
        
        Args:
            path: File path.
            root: Root directory.
            
        Returns:
            Group name (first directory or 'root').
        """
        try:
            rel_path = path.relative_to(root)
            if len(rel_path.parts) > 1:
                return rel_path.parts[0]
            return "root"
        except ValueError:
            return "unknown"


def create_script_item(path: Path, root: Path, content: str, suite: str, noun: str) -> RunItem:
    """
    Create a RunItem for a Python file that is run directly.
    
    Args:
        path: Script file.
        root: Root directory of the suite.
        content: Text of the script.
        suite: Suite name.
        noun: What the skip reason of an interactive file calls it.
        
    Returns:
        RunItem with the directives and agent usage found in the file.
    """
    rel_path = path.relative_to(root).as_posix()
    
    # Parse directives from first 30 lines
    lines = content.split('\n')[:30]
    header = '\n'.join(lines)
    
    skip = False
    skip_reason = None
    timeout = None
    require_env = []
    xfail = None
    
    for match in DIRECTIVE_PATTERN.finditer(header):
        key, value = match.group(1), match.group(2).strip()
    
        if key == 'skip':
            skip = value.lower() in ('true', '1', 'yes')
            if skip:
                skip_reason = "skip=true directive"
        elif key == 'timeout':
            try:
                timeout = int(value)
            except ValueError:
                pass
        elif key == 'require_env':
            require_env = [k.strip() for k in value.split(',') if k.strip()]
        elif key == 'xfail':
            xfail = value
    
    # Detect interactive input() calls
    is_interactive = bool(INPUT_PATTERN.search(content))
    if is_interactive and not skip:
        skip = True
        skip_reason = f"Interactive {noun} (contains input())"
    
    # Detect agent-centric usage
    uses_agent = bool(AGENT_PATTERN.search(content))
    uses_agents = bool(AGENTS_PATTERN.search(content))
    uses_workflow = bool(WORKFLOW_PATTERN.search(content))
    
    # Determine runnable status
    runnable = not skip
    runnable_decision = "runnable" if runnable else (skip_reason or "skipped")
    
    return RunItem(
        item_id=rel_path.replace('/', '__').replace('.py', ''),
        suite=suite,
        group=FileDiscovery.get_group_for_path(path, root),
        source_path=path,
        block_index=0,
        language="python",
        code=content,
        script_path=path,
        runnable=runnable,
        runnable_decision=runnable_decision,
        skip=skip,
        skip_reason=skip_reason,
        timeout=timeout,
        require_env=require_env,
        xfail=xfail,
        is_interactive=is_interactive,
        uses_agent=uses_agent,
        uses_agents=uses_agents,
        uses_workflow=uses_workflow,
    )


def get_pythonpath_for_dev(start_path: Path) -> List[str]:
    """
    Get PYTHONPATH additions for local package imports in dev mode.
    
    Searches up from start_path to find src/ directories.
    
    Args:
        start_path: Starting path to search from.
        
    Returns:
        List of paths to add to PYTHONPATH.
    """
    paths = []
    current = Path(start_path).resolve()
    
    for _ in range(10):  # Look up to 10 levels
        # Check for src directory
        src_dir = current / "src"
        if src_dir.exists():
            # Add all immediate subdirs of src
            for subdir in src_dir.iterdir():
                if subdir.is_dir() and not subdir.name.startswith('.'):
                    paths.append(str(subdir))
            break
        
        # Also check for common package directories
        for pkg in ["praisonai-agents", "praisonai"]:
            pkg_dir = current / "src" / pkg
            if pkg_dir.exists():
                paths.append(str(pkg_dir))
        
        parent = current.parent
        if parent == current:
            break
        current = parent
    
    return paths
