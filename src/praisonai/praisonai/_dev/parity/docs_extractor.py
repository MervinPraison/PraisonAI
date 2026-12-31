"""
Documentation Extractor Base Classes for PraisonAI SDK.

Extracts documented topics from MDX files for parity tracking.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Set
import yaml

from ._paths import find_repo_root


def find_docs_root(repo_root: Optional[Path] = None) -> Path:
    """
    Locate the PraisonAIDocs ``docs/`` directory relative to the repo root.

    Checks ``<repo>/PraisonAIDocs/docs`` (CI checkout layout) and
    ``<repo>/../PraisonAIDocs/docs`` (sibling checkout layout). Raises
    ``FileNotFoundError`` when neither exists so callers never silently
    fall back to a machine-specific path or write zero-count trackers.
    """
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    candidates = (
        root / "PraisonAIDocs" / "docs",
        root.parent / "PraisonAIDocs" / "docs",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate PraisonAIDocs/docs (checked: {tried}). "
        "Clone PraisonAIDocs alongside the repository or pass --docs-root <path>."
    )


def validate_docs_dir(directory: Path, label: str = "Documentation directory") -> Path:
    """
    Verify that a documentation directory exists, is a directory, and is readable.

    Raises:
        FileNotFoundError: If ``directory`` does not exist.
        NotADirectoryError: If ``directory`` is not a directory.
        PermissionError: If ``directory`` cannot be read.
    """
    path = Path(directory)
    if not path.exists():
        raise FileNotFoundError(
            f"{label} does not exist: {path}. "
            "Pass --docs-root <path> pointing to a valid PraisonAIDocs/docs checkout."
        )
    if not path.is_dir():
        raise NotADirectoryError(f"{label} is not a directory: {path}")
    try:
        next(path.iterdir(), None)
    except PermissionError as exc:
        raise PermissionError(f"{label} is not readable: {path}") from exc
    return path


@dataclass
class DocsTopic:
    """Information about a documented topic."""
    name: str           # Normalized topic name (e.g., "agent")
    title: str          # Original title from frontmatter
    path: str           # Relative path to MDX file
    category: str       # Category: concepts, features, guides, cli, etc.
    sidebar_title: Optional[str] = None  # Optional sidebar title
    description: Optional[str] = None    # Optional description
    line_count: int = 0  # Number of lines in the documentation file


@dataclass
class DocsFeatures:
    """Extracted documentation topics from an SDK."""
    topics: List[DocsTopic] = field(default_factory=list)
    categories: Dict[str, List[str]] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'topics': [
                {
                    'name': t.name,
                    'title': t.title,
                    'path': t.path,
                    'category': t.category,
                    'sidebarTitle': t.sidebar_title,
                    'description': t.description,
                }
                for t in self.topics
            ],
            'categories': self.categories,
        }
    
    def get_topic_names(self) -> Set[str]:
        """Get set of all normalized topic names."""
        return {t.name for t in self.topics}


class DocsExtractor(Protocol):
    """Protocol for documentation extraction."""
    
    def extract(self) -> DocsFeatures:
        """Extract all documented topics."""
        ...
    
    def get_topic_names(self) -> Set[str]:
        """Get normalized topic names."""
        ...


class BaseDocsExtractor:
    """
    Base class for documentation extractors.
    
    Provides common functionality for parsing MDX frontmatter
    and normalizing topic names.
    """
    
    def __init__(self, docs_root: Optional[Path] = None):
        """Initialize extractor with documentation root path."""
        if docs_root is None:
            docs_root = find_docs_root()
        self.docs_root = Path(docs_root).resolve()
    
    def _parse_frontmatter(self, file_path: Path) -> Dict[str, str]:
        """
        Parse YAML frontmatter from an MDX file.
        
        Returns dict with title, sidebarTitle, description, icon.

        Raises:
            OSError: If ``file_path`` cannot be read.
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            return {}
        
        # Match YAML frontmatter between --- markers
        match = re.match(r'^---\s*\n(.*?)\n---', content, re.DOTALL)
        if not match:
            return {}
        
        try:
            frontmatter = yaml.safe_load(match.group(1))
            if isinstance(frontmatter, dict):
                return frontmatter
        except yaml.YAMLError:
            pass
        
        return {}
    
    def _normalize_topic_name(self, name: str) -> str:
        """
        Normalize a topic name for comparison.
        
        - Lowercase
        - Replace underscores with hyphens
        - Handle common variations
        """
        from .topic_normalizer import normalize_topic
        return normalize_topic(name)
    
    def _extract_topic_from_path(self, file_path: Path, base_path: Path) -> Optional[DocsTopic]:
        """
        Extract a DocsTopic from an MDX file.
        
        Args:
            file_path: Path to the MDX file
            base_path: Base path for calculating relative paths
            
        Returns:
            DocsTopic or None if extraction fails
        """
        frontmatter = self._parse_frontmatter(file_path)
        
        # Get title - prefer sidebarTitle, then title, then filename
        title = frontmatter.get('sidebarTitle') or frontmatter.get('title')
        if not title:
            title = file_path.stem.replace('-', ' ').title()
        
        # Determine category from path
        rel_path = file_path.relative_to(base_path)
        parts = rel_path.parts
        category = parts[0] if len(parts) > 1 else 'root'
        
        # Normalize the topic name from the filename
        raw_name = file_path.stem
        normalized_name = self._normalize_topic_name(raw_name)
        
        # Count lines in the file
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                line_count = sum(1 for _ in f)
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                line_count = sum(1 for _ in f)
        
        return DocsTopic(
            name=normalized_name,
            title=title,
            path=str(rel_path),
            category=category,
            sidebar_title=frontmatter.get('sidebarTitle'),
            description=frontmatter.get('description'),
            line_count=line_count,
        )
    
    def _scan_directory(self, directory: Path, base_path: Path) -> List[DocsTopic]:
        """
        Recursively scan a directory for MDX files.
        
        Args:
            directory: Directory to scan
            base_path: Base path for relative path calculation
            
        Returns:
            List of DocsTopic objects

        Raises:
            OSError: If ``directory`` or any subdirectory/file cannot be read.
        """
        topics = []
        
        if not directory.exists():
            return topics

        def _raise_walk_error(error: OSError) -> None:
            raise error

        for root, dirnames, filenames in os.walk(directory, onerror=_raise_walk_error):
            dirnames.sort()
            root_path = Path(root)
            for filename in sorted(filenames):
                if not filename.endswith(".mdx"):
                    continue
                topic = self._extract_topic_from_path(root_path / filename, base_path)
                if topic:
                    topics.append(topic)
        
        return topics
