"""Skill discovery and directory scanning."""

import logging
from pathlib import Path
from typing import List, Optional

from .parser import find_skill_md, parse_frontmatter, read_properties
from .models import ParseError, SkillProperties
from ..paths import get_skills_dir, get_project_data_dir, get_cache_dir

logger = logging.getLogger(__name__)


def skill_source_dirs(root: Path) -> List[Path]:
    """Find a single skill, immediate child skills, or a repository's skills/ collection."""
    if find_skill_md(root) is not None:
        return [root]
    directories = [item for item in sorted(root.iterdir()) if item.is_dir() and find_skill_md(item)]
    collection = root / "skills"
    if collection.is_dir() and collection not in directories:
        directories.extend(
            item for item in sorted(collection.iterdir()) if item.is_dir() and find_skill_md(item)
        )
    return directories


def validated_skill_source(root: Path) -> List[tuple[str, Path]]:
    """Validate every skill in an explicit installation source before copying it."""
    import os

    from .validator import validate_metadata

    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a skill directory: {root}")
    skills = []
    seen = set()
    for directory in skill_source_dirs(root):
        if directory.is_symlink() or (directory.parent != root and directory.parent.is_symlink()):
            raise ValueError(f"Symbolic link in skill source: {directory}")
        for parent, subdirs, files in os.walk(directory):
            for name in subdirs + files:
                path = Path(parent) / name
                if path.is_symlink() or (not path.is_dir() and not path.is_file()):
                    raise ValueError(f"Unsupported file in skill source: {path}")
        skill_file = find_skill_md(directory)
        try:
            metadata, _ = parse_frontmatter(skill_file.read_text(encoding="utf-8"))
        except ParseError as exc:
            raise ValueError(f"{skill_file}: {exc}") from exc
        # Legacy child directories were discovered by frontmatter name.
        errors = validate_metadata(metadata, directory if directory.parent == root / "skills" else None)
        if errors:
            raise ValueError(f"{skill_file}: {'; '.join(errors)}")
        name = metadata["name"].strip()
        if name.casefold() in seen:
            raise ValueError(f"Duplicate skill name: {name}")
        seen.add(name.casefold())
        skills.append((name, directory))
    if not skills:
        raise ValueError(f"No SKILL.md found in {root}")
    return skills


def get_default_skill_dirs() -> List[Path]:
    """Get default skill directory locations.

    Uses centralized paths.py for consistent path management.
    Returns directories in precedence order (high to low):
    1. Project: ./.praisonai/skills/ or ./.claude/skills/
    2. User: ~/.praisonai/skills/
    3. System: /etc/praison/skills/ (admin-managed)

    Returns:
        List of existing skill directories
    """
    return _default_skill_dirs([], set())


def _default_skill_dirs(remote_dirs: List[Path], excluded_remote_ids: set[str]) -> List[Path]:
    dirs = []
    cwd = Path.cwd()

    # Project-level directories (use centralized path)
    project_data_dir = get_project_data_dir()
    project_skills = project_data_dir / "skills"
    if project_skills.exists() and project_skills.is_dir():
        dirs.append(project_skills)
    
    # Also check .claude/skills for compatibility
    claude_skills = cwd / ".claude" / "skills"
    if claude_skills.exists() and claude_skills.is_dir():
        dirs.append(claude_skills)

    # G10: Walk ancestor directories for nested `.claude/skills` or
    # `.praisonai/skills` so monorepo packages pick up workspace skills.
    for parent in cwd.parents:
        for sub in (".praisonai/skills", ".claude/skills"):
            p = parent / sub
            if p.exists() and p.is_dir() and p not in dirs:
                dirs.append(p)

    # User-level directory (use centralized path)
    user_skills = get_skills_dir()
    if user_skills.exists() and user_skills.is_dir():
        dirs.append(user_skills)

    # Remote skill cache populated by `praisonai skills sync` (declarative
    # remote sources). Each source keeps a pointer to its
    # last-good versioned tree; adding those makes synced remote skills
    # discoverable by every agent without re-running install. Cheap: a couple
    # of `exists()` checks, no network and no YAML parsing. Lowest precedence
    # (appended after user skills) so local always wins.
    dirs.extend(remote_dirs)
    remote_cache = get_cache_dir() / "remote-skills"
    if remote_cache.exists() and remote_cache.is_dir():
        try:
            from .remote import default_remote_skill_dirs

            dirs.extend(default_remote_skill_dirs(remote_cache, excluded_remote_ids))
        except OSError:
            pass

    # System-level directory (Unix-like systems)
    system_dir = Path("/etc/praison/skills")
    if system_dir.exists() and system_dir.is_dir():
        dirs.append(system_dir)

    return dirs


def discover_skills(
    skill_dirs: Optional[List[str]] = None,
    include_defaults: bool = True,
    sources: Optional[List] = None,
) -> List[SkillProperties]:
    """Discover all valid skills in the given directories.

    Args:
        skill_dirs: List of directory paths to scan for skills.
            Each directory should contain skill subdirectories.
        include_defaults: Whether to include default skill directories
        sources: Optional declarative remote skill sources (URL strings,
            ``{"url","ref"}`` dicts, or objects implementing ``fetch``). These
            are synced into a versioned local cache and scanned after local
            directories. Opt-in and offline-safe (falls back to the last-good
            cache). Remote skills are re-validated by the parser like any other.

    Returns:
        List of SkillProperties for all valid skills found
    """
    all_dirs = []

    # Add explicit directories
    if skill_dirs:
        for d in skill_dirs:
            path = Path(d).expanduser().resolve()
            if path.exists() and path.is_dir():
                all_dirs.append(path)

    # Refresh explicit sources before reading the default cache selection.
    remote_dirs = []
    excluded_remote_ids = set()
    if sources:
        try:
            from .remote import fetch_remote_skill_dirs, remote_default_ids

            excluded_remote_ids = remote_default_ids(sources)
            remote_dirs = fetch_remote_skill_dirs(sources)
        except Exception as exc:  # noqa: BLE001 - never break local discovery
            logger.warning("Skipping remote skill sources: %s", exc)

    if include_defaults:
        all_dirs.extend(_default_skill_dirs(remote_dirs, excluded_remote_ids))
    else:
        all_dirs.extend(remote_dirs)

    # Remove duplicates while preserving order
    seen = set()
    unique_dirs = []
    for d in all_dirs:
        if d not in seen:
            seen.add(d)
            unique_dirs.append(d)

    skills = []
    names = set()

    def _add_skill(item: Path) -> None:
        try:
            props = read_properties(item)
        except Exception as exc:
            logger.warning("Skipping invalid skill %s: %s", item, exc)
            return
        # G9: log collisions so users can see which skill won
        if props.name in names:
            logger.info(
                "Skill '%s' at %s shadowed by earlier entry (precedence).",
                props.name, item,
            )
            return
        skills.append(props)
        names.add(props.name)

    for parent_dir in unique_dirs:
        try:
            for item in skill_source_dirs(parent_dir):
                _add_skill(item)
        except PermissionError as exc:
            logger.warning("Cannot read skills directory %s: %s", parent_dir, exc)
            continue

    return skills


def discover_skill(skill_path: str) -> Optional[SkillProperties]:
    """Discover a single skill from a directory path.

    Args:
        skill_path: Path to a skill directory

    Returns:
        SkillProperties if valid, None otherwise
    """
    path = Path(skill_path).expanduser().resolve()

    if not path.exists() or not path.is_dir():
        return None

    skill_md = find_skill_md(path)
    if skill_md is None:
        return None

    try:
        return read_properties(path)
    except Exception:
        return None
