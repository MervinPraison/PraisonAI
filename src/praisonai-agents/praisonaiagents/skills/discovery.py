"""Skill discovery and directory scanning."""

import logging
from pathlib import Path
from typing import List, Optional, Set, Tuple

from .parser import find_skill_md, read_properties
from .models import SkillProperties
from ..paths import get_skills_dir, get_project_data_dir, get_cache_dir

logger = logging.getLogger(__name__)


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
    # remote sources). Each source keeps a `current` alias pointing at its
    # last-good versioned tree; adding those makes synced remote skills
    # discoverable by every agent without re-running install, without accessing
    # the network. Append after user skills to preserve their precedence.
    dirs.extend(_cached_remote_skill_dirs())

    # System-level directory (Unix-like systems)
    system_dir = Path("/etc/praison/skills")
    if system_dir.exists() and system_dir.is_dir():
        dirs.append(system_dir)

    return dirs


def _cached_remote_skill_dirs() -> List[Path]:
    dirs = []
    remote_cache = get_cache_dir() / "remote-skills"
    if remote_cache.exists() and remote_cache.is_dir():
        from .remote import _catalog_skill_dirs

        try:
            for source_dir in remote_cache.iterdir():
                current = source_dir / "current"
                if current.exists() and current.is_dir() and current not in dirs:
                    dirs.append(current)
                    dirs.extend(skill for skill in _catalog_skill_dirs(current) if skill not in dirs)
        except OSError:
            pass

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
    skills, _ = _scan_skills(skill_dirs, include_defaults, sources)
    return skills


def _scan_skills(
    skill_dirs: Optional[List[str]],
    include_defaults: bool,
    sources: Optional[List] = None,
) -> Tuple[List[SkillProperties], Set[str]]:
    """Scan once and retain the names actually found by explicit directories."""
    explicit_dirs = []
    for directory in skill_dirs or ():
        path = Path(directory).expanduser().resolve()
        if path.exists() and path.is_dir():
            explicit_dirs.append(path)
    all_dirs = list(explicit_dirs)

    # Refresh before collecting defaults so they see the latest cached tree.
    remote_dirs = []
    if sources:
        try:
            from .remote import fetch_remote_skill_dirs

            remote_dirs = fetch_remote_skill_dirs(sources)
        except Exception as exc:  # noqa: BLE001 - never break local discovery
            logger.warning("Skipping remote skill sources: %s", exc)

    if include_defaults:
        all_dirs.extend(get_default_skill_dirs())
    all_dirs.extend(remote_dirs)

    # Remove duplicates while preserving order
    seen = set()
    unique_dirs = []
    for d in all_dirs:
        if d not in seen:
            seen.add(d)
            unique_dirs.append(d)

    skills = []
    explicit_names: Set[str] = set()
    explicit_dir_set = set(explicit_dirs)

    def _add_skill(item: Path, explicit: bool) -> None:
        # Check if this directory contains a SKILL.md
        if find_skill_md(item) is None:
            return
        try:
            props = read_properties(item)
        except Exception as exc:
            logger.warning("Skipping invalid skill %s: %s", item, exc)
            return
        # G9: log collisions so users can see which skill won
        if any(p.name == props.name for p in skills):
            logger.info(
                "Skill '%s' at %s shadowed by earlier entry (precedence).",
                props.name, item,
            )
            return
        skills.append(props)
        if explicit:
            explicit_names.add(props.name)

    for parent_dir in unique_dirs:
        explicit = parent_dir in explicit_dir_set
        # A returned dir may itself be a single skill (SKILL.md at its root,
        # e.g. a remote repo cached as one skill) or a parent holding skill
        # subdirectories. Handle both without double-counting.
        if find_skill_md(parent_dir) is not None:
            _add_skill(parent_dir, explicit)
            continue
        try:
            for item in parent_dir.iterdir():
                if item.is_dir():
                    _add_skill(item, explicit)
        except PermissionError as exc:
            logger.warning("Cannot read skills directory %s: %s", parent_dir, exc)
        except FileNotFoundError:
            continue  # A concurrent cache refresh can remove an old snapshot.

    return skills, explicit_names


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
