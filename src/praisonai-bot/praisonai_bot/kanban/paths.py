"""Path utilities for kanban data storage."""
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def get_praisonai_home() -> Path:
    """Get PraisonAI home directory (honouring ``PRAISONAI_HOME``)."""
    from .._paths import praisonai_home

    return praisonai_home()


def get_kanban_db_path(board: Optional[str] = None) -> Path:
    """Get kanban database path.
    
    Args:
        board: Board slug for multi-board support. None for default board.
        
    Returns:
        Path to SQLite database file.
    """
    home = get_praisonai_home()
    
    # Read from environment variable for override
    if board is None:
        board = os.environ.get('PRAISONAI_KANBAN_BOARD')
        if not board:
            # Try to read from persisted config file
            try:
                import json
                from .._paths import resolve_home_path

                config_file = resolve_home_path("kanban_config.json", migrate_legacy=True)
                if config_file.exists():
                    with open(config_file) as f:
                        config = json.load(f)
                        board = config.get('active_board', 'default')
                else:
                    board = 'default'
            except Exception:
                board = 'default'
    
    # Legacy override for single DB file
    if db_override := os.environ.get('PRAISONAI_KANBAN_DB'):
        return Path(db_override)
    
    # Default board at root
    if board == 'default':
        from .._paths import resolve_home_path

        return resolve_home_path("kanban.db", migrate_legacy=True)
    
    # Multi-board at boards/<slug>/
    from .._paths import resolve_home_path

    db_path = resolve_home_path(
        "kanban", "boards", board, "kanban.db", migrate_legacy=True
    )
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def get_kanban_boards_dir() -> Path:
    """Get kanban boards directory."""
    return get_praisonai_home() / "kanban" / "boards"


def list_available_boards() -> list[str]:
    """List all available board slugs."""
    from .._paths import (
        LegacyMigrationError,
        is_custom_praisonai_home,
        legacy_praisonai_home,
        migrate_legacy_file,
    )

    if is_custom_praisonai_home():
        legacy_boards = legacy_praisonai_home() / "kanban" / "boards"
        if legacy_boards.is_dir() and not legacy_boards.is_symlink():
            for board_dir in legacy_boards.iterdir():
                if (
                    board_dir.is_dir()
                    and not board_dir.is_symlink()
                    and (board_dir / "kanban.db").is_file()
                ):
                    try:
                        migrate_legacy_file(
                            "kanban", "boards", board_dir.name, "kanban.db"
                        )
                    except LegacyMigrationError as exc:
                        logger.warning(
                            "Skipping legacy kanban board %s migration: %s",
                            board_dir.name,
                            exc,
                        )

    boards_dir = get_kanban_boards_dir()
    if not boards_dir.exists():
        return ["default"]
    
    boards = ["default"]  # Always include default
    
    for board_dir in boards_dir.iterdir():
        if board_dir.is_dir() and (board_dir / "kanban.db").exists():
            boards.append(board_dir.name)
    
    return sorted(set(boards))