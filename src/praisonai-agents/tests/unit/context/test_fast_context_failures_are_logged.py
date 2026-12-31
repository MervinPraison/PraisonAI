"""Swallowed failures under ``praisonaiagents/context/fast/`` leave a debug trace (T-08)."""

import builtins
import logging
from pathlib import Path

from praisonaiagents.context.fast import search_tools
from praisonaiagents.context.fast.indexer import file_indexer
from tests.source_scan import silent_handlers


def test_no_silent_broad_handlers_in_fast_context():
    assert silent_handlers("context/fast") == []


def _fail_opening(monkeypatch, filename):
    real_open = builtins.open

    def fake_open(file, *a, **k):
        if Path(file).name == filename:
            raise PermissionError("denied")
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)


def test_unreadable_gitignore_in_search_tools_is_logged(tmp_path, monkeypatch, caplog):
    (tmp_path / ".gitignore").write_text("*.log\n")
    _fail_opening(monkeypatch, ".gitignore")
    with caplog.at_level(logging.DEBUG, logger=search_tools.logger.name):
        patterns = search_tools._load_gitignore_patterns(str(tmp_path))
    assert "*.log" not in patterns
    assert any(r.exc_info and ".gitignore" in r.getMessage() for r in caplog.records
               if r.name == search_tools.logger.name and r.levelno == logging.DEBUG)


def test_unreadable_gitignore_in_file_indexer_is_logged(tmp_path, monkeypatch, caplog):
    (tmp_path / ".gitignore").write_text("*.log\n")
    indexer = file_indexer.FileIndexer(str(tmp_path))
    _fail_opening(monkeypatch, ".gitignore")
    with caplog.at_level(logging.DEBUG, logger=file_indexer.logger.name):
        indexer._load_gitignore()
    assert "*.log" not in indexer._gitignore_patterns
    assert any(r.exc_info and ".gitignore" in r.getMessage() for r in caplog.records
               if r.name == file_indexer.logger.name and r.levelno == logging.DEBUG)
