"""Regression tests for FileMemory JSON/IO error logging and config preservation."""

import builtins
import json
import logging
import tempfile

from praisonaiagents.memory import file_memory
from praisonaiagents.memory.file_memory import FileMemory


def test_corrupt_config_json_is_preserved_and_warns_when_verbose_zero(tmp_path, caplog):
    user_dir = tmp_path / "u1"
    user_dir.mkdir(parents=True)
    config_path = user_dir / "config.json"
    corrupt_bytes = b'{"short_term_limit": 50, broken'
    config_path.write_bytes(corrupt_bytes)

    with caplog.at_level(logging.WARNING, logger=file_memory.logger.name):
        memory = FileMemory(user_id="u1", base_path=str(tmp_path), verbose=0)

    assert memory.config == FileMemory.DEFAULT_CONFIG
    assert config_path.read_bytes() == corrupt_bytes
    assert any(
        r.name == file_memory.logger.name and r.levelno == logging.WARNING
        for r in caplog.records
    )


def test_corrupt_config_json_is_preserved_even_with_overrides(tmp_path, caplog):
    user_dir = tmp_path / "u2"
    user_dir.mkdir(parents=True)
    config_path = user_dir / "config.json"
    corrupt_text = "{not valid json"
    config_path.write_text(corrupt_text, encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=file_memory.logger.name):
        memory = FileMemory(
            user_id="u2",
            base_path=str(tmp_path),
            config={"short_term_limit": 25},
            verbose=0,
        )

    assert memory.config["short_term_limit"] == 25
    assert memory.config["long_term_limit"] == FileMemory.DEFAULT_CONFIG["long_term_limit"]
    assert config_path.read_text(encoding="utf-8") == corrupt_text
    assert any(
        r.name == file_memory.logger.name and r.levelno == logging.WARNING
        for r in caplog.records
    )


def test_non_object_config_json_is_preserved_and_warns(tmp_path, caplog):
    user_dir = tmp_path / "u3"
    user_dir.mkdir(parents=True)
    config_path = user_dir / "config.json"
    raw = "[1, 2, 3]"
    config_path.write_text(raw, encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=file_memory.logger.name):
        memory = FileMemory(user_id="u3", base_path=str(tmp_path), verbose=0)

    assert memory.config == FileMemory.DEFAULT_CONFIG
    assert config_path.read_text(encoding="utf-8") == raw
    assert any(
        r.name == file_memory.logger.name
        and r.levelno == logging.WARNING
        and "expected JSON object" in r.getMessage()
        for r in caplog.records
    )


def test_unreadable_config_json_is_preserved_and_warns(tmp_path, monkeypatch, caplog):
    user_dir = tmp_path / "u4"
    user_dir.mkdir(parents=True)
    config_path = user_dir / "config.json"
    original = json.dumps({"short_term_limit": 42})
    config_path.write_text(original, encoding="utf-8")

    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        if str(file) == str(config_path):
            raise PermissionError("permission denied")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)

    with caplog.at_level(logging.WARNING, logger=file_memory.logger.name):
        memory = FileMemory(user_id="u4", base_path=str(tmp_path), verbose=0)

    monkeypatch.undo()
    assert memory.config == FileMemory.DEFAULT_CONFIG
    assert config_path.read_text(encoding="utf-8") == original
    assert any(
        r.name == file_memory.logger.name
        and r.levelno == logging.WARNING
        and "Error reading" in r.getMessage()
        for r in caplog.records
    )


def test_missing_config_json_writes_default_config(tmp_path):
    memory = FileMemory(user_id="fresh", base_path=str(tmp_path), verbose=0)
    assert memory.config_file.exists()
    assert json.loads(memory.config_file.read_text(encoding="utf-8")) == FileMemory.DEFAULT_CONFIG


def test_read_json_logs_warning_when_verbose_zero(tmp_path, caplog):
    memory = FileMemory(user_id="read_err", base_path=str(tmp_path), verbose=0)
    bad_json = memory.short_term_file
    bad_json.write_text("{corrupt", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=file_memory.logger.name):
        result = memory._read_json(bad_json, [])

    assert result == []
    assert any(
        r.name == file_memory.logger.name
        and r.levelno == logging.WARNING
        and "Error reading" in r.getMessage()
        for r in caplog.records
    )

    bad_utf8 = memory.long_term_file
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=file_memory.logger.name):
        result = memory._read_json(bad_utf8, [])

    assert result == []
    assert any(
        r.name == file_memory.logger.name
        and r.levelno == logging.WARNING
        and "Error reading" in r.getMessage()
        for r in caplog.records
    )


def test_write_json_logs_warning_on_os_error_when_verbose_zero(tmp_path, monkeypatch, caplog):
    memory = FileMemory(user_id="write_err", base_path=str(tmp_path), verbose=0)

    def fail_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail_replace)

    with caplog.at_level(logging.WARNING, logger=file_memory.logger.name):
        ok = memory._write_json(memory.short_term_file, [{"content": "x"}])

    assert ok is False
    assert any(
        r.name == file_memory.logger.name
        and r.levelno == logging.WARNING
        and "Error writing" in r.getMessage()
        for r in caplog.records
    )

    def fail_mkstemp(*args, **kwargs):
        raise PermissionError("read-only directory")

    monkeypatch.setattr(tempfile, "mkstemp", fail_mkstemp)
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger=file_memory.logger.name):
        ok = memory._write_json(memory.short_term_file, [{"content": "y"}])

    assert ok is False
    assert any(
        r.name == file_memory.logger.name
        and r.levelno == logging.WARNING
        and "Error writing" in r.getMessage()
        for r in caplog.records
    )
