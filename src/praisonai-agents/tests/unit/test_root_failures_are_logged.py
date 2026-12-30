"""Swallowed failures in the package root, version lookup and outbound
redaction leave a debug trace (T-08).

Each block used to be ``except Exception: pass``. The fallbacks are unchanged;
these tests pin that, and that a debug record with a traceback is written.
"""

import importlib.metadata
import logging

import pytest

import praisonaiagents
from praisonaiagents import _config, _version, secrets
from praisonaiagents import telemetry as telemetry_pkg
from tests.source_scan import silent_handlers

_FILES = ["__init__.py", "_version.py", "secrets.py"]


@pytest.mark.parametrize("rel", _FILES)
def test_no_silent_broad_handlers_left(rel):
    assert silent_handlers(rel) == []


def _debug_records(caplog, logger_name):
    return [r for r in caplog.records
            if r.name == logger_name and r.levelno == logging.DEBUG and r.exc_info]


@pytest.mark.parametrize("broken", ["_get_credential_shape_re", "redact_secrets"])
def test_a_text_the_secret_filter_cannot_check_is_left_out(monkeypatch, caplog, broken):
    def _boom(*args):
        raise RuntimeError("regex broke on private words")

    monkeypatch.setattr(secrets, broken, _boom)
    monkeypatch.setattr(secrets, "_failure_logged", False)
    with caplog.at_level(logging.DEBUG, logger=secrets.__name__):
        results = {secrets.redact_outbound("private words") for _ in range(2)}

    assert results == {secrets._HELD_BACK}
    logged = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(logged) == 1 and "RuntimeError" in caplog.text
    assert "private words" not in caplog.text


def test_version_metadata_failure_is_logged_and_unknown_returned(monkeypatch, caplog):
    def _boom(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(_version, "_version_from_source_tree", lambda: None)
    monkeypatch.setattr(importlib.metadata, "version", _boom)
    with caplog.at_level(logging.DEBUG, logger=_version.__name__):
        with pytest.warns(RuntimeWarning, match="Could not determine"):
            result = _version.get_version()

    assert result == "unknown"
    assert _debug_records(caplog, _version.__name__)


def test_telemetry_init_failure_is_logged_and_import_unaffected(monkeypatch, caplog):
    def _boom():
        raise RuntimeError("telemetry broke")

    monkeypatch.setattr(_config, "TELEMETRY_ENABLED", True)
    monkeypatch.setattr(telemetry_pkg, "get_telemetry", _boom)
    with caplog.at_level(logging.DEBUG, logger=praisonaiagents.__name__):
        result = praisonaiagents._init_telemetry()

    assert result is None
    assert _debug_records(caplog, praisonaiagents.__name__)
