"""Unit tests for optional database driver checks in praisonai doctor.

Guards against issue #7246 where non-ImportError exceptions raised while
importing optional database drivers (e.g. ``AttributeError: module 'lib' has
no attribute 'GEN_EMAIL'`` from pyOpenSSL/cryptography skew during
``import pymongo``) escaped to the doctor engine and were reported as ERROR.
"""

import builtins
import sys
import types

from praisonai_code.cli.features.doctor.checks import db_checks
from praisonai_code.cli.features.doctor.models import (
    CheckStatus,
    DoctorConfig,
)


def _patch_import(monkeypatch, target_module: str, exc_or_module):
    """Intercept imports of ``target_module`` in builtins.__import__."""
    monkeypatch.delitem(sys.modules, target_module, raising=False)
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == target_module:
            if isinstance(exc_or_module, BaseException):
                raise exc_or_module
            return exc_or_module
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_mongodb_driver_pyopenssl_attribute_error_returns_warn(monkeypatch):
    """pyOpenSSL/cryptography skew (GEN_EMAIL AttributeError) returns WARN with pin."""
    _patch_import(
        monkeypatch,
        "pymongo",
        AttributeError("module 'lib' has no attribute 'GEN_EMAIL'"),
    )

    result = db_checks.check_db_driver_mongodb(DoctorConfig())

    assert result.status == CheckStatus.WARN
    assert "AttributeError" in result.message
    assert result.details and "GEN_EMAIL" in result.details
    assert result.remediation and "pyopenssl>=23.2.0" in result.remediation.lower()


def test_mongodb_driver_generic_import_failure_returns_warn(monkeypatch):
    """Any non-ImportError while importing pymongo returns WARN, not ERROR."""
    _patch_import(monkeypatch, "pymongo", RuntimeError("broken C extension"))

    result = db_checks.check_db_driver_mongodb(DoctorConfig())

    assert result.status == CheckStatus.WARN
    assert "RuntimeError" in result.message
    assert result.remediation and "pymongo" in result.remediation


def test_mongodb_driver_missing_returns_skip(monkeypatch):
    """Missing pymongo still returns SKIP."""
    _patch_import(monkeypatch, "pymongo", ImportError("No module named 'pymongo'"))

    result = db_checks.check_db_driver_mongodb(DoctorConfig())

    assert result.status == CheckStatus.SKIP


def test_mongodb_driver_available_returns_pass(monkeypatch):
    """Working pymongo still returns PASS with its version."""
    fake_pymongo = types.ModuleType("pymongo")
    fake_pymongo.__version__ = "4.12.1"
    _patch_import(monkeypatch, "pymongo", fake_pymongo)

    result = db_checks.check_db_driver_mongodb(DoctorConfig())

    assert result.status == CheckStatus.PASS
    assert "4.12.1" in result.message


def test_redis_driver_broken_import_returns_warn(monkeypatch):
    """Non-ImportError while importing redis returns WARN."""
    _patch_import(monkeypatch, "redis", RuntimeError("broken redis dependency"))

    result = db_checks.check_db_driver_redis(DoctorConfig())

    assert result.status == CheckStatus.WARN
    assert "RuntimeError" in result.message
    assert result.remediation and "redis" in result.remediation


def test_postgresql_driver_broken_psycopg2_returns_warn(monkeypatch):
    """Non-ImportError while importing psycopg2 returns WARN."""
    _patch_import(
        monkeypatch, "psycopg2", OSError("libpq.so.5: cannot open shared object file")
    )

    result = db_checks.check_db_driver_postgresql(DoctorConfig())

    assert result.status == CheckStatus.WARN
    assert "OSError" in result.message
    assert result.remediation and "psycopg2" in result.remediation


def test_postgresql_driver_broken_asyncpg_returns_warn(monkeypatch):
    """Non-ImportError while importing asyncpg (when psycopg2 is absent) returns WARN."""
    monkeypatch.delitem(sys.modules, "psycopg2", raising=False)
    monkeypatch.delitem(sys.modules, "asyncpg", raising=False)
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "psycopg2":
            raise ImportError("No module named 'psycopg2'")
        if name == "asyncpg":
            raise RuntimeError("broken asyncpg wheel")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    result = db_checks.check_db_driver_postgresql(DoctorConfig())

    assert result.status == CheckStatus.WARN
    assert "RuntimeError" in result.message
    assert result.remediation and "asyncpg" in result.remediation


def test_chromadb_broken_import_returns_warn(monkeypatch):
    """Non-ImportError while importing chromadb returns WARN."""
    _patch_import(monkeypatch, "chromadb", RuntimeError("unsupported sqlite3 version"))

    result = db_checks.check_db_chromadb(DoctorConfig())

    assert result.status == CheckStatus.WARN
    assert "RuntimeError" in result.message
    assert result.remediation and "chromadb" in result.remediation


def test_chromadb_protobuf_mismatch_names_the_dependency(monkeypatch):
    version_error = type("VersionError", (RuntimeError,), {
        "__module__": "google.protobuf.runtime_version",
    })
    _patch_import(monkeypatch, "chromadb", version_error("gencode/runtime mismatch"))

    result = db_checks.check_db_chromadb(DoctorConfig())

    assert result.status == CheckStatus.WARN
    assert "gencode/runtime mismatch" in result.details
    assert "upgrade chromadb and protobuf together" in result.remediation
    assert db_checks.sys.executable in result.remediation


def test_sqlite_connectivity_strips_url_query_options(tmp_path):
    """Query options and fragments on a sqlite:// DSN are not part of the filename."""
    import os
    import sqlite3

    db_file = tmp_path / "doctor.db"
    sqlite3.connect(str(db_file)).close()

    for dsn in (
        f"sqlite:///{db_file}?timeout=30",
        f"sqlite:///{db_file}?mode=ro&cache=shared#frag",
        f"SQLite:///{db_file}?check_same_thread=false",
    ):
        result = db_checks.check_db_connectivity(DoctorConfig(dsn=dsn))
        assert result.status == CheckStatus.PASS, f"failed for {dsn}: {result.message}"

    assert not any("?" in name or "#" in name for name in os.listdir(tmp_path))


def test_sqlite_connectivity_missing_file_reports_clean_path(tmp_path):
    """Missing DB warning should report the clean path without ?query options."""
    import os

    missing = tmp_path / "missing.db"
    result = db_checks.check_db_connectivity(
        DoctorConfig(dsn=f"sqlite:///{missing}?timeout=30")
    )

    assert result.status == CheckStatus.WARN
    assert str(missing) in result.message
    assert "?timeout=30" not in result.message
    assert os.listdir(tmp_path) == []


def test_sqlite_connectivity_in_memory_url_with_options(tmp_path, monkeypatch):
    """In-memory sqlite URLs with query options succeed without creating files."""
    import os

    monkeypatch.chdir(tmp_path)
    for dsn in ("sqlite://", "sqlite://?mode=memory", "sqlite:///:memory:?cache=shared"):
        result = db_checks.check_db_connectivity(DoctorConfig(dsn=dsn))
        assert result.status == CheckStatus.PASS, f"failed for {dsn}: {result.message}"
    assert os.listdir(tmp_path) == []
