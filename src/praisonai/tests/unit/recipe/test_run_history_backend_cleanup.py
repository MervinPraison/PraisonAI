"""RunHistory.cleanup() with a storage backend instead of run directories."""

import pytest


@pytest.fixture
def history(tmp_path, monkeypatch):
    from praisonaiagents.storage import SQLiteBackend

    from praisonai.recipe.history import RunHistory

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return RunHistory(
        path=tmp_path / "runs", backend=SQLiteBackend(str(tmp_path / "runs.db"))
    )


def _store(history, run_id, **kwargs):
    from praisonai.recipe.models import RecipeResult

    return history.store(
        RecipeResult(
            run_id=run_id,
            recipe="demo",
            version="1.0",
            status="success",
            output={"a": 1},
        ),
        **kwargs,
    )


def test_cleanup_keeps_runs_stored_in_backend(history):
    _store(history, "run-1")

    assert history.cleanup() == 0
    assert [r["run_id"] for r in history.list_runs()] == ["run-1"]


def test_cleanup_drops_expired_backend_runs(history, monkeypatch):
    from praisonai.recipe import history as history_module

    monkeypatch.setattr(
        history_module, "_get_timestamp", lambda: "2000-01-01T00:00:00+00:00"
    )
    _store(history, "old-run", data_policy={"retention_days": 7})
    monkeypatch.undo()
    _store(history, "new-run", data_policy={"retention_days": 7})

    assert history.cleanup() == 1
    assert [r["run_id"] for r in history.list_runs()] == ["new-run"]
    assert history._backend.load("run:old-run") is None
