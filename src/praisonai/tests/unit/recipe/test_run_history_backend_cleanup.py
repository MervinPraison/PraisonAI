"""RunHistory.cleanup() with a storage backend instead of run directories."""

import json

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


def test_cleanup_prunes_orphaned_backend_index_entries(history):
    _store(history, "valid-run")
    _store(history, "orphan-run")

    assert history._backend.delete("run:orphan-run") is True

    assert history.cleanup() == 1
    assert [r["run_id"] for r in history.list_runs()] == ["valid-run"]


def test_cleanup_uses_backend_exists_and_falls_back_without_exists(tmp_path):
    from praisonai.recipe.history import RunHistory

    class _SpyBackend:
        def __init__(self):
            self._data = {}
            self.exists_calls = []
            self.load_calls = []

        def save(self, key, data):
            self._data[key] = data

        def load(self, key):
            self.load_calls.append(key)
            return self._data.get(key)

        def delete(self, key):
            return self._data.pop(key, None) is not None

        def exists(self, key):
            self.exists_calls.append(key)
            return key in self._data

    spy = _SpyBackend()
    hist = RunHistory(path=tmp_path / "runs-spy", backend=spy)
    _store(hist, "run-1")
    spy.exists_calls.clear()
    spy.load_calls.clear()

    assert hist.cleanup() == 0
    assert spy.exists_calls == ["run:run-1"]
    assert spy.load_calls.count("run:run-1") == 1

    class _NoExistsBackend:
        def __init__(self):
            self._data = {}

        def save(self, key, data):
            self._data[key] = data

        def load(self, key):
            return self._data.get(key)

        def delete(self, key):
            return self._data.pop(key, None) is not None

    minimal = _NoExistsBackend()
    hist_minimal = RunHistory(path=tmp_path / "runs-min", backend=minimal)
    _store(hist_minimal, "keep-run")
    _store(hist_minimal, "gone-run")
    minimal.delete("run:gone-run")

    assert hist_minimal.cleanup() == 1
    assert [r["run_id"] for r in hist_minimal.list_runs()] == ["keep-run"]


def test_cleanup_file_corrupt_run_json_survives_orphan_pruning(tmp_path):
    from praisonai.recipe.history import RunHistory

    runs_path = tmp_path / "runs"
    file_history = RunHistory(path=runs_path)
    _store(file_history, "valid-run")
    _store(file_history, "corrupt-run")
    _store(file_history, "orphan-run")

    (runs_path / "corrupt-run" / "run.json").write_text("{not valid json")
    (runs_path / "orphan-run" / "run.json").unlink()

    assert file_history.cleanup() == 1
    assert {r["run_id"] for r in file_history.list_runs()} == {
        "valid-run",
        "corrupt-run",
    }
    assert (runs_path / "corrupt-run" / "run.json").exists()


def test_cleanup_file_rejects_traversal_run_id(tmp_path):
    from praisonai.recipe.history import RunHistory, RunHistoryError

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_run = outside / "run.json"
    outside_run.write_text(
        json.dumps(
            {
                "run_id": "../outside",
                "stored_at": "2000-01-01T00:00:00+00:00",
                "retention_days": 1,
            }
        )
    )

    runs_path = tmp_path / "runs"
    file_history = RunHistory(path=runs_path)
    index = file_history._load_index()
    index["runs"]["../outside"] = {
        "recipe": "demo",
        "version": "1.0",
        "status": "success",
        "stored_at": "2000-01-01T00:00:00+00:00",
    }
    file_history._save_index(index)

    with pytest.raises(RunHistoryError):
        file_history._run_exists("../outside")
    with pytest.raises(RunHistoryError):
        file_history._load_run_meta("../outside")
    with pytest.raises(RunHistoryError):
        file_history.cleanup()
    assert outside_run.exists()
