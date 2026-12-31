"""
Unit tests for the per-job durable scratchpad (JobStateStoreProtocol) on
``ConfigYamlScheduleStore``.

Covers:
- get_state returns {} when absent; set/get round-trip and persist across
  fresh store instances (config.yaml)
- clear_state and empty-state-clears semantics
- state is dropped when a job is removed (remove / remove_by_name)
- oversized state is rejected (prior kept)
- the store satisfies the core JobStateStoreProtocol
"""

import json
import os
import tempfile

import yaml

from praisonaiagents.scheduler.models import Schedule, ScheduleJob
from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
from praisonaiagents.scheduler.protocols import JobStateStoreProtocol


def _cfg(d):
    return os.path.join(d, "config.yaml")


def _make_job(name="job", every=1):
    return ScheduleJob(
        name=name,
        schedule=Schedule(kind="every", every_seconds=every),
        message="hello",
    )


class TestJobState:
    def test_absent_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            assert store.get_state("nope") == {}

    def test_set_get_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            store.set_state("j1", {"last_seen_pr": 4821})
            assert store.get_state("j1") == {"last_seen_pr": 4821}

    def test_persists_across_instances(self):
        with tempfile.TemporaryDirectory() as d:
            path = _cfg(d)
            store = ConfigYamlScheduleStore(config_path=path)
            store.set_state("j1", {"cursor": "abc"})
            fresh = ConfigYamlScheduleStore(config_path=path)
            assert fresh.get_state("j1") == {"cursor": "abc"}

    def test_get_returns_copy(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            store.set_state("j1", {"n": 1})
            got = store.get_state("j1")
            got["n"] = 999
            assert store.get_state("j1") == {"n": 1}

    def test_get_returns_deep_copy(self):
        # A mutated nested value in a read result must not leak into the store
        # (bypassing set_state's size cap). Guards the copy-on-read promise.
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            store.set_state("j1", {"seen": [1, 2], "meta": {"k": "v"}})
            got = store.get_state("j1")
            got["seen"].append(3)
            got["meta"]["k"] = "mutated"
            assert store.get_state("j1") == {"seen": [1, 2], "meta": {"k": "v"}}

    def test_set_snapshots_deep_copy(self):
        # Mutating the caller's dict after set_state must not alter stored state.
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            src = {"seen": [1, 2]}
            store.set_state("j1", src)
            src["seen"].append(99)
            assert store.get_state("j1") == {"seen": [1, 2]}

    def test_clear_state(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            store.set_state("j1", {"n": 1})
            store.clear_state("j1")
            assert store.get_state("j1") == {}

    def test_empty_state_clears(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            store.set_state("j1", {"n": 1})
            store.set_state("j1", {})
            assert store.get_state("j1") == {}

    def test_state_dropped_on_remove(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            job = _make_job()
            store.add(job)
            store.set_state(job.id, {"n": 1})
            assert store.remove(job.id) is True
            assert store.get_state(job.id) == {}

    def test_state_dropped_on_remove_by_name(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            job = _make_job(name="daily")
            store.add(job)
            store.set_state(job.id, {"n": 1})
            assert store.remove_by_name("daily") is True
            assert store.get_state(job.id) == {}

    def test_oversized_rejected_keeps_prior(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            store.set_state("j1", {"ok": 1})
            store.set_state("j1", {"big": "x" * (32 * 1024)})
            # oversized write rejected → prior state retained
            assert store.get_state("j1") == {"ok": 1}

    def test_job_state_key_absent_when_empty(self):
        with tempfile.TemporaryDirectory() as d:
            path = _cfg(d)
            store = ConfigYamlScheduleStore(config_path=path)
            store.add(_make_job())
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            assert "job_state" not in data

    def test_satisfies_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConfigYamlScheduleStore(config_path=_cfg(d))
            assert isinstance(store, JobStateStoreProtocol)


class TestInvalidConfigValues:
    """A value the store cannot use costs neither other jobs nor their state."""

    def test_bad_values_cost_no_state_or_other_job(self, tmp_path):
        path = tmp_path / "config.yaml"
        bad = {"id": [1], "name": "list id"}
        path.write_text(yaml.safe_dump({
            "schedules": {"a": bad, "b": _make_job("good").to_dict()},
            "migrated_schedules": 5,
            "job_state": {"b": {"cursor": 7}},
        }, sort_keys=False))
        store = ConfigYamlScheduleStore(config_path=str(path))
        store.add(_make_job("new"))
        assert [j.name for j in store.list()] == ["good", "new"]
        saved = yaml.safe_load(path.read_text())
        assert saved["schedules"]["a"] == bad
        assert saved["job_state"] == {"b": {"cursor": 7}}

    def test_bad_entry_the_user_deleted_does_not_return(self, tmp_path):
        path = tmp_path / "config.yaml"
        for emptied in ("schedules:\n", None):
            path.write_text(yaml.safe_dump({"schedules": {"a": "oops"}}))
            store = ConfigYamlScheduleStore(config_path=str(path))
            if emptied is None:
                path.unlink()
            else:
                path.write_text(emptied)
            job = _make_job()
            store.add(job)
            assert list(yaml.safe_load(path.read_text())["schedules"]) == [job.id]

    def test_migration_does_not_replace_a_bad_entry(self, tmp_path):
        path, legacy, job = tmp_path / "config.yaml", tmp_path / "jobs.json", _make_job()
        path.write_text(yaml.safe_dump({"schedules": {job.id: "oops"}}))
        legacy.write_text(json.dumps([job.to_dict()]))
        store = ConfigYamlScheduleStore(config_path=str(path))
        assert store.migrate_from_json(str(legacy)) == 0
        assert yaml.safe_load(path.read_text())["schedules"] == {job.id: "oops"}
