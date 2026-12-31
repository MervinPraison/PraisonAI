"""Both schedule stores report a failed save and keep what others have saved."""
import json
import threading
from pathlib import Path
from unittest import mock

import pytest
import yaml

from praisonaiagents.scheduler import store as file_store
from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
from praisonaiagents.scheduler.models import Schedule, ScheduleJob
from praisonaiagents.scheduler.store import FileScheduleStore

OPEN = {
    "file": lambda path: FileScheduleStore(store_dir=str(path)),
    "config_yaml": lambda path: ConfigYamlScheduleStore(config_path=str(path / "config.yaml")),
}


@pytest.fixture(params=OPEN)
def reopen(request, tmp_path):
    """Open the store on the same files again, as another process does."""
    return lambda: OPEN[request.param](tmp_path)


def _job(name="job"):
    return ScheduleJob(name=name, message="hi", schedule=Schedule(kind="every", every_seconds=60))


def _full_disk(*args, **kwargs):
    raise OSError("disk full")


def test_a_failed_save_raises_changes_nothing_and_fires_no_hook(reopen):
    store = reopen()
    kept = _job("kept")
    store.add(kept)
    edited = ScheduleJob.from_dict({**kept.to_dict(), "message": "edited"})
    changes = [lambda: store.add(_job("new")), lambda: store.update(edited),
               lambda: store.remove(kept.id), lambda: store.remove_by_name("kept")]
    with mock.patch("os.replace", _full_disk), \
            mock.patch.object(file_store, "emit_schedule_add") as added, \
            mock.patch.object(file_store, "emit_schedule_remove") as removed:
        for change in changes:
            with pytest.raises(OSError):
                change()
    assert not added.called and not removed.called
    for view in (store, reopen()):
        assert [(j.name, j.message) for j in view.list()] == [("kept", "hi")]


def test_history_of_two_processes_is_merged(reopen):
    one, two = reopen(), reopen()
    one.log_run("j1", "succeeded")
    two.log_run("j2", "succeeded")
    one.log_run("j3", "succeeded")
    assert [r.job_id for r in reopen().get_history()] == ["j3", "j2", "j1"]


def test_history_that_could_not_be_saved_is_saved_later(reopen):
    store = reopen()
    with mock.patch("os.replace", _full_disk):
        store.log_run("j1", "succeeded")
    assert reopen().get_history() == []
    store.log_run("j2", "succeeded")
    assert [r.job_id for r in reopen().get_history()] == ["j2", "j1"]


def test_history_of_many_threads_with_their_own_store(reopen):
    threads = [threading.Thread(target=lambda i=i: reopen().log_run(f"j{i}", "succeeded")) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(reopen().get_history()) == 8


# ── config.yaml only ─────────────────────────────────────────────────

def _config(tmp_path):
    return ConfigYamlScheduleStore(config_path=str(tmp_path / "config.yaml"))


def test_a_failed_removal_keeps_the_state_of_the_job(tmp_path):
    store, job = _config(tmp_path), _job()
    store.add(job)
    store.set_state(job.id, {"cursor": 7})
    with mock.patch("os.replace", _full_disk), pytest.raises(OSError):
        store.remove(job.id)
    assert store.get_state(job.id) == {"cursor": 7}


def test_a_damaged_config_is_kept_and_add_reports_it(tmp_path):
    store = _config(tmp_path)
    kept = _job("one")
    store.add(kept)
    path = tmp_path / "config.yaml"
    damaged = path.read_text() + "\n  : [cut"
    path.write_text(damaged)
    for change in (
        lambda: store.add(_job("two")),
        lambda: store.update(kept),
        lambda: store.remove(kept.id),
        lambda: store.remove_by_name("one"),
    ):
        with pytest.raises(OSError):
            change()
    assert path.read_text() == damaged
    assert [j.name for j in store.list()] == ["one"]


def test_claiming_from_a_damaged_config_is_logged_once(tmp_path, caplog):
    store = _config(tmp_path)
    store.add(_job())
    path = tmp_path / "config.yaml"
    good = path.read_text()
    path.write_text(good + "\n  : [cut")
    later = 10_000_000_000.0
    for _ in range(3):
        assert store.claim_due(later, "me") == []
    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 1

    path.write_text(good)
    assert [j.name for j in store.claim_due(later, "me")] == ["job"]


def test_failed_state_save_raises_and_rolls_back(tmp_path):
    store, job = _config(tmp_path), _job()
    store.add(job)
    store.set_state(job.id, {"cursor": 1})
    with mock.patch("os.replace", _full_disk):
        with pytest.raises(OSError):
            store.set_state(job.id, {"cursor": 2})
        assert store.get_state(job.id) == {"cursor": 1}
        with pytest.raises(OSError):
            store.clear_state(job.id)
        assert store.get_state(job.id) == {"cursor": 1}
    assert _config(tmp_path).get_state(job.id) == {"cursor": 1}


def test_claim_due_auto_retire_drops_job_state(tmp_path):
    store = _config(tmp_path)
    job = ScheduleJob(
        name="expired",
        message="hi",
        schedule=Schedule(kind="every", every_seconds=60),
        until="2020-01-01T00:00:00+00:00",
    )
    store.add(job)
    store.set_state(job.id, {"cursor": 9})
    assert store.claim_due(1_800_000_000.0, "worker") == []
    assert store.list() == []
    assert store.get_state(job.id) == {}
    assert _config(tmp_path).get_state(job.id) == {}


def test_a_damaged_history_is_not_overwritten(tmp_path):
    store = _config(tmp_path)
    path = tmp_path / "run_history.yaml"
    path.write_text("- [cut")
    store.log_run("j1", "succeeded")
    assert path.read_text() == "- [cut"
    assert [r.job_id for r in store.get_history()] == ["j1"]


@pytest.mark.parametrize("bad", [{"message": "no name"}, {"name": "x", "context_from": 3}, "oops"])
def test_a_bad_entry_costs_no_other_job_and_is_kept(tmp_path, bad):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(
        {"server": {"port": 1}, "schedules": {"a": bad, "b": _job("good").to_dict()}}, sort_keys=False))
    store = _config(tmp_path)
    store.add(_job("new"))
    assert [j.name for j in store.list()] == ["good", "new"]
    saved = yaml.safe_load(path.read_text())
    assert saved["schedules"]["a"] == bad
    assert saved["server"] == {"port": 1}


def _legacy(tmp_path, *jobs):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps([j.to_dict() for j in jobs]))
    return str(path)


def test_a_migrated_job_that_was_removed_does_not_return(tmp_path):
    old, late = _job("old"), _job("late")
    legacy = _legacy(tmp_path, old)
    store = _config(tmp_path)
    assert store.migrate_from_json(legacy) == 1
    assert store.remove(old.id)

    assert _config(tmp_path).migrate_from_json(legacy) == 0
    assert _config(tmp_path).list() == []
    # A job that the old store gets later is still taken over.
    _legacy(tmp_path, old, late)
    assert _config(tmp_path).migrate_from_json(legacy) == 1
    assert [j.name for j in _config(tmp_path).list()] == ["late"]


def test_migration_keeps_a_job_another_process_added(tmp_path):
    store = _config(tmp_path)
    _config(tmp_path).add(_job("other"))
    assert store.migrate_from_json(_legacy(tmp_path, _job("old"))) == 1
    assert sorted(j.name for j in _config(tmp_path).list()) == ["old", "other"]


def test_a_failed_migration_counts_nothing_and_is_tried_again(tmp_path):
    store, legacy = _config(tmp_path), _legacy(tmp_path, _job("old"))
    with mock.patch("os.replace", _full_disk):
        assert store.migrate_from_json(legacy) == 0
    assert store.list() == []
    assert store.migrate_from_json(legacy) == 1
    assert Path(legacy).exists()
