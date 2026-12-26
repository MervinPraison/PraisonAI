"""Tests for declarative gateway schedules (Issue #4913).

Covers the three parity arms:
- YAML/schema validation (``ScheduleConfigSchema``)
- config→store coercion + idempotent upsert (``load_schedules_into_store``)
- the CLI mutation surface (``GatewayHandler.schedules``)
"""

from types import SimpleNamespace

import pytest
import yaml


def _spec(**overrides):
    # Default to an interval trigger so coercion tests don't require the
    # optional ``croniter`` engine (cron parsing is covered separately).
    base = {
        "agent": "personal",
        "prompt": "Summarise my day",
        "every": "24h",
        "deliver": {"channel": "telegram", "channel_id": "12345"},
    }
    base.update(overrides)
    return base


# ── schema validation ────────────────────────────────────────────────────

def test_schedule_schema_accepts_cron():
    from praisonai_bot.bots._config_schema import ScheduleConfigSchema

    s = ScheduleConfigSchema(**_spec(every=None, cron="0 8 * * *"))
    assert s.agent == "personal"
    assert s.cron == "0 8 * * *"
    assert s.deliver.channel == "telegram"
    assert s.deliver.channel_id == "12345"


def test_schedule_schema_requires_one_trigger():
    from praisonai_bot.bots._config_schema import ScheduleConfigSchema

    with pytest.raises(Exception):
        ScheduleConfigSchema(agent="a", prompt="p")  # no cron/every/at


def test_schedule_schema_rejects_multiple_triggers():
    from praisonai_bot.bots._config_schema import ScheduleConfigSchema

    with pytest.raises(Exception):
        ScheduleConfigSchema(agent="a", prompt="p", cron="0 8 * * *", every="24h")


def test_gateway_schema_carries_schedules():
    from praisonai_bot.bots._config_schema import GatewayConfigSchema

    cfg = GatewayConfigSchema(
        channels={"telegram": {"token": "x"}},
        schedules={"morning-brief": _spec()},
    )
    assert "morning-brief" in cfg.schedules
    # Schedules are kept as raw dicts on the gateway schema (best-effort,
    # per-entry validation happens in the loader) so a malformed entry cannot
    # reject the whole config.
    assert cfg.schedules["morning-brief"]["agent"] == "personal"


def test_gateway_schema_does_not_abort_on_malformed_schedule():
    """A malformed schedule entry must NOT block the whole gateway (#4913)."""
    from praisonai_bot.bots._config_schema import GatewayConfigSchema

    # "bad" has no trigger — invalid per ScheduleConfigSchema — but the gateway
    # config must still validate so the gateway can start and skip it at load.
    cfg = GatewayConfigSchema(
        channels={"telegram": {"token": "x"}},
        schedules={"good": _spec(), "bad": {"agent": "x", "prompt": "p"}},
    )
    assert set(cfg.schedules) == {"good", "bad"}


# ── config → store coercion ──────────────────────────────────────────────

class _FakeStore:
    def __init__(self):
        self.jobs = {}

    def get(self, job_id):
        return self.jobs.get(job_id)

    def add(self, job):
        if job.id in self.jobs:
            raise ValueError("exists")
        self.jobs[job.id] = job

    def update(self, job):
        # Mirror the real store: ``update`` preserves only the lease, not
        # ``last_run_at`` — the loader is responsible for carrying that over.
        self.jobs[job.id] = job

    def list(self, agent_id=None, principal=None):
        return list(self.jobs.values())

    def remove(self, job_id):
        return self.jobs.pop(job_id, None) is not None


def test_job_from_config_delivery():
    from praisonai_bot.scheduler import schedule_job_from_config

    job = schedule_job_from_config("morning-brief", _spec())
    assert job.name == "morning-brief"
    assert job.agent_id == "personal"
    assert job.message == "Summarise my day"
    assert job.delivery is not None
    assert job.delivery.channel == "telegram"
    assert job.delivery.channel_id == "12345"


def test_schedule_tz_is_validated_and_carried_to_the_job():
    from praisonai_bot.bots._config_schema import ScheduleConfigSchema
    from praisonai_bot.scheduler import schedule_job_from_config

    assert ScheduleConfigSchema(**_spec(tz="Europe/London")).tz == "Europe/London"
    with pytest.raises(ValueError, match="Unknown IANA timezone"):
        ScheduleConfigSchema(**_spec(tz="Mars/Olympus"))

    job = schedule_job_from_config("brief", _spec(every=None, at="2030-01-01T07:00:00", tz="Europe/London"))
    assert job.schedule.tz == "Europe/London"
    assert job.schedule.at.endswith("+00:00")  # 07:00 London in January is UTC+0

    summer = schedule_job_from_config("brief", _spec(every=None, at="2030-07-01T07:00:00", tz="Europe/London"))
    assert summer.schedule.at.endswith("+01:00")  # British Summer Time


def test_cron_schedule_tz_fires_at_local_time_across_dst():
    pytest.importorskip("croniter")
    from datetime import datetime, timezone
    from praisonaiagents.scheduler.due import next_fire_time
    from praisonai_bot.scheduler import schedule_job_from_config

    job = schedule_job_from_config("brief", _spec(every=None, cron="0 7 * * *", tz="Europe/London"))
    assert job.schedule.tz == "Europe/London"

    def next_utc(base):
        ts = next_fire_time(job.schedule.cron_expr, base.timestamp(), job.schedule.tz)
        return datetime.fromtimestamp(ts, timezone.utc)

    # Clocks go forward on 31 Mar 2030: 07:00 London moves from 07:00 to 06:00 UTC.
    assert next_utc(datetime(2030, 3, 29, 12, tzinfo=timezone.utc)) == datetime(2030, 3, 30, 7, tzinfo=timezone.utc)
    assert next_utc(datetime(2030, 3, 30, 12, tzinfo=timezone.utc)) == datetime(2030, 3, 31, 6, tzinfo=timezone.utc)


def test_schedule_without_tz_is_unchanged():
    from praisonai_bot.scheduler import schedule_job_from_config

    assert schedule_job_from_config("brief", _spec()).schedule.tz is None


def test_job_from_config_failure_deliver():
    from praisonai_bot.scheduler import schedule_job_from_config
    from praisonai_bot.scheduler.executor import ScheduledAgentExecutor

    # Omitted → unset, notices fall back to the result lane.
    job = schedule_job_from_config("m", _spec())
    assert job.failure_delivery is None
    assert ScheduledAgentExecutor._ops_target(job) is job.delivery

    # Concrete target → its own lane.
    job = schedule_job_from_config(
        "m", _spec(failure_deliver={"channel": "slack", "channel_id": "C999"})
    )
    assert job.failure_delivery.channel == "slack"
    assert job.failure_delivery.channel_id == "C999"
    assert ScheduledAgentExecutor._ops_target(job) is job.failure_delivery

    # ``none`` → notices suppressed.
    job = schedule_job_from_config("m", _spec(failure_deliver={"channel": "none"}))
    assert ScheduledAgentExecutor._ops_target(job) is None


def test_schedule_schema_accepts_failure_deliver():
    from praisonai_bot.bots._config_schema import ScheduleConfigSchema

    s = ScheduleConfigSchema(**_spec(failure_deliver={"channel": "none"}))
    assert s.failure_deliver.channel == "none"


def test_job_from_config_every_interval():
    from praisonai_bot.scheduler import schedule_job_from_config

    job = schedule_job_from_config("hb", _spec(every="24h"))
    assert job.schedule.kind == "every"
    assert job.schedule.every_seconds == 24 * 3600


def test_load_into_store_is_idempotent():
    from praisonai_bot.scheduler import load_schedules_into_store

    store = _FakeStore()
    config = {"schedules": {"morning-brief": _spec()}}

    n1 = load_schedules_into_store(config, store)
    n2 = load_schedules_into_store(config, store)

    assert n1 == 1
    assert n2 == 1
    # Idempotent on a stable id: re-loading must not duplicate.
    assert len(store.jobs) == 1


def test_load_skips_malformed_entry():
    from praisonai_bot.scheduler import load_schedules_into_store

    store = _FakeStore()
    config = {"schedules": {"good": _spec(), "bad": {"agent": "x"}}}  # bad: no trigger

    loaded = load_schedules_into_store(config, store)
    assert loaded == 1
    assert len(store.jobs) == 1


def test_load_no_schedules_is_noop():
    from praisonai_bot.scheduler import load_schedules_into_store

    store = _FakeStore()
    assert load_schedules_into_store({}, store) == 0
    assert store.jobs == {}


def test_load_preserves_last_run_at_on_upsert():
    """Re-loading must not reset run-state and re-fire the job (#4913)."""
    from praisonai_bot.scheduler import load_schedules_into_store

    store = _FakeStore()
    config = {"schedules": {"morning-brief": _spec()}}
    load_schedules_into_store(config, store)

    # Simulate the job having already run once.
    (job_id,) = list(store.jobs)
    store.jobs[job_id].last_run_at = 1_000_000.0

    # Re-load the same config (e.g. gateway restart / hot-reload).
    load_schedules_into_store(config, store)
    assert store.jobs[job_id].last_run_at == 1_000_000.0


def test_load_prunes_removed_config_job():
    """A schedule removed from YAML must stop firing after reconcile (#4913)."""
    from praisonai_bot.scheduler import load_schedules_into_store

    store = _FakeStore()
    load_schedules_into_store(
        {"schedules": {"a": _spec(), "b": _spec()}}, store
    )
    assert len(store.jobs) == 2

    # "b" removed from config → pruned on next load.
    load_schedules_into_store({"schedules": {"a": _spec()}}, store)
    assert len(store.jobs) == 1


def test_failed_update_keeps_declared_schedule_and_prunes_only_removed_jobs(monkeypatch):
    from praisonai_bot.scheduler import load_schedules_into_store

    store = _FakeStore()
    load_schedules_into_store({"schedules": {"keep": _spec(), "remove": _spec()}}, store)
    old = next(job for job in store.jobs.values() if job.name == "keep")
    old.last_run_at = 1000.0

    def fail_update(job):
        raise OSError("temporary update failure")

    monkeypatch.setattr(store, "update", fail_update)
    assert load_schedules_into_store(
        {"schedules": {"keep": _spec(prompt="New prompt")}}, store
    ) == 0
    assert list(store.jobs.values()) == [old]
    assert old.last_run_at == 1000.0


def test_prune_leaves_chat_created_jobs_untouched():
    """Reconciliation only prunes config-owned (cfg-*) jobs (#4913)."""
    from praisonai_bot.scheduler import load_schedules_into_store
    from praisonaiagents.scheduler.models import ScheduleJob
    from praisonaiagents.scheduler.parser import parse_schedule

    store = _FakeStore()
    chat_job = ScheduleJob(
        id="chat-random-xyz",
        name="chat-job",
        schedule=parse_schedule("*/24h"),
        message="from chat",
    )
    store.add(chat_job)

    # Load an empty schedules block: config-owned jobs would be pruned, but the
    # chat-created job (non ``cfg-`` id) must survive.
    load_schedules_into_store({"schedules": {}}, store)
    assert "chat-random-xyz" in store.jobs


# ── CLI mutation surface ─────────────────────────────────────────────────

def test_cli_schedule_add_list_remove(tmp_path):
    from praisonai_bot.cli.features.gateway import GatewayHandler

    config_path = str(tmp_path / "gateway.yaml")
    handler = GatewayHandler()

    # add
    code = handler.schedules(SimpleNamespace(
        schedules_command="add", name="morning-brief", agent="personal",
        prompt="Summarise my day", cron="0 8 * * *", every=None, at=None,
        channel="telegram", channel_id="12345", pre_run=None,
        config_file=config_path,
    ))
    assert code == 0

    with open(config_path) as f:
        data = yaml.safe_load(f)
    assert data["schedules"]["morning-brief"]["agent"] == "personal"
    assert data["schedules"]["morning-brief"]["cron"] == "0 8 * * *"  # noqa
    assert data["schedules"]["morning-brief"]["deliver"]["channel"] == "telegram"

    # list (should not error)
    assert handler.schedules(SimpleNamespace(
        schedules_command="list", config_file=config_path,
    )) == 0

    # remove
    assert handler.schedules(SimpleNamespace(
        schedules_command="remove", name="morning-brief", config_file=config_path,
    )) == 0
    with open(config_path) as f:
        data = yaml.safe_load(f)
    assert "morning-brief" not in (data.get("schedules") or {})


def test_cli_schedule_add_requires_single_trigger(tmp_path):
    from praisonai_bot.cli.features.gateway import GatewayHandler

    config_path = str(tmp_path / "gateway.yaml")
    code = GatewayHandler().schedules(SimpleNamespace(
        schedules_command="add", name="x", agent="a", prompt="p",
        cron="0 8 * * *", every="24h", at=None,
        channel=None, channel_id=None, pre_run=None, config_file=config_path,
    ))
    assert code == 1


def test_cli_schedule_add_refuses_to_clobber_broken_config(tmp_path):
    """`schedule add` must not overwrite an unreadable config (#4913)."""
    from praisonai_bot.cli.features.gateway import GatewayHandler

    config_path = tmp_path / "gateway.yaml"
    # A file that exists but is not a YAML mapping (a list at the root).
    config_path.write_text("- not\n- a\n- mapping\n")

    code = GatewayHandler().schedules(SimpleNamespace(
        schedules_command="add", name="x", agent="a", prompt="p",
        cron="0 8 * * *", every=None, at=None,
        channel=None, channel_id=None, pre_run=None, config_file=str(config_path),
    ))
    assert code == 1
    # The original (non-mapping) content must be preserved, not clobbered.
    assert config_path.read_text() == "- not\n- a\n- mapping\n"


def test_cli_schedule_remove_refuses_to_clobber_broken_config(tmp_path):
    """`schedule remove` must not overwrite an unreadable config (#4913)."""
    from praisonai_bot.cli.features.gateway import GatewayHandler

    config_path = tmp_path / "gateway.yaml"
    config_path.write_text("- broken\n")

    code = GatewayHandler().schedules(SimpleNamespace(
        schedules_command="remove", name="x", config_file=str(config_path),
    ))
    assert code == 1
    assert config_path.read_text() == "- broken\n"


def test_cli_idle_schedule_uses_yaml_contract(tmp_path):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands.gateway import app
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    target = tmp_path / "gateway.yaml"
    args = [
        "schedule", "add", "digest", "--every", "10s", "--agent", "test",
        "--prompt", "news", "--config", str(target), "--idle-only",
    ]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code != 0
    assert not target.exists()
    result = runner.invoke(app, args + [
        "--channel", "telegram", "--channel-id", "42", "--session-id", "live",
        "--session-target", "main", "--idle-threshold", "120",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    spec = yaml.safe_load(target.read_text())["schedules"]["digest"]
    job = schedule_job_from_config("digest", spec)
    assert (job.idle_only, job.idle_threshold_seconds) == (True, 120)
    assert (job.session_target, job.session_id, job.delivery.session_id) == ("main", "live", "live")


def test_cli_binds_a_silent_job_to_a_session_without_a_channel(tmp_path):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands.gateway import app
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    target = tmp_path / "gateway.yaml"
    args = [
        "schedule", "add", "digest", "--every", "10s", "--agent", "test",
        "--prompt", "news", "--config", str(target), "--session-id", "live",
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code != 0  # an isolated job has no use for the session
    assert not target.exists()

    result = CliRunner().invoke(app, args + ["--session-target", "main"])
    assert result.exit_code == 0, (result.output, result.exception)
    spec = yaml.safe_load(target.read_text())["schedules"]["digest"]
    job = schedule_job_from_config("digest", spec)
    assert (job.session_target, job.session_id, job.delivery) == ("main", "live", None)


def test_cli_rejects_new_session_binding_on_older_core(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from praisonaiagents.scheduler import models
    from praisonai_bot.cli.commands.gateway import app

    class LegacyScheduleJob:
        pass

    monkeypatch.setattr(models, "ScheduleJob", LegacyScheduleJob)
    target = tmp_path / "gateway.yaml"
    target.write_text("schedules: {}\n")
    result = CliRunner().invoke(app, [
        "schedule", "add", "digest", "--every", "10s", "--agent", "test",
        "--prompt", "news", "--config", str(target), "--channel", "telegram",
        "--session-id", "live", "--session-target", "main",
    ])

    assert result.exit_code != 0
    assert "session_id requires a newer praisonaiagents package" in result.output
    assert target.read_text() == "schedules: {}\n"


def test_idle_schedule_retains_legacy_numeric_interval_and_channel():
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    job = schedule_job_from_config("digest", {
        "every": 3600,
        "idle_only": True,
        "session_target": "main",
        "deliver": {"channel": "telegram", "channel_id": 42, "session_id": "live"},
    })
    assert job.schedule.every_seconds == 3600
    assert job.delivery.channel_id == "42"
    assert job.idle_only and job.session_target == "main"


def test_yaml_session_binds_a_silent_job_without_delivery():
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    job = schedule_job_from_config(
        "recheck", _spec(deliver=None, session_target="main", session_id="case-17"),
    )
    assert (job.session_target, job.session_id, job.delivery) == ("main", "case-17", None)


@pytest.mark.parametrize("overrides", [
    {"session_id": "case-17"},  # isolated: delivery or session alone never binds
    {"session_id": " ", "session_target": "main"},
])
def test_yaml_session_requires_main_target(overrides):
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    with pytest.raises(ValueError, match="session_id requires"):
        schedule_job_from_config("recheck", _spec(**overrides))



def test_yaml_idle_guard_accepts_silent_execution_session():
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    job = schedule_job_from_config(
        "recheck", _spec(deliver=None, session_target="main", session_id="case-17", idle_only=True),
    )
    assert job.idle_only
    assert job.execution_session_id == "case-17"
    assert job.delivery is None
