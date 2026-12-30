"""Scheduled deployments of the hosted backend, with a mocked Anthropic client.

Fields follow the anthropic SDK's deployment and deployment run types.
"""

from datetime import datetime, timezone
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock

import pytest

from praisonai.integrations.managed_agents import AnthropicManagedAgent, DeploymentManager

NEXT = datetime(2026, 12, 26, 1, 0, tzinfo=timezone.utc)

VALID = dict(
    name="Weekly report",
    prompt="Write the report.",
    cron="0 20 * * 5",
    timezone="America/New_York",
    agent_id="agent_1",
    environment_id="env_1",
)


def _deployment(**fields):
    values = dict(
        id="dep_1",
        name="Weekly report",
        status="active",
        paused_reason=None,
        archived_at=None,
        budget=Obj(type="limit", max_list_cost=Obj(amount="2000", currency="USD")),
        schedule=Obj(
            expression="0 20 * * 5",
            timezone="America/New_York",
            last_run_at=None,
            upcoming_runs_at=[NEXT],
        ),
    )
    return Obj(**{**values, **fields})


@pytest.fixture
def client():
    mock = MagicMock()
    # The client without retries is another object, as in the SDK.
    mock.with_options.return_value.beta.deployments.create.return_value = _deployment()
    return mock


def _create(client, **changes):
    return DeploymentManager(client).create(**{**VALID, **changes})


def _sent(client):
    return client.with_options.return_value.beta.deployments.create


def test_create_sends_one_request_without_retries(client):
    created = _create(client, budget_usd=20)

    client.with_options.assert_called_once_with(max_retries=0)
    client.beta.deployments.create.assert_not_called()
    _sent(client).assert_called_once_with(
        name="Weekly report",
        agent="agent_1",
        environment_id="env_1",
        initial_events=[
            {"type": "user.message", "content": [{"type": "text", "text": "Write the report."}]}
        ],
        schedule={"type": "cron", "expression": "0 20 * * 5", "timezone": "America/New_York"},
        budget={"type": "limit", "max_list_cost": {"amount": "2000", "currency": "USD"}},
    )
    assert created == {
        "id": "dep_1",
        "name": "Weekly report",
        "status": "active",
        "paused_reason": None,
        "archived_at": None,
        "budget": {"type": "limit", "max_list_cost": {"amount": "2000", "currency": "USD"}},
        "schedule": {
            "expression": "0 20 * * 5",
            "timezone": "America/New_York",
            "last_run_at": None,
            "upcoming_runs_at": [NEXT],
        },
    }


def test_create_without_a_budget_sends_none(client):
    _create(client)
    assert "budget" not in _sent(client).call_args.kwargs


@pytest.mark.parametrize("dollars, cents", [(20, "2000"), (0.29, "29"), (19.99, "1999"), (0.01, "1")])
def test_budget_is_a_string_of_cents(client, dollars, cents):
    _create(client, budget_usd=dollars)
    assert _sent(client).call_args.kwargs["budget"]["max_list_cost"]["amount"] == cents


@pytest.mark.parametrize("changes, message", [
    ({"cron": "0 20 * *"}, "five fields"),
    ({"cron": "0 0 20 * * 5"}, "five fields"),
    ({"cron": "@weekly"}, "five fields"),
    ({"cron": ""}, "five fields"),
    ({"timezone": "Mars/Olympus"}, "Mars/Olympus"),
    ({"timezone": "America"}, "time zone"),
    ({"timezone": "../etc/passwd"}, "time zone"),
    ({"timezone": ""}, "time zone"),
    ({"budget_usd": 0}, "positive"),
    ({"budget_usd": -5}, "positive"),
    ({"budget_usd": 0.001}, "whole cents"),
    ({"budget_usd": float("nan")}, "positive"),
    ({"budget_usd": float("inf")}, "positive"),
    ({"budget_usd": "twenty"}, "positive"),
])
def test_bad_input_is_refused_before_any_request(client, changes, message):
    with pytest.raises(ValueError, match=message):
        _create(client, **changes)
    assert client.mock_calls == []


@pytest.mark.parametrize("call", [
    lambda manager: manager.create(**VALID),
    lambda manager: manager.list(),
    lambda manager: manager.retrieve("dep_1"),
    lambda manager: manager.pause("dep_1"),
    lambda manager: manager.unpause("dep_1"),
    lambda manager: manager.archive("dep_1"),
    lambda manager: manager.runs("dep_1"),
])
def test_old_sdk_names_the_version_to_install(call):
    client = Obj(beta=Obj())
    client.with_options = lambda **_: client
    with pytest.raises(RuntimeError, match=r"anthropic>=0\.109\.0"):
        call(DeploymentManager(client))


def test_sdk_without_budgets_names_the_version_to_install(client):
    _sent(client).side_effect = TypeError("create() got an unexpected keyword argument 'budget'")
    with pytest.raises(RuntimeError, match=r"anthropic>=0\.121\.0"):
        _create(client, budget_usd=5)


def test_other_type_errors_are_not_hidden(client):
    _sent(client).side_effect = TypeError("something else")
    with pytest.raises(TypeError, match="something else"):
        _create(client, budget_usd=5)


def test_list_returns_one_page_and_passes_filters(client):
    client.beta.deployments.list.return_value = Obj(data=[_deployment(), _deployment(id="dep_2")])
    rows = DeploymentManager(client).list(agent_id="agent_1", limit=2)
    assert [row["id"] for row in rows] == ["dep_1", "dep_2"]
    client.beta.deployments.list.assert_called_once_with(agent_id="agent_1", limit=2)


def test_null_schedule_and_budget(client):
    client.beta.deployments.retrieve.return_value = _deployment(schedule=None, budget=None)
    found = DeploymentManager(client).retrieve("dep_1")
    client.beta.deployments.retrieve.assert_called_once_with("dep_1")
    assert found["schedule"] is None
    assert found["budget"] is None


def test_budget_of_an_sdk_without_a_budget_type(client):
    """SDK 0.109 to 0.120 returns the unknown field as a plain dict."""
    budget = {"type": "limit", "max_list_cost": {"amount": "2000", "currency": "USD"}}
    client.beta.deployments.retrieve.return_value = _deployment(budget=budget)
    assert DeploymentManager(client).retrieve("dep_1")["budget"] == budget


def test_archived_state_is_kept_beside_the_active_status(client):
    client.beta.deployments.archive.return_value = _deployment(archived_at=NEXT)
    archived = DeploymentManager(client).archive("dep_1")
    client.beta.deployments.archive.assert_called_once_with("dep_1")
    assert (archived["status"], archived["archived_at"]) == ("active", NEXT)


def test_pause_and_unpause(client):
    class Reason:
        def model_dump(self):
            return {"type": "manual"}

    client.beta.deployments.pause.return_value = _deployment(status="paused", paused_reason=Reason())
    client.beta.deployments.unpause.return_value = _deployment()
    manager = DeploymentManager(client)

    paused = manager.pause("dep_1")
    assert (paused["status"], paused["paused_reason"]) == ("paused", {"type": "manual"})
    assert manager.unpause("dep_1")["status"] == "active"
    client.beta.deployments.pause.assert_called_once_with("dep_1")
    client.beta.deployments.unpause.assert_called_once_with("dep_1")


def test_started_and_failed_runs(client):
    client.beta.deployment_runs.list.return_value = Obj(data=[
        Obj(id="drun_1", deployment_id="dep_1", created_at=NEXT,
            trigger_context=Obj(type="schedule"), session_id="sesn_1", error=None),
        Obj(id="drun_2", deployment_id="dep_1", created_at=NEXT,
            trigger_context=Obj(type="manual"), session_id=None,
            error=Obj(type="environment_archived", message="Gone")),
    ])
    started, failed = DeploymentManager(client).runs("dep_1", has_error=None, limit=5)

    client.beta.deployment_runs.list.assert_called_once_with(
        deployment_id="dep_1", has_error=None, limit=5
    )
    assert started == {
        "id": "drun_1", "deployment_id": "dep_1", "created_at": NEXT,
        "trigger": "schedule", "session_id": "sesn_1", "error": None,
    }
    assert failed["session_id"] is None
    assert failed["trigger"] == "manual"
    assert failed["error"] == {"type": "environment_archived", "message": "Gone"}


def test_reading_never_starts_a_run(client):
    client.beta.deployments.list.return_value = Obj(data=[_deployment()])
    client.beta.deployments.retrieve.return_value = _deployment()
    client.beta.deployment_runs.list.return_value = Obj(data=[])
    manager = DeploymentManager(client)

    manager.list()
    manager.retrieve("dep_1")
    manager.runs("dep_1")

    assert [call[0] for call in client.mock_calls] == [
        "beta.deployments.list", "beta.deployments.retrieve", "beta.deployment_runs.list",
    ]


def test_runs_refuses_an_empty_id(client):
    """It is only a filter, so an empty one could list the runs of every deployment."""
    with pytest.raises(ValueError, match="deployment_id"):
        DeploymentManager(client).runs("")
    assert client.mock_calls == []


def test_agent_property_is_cached_until_reset_all():
    managed = AnthropicManagedAgent(api_key="test-key")
    assert managed._deployment_manager is None
    managed._client = first = MagicMock()

    manager = managed.deployments
    assert manager is managed.deployments
    assert manager.client is first

    managed.reset_all()
    managed._client = second = MagicMock()
    assert managed.deployments.client is second
