"""``praisonai run submit|status|result|cancel|list|stream`` manage jobs."""
import json

import httpx
import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import run
from praisonai_code.cli.features.jobs import JobsHandler

JOB = {"job_id": "run_1", "status": "succeeded", "progress": {"percentage": 100}, "result": "done"}


@pytest.fixture
def prompts(monkeypatch):
    """Collect what would be sent to a model."""
    seen = []
    monkeypatch.setattr(run, "_run_prompt", lambda prompt, **kwargs: seen.append(prompt))
    return seen


@pytest.fixture
def server(monkeypatch):
    """A jobs server that remembers the requests."""
    requests = []

    def respond(request):
        requests.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/runs"):
            body = {**JOB, "poll_url": "/x"} if request.method == "POST" else {"jobs": [JOB], "total": 1}
            return httpx.Response(200, json=body)
        return httpx.Response(200, json=JOB)

    monkeypatch.setattr(
        JobsHandler, "_get_client", lambda self: httpx.Client(transport=httpx.MockTransport(respond))
    )
    return requests


@pytest.mark.parametrize("args, request_line", [
    (["submit", "Write a report"], "POST /api/v1/runs"),
    (["status", "run_1"], "GET /api/v1/runs/run_1"),
    (["result", "run_1"], "GET /api/v1/runs/run_1/result"),
    (["cancel", "run_1"], "POST /api/v1/runs/run_1/cancel"),
    (["list"], "GET /api/v1/runs"),
])
def test_job_command_reaches_the_server_and_prints_one_json_document(prompts, server, args, request_line):
    result = CliRunner().invoke(run.app, [*args, "--json"])
    assert result.exit_code == 0, result.output
    assert server == [request_line]
    assert prompts == []
    assert "run_1" in json.dumps(json.loads(result.output))


def test_help_of_a_job_command(prompts):
    result = CliRunner().invoke(run.app, ["list", "--help"])
    assert result.exit_code == 0
    assert "--page-size" in result.output
    assert prompts == []


def test_a_prompt_that_starts_with_such_a_word_is_still_a_prompt(prompts, server):
    CliRunner().invoke(run.app, ["list the files here"])
    assert prompts == ["list the files here"]
    assert server == []


def test_without_a_server_the_user_learns_how_to_start_one(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(
        JobsHandler, "_get_client", lambda self: httpx.Client(transport=httpx.MockTransport(refuse))
    )
    result = CliRunner().invoke(run.app, ["list"])
    assert result.exit_code == 1
    assert "praisonai serve jobs" in " ".join(result.output.split())


def test_a_wrong_combination_is_explained(server):
    result = CliRunner().invoke(run.app, ["submit", "x", "--recipe", "a", "--agent-file", "b.yaml"])
    assert result.exit_code == 1
    assert "Choose one" in result.output
    assert server == []


def test_force_direct_prompt_env_bypasses_job_and_yaml_routing(monkeypatch, prompts, server, tmp_path):
    """Explicit -p/--prompt sets PRAISONAI_FORCE_DIRECT_PROMPT=1 so values stay prompts."""
    yaml_file = tmp_path / "agents.yaml"
    yaml_file.write_text("framework: praisonai\n", encoding="utf-8")

    assert run._is_yaml_file(str(yaml_file)) is True

    monkeypatch.setenv(run._FORCE_DIRECT_PROMPT_ENV, "1")
    assert run._is_yaml_file(str(yaml_file)) is False

    result = CliRunner().invoke(run.app, ["status"])
    assert result.exit_code == 0, result.output
    assert prompts == ["status"]
    assert server == []
