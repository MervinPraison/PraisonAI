"""`praisonai serve recipe` without --recipe starts the REST server for recipes."""
import praisonai.recipe.serve as rest
from typer.testing import CliRunner

from praisonai.cli.commands.recipe import app as recipe_app
from praisonai_code.cli.commands.serve import app as serve_app


def _record(monkeypatch):
    calls = []
    monkeypatch.setattr(rest, "serve", lambda **kwargs: calls.append(kwargs))
    for name in ("PRAISONAI_API_KEY", "PRAISONAI_SERVE_HOST", "PRAISONAI_SERVE_PORT"):
        monkeypatch.delenv(name, raising=False)
    return calls


def test_serve_recipe_starts_the_rest_server(monkeypatch):
    calls = _record(monkeypatch)
    result = CliRunner().invoke(serve_app, ["recipe", "--port", "9001"])
    assert result.exit_code == 0, result.output
    assert calls[0]["host"] == "127.0.0.1"
    assert calls[0]["port"] == 9001


def test_serve_recipe_passes_key_workers_metrics_and_admin(monkeypatch):
    calls = _record(monkeypatch)
    args = ["recipe", "--host", "0.0.0.0", "--api-key", "k", "--workers", "2", "--metrics", "--admin"]
    result = CliRunner().invoke(serve_app, args)
    assert result.exit_code == 0, result.output
    config = calls[0]["config"]
    assert calls[0]["workers"] == 2
    assert config["auth"] == "api-key" and config["api_key"] == "k"
    assert config["enable_metrics"] is True and config["enable_admin"] is True


def test_settings_of_the_config_file_are_used(monkeypatch, tmp_path):
    calls = _record(monkeypatch)
    path = tmp_path / "serve.yaml"
    path.write_text(
        "host: 0.0.0.0\nport: 9005\nworkers: 3\nauth: api-key\napi_key: k\n"
        "rate_limit: 7\ncors_origins: https://app.example.com\n"
    )
    result = CliRunner().invoke(serve_app, ["recipe", "--config", str(path)])
    assert result.exit_code == 0, result.output
    assert (calls[0]["host"], calls[0]["port"], calls[0]["workers"]) == ("0.0.0.0", 9005, 3)
    assert calls[0]["config"]["rate_limit"] == 7
    assert calls[0]["config"]["cors_origins"] == "https://app.example.com"


def test_options_win_over_the_config_file(monkeypatch, tmp_path):
    calls = _record(monkeypatch)
    path = tmp_path / "serve.yaml"
    path.write_text("port: 9005\ncors_origins: https://app.example.com\n")
    args = ["recipe", "--config", str(path), "--port", "9006", "--cors", "https://other.example.com"]
    result = CliRunner().invoke(serve_app, args)
    assert result.exit_code == 0, result.output
    assert calls[0]["port"] == 9006
    assert calls[0]["config"]["cors_origins"] == "https://other.example.com"


def test_public_address_in_the_config_file_needs_a_key(monkeypatch, tmp_path):
    calls = _record(monkeypatch)
    path = tmp_path / "serve.yaml"
    path.write_text("host: 0.0.0.0\n")
    result = CliRunner().invoke(serve_app, ["recipe", "--config", str(path)])
    assert result.exit_code == 1
    assert calls == []


def test_public_address_without_a_key_is_refused(monkeypatch):
    calls = _record(monkeypatch)
    result = CliRunner().invoke(serve_app, ["recipe", "--host", "0.0.0.0"])
    assert result.exit_code == 1
    assert calls == []


def test_one_recipe_refuses_the_options_of_the_rest_server(monkeypatch):
    calls = _record(monkeypatch)
    result = CliRunner().invoke(serve_app, ["recipe", "--recipe", "demo", "--api-key", "k"])
    assert result.exit_code == 2
    assert calls == []


def test_the_older_command_still_starts_the_same_server(monkeypatch):
    calls = _record(monkeypatch)
    result = CliRunner().invoke(recipe_app, ["serve", "demo", "--port", "9002"])
    assert result.exit_code == 0, result.output
    assert calls[0]["port"] == 9002
    assert calls[0]["config"]["recipes"] == ["demo"]


def test_port_zero_is_kept(monkeypatch):
    calls = _record(monkeypatch)
    assert CliRunner().invoke(serve_app, ["recipe", "--port", "0"]).exit_code == 0
    assert calls[0]["port"] == 0


def test_a_missing_config_file_is_an_error(monkeypatch):
    calls = _record(monkeypatch)
    result = CliRunner().invoke(serve_app, ["recipe", "--config", "nothere.yaml"])
    assert result.exit_code == 1
    assert calls == []
