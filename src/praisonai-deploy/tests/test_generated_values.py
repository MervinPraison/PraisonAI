"""Config values must not add Dockerfile lines or CLI options.

One helper, ``models.check_value``, checks every value that is written into a
generated Dockerfile or passed to a cloud CLI. The guard tests list every
field and every provider so a new one has to be checked too.
"""
import ast
from pathlib import Path
from unittest import mock

import pytest
from pydantic import ValidationError

from praisonai_deploy import models
from praisonai_deploy.docker import generate_dockerfile
from praisonai_deploy.models import CloudConfig, DockerConfig

INJECTED_LINE = "python:3.11-slim\nRUN echo INJECTED"


# --- Dockerfile ----------------------------------------------------------------

@pytest.mark.parametrize("field", ["base_image", "image_name", "tag", "registry"])
@pytest.mark.parametrize("bad", [INJECTED_LINE, "img RUN x", "img\r", "-img", ""])
def test_docker_config_rejects_values_that_break_a_line(field, bad):
    with pytest.raises(ValidationError):
        DockerConfig(**{field: bad})


def test_docker_config_rejects_unsafe_value_on_assignment():
    cfg = DockerConfig()
    with pytest.raises(ValidationError):
        cfg.base_image = INJECTED_LINE


def test_generate_dockerfile_has_no_injected_directive():
    cfg = DockerConfig()
    object.__setattr__(cfg, "base_image", INJECTED_LINE)  # skip the model validation
    with pytest.raises(ValueError):
        generate_dockerfile("agents.yaml", cfg)


@pytest.mark.parametrize("name", ["agents.yaml\nRUN echo x", "my agents.yaml", "a.yaml;x"])
def test_generate_dockerfile_rejects_agents_file_names_that_break_copy(name):
    with pytest.raises(ValueError):
        generate_dockerfile(f"/tmp/{name}")


@pytest.mark.parametrize("image", [
    "python:3.11-slim", "ghcr.io/org/app:1.2.3", "localhost:5000/app",
    "python@sha256:" + "a" * 64,
])
def test_real_image_references_still_work(image):
    text = generate_dockerfile("/abs/path/agents.yaml", DockerConfig(base_image=image))
    assert text.startswith(f"FROM {image}\n")
    assert "COPY agents.yaml /app/agents.yaml" in text


# --- cloud CLI arguments -------------------------------------------------------

def _cloud(**kw):
    base = dict(provider="azure", region="eastus", service_name="svc", resource_group="rg")
    base.update(kw)
    return CloudConfig(**base)


@pytest.mark.parametrize("key", ["--image", "--image=rogue", "-a", "A B", "A=B", "1ABC", ""])
def test_env_var_keys_must_be_names(key):
    with pytest.raises(ValidationError):
        _cloud(env_vars={key: "x"})


def test_env_var_values_are_free_text():
    cfg = _cloud(env_vars={"PEM": "-----BEGIN-----\nabc", "FLAGS": "--x"})
    assert cfg.env_vars["FLAGS"] == "--x"


CLI_FIELDS = ["region", "service_name", "image", "cpu", "memory", "cluster_name",
              "task_definition", "resource_group", "subscription_id", "project_id"]


@pytest.mark.parametrize("field", CLI_FIELDS)
@pytest.mark.parametrize("bad", ["--yes", "-x", "a\nb"])
def test_cli_values_cannot_become_options(field, bad):
    with pytest.raises(ValidationError):
        _cloud(**{field: bad})


def test_azure_argv_keeps_env_pairs_as_values():
    from praisonai_deploy.providers.azure import AzureProvider
    cfg = _cloud(env_vars={"OPENAI_API_KEY": "--image=x"}, subscription_id="sub")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return mock.Mock(returncode=0, stdout="{}", stderr="")

    with mock.patch("subprocess.run", side_effect=fake_run):
        AzureProvider(cfg).deploy()
    create = next(c for c in calls if c[:3] == ["az", "containerapp", "create"])
    pairs = create[create.index("--env-vars") + 1:]
    assert len(pairs) == 1 and pairs[0].startswith("OPENAI_API_KEY=@")


# --- guards --------------------------------------------------------------------

def test_guard_every_str_cloud_field_is_checked():
    """Every optional/required str field of CloudConfig reaches some CLI argv."""
    str_fields = {
        name for name, f in CloudConfig.model_fields.items()
        if f.annotation in (str, models.Optional[str])
    }
    assert str_fields == set(CLI_FIELDS)
    validators = CloudConfig.__pydantic_decorators__.field_validators
    checked = set(validators["_validate_cli_value"].info.fields)
    assert checked == set(CLI_FIELDS)
    assert set(validators["_validate_env_keys"].info.fields) == {"env_vars"}


def test_guard_every_dockerfile_interpolation_is_checked():
    """Every value ``generate_dockerfile`` writes is checked or an int/constant."""
    import praisonai_deploy.docker as docker_mod
    tree = ast.parse(Path(docker_mod.__file__).read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate_dockerfile")
    written = set()
    for node in ast.walk(func):
        if isinstance(node, ast.FormattedValue):
            written.add(ast.unparse(node.value))
    # base_image: model validator + render check; agents_basename: render check;
    # expose / expose[0]: List[int]; DEFAULT_GUNICORN_TIMEOUT: constant.
    assert written == {"config.base_image", "agents_basename", "port", "expose_lines",
                       "config.expose[0]", "DEFAULT_GUNICORN_TIMEOUT"}
    src = ast.unparse(func)
    assert "check_value(config.base_image" in src
    assert "agents_basename = check_value(" in src


PROVIDERS_DIR = Path(models.__file__).parent / "providers"


def test_guard_providers_take_argv_values_only_from_cloud_config():
    """Providers build argv from ``self.config`` (validated) and literals only."""
    for path in sorted(PROVIDERS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "subprocess.run":
                assert node.args, f"{path.name}:{node.lineno}"
                arg = node.args[0]
                # A list literal, a local list, or a self._*_command() helper; never a shell string.
                is_helper = isinstance(arg, ast.Call) and ast.unparse(arg.func).startswith("self._")
                assert is_helper or isinstance(arg, (ast.List, ast.Name, ast.BinOp)), f"{path.name}:{node.lineno}"
                assert not any(k.arg == "shell" for k in node.keywords), f"{path.name}:{node.lineno}"


# --- env values: whole, and never in the arguments of a command ----------------

ENV = {"API_KEY": "sk-secret,DEBUG=true", "AT": "@home", "PEM": "-----BEGIN-----\nsk-secret\n",
       "TEXT": " 'a' \"b\" # : \\ \U0001f600", "FLAG": "true", "EMPTY": ""}


def _az_env(cmd, flag, files):
    """The variables az sees: KEY=@file is replaced by the file, less line breaks at its end."""
    pairs = dict(a.split("=@", 1) for a in cmd[cmd.index(flag) + 1:])
    return {key: files[path].rstrip("\n") for key, path in pairs.items()}


def _received(provider, cmd, files, kw):
    """The env values one call hands to the provider CLI, or None."""
    import json
    import yaml
    if provider == "gcp" and "--env-vars-file" in cmd:
        return yaml.safe_load(files[cmd[cmd.index("--env-vars-file") + 1]])
    if provider == "azure" and cmd[2] == "create" and "--env-vars" in cmd:
        return _az_env(cmd, "--env-vars", files)
    if provider == "azure" and cmd[2] == "update":
        return _az_env(cmd, "--set-env-vars", files)
    if provider == "aws" and "--cli-input-json" in cmd:
        path = cmd[cmd.index("--cli-input-json") + 1]
        assert path.startswith("file://")
        env = json.loads(files[path[len("file://"):]])["containerDefinitions"][0]["environment"]
        return {e["name"]: e["value"] for e in env}
    if provider == "fly" and cmd[1] == "secrets":
        assert cmd[-1].endswith("=-")
        return {cmd[-1][:-2]: kw["input"]}
    return None


@pytest.mark.parametrize("provider", ["aws", "azure", "fly", "gcp"])
def test_env_values_reach_the_cli_outside_its_arguments(provider, tmp_path, monkeypatch):
    import tempfile

    from praisonai_deploy.providers.base import get_provider

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    cfg = CloudConfig(provider=provider, region="r1", service_name="svc", project_id="proj",
                      resource_group="rg", subscription_id="sub", env_vars=ENV)
    received, calls = [], []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        files = {}
        for path in tmp_path.rglob("*.yaml"):
            assert path.stat().st_mode & 0o077 == 0 and path.parent.stat().st_mode & 0o077 == 0
            files[str(path)] = path.read_bytes().decode("utf-8")
        got = _received(provider, cmd, files, kw)
        if got is not None:
            received.append(got)
        failed = cmd[:3] == ["az", "containerapp", "create"]  # so that update runs too
        return mock.Mock(returncode=int(failed), stdout="{}", stderr="")

    with mock.patch("subprocess.run", side_effect=fake_run):
        assert get_provider(cfg).deploy().success
    assert "sk-secret" not in str(calls)
    if provider == "fly":
        assert {k: v for got in received for k, v in got.items()} == ENV
    else:
        expected = {**ENV, "PEM": ENV["PEM"].rstrip("\n")} if provider == "azure" else ENV
        assert received == [expected] * (2 if provider == "azure" else 1)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("provider, flag", [
    ("gcp", "--env-vars-file"), ("azure", "--env-vars"), ("fly", "secrets")])
def test_no_env_vars_adds_no_argument(provider, flag):
    from praisonai_deploy.providers.base import get_provider

    cfg = CloudConfig(provider=provider, region="r1", service_name="svc", project_id="proj",
                      resource_group="rg", subscription_id="sub")
    with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0, stdout="{}", stderr="")) as run:
        get_provider(cfg).deploy()
    assert flag not in [arg for call in run.call_args_list for arg in call.args[0]]


@pytest.mark.parametrize("provider, command", [("aws", "register-task-definition"), ("azure", "containerapp"),
                                               ("gcp", "--env-vars-file")])
def test_the_files_go_away_when_the_command_fails(provider, command, tmp_path, monkeypatch):
    import subprocess
    import tempfile

    from praisonai_deploy.providers.base import get_provider

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    cfg = CloudConfig(provider=provider, region="r1", service_name="svc", project_id="proj",
                      resource_group="rg", subscription_id="sub", env_vars=ENV)
    seen = []

    def fake_run(cmd, **kw):
        files = list(tmp_path.rglob("*.yaml"))
        if command in cmd and files:
            seen.extend(files)
            raise subprocess.TimeoutExpired(cmd, 1)
        return mock.Mock(returncode=0, stdout="{}", stderr="")

    with mock.patch("subprocess.run", side_effect=fake_run):
        assert not get_provider(cfg).deploy().success
    assert seen and list(tmp_path.iterdir()) == []


def test_fly_names_a_value_that_was_not_stored(caplog):
    from praisonai_deploy.providers.base import get_provider

    cfg = CloudConfig(provider="fly", region="", service_name="svc", env_vars={"BIG": "sk-secret", "OK": "1"})

    def fake_run(cmd, **kw):
        failed = cmd[-1] == "BIG=-"
        return mock.Mock(returncode=int(failed), stdout="{}", stderr="Input exceeded max length" if failed else "")

    with mock.patch("subprocess.run", side_effect=fake_run):
        result = get_provider(cfg).deploy()
    assert result.metadata["not_stored"] == ["BIG"] and "without BIG" in result.message
    assert "did not store BIG: Input exceeded max length" in caplog.text
    assert "OK" not in caplog.text and "sk-secret" not in caplog.text
