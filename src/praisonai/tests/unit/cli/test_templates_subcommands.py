"""``praisonai templates`` offers the subcommands its handler implements."""

import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("typer.testing")
from click import unstyle
from typer.testing import CliRunner

from praisonai.templates.cache import TemplateCache
from praisonai.templates.registry import TemplateRegistry
from praisonai_code.cli.commands.templates import app


@pytest.fixture
def templates(tmp_path, monkeypatch):
    """Run ``praisonai templates ...`` with its own home and working directory."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setattr(TemplateCache, "DEFAULT_CACHE_DIR", tmp_path / "home" / "cache")
    demo = tmp_path / "src" / "demo"
    demo.mkdir(parents=True)
    (demo / "TEMPLATE.yaml").write_text("name: demo\nversion: 1.2.0\ndescription: A demo\n", encoding="utf-8")
    (demo / "workflow.yaml").write_text("steps: []\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def run(*argv, code=0):
        result = CliRunner().invoke(app, list(argv))
        assert result.exit_code == code, (argv, result.output, result.exception)
        return unstyle(result.output)  # GitHub Actions gets styled help

    return run


def test_help_lists_the_subcommands(templates):
    output = templates("--help")
    for name in ("list", "info", "init", "add", "cache", "browse", "catalog", "validate", "run"):
        assert f" {name} " in output
    assert "--template TEMPLATE" in templates("init", "--help")


def test_arguments_reach_the_handler_unchanged(templates, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "praisonai.cli.features.templates.handle_templates_command", lambda argv: seen.append(argv) or 3
    )
    templates("init", "--offline", "app", "--template", "demo", code=3)
    assert seen == [["init", "--offline", "app", "--template", "demo"]]


def test_add_then_list_info_and_init_by_name(templates):
    templates("add", "./src/demo")
    assert "demo" in templates("list", "--source", "custom")
    assert "1.2.0" in templates("info", "demo")
    assert "praisonai run workflow.yaml" in templates("init", "app", "--template", "demo")
    assert Path("app/workflow.yaml").is_file()
    templates("init", "app", "--template", "demo", code=1)


def test_template_added_from_github_is_found_by_name(templates, monkeypatch):
    """The official recipes hold an agents.yaml and no TEMPLATE.yaml."""

    def download(url, target):
        assert url == "https://github.com/me/recipes/archive/refs/heads/main.zip"
        with zipfile.ZipFile(target, "w") as archive:
            archive.writestr("recipes-main/agent_recipes/templates/two-file/agents.yaml", "metadata: {name: two-file}\n")

    monkeypatch.setattr("urllib.request.urlretrieve", download)
    templates("add", "github:me/recipes/two-file")
    assert "two-file" in templates("list")
    assert "praisonai run agents.yaml" in templates("init", "app", "--template", "two-file")


def test_add_leaves_installed_templates_alone_on_bad_input(templates):
    templates("add", "./src/demo")
    installed = Path.home() / ".praison" / "templates" / "demo"
    templates("add", str(installed), code=1)
    for source in ("github:a/b", "github:a/b/", "github:a/b/..", "./missing", "demo"):
        templates("add", source, code=1)
    assert (installed / "workflow.yaml").is_file()


def test_add_follows_the_source_settings(templates):
    settings = Path.home() / ".praison" / "security.yaml"
    settings.parent.mkdir(parents=True)
    settings.write_text("allow_local: false\nallow_any_github: false\n", encoding="utf-8")
    assert "not allowed" in templates("add", "./src/demo", code=1)
    assert "not allowed" in templates("add", "github:a/b/c", code=1)


def test_unreachable_github_template_is_an_error(templates, monkeypatch):
    def offline(self, url, headers=None):
        raise OSError("network is down")

    monkeypatch.setattr(TemplateRegistry, "_make_request", offline)
    assert "network is down" in templates("init", "app", "--template", "github:a/b/c", code=1)
    assert not Path("app").exists()


def test_validate_reports_broken_templates(templates):
    assert json.loads(templates("validate", "--source", "src", "--json"))[0]["valid"] is True
    Path("src/demo/TEMPLATE.yaml").write_text("name: demo\n", encoding="utf-8")
    assert "Missing required field: version" in templates("validate", "--source", "src", code=1)


def test_option_values_are_never_dropped(templates):
    assert json.loads(templates("validate", "--source=src", "--json"))[0]["name"] == "demo"
    assert "missing-dir" in templates("validate", "--source=missing-dir", code=1)
    for argv in (["validate", "--source"], ["validate", "--source", "--json"], ["init", "app", "--template"]):
        assert "requires an argument" in templates(*argv, code=2)


def test_catalog_cache_and_browse(templates, monkeypatch):
    templates("catalog", "build", "--source", "src", "--out", "out.json")
    assert json.loads(Path("out.json").read_text(encoding="utf-8"))["count"] == 1
    templates("catalog", "bogus", code=1)
    templates("cache", "list")
    templates("cache", "bogus", code=1)
    monkeypatch.setattr("webbrowser.open", lambda url: False)
    assert "https://" in templates("browse", "--print")
    templates("browse", code=1)


@pytest.mark.parametrize("name", ["search", "install", "add-sources", "remove-sources"])
def test_unsupported_subcommands_say_so(templates, name):
    assert "not available" in templates(name, "x", "--flag", code=1)
