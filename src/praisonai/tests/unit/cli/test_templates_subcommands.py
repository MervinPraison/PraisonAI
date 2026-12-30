"""``praisonai templates`` offers the subcommands its handler implements."""

import json
import zipfile
from pathlib import Path
from urllib.error import HTTPError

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


def test_a_failed_add_keeps_the_installed_template(templates, monkeypatch):
    templates("add", "./src/demo")

    def download(url, target):
        with zipfile.ZipFile(target, "w") as archive:
            archive.writestr("recipes-main/demo", "a file, not a template")

    monkeypatch.setattr("urllib.request.urlretrieve", download)
    templates("add", "github:me/recipes/demo", code=1)

    (Path("src/demo") / "gone.yaml").symlink_to("missing")
    assert CliRunner().invoke(app, ["add", "./src/demo"]).exit_code == 1

    installed = Path.home() / ".praison" / "templates"
    assert [path.name for path in installed.iterdir()] == ["demo"]
    assert (installed / "demo" / "workflow.yaml").is_file()


def test_init_names_the_workflow_the_template_declares(templates):
    Path("src/demo/workflow.yaml").rename("src/demo/pipeline.yml")
    Path("src/demo/TEMPLATE.yaml").write_text("name: demo\nworkflow: pipeline.yml\n", encoding="utf-8")
    templates("add", "./src/demo")
    assert "praisonai run pipeline.yml" in templates("init", "app", "--template", "demo")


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


def test_a_half_downloaded_github_template_is_an_error(templates, monkeypatch):
    def request(self, url, headers=None):
        if "/contents/" in url:
            return json.dumps([{"type": "file", "name": name, "download_url": name}
                               for name in ("TEMPLATE.yaml", "workflow.yaml")]).encode()
        if url == "TEMPLATE.yaml":
            return b"name: c"
        raise OSError("connection lost")

    monkeypatch.setattr(TemplateRegistry, "_make_request", request)
    for _ in range(2):  # and it is not cached
        assert "connection lost" in templates("init", "app", "--template", "github:a/b/c", code=1)


@pytest.mark.parametrize("status, code", [(404, 0), (500, 1)])
def test_the_raw_fallback_only_skips_missing_files(templates, monkeypatch, status, code):
    def request(self, url, headers=None):
        if url.endswith("/TEMPLATE.yaml") and "/contents/" not in url:  # the first file, before the others fail
            return b"name: c"
        raise HTTPError(url, status if "/contents/" not in url else 403, "no", None, None)

    monkeypatch.setattr(TemplateRegistry, "_make_request", request)
    for _ in range(2):  # and an incomplete one is not cached
        templates("init", f"app{_}", "--template", "github:a/b/c", code=code)


def test_agents_only_recipes_are_in_the_catalog_and_validated(templates):
    for name, text in (("plain", "agents: {}\n"), ("named", "metadata:\n  version: 2.0.0\n  description: Named\n"),
                       ("broken", "agents: [\n")):
        Path("src", name).mkdir()
        Path("src", name, "agents.yaml").write_text(text, encoding="utf-8")
    templates("catalog", "build", "--source", "src", "--out", "out.json")
    catalog = json.loads(Path("out.json").read_text(encoding="utf-8"))["templates"]
    assert {t["name"]: t["version"] for t in catalog} == {"demo": "1.2.0", "plain": "1.0.0", "named": "2.0.0"}
    results = {r["name"]: r for r in json.loads(templates("validate", "--source", "src", "--json", code=1))}
    assert [n for n, r in results.items() if not r["valid"]] == ["broken"]
    assert results["plain"]["warnings"] == ["No description"] and not results["named"]["warnings"]


def test_catalog_build_makes_the_output_folder(templates):
    templates("catalog", "build", "--source", "src", "--out", "./new/dist")
    plain = Path("new/dist/templates.json").read_text(encoding="utf-8")
    assert json.loads(plain)["count"] == 1
    templates("catalog", "build", "--source", "src", "--out", "./new/dist", "--minify")
    minified = Path("new/dist/templates.json").read_text(encoding="utf-8")
    assert json.loads(minified)["count"] == 1
    assert "\n" in plain and "\n" not in minified


def test_validate_reports_broken_templates(templates):
    assert json.loads(templates("validate", "--source", "src", "--json"))[0]["valid"] is True
    Path("src/demo/TEMPLATE.yaml").write_text("name: demo\n", encoding="utf-8")
    assert "Missing required field: version" in templates("validate", "--source", "src", code=1)


def test_option_values_are_never_dropped(templates):
    assert json.loads(templates("validate", "--source=src", "--json"))[0]["name"] == "demo"
    assert "missing-dir" in templates("validate", "--source=missing-dir", code=1)
    assert "missing-dir" in json.loads(templates("validate", "--source", "missing-dir", "--json", code=1))["error"]
    for argv in (["validate", "--source"], ["validate", "--source", "--json"], ["init", "app", "--template"]):
        assert "requires an argument" in templates(*argv, code=2)


def test_catalog_cache_and_browse(templates, monkeypatch):
    templates("catalog", "build", "--source", "src", "--out", "out.json")
    assert json.loads(Path("out.json").read_text(encoding="utf-8"))["count"] == 1
    synced = Path.home() / ".praison" / "cache" / "Agent-Recipes" / "agent_recipes" / "templates"
    synced.parent.mkdir(parents=True)
    Path("src").rename(synced)
    templates("catalog", "build", "--out", "synced.json")
    assert json.loads(Path("synced.json").read_text(encoding="utf-8"))["count"] == 1
    templates("catalog", "bogus", code=1)
    templates("cache", "list")
    templates("cache", "bogus", code=1)
    monkeypatch.setattr("webbrowser.open", lambda url: False)
    assert "https://" in templates("browse", "--print")
    templates("browse", code=1)


@pytest.mark.parametrize("name", ["search", "install", "add-sources", "remove-sources"])
def test_unsupported_subcommands_say_so(templates, name):
    assert "not available" in templates(name, "x", "--flag", code=1)
