"""User-facing skills commands work independently of the wrapper."""
from pathlib import Path

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands.skills import app
from praisonai_code.cli.features.skills import SkillsHandler


def test_create_validate_and_install_collection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    collection = tmp_path / "collection"
    skills = collection / "skills"
    skills.mkdir(parents=True)
    runner = CliRunner()
    description = "Example: handle structured input --- including delimiters"
    made = runner.invoke(app, ["create", "portable", "--output-dir", str(skills),
                               "--description", description])
    assert made.exit_code == 0, made.output
    source = skills / "portable"
    from praisonaiagents.skills.parser import read_properties

    assert read_properties(source).description == description
    for args in ([str(source)], ["--path", str(source)]):
        checked = runner.invoke(app, ["validate", *args])
        assert checked.exit_code == 0, checked.output
    installed = runner.invoke(app, ["install", str(collection), "--dest", str(tmp_path / "installed")])
    assert installed.exit_code == 0, installed.output
    assert (tmp_path / "installed" / "portable" / "SKILL.md").is_file()


def test_create_rejects_overlong_description_before_writing(tmp_path):
    result = CliRunner().invoke(app, [
        "create", "example", "--output-dir", str(tmp_path), "--description", "a" * 1025,
    ])
    assert result.exit_code == 1, result.output
    assert "1024 character limit" in result.output
    assert not (tmp_path / "example").exists()


def test_create_rejects_ai_metadata_that_cannot_load(tmp_path, monkeypatch):
    monkeypatch.setattr(
        SkillsHandler,
        "_generate_skill_content_with_ai",
        lambda *_: {"skill_md": "---\nname: example\ndescription: Example\nuse-count: .inf\n---\nInstructions.\n"},
    )
    result = CliRunner().invoke(app, ["create", "example", "--output-dir", str(tmp_path), "--ai"])
    assert result.exit_code == 1, result.output
    assert "infinity" in result.output
    assert not (tmp_path / "example").exists()


def test_sync_reports_successful_and_failed_sources(monkeypatch, tmp_path):
    import praisonaiagents.skills as skills
    from praisonai_code.cli.commands import skills as commands

    location = tmp_path / "first"
    location.mkdir()
    (location / "SKILL.md").write_text(
        "---\nname: first\ndescription: Sample\n---\nInstructions.\n", encoding="utf-8",
    )

    def fetch(sources, *, strict):
        assert strict
        if sources == ["unavailable"]:
            raise ValueError("Remote unavailable")
        return [location]

    monkeypatch.setattr(skills, "fetch_remote_skill_dirs", fetch)
    monkeypatch.setattr(commands, "_load_configured_skill_sources", lambda: ["working", "unavailable"])
    result = CliRunner().invoke(app, ["sync"])
    assert result.exit_code == 1, result.output
    assert "Source 1 refreshed" in result.output
    assert "Source 2 could not be refreshed" in result.output
    assert "Synced 1 skill(s)" in result.output


def test_project_skill_ref_takes_precedence_over_global_source(monkeypatch, tmp_path):
    from praisonai_code.cli.commands.skills import _load_configured_skill_sources
    from praisonaiagents import paths

    project = tmp_path / "project"
    project.mkdir()
    global_config = tmp_path / "config.yaml"
    url = "https://example.org/skills.git"
    global_config.write_text(f"skills:\n  urls: [{url}]\n", encoding="utf-8")
    entries = "".join(f"    - url: {url}\n      ref: {ref}\n" for ref in ("stable", "preview", "stable"))
    (project / "praisonai.yaml").write_text(f"skills:\n  sources:\n{entries}", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setattr(paths, "get_config_path", lambda: global_config)

    assert _load_configured_skill_sources() == [
        {"url": url, "ref": "stable"},
        {"url": url, "ref": "preview"},
    ]


@pytest.mark.parametrize("name", ["123-skill", "class"])
def test_template_with_script_uses_valid_function_name(tmp_path, name):
    path = Path(SkillsHandler(verbose=False).create_skill(
        name, output_dir=str(tmp_path), template=True, generate_script=True,
    ))
    script_path = path / "scripts" / "skill.py"
    script = script_path.read_text(encoding="utf-8")
    compile(script, str(script_path), "exec")
    function_name = f"skill_{name.replace('-', '_')}"
    assert f"def {function_name}(" in script
    assert f"from scripts.skill import {function_name}" in (path / "SKILL.md").read_text(encoding="utf-8")


def test_invalid_multi_skill_install_preserves_existing_destination(tmp_path):
    source = tmp_path / "collection" / "skills"
    for name, text in {
        "good": "---\nname: good\ndescription: Example\n---\nInstructions.\n",
        "bad": "---\nname: bad\n---\nInstructions.\n",
    }.items():
        path = source / name
        path.mkdir(parents=True)
        (path / "SKILL.md").write_text(text, encoding="utf-8")
    destination = tmp_path / "installed"
    destination.mkdir()
    marker = destination / "keep"
    marker.write_text("existing", encoding="utf-8")
    result = CliRunner().invoke(app, ["install", str(source.parent), "--dest", str(destination)])
    assert result.exit_code == 1, result.output
    assert "description" in result.output
    assert list(Path(destination).iterdir()) == [marker]
