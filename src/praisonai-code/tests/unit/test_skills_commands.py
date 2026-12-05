"""User-facing skills commands work independently of the wrapper."""
from pathlib import Path

from typer.testing import CliRunner

from praisonai_code.cli.commands.skills import app


def test_create_validate_and_install_collection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    collection = tmp_path / "collection"
    skills = collection / "skills"
    skills.mkdir(parents=True)
    runner = CliRunner()
    made = runner.invoke(app, ["create", "portable", "--output-dir", str(skills),
                               "--description", "Example: handle structured input"])
    assert made.exit_code == 0, made.output
    source = skills / "portable"
    for args in ([str(source)], ["--path", str(source)]):
        checked = runner.invoke(app, ["validate", *args])
        assert checked.exit_code == 0, checked.output
    installed = runner.invoke(app, ["install", str(collection), "--dest", str(tmp_path / "installed")])
    assert installed.exit_code == 0, installed.output
    assert (tmp_path / "installed" / "portable" / "SKILL.md").is_file()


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
