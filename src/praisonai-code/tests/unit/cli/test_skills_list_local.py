"""``praisonai skills list`` must run locally, not through the legacy CLI.

It used to re-enter ``PraisonAI().main()`` through the wrapper bridge, which
imported the wrapper's optional third-party stack (NLTK -> SciPy -> NumPy) just
to read SKILL.md files and printed that stack's ABI warnings (#7469).
"""

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.configuration.paths import PROJECT_DATA_DIRNAME


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.delenv("PRAISONAI_PROJECT", raising=False)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    skill = tmp_path / PROJECT_DATA_DIRNAME / "skills" / "probe-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: probe-skill\ndescription: a probe skill\n---\nBody.\n",
        encoding="utf-8",
    )
    return tmp_path


def _fail(*_args, **_kwargs):
    raise AssertionError("skills list must not re-enter the legacy CLI")


@pytest.mark.parametrize("argv", [["list"], ["list", "--verbose"]])
def test_skills_list_does_not_reenter_legacy_cli(project, monkeypatch, argv):
    from praisonai_code import _wrapper_bridge
    from praisonai_code.cli.commands import skills
    from praisonai_code.cli.legacy.praison_ai import PraisonAI

    monkeypatch.setattr(_wrapper_bridge, "run_wrapper_command", _fail)
    monkeypatch.setattr(PraisonAI, "main", _fail)

    result = CliRunner().invoke(skills.app, argv)

    assert result.exit_code == 0, result.output
    assert "probe-skill" in result.output
