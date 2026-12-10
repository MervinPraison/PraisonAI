"""``praisonai test run`` must not collect a foreign ``site-packages/tests``."""

import os

from praisonai_code.cli.commands import test as test_cmd


def _fake_install(tmp_path, monkeypatch, *, project_root: bool):
    """Place test.py at <root>/praisonai_code/cli/commands/ with a <root>/tests dir."""
    root = tmp_path / "root"
    module = root / "praisonai_code" / "cli" / "commands" / "test.py"
    module.parent.mkdir(parents=True)
    module.write_text("")
    (root / "tests" / "unit").mkdir(parents=True)
    if project_root:
        (root / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    monkeypatch.setattr(test_cmd, "__file__", str(module))
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    return root


def test_site_packages_tests_dir_is_ignored(tmp_path, monkeypatch):
    _fake_install(tmp_path, monkeypatch, project_root=False)

    assert test_cmd._find_tests_root() is None


def test_source_checkout_tests_dir_is_used(tmp_path, monkeypatch):
    root = _fake_install(tmp_path, monkeypatch, project_root=True)

    assert test_cmd._find_tests_root() == str(root)


def test_cwd_tests_dir_takes_precedence(tmp_path, monkeypatch):
    _fake_install(tmp_path, monkeypatch, project_root=True)
    (tmp_path / "work" / "tests").mkdir()

    assert test_cmd._find_tests_root() == os.getcwd()
