"""``praisonai docs`` and ``examples`` must not look in one developer's folders."""

from pathlib import Path

import pytest

from praisonai.cli.commands import docs, examples


@pytest.mark.parametrize("module", [docs, examples], ids=["docs", "examples"])
def test_no_personal_folder_in_source(module):
    assert "/Users/" not in Path(module.__file__).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "default_path",
    [docs._get_default_docs_path, examples._get_default_examples_path],
    ids=["docs", "examples"],
)
def test_default_folder_is_home_current_or_repository(default_path, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "exists", lambda path: seen.append(path) or False)

    default_path()

    repository = Path(docs.__file__).parents[4]
    assert seen
    assert all(path.is_relative_to(tmp_path) or path.is_relative_to(repository) for path in seen), seen
