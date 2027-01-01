"""Tests that recipes installed under ~/.praison/recipes are discoverable."""

from praisonai import recipe
from praisonai.templates.discovery import TemplateDiscovery


def test_list_recipes_and_describe_discover_home_recipes_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_RECIPE_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    TemplateDiscovery._cache.clear()

    recipe_dir = tmp_path / ".praison" / "recipes" / "installed-demo"
    recipe_dir.mkdir(parents=True)
    (recipe_dir / "TEMPLATE.yaml").write_text(
        "name: installed-demo\n"
        "version: 1.0.0\n"
        "description: Installed home recipe\n"
        "tags:\n"
        "  - demo\n",
        encoding="utf-8",
    )
    (recipe_dir / "agents.yaml").write_text(
        "framework: praisonai\n"
        "topic: test\n"
        "roles:\n"
        "  helper:\n"
        "    role: Helper\n"
        "    goal: Help\n"
        "    backstory: Helpful\n"
        "    tasks:\n"
        "      t1:\n"
        "        description: Say hi\n"
        "        expected_output: hi\n",
        encoding="utf-8",
    )

    listed = recipe.list_recipes()
    assert any(r.name == "installed-demo" for r in listed)

    loaded = recipe.describe("installed-demo")
    assert loaded is not None
    assert loaded.name == "installed-demo"
    assert loaded.description == "Installed home recipe"
