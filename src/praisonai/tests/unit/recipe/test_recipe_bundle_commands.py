"""``recipe pack``, ``unpack`` and ``publish``: names and files of a bundle."""

import io
import json
import tarfile

import pytest

from praisonai.cli.features.recipe import RecipeHandler


def _bundle(path, name):
    with tarfile.open(path, "w:gz") as tar:
        for member, data in {
            "manifest.json": json.dumps({"name": name, "version": "1.0.0"}).encode(),
            "TEMPLATE.yaml": b"name: x\n",
        }.items():
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize("name", ["../beside", "/tmp/elsewhere", "a/b", "a\\b", "C:x", "..", ".git", " ", "", "a\nb", "a\u202eb", ["x"], None])
def test_unpack_needs_a_plain_recipe_name(tmp_path, capsys, name):
    out = tmp_path / "out"
    out.mkdir()
    bundle = _bundle(tmp_path / "x-1.0.0.praison", name)
    code = RecipeHandler().cmd_unpack([str(bundle), "-o", str(out)])
    assert code == RecipeHandler.EXIT_VALIDATION_ERROR
    assert "Invalid recipe name" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "x-1.0.0.praison"]
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("name", ["my.recipe_1-a", "My Recipe: part 2", "ரெசிபி", "My\u00a0Recipe", "می\u200cخواهم"])
def test_unpack_uses_the_name_of_the_manifest(tmp_path, name):
    bundle = _bundle(tmp_path / "x-1.0.0.praison", name)
    assert RecipeHandler().cmd_unpack([str(bundle), "-o", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / name / "TEMPLATE.yaml").is_file()


@pytest.fixture
def recipe_dir(tmp_path):
    # Below a hidden folder: only the path inside the recipe counts.
    root = tmp_path / ".work" / "demo"
    for name in ("TEMPLATE.yaml", "tools.py", "data/notes.md", "data/venv", ".env", ".git/config",
                 ".venv/lib/site.py", "data/.cache/x.json", "venv/pyvenv.cfg",
                 "__pycache__/tools.pyc", "ui/node_modules/a/index.js"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("name: demo\nversion: 1.0.0\n" if name == "TEMPLATE.yaml" else "x")
    return root


def _contents(bundle):
    with tarfile.open(bundle, "r:gz") as tar:
        listed = [f["path"] for f in json.load(tar.extractfile("manifest.json"))["files"]]
        return sorted(tar.getnames()), sorted(listed)


FILES = ["TEMPLATE.yaml", "data/notes.md", "data/venv", "tools.py"]


def test_pack_leaves_hidden_and_generated_folders_out(recipe_dir, tmp_path):
    bundle = tmp_path / "demo.praison"
    assert RecipeHandler().cmd_pack([str(recipe_dir), "-o", str(bundle)]) == 0
    assert _contents(bundle) == (sorted([*FILES, "manifest.json"]), FILES)


def test_publish_leaves_hidden_and_generated_folders_out(recipe_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    registry = tmp_path / "registry"
    assert RecipeHandler().cmd_publish([str(recipe_dir), "--registry", str(registry)]) == 0
    (bundle,) = registry.rglob("*.praison")
    assert _contents(bundle) == (sorted([*FILES, "manifest.json"]), FILES)
