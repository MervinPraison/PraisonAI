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


@pytest.mark.parametrize("name", ["../beside", "/tmp/elsewhere", "a/b", "..", "", ["x"], None])
def test_unpack_needs_a_plain_recipe_name(tmp_path, capsys, name):
    out = tmp_path / "out"
    out.mkdir()
    bundle = _bundle(tmp_path / "x-1.0.0.praison", name)
    code = RecipeHandler().cmd_unpack([str(bundle), "-o", str(out)])
    assert code == RecipeHandler.EXIT_VALIDATION_ERROR
    assert "Invalid recipe name" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "x-1.0.0.praison"]
    assert list(out.iterdir()) == []


def test_unpack_uses_the_name_of_the_manifest(tmp_path):
    bundle = _bundle(tmp_path / "x-1.0.0.praison", "my.recipe_1-a")
    assert RecipeHandler().cmd_unpack([str(bundle), "-o", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "my.recipe_1-a" / "TEMPLATE.yaml").is_file()
