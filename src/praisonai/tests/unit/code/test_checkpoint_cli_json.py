import json

from typer.testing import CliRunner

from praisonai.cli.commands import checkpoint


def test_checkpoint_json_workflow(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(checkpoint.app, [*args, "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output
        return result.output

    assert json.loads(invoke("list", "--limit", "0", "--json")) == []

    file = workspace / "example.txt"
    file.write_text("first\n", encoding="utf-8")
    invoke("save", "First")
    file.write_text("first\nsecond\n", encoding="utf-8")
    invoke("save", "Second")
    file.write_text("unsaved\n", encoding="utf-8")

    newest, oldest = json.loads(invoke("list", "--limit", "2", "--json"))
    assert [newest["message"], oldest["message"]] == ["Second", "First"]
    assert json.loads(invoke("list", "--limit", "1", "--json")) == [newest]
    assert newest["id"] != oldest["id"]

    diff = json.loads(invoke("diff", oldest["short_id"], "last", "--json"))
    assert diff["from_checkpoint"] == oldest["short_id"]
    assert diff["to_checkpoint"] == newest["short_id"]
    assert [entry["path"] for entry in diff["files"]] == ["example.txt"]
    assert "absolute_path" not in diff["files"][0]
    assert diff["total_additions"] == 1
    assert diff["total_deletions"] == 0
    assert file.read_text(encoding="utf-8") == "unsaved\n"
    assert "example.txt" in invoke("diff", oldest["id"], newest["id"])

    invalid = runner.invoke(
        checkpoint.app, ["diff", "missing", "--json", "--workspace", str(workspace)]
    )
    assert invalid.exit_code == 1
    assert invalid.stdout == ""
    assert "No checkpoint found for: missing" in invalid.stderr
