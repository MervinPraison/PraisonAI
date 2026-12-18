import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from typer.testing import CliRunner

from praisonai_code.cli.commands import checkpoint
from praisonai_code.cli.features.checkpoints import CheckpointsHandler


def test_checkpoint_list_json_returns_only_known_metadata(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(checkpoint.app, [*args, "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output
        return result.stdout

    assert json.loads(invoke("list", "--json")) == []
    assert not (tmp_path / "store").exists()

    file = workspace / "tracked.txt"
    file.write_text("first\n", encoding="utf-8")
    invoke("save", "First")
    file.write_text("second\n", encoding="utf-8")
    subject = "Second | notes\u2028follow-up"
    invoke("save", subject)
    file.write_text("unsaved\n", encoding="utf-8")

    newest, oldest = json.loads(invoke("list", "--limit", "2", "--json"))
    assert [newest["message"], oldest["message"]] == [subject, "First"]
    assert set(newest) == {"id", "short_id", "message", "timestamp", "step"}
    assert newest["id"].startswith(newest["short_id"])
    assert newest["timestamp"]
    assert json.loads(invoke("list", "--limit", "1", "--json")) == [newest]
    assert json.loads(invoke("list", "--limit", "0", "--json")) == []
    assert file.read_text(encoding="utf-8") == "unsaved\n"


def test_checkpoint_list_json_reports_unreadable_history_to_stderr(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    result = CliRunner().invoke(
        checkpoint.app, ["list", "--json", "--workspace", str(tmp_path / "absent")]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Checkpoint history is unavailable" in result.stderr


def test_checkpoint_list_json_requires_strict_reads_on_older_sdk(monkeypatch):
    class OlderService:
        async def list_checkpoints(self, limit=50):
            return [SimpleNamespace(to_dict=lambda: {})]

    monkeypatch.setattr(CheckpointsHandler, "_get_service", AsyncMock(return_value=OlderService()))
    monkeypatch.setattr(CheckpointsHandler, "_create_service", lambda _: OlderService(), raising=False)
    monkeypatch.setattr(CheckpointsHandler, "_print_checkpoints_table", lambda *_: None)
    runner = CliRunner()

    text = runner.invoke(checkpoint.app, ["list"])
    assert text.exit_code == 0, text.exception
    result = runner.invoke(checkpoint.app, ["list", "--json"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "upgrade praisonaiagents" in result.stderr


def test_checkpoint_list_json_does_not_reinitialize_incomplete_storage(tmp_path, monkeypatch):
    from praisonaiagents.checkpoints import CheckpointService

    storage = tmp_path / "store"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    service = CheckpointService(str(workspace), storage_dir=str(storage))
    checkpoint_dir = Path(service.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True)
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(storage))

    result = CliRunner().invoke(
        checkpoint.app, ["list", "--json", "--workspace", str(workspace)]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Failed to list checkpoints" in result.stderr
    assert not (checkpoint_dir / ".git").exists()
