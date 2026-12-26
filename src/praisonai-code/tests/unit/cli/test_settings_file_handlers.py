"""The compaction, thinking and output commands keep their settings in one JSON file each."""

import json

import pytest

from praisonai_code.cli.features.compaction import CompactionHandler, handle_compaction_command
from praisonai_code.cli.features.output_style import OutputStyleHandler, handle_output_command
from praisonai_code.cli.features.thinking import ThinkingHandler, handle_thinking_command


@pytest.mark.parametrize("handler, command, name, value, saved", [
    (CompactionHandler, handle_compaction_command, "compaction", "smart", {"strategy": "smart"}),
    (ThinkingHandler, handle_thinking_command, "thinking", "low", {"level": "low", "max_tokens": 4000}),
    (OutputStyleHandler, handle_output_command, "output", "minimal", {
        "style": "minimal", "verbosity": "minimal", "target_length": 200,
        "use_headers": False, "include_examples": False}),
])
def test_set_saves_and_status_reads(handler, command, name, value, saved, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert handler().feature_name == name
    assert handler.CONFIG_NAME == f"{name}.json"
    assert handler(verbose=True).verbose is True

    assert command(["set", value]) == 0
    assert "✓ " in capsys.readouterr().out
    target = tmp_path / ".praisonai" / f"{name}.json"
    assert json.loads(target.read_text()) == saved
    status = handler().status()
    assert {k: status[k] for k in saved if k in status} == {k: v for k, v in saved.items() if k in status}

    assert command(["set", "bogus"]) == 1
    assert "Error: Invalid " in capsys.readouterr().out
    assert json.loads(target.read_text()) == saved

    target.write_text("{broken")
    assert handler()._load_config() == {}
