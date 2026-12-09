"""Token previews use prepared labels and preserve the CLI dry-run output."""

from types import SimpleNamespace
from unittest.mock import Mock

import yaml
from typer.testing import CliRunner

from praisonai_train.cli.app import app
from praisonai_train.train.llm import launch, token_preview


class Rows(list):
    @property
    def column_names(self):
        return list(self[0]) if self else []


def test_preview_uses_actual_labels_and_bounds_the_output(capsys):
    trainer = SimpleNamespace(
        is_world_process_zero=lambda: True,
        train_dataset=Rows([{"input_ids": [65] * 300, "labels": [-100] * 300}]),
    )
    tokenizer = SimpleNamespace(decode=lambda ids: "".join(chr(token) for token in ids))
    token_preview.report_dataset(trainer, tokenizer)
    output = capsys.readouterr().out
    assert "every label in the first sample is -100" in output
    assert f"[[-100: {'A' * 256}]]" in output
    assert "first 256 tokens" in output


def test_preview_skips_worker_ranks_and_refuses_to_guess_missing_labels(capsys):
    trainer = SimpleNamespace(
        is_world_process_zero=lambda: False,
        train_dataset=Rows([{"input_ids": [65]}]),
    )
    tokenizer = Mock()
    token_preview.report_dataset(trainer, tokenizer)
    assert capsys.readouterr().out == ""
    trainer.is_world_process_zero = lambda: True
    token_preview.report_dataset(trainer, tokenizer)
    assert "no prepared labels" in capsys.readouterr().out
    tokenizer.decode.assert_not_called()


def test_dry_run_stdout_remains_a_yaml_config(tmp_path):
    data = tmp_path / "sample.jsonl"
    data.write_text('{"text": "private sample"}\n')
    cfg = tmp_path / "config.yml"
    resolved = {"model_name": "org/model", "dataset": [{"name": str(data)}]}
    cfg.write_text(yaml.safe_dump(resolved))
    result = CliRunner().invoke(app, ["llm", "-c", str(cfg), "--dry-run", "--preview-tokens"])
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.stdout) == {**resolved, "preview_tokens": True}


def test_preview_flag_reaches_the_training_launcher(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    started = Mock()
    monkeypatch.setattr(launch, "launch", started)
    result = CliRunner().invoke(app, ["llm", "dataset.jsonl", "--preview-tokens"])
    assert result.exit_code == 0, result.output
    assert started.call_args.args[0]["preview_tokens"] is True
