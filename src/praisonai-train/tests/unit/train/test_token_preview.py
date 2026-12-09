"""--preview-tokens: one decoded sample with masked (-100) spans marked."""

import json

import yaml
from typer.testing import CliRunner

from praisonai_train.cli import app as app_mod
from praisonai_train.train.llm import token_preview as tp

runner = CliRunner()


def decode(ids):
    return "".join(chr(i) for i in ids)


def test_masked_spans_are_marked_and_kept_text_is_plain():
    ids = [ord(c) for c in "ab" "CD" "e"]
    labels = [-100, -100, ord("C"), ord("D"), -100]
    assert tp.mark_labels(ids, labels, decode) == "[[-100: ab]]CD[[-100: e]]"


def test_no_masking_shows_plain_text():
    ids = [ord(c) for c in "hi"]
    assert tp.mark_labels(ids, ids, decode) == "hi"


def test_all_masked_rows_are_detected():
    assert tp.all_masked([[-100, -100], [-100]])
    assert not tp.all_masked([[-100, 5]])
    assert not tp.all_masked([])


def test_report_dataset_shows_only_when_asked(capsys):
    row = {"input_ids": [ord("a"), ord("b")], "labels": [-100, ord("b")]}
    tp.report_dataset([row], decode, show=False)
    assert capsys.readouterr().out == ""
    tp.report_dataset([row], decode, show=True)
    assert "[[-100: a]]b" in capsys.readouterr().out


def test_all_masked_warning_text(capsys):
    tp.report_dataset([{"input_ids": [1], "labels": [-100]}], decode, show=False)
    out = capsys.readouterr().out
    assert "WARNING" in out and "every label is -100" in out


def test_text_level_masking_follows_the_turn_markers():
    text = "<u>hi<a>yo<u>q<a>ok"
    assert tp.mark_text(text, "<u>", "<a>") == "[[-100: <u>hi<a>]]yo[[-100: <u>q<a>]]ok"


class _Tok:
    def apply_chat_template(self, convo, tokenize=False, add_generation_prompt=False, **kw):
        return "".join(f"<|im_start|>{t['role']}\n{t['content']}<|im_end|>\n" for t in convo)


def test_dry_run_prints_a_sample_when_the_data_is_local(tmp_path, monkeypatch):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"},
                                             {"role": "assistant", "content": "yo"}]}) + "\n")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"model_name": "unsloth/Qwen2.5-0.5B-Instruct",
                                   "dataset": [{"name": str(data)}], "max_seq_length": 256}))
    monkeypatch.setattr(tp, "_load_tokenizer", lambda name: _Tok())
    result = runner.invoke(app_mod.app, ["llm", "-c", str(cfg), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "token preview" in result.output
    assert "[[-100: <|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n]]yo<|im_end|>" in result.output
    assert yaml.safe_load(result.output.split("\n#")[0])["max_seq_length"] == 256


def test_dry_run_with_a_hub_dataset_prints_no_preview(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"model_name": "m", "dataset": [{"name": "org/data"}]}))
    result = runner.invoke(app_mod.app, ["llm", "-c", str(cfg), "--dry-run"])
    assert result.exit_code == 0 and "token preview" not in result.output


def test_show_without_labels_prints_the_whole_sample(capsys):
    tp.report_dataset([{"input_ids": [ord("o"), ord("k")]}], decode, show=True)
    assert "\nok" in capsys.readouterr().out
