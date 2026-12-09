"""Model card facts built from what the run left behind: limits from failed
checks, links to the saved samples, steps / wall time / versions, and the
base model's license when it can be read offline (never invented)."""
import json

import pytest

from praisonai_train.train import model_card


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _card(tmp_path, config, report):
    out = tmp_path / "out" / "final"
    out.mkdir(parents=True, exist_ok=True)
    model_card.write(str(out), {"output_dir": str(tmp_path / "out"), **config}, report)
    return out, (out / "README.md").read_text()


def test_limits_come_from_failed_checks(tmp_path):
    _, card = _card(tmp_path, {"task": "image", "model_name": "org/sdxl"}, {
        "eval_rows": 4, "base": {"clip_score": 31.5, "denoise_loss": 0.2},
        "tuned": {"clip_score": 27.25, "denoise_loss": 0.25}})
    assert "## Limits" in card
    assert "Only 4 held-out samples" in card and "too few" in card
    assert "clip_score fell (31.5000 -> 27.2500)" in card and "overfitting" in card
    assert "denoise_loss got worse (0.2000 -> 0.2500)" in card


def test_no_limits_section_when_every_check_held(tmp_path):
    _, card = _card(tmp_path, {"task": "classification", "model_name": "org/bert"}, {
        "eval_rows": 300, "base": {"accuracy": 0.5, "eval_loss": 2.0},
        "tuned": {"accuracy": 0.9, "eval_loss": 0.4}})
    assert "## Limits" not in card


def test_samples_are_linked(tmp_path):
    out = tmp_path / "out" / "final"
    (out / "eval_audio" / "tuned").mkdir(parents=True)
    (out / "samples_base.png").write_bytes(b"png")
    (out / "samples_tuned.png").write_bytes(b"png")
    (out / "eval_audio" / "tuned" / "index.json").write_text(json.dumps(
        [{"file": "000.wav", "text": "hello there", "transcript": "hello there", "cer": 0.0}]))
    _, card = _card(tmp_path, {"task": "tts", "model_name": "org/orpheus"}, {})
    assert "![base samples](samples_base.png)" in card and "![tuned samples](samples_tuned.png)" in card
    assert "[eval_audio/tuned/000.wav](eval_audio/tuned/000.wav)" in card and "hello there" in card


def test_steps_wall_time_and_versions(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "timeline.json").write_text(json.dumps({"stages": {
        "train": {"status": "done", "started": 1000.0, "ended": 4725.0}}}))
    _, card = _card(tmp_path, {"task": "speech", "model_name": "openai/whisper-small"},
                    {"train": {"global_step": 600}})
    assert "600 optimizer steps" in card and "1 h 2 min" in card
    assert "praisonai-train " in card


def test_license_read_from_a_local_base_and_never_invented(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "README.md").write_text("---\nlicense: apache-2.0\ntags: [x]\n---\n# base")
    _, card = _card(tmp_path, {"task": "llm", "model_name": str(base)}, {})
    assert "license: apache-2.0" in card
    _, card = _card(tmp_path, {"task": "llm", "model_name": "nobody/not-cached-model"}, {})
    assert "license:" not in card


def test_the_card_goes_through_the_sanitiser(tmp_path, monkeypatch):
    from praisonai_train import _privacy
    monkeypatch.setattr(_privacy.socket, "gethostname", lambda: "alice-mbp")
    _, card = _card(tmp_path, {"task": "llm", "model_name": "org/m",
                               "dataset": {"name": "org/d", "split": "alice-mbp"}}, {})
    assert "alice-mbp" not in card and "<redacted>" in card
