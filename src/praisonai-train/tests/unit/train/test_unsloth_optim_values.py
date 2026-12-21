"""unsloth 2026.12.5 optimiser names pass through to the training arguments.

``muon`` (8-bit momentum is ``muon_8bit``) and ``adamw_4bit_unsloth`` are
placeholders unsloth's trainer swaps for its own optimisers; they must reach
SFTConfig / UnslothTrainingArguments unchanged and pass config validation.
"""
import pytest

from praisonai_train.train.llm import trainer as trainer_mod

from .test_unsloth_train_and_optimizers import _SFT, _fake_unsloth, _run

NAMES = ["muon", "muon_8bit", "adamw_4bit_unsloth"]


@pytest.mark.parametrize("name", NAMES)
def test_optim_reaches_the_training_arguments_unchanged(name, monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch)
    _run(monkeypatch, tmp_path, {"optim": name})
    assert _SFT.last.kw["args"].optim == name


@pytest.mark.parametrize("name", NAMES)
def test_optim_survives_the_loraplus_trainer_too(name, monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch)
    _run(monkeypatch, tmp_path, {"optim": name, "loraplus_lr_ratio": 16})
    assert trainer_mod  # UnslothTrainer path
    from .test_unsloth_train_and_optimizers import _Unsloth
    assert _Unsloth.last.kw["args"].optim == name


@pytest.mark.parametrize("name", NAMES)
def test_validate_config_does_not_reject_the_optim(name, capsys):
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "m", "max_seq_length": 64, "optim": name,
                 "dataset": [{"name": "d"}]}
    try:
        tm.validate_config()
    except Exception as exc:  # unrelated gaps in this stub config are not the point
        assert "optim" not in str(exc).lower()
    assert "optim" not in capsys.readouterr().out
