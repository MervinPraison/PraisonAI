"""The HF Trainer's own push_to_hub uploads every checkpoint during training
(training_args.bin, local paths) with no chance to check it first, so the
llm trainer refuses it unless allow_personal_info is set; the final model is
pushed through the privacy guard instead (huggingface_save)."""
import pytest


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO", "")


def _validate(monkeypatch, **cfg):
    from praisonai_train.train.llm import trainer as trainer_mod

    class _Cuda:
        is_available = staticmethod(lambda: True)
        get_device_capability = staticmethod(lambda *a: (9, 0))
        get_arch_list = staticmethod(lambda: ["sm_80", "sm_90"])

    class _Torch:
        cuda = _Cuda()
        __version__ = "2.7.0+cu126"

    monkeypatch.setattr(trainer_mod, "torch", _Torch(), raising=False)
    monkeypatch.setattr("praisonai_train.preflight.build_tool_problems", lambda *a, **k: [])
    monkeypatch.setattr("praisonai_train.preflight.environment_problems", lambda *a, **k: [])
    obj = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    obj._has_hf_credentials = lambda: True
    obj.config = {"model_name": "unsloth/Qwen3-0.6B", "max_seq_length": 512,
                  "dataset": [{"name": "x"}], "backend": "cuda", **cfg}
    obj.validate_config()


def test_training_time_hub_push_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="allow_personal_info"):
        _validate(monkeypatch, push_to_hub=True, hub_model_id="me/m")


def test_it_runs_when_allowed_or_when_only_the_final_model_is_pushed(monkeypatch):
    _validate(monkeypatch, push_to_hub=True, hub_model_id="me/m", allow_personal_info=True)
    _validate(monkeypatch, huggingface_save=True, hf_model_name="me/m")
