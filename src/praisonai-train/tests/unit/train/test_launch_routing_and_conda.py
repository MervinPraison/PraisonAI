"""launch.py: conda env checked before refusing (P1-9); vision routing beyond name markers.

Every subprocess and the Hub are faked: no conda, network or torch is touched.
"""
import json
import subprocess
import sys
import types

import pytest

from praisonai_train.train.llm import launch as launch_mod

LLM = ["-m", "praisonai_train.train.llm.trainer", "train"]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praison"))
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)


def _is_vision(invocation):
    return invocation[0].endswith("train_vision.py")


def test_embedding_launches_without_unsloth_or_conda(monkeypatch):
    monkeypatch.setattr(launch_mod.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(launch_mod, "_conda_env_has_unsloth", lambda: False)
    monkeypatch.setattr(launch_mod, "_conda_env_ready", lambda: pytest.fail("must not use Conda"))
    calls = []
    monkeypatch.setattr(launch_mod, "_stream", lambda cmd, env: calls.append(cmd))

    launch_mod.launch({"task": "embedding", "model_name": "m", "use_unsloth": False})

    assert calls == [
        [sys.executable, "-u", "-m", "praisonai_train.train.embedding.trainer", "train"]
    ]


# --- P1-9: conda before refusing -----------------------------------------------

class TestCondaBeforeRefusing:

    def _no_local_unsloth(self, monkeypatch):
        monkeypatch.setattr(launch_mod.importlib.util, "find_spec", lambda name: None)

    def test_trains_in_conda_env_that_has_unsloth(self, monkeypatch):
        self._no_local_unsloth(monkeypatch)
        monkeypatch.setattr(launch_mod, "_conda_env_has_unsloth", lambda: True)
        calls = []
        monkeypatch.setattr(launch_mod, "_stream", lambda cmd, env: calls.append(cmd))
        launch_mod.launch({"model_name": "m"})
        assert calls[0][:5] == ["conda", "run", "--no-capture-output", "--name", "praison_env"]
        assert calls[0][-3:] == LLM

    def test_refuses_when_neither_python_nor_conda_has_unsloth(self, monkeypatch):
        self._no_local_unsloth(monkeypatch)
        monkeypatch.setattr(launch_mod, "_conda_env_has_unsloth", lambda: False)
        monkeypatch.setattr(launch_mod, "_stream", lambda *a: pytest.fail("must not run"))
        with pytest.raises(launch_mod.TrainingDepsMissing, match="praison_env"):
            launch_mod.launch({"model_name": "m"})

    def test_missing_unsloth_never_creates_the_env(self, monkeypatch):
        self._no_local_unsloth(monkeypatch)
        monkeypatch.setattr(launch_mod, "_conda_env_ready",
                            lambda: pytest.fail("env setup must not run"))
        monkeypatch.setattr(launch_mod, "_conda_env_has_unsloth", lambda: False)
        with pytest.raises(launch_mod.TrainingDepsMissing):
            launch_mod.launch({"model_name": "m"})

    def test_no_fallback_to_a_python_without_unsloth(self, monkeypatch):
        self._no_local_unsloth(monkeypatch)
        monkeypatch.setattr(launch_mod, "_conda_env_has_unsloth", lambda: True)
        calls = []

        def failing(cmd, env):
            calls.append(cmd)
            raise subprocess.CalledProcessError(1, cmd)

        monkeypatch.setattr(launch_mod, "_stream", failing)
        with pytest.raises(subprocess.CalledProcessError):
            launch_mod.launch({"model_name": "m"})
        assert all(cmd[0] == "conda" for cmd in calls)

    def test_probe_runs_unsloth_check_inside_the_env(self, monkeypatch):
        monkeypatch.setattr(launch_mod, "_conda_has_env", lambda: True)
        seen = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            return types.SimpleNamespace(returncode=0)

        monkeypatch.setattr(launch_mod.subprocess, "run", fake_run)
        assert launch_mod._conda_env_has_unsloth() is True
        assert seen["cmd"][:4] == ["conda", "run", "--name", "praison_env"]
        assert "unsloth" in seen["cmd"][-1]

    def test_probe_is_false_without_conda(self, monkeypatch):
        def no_conda():
            raise FileNotFoundError("conda")

        monkeypatch.setattr(launch_mod, "_conda_has_env", no_conda)
        assert launch_mod._conda_env_has_unsloth() is False


# --- vision routing ------------------------------------------------------------

def _never_read(name, config):
    pytest.fail("config.json must not be read for this decision")


class TestVisionRouting:

    def test_explicit_false_trains_a_vl_model_as_text(self, monkeypatch):
        monkeypatch.setattr(launch_mod, "read_model_config", _never_read)
        inv = launch_mod.trainer_invocation({"model_name": "unsloth/Qwen2-VL-7B", "vision": False})
        assert inv == LLM

    def test_explicit_true_routes_any_name_to_vision(self, monkeypatch):
        monkeypatch.setattr(launch_mod, "read_model_config", _never_read)
        assert _is_vision(launch_mod.trainer_invocation(
            {"model_name": "llava-hf/llava-1.5-7b-hf", "vision": "true"}))

    def test_image_column_asks_for_image_training(self):
        assert launch_mod.wants_vision_trainer(
            {"model_name": "mistralai/Pixtral-12B", "image_column": "photo"}, _never_read)

    @pytest.mark.parametrize("model", [
        "unsloth/Qwen3.5-4B", "unsloth/Qwen4-35B-A3B", "unsloth/gemma-4-E4B-it"])
    def test_multimodal_models_train_as_text_unless_asked(self, model):
        assert launch_mod.wants_vision_trainer({"model_name": model}, _never_read) is False

    def test_marker_name_with_text_only_config_goes_to_llm(self):
        text_cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
        assert launch_mod.wants_vision_trainer(
            {"model_name": "acme/llama-vision-distilled"}, lambda n, c: text_cfg) is False

    def test_marker_name_with_vision_config_goes_to_vision(self):
        cfg = {"architectures": ["Qwen2VLForConditionalGeneration"], "vision_config": {"depth": 32}}
        assert launch_mod.wants_vision_trainer(
            {"model_name": "unsloth/Qwen2-VL-7B"}, lambda n, c: cfg) is True

    def test_unreadable_config_falls_back_to_the_marker(self):
        assert launch_mod.wants_vision_trainer(
            {"model_name": "unsloth/Llama-3.2-11B-Vision-Instruct"}, lambda n, c: None) is True

    def test_image_token_conditional_generation_counts_as_image_model(self):
        assert launch_mod.is_image_model_config(
            {"architectures": ["LlavaForConditionalGeneration"], "image_token_index": 32000})
        assert not launch_mod.is_image_model_config(
            {"architectures": ["WhisperForConditionalGeneration"]})


class TestReadModelConfig:

    def test_local_folder_is_read_without_the_hub(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # import would fail
        (tmp_path / "config.json").write_text(json.dumps({"vision_config": {}}))
        assert launch_mod.read_model_config(str(tmp_path), {}) == {"vision_config": {}}

    def test_hub_fetches_only_config_json_and_honours_offline(self, tmp_path, monkeypatch):
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"model_type": "llama"}))
        seen = {}
        hub = types.ModuleType("huggingface_hub")

        def hf_hub_download(**kwargs):
            seen.update(kwargs)
            return str(path)

        hub.hf_hub_download = hf_hub_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        out = launch_mod.read_model_config("org/m", {"hf_token": "hf_x", "revision": "r1"})
        assert out == {"model_type": "llama"}
        assert seen["filename"] == "config.json" and seen["local_files_only"] is True
        assert seen["token"] == "hf_x" and seen["revision"] == "r1"

    def test_hub_failure_returns_none(self, monkeypatch):
        hub = types.ModuleType("huggingface_hub")

        def boom(**kwargs):
            raise OSError("offline")

        hub.hf_hub_download = boom
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        assert launch_mod.read_model_config("org/m", {}) is None

    def test_launch_module_does_not_import_torch(self):
        code = ("import sys; import praisonai_train.train.llm.launch as l; "
                "l.wants_vision_trainer({'model_name': 'unsloth/Qwen4-35B-A3B'}); "
                "print('torch' in sys.modules, 'transformers' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=60)
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "False False"


def test_read_config_is_resolved_when_called(monkeypatch):
    """Review: the default argument captured the original reader, so patching
    launch.read_model_config had no effect."""
    from praisonai_train.train.llm import launch
    monkeypatch.setattr(launch, "read_model_config",
                        lambda model, cfg: {"architectures": ["Qwen2VLForConditionalGeneration"],
                                            "vision_config": {}})
    launch.wants_vision_trainer({"model_name": "unsloth/Qwen2-VL-7B"})  # must not touch the Hub


def test_conda_probe_needs_the_trainer_package_too(monkeypatch):
    from praisonai_train.train.llm import launch
    seen = {}
    monkeypatch.setattr(launch, "_conda_has_env", lambda: True)

    def fake_run(cmd, **kw):
        seen["probe"] = cmd[-1]
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    assert launch._conda_env_has_unsloth()
    assert "praisonai_train" in seen["probe"] and "unsloth" in seen["probe"]
