"""`fsdp2: true` / `num_gpus: N` launch the LLM trainer on several GPUs through torchrun."""
import sys
from unittest.mock import patch

import pytest

from praisonai_train.train.llm import launch as launch_mod
from praisonai_train.train.llm import methods as methods_mod


@pytest.fixture(autouse=True)
def _cuda_box(monkeypatch):
    monkeypatch.setattr(launch_mod.backend, "mlx_available", lambda: False)


def test_single_gpu_config_has_no_plan():
    assert launch_mod.distributed_plan({"model_name": "m"}, gpu_count=2) is None
    assert launch_mod.distributed_plan({"model_name": "m", "num_gpus": 1}, gpu_count=2) is None


def test_fsdp2_uses_every_visible_gpu_and_sets_unsloth_flag():
    nproc, env = launch_mod.distributed_plan({"model_name": "m", "fsdp2": True}, gpu_count=2)
    assert nproc == 2 and env == {"UNSLOTH_FSDP2": "1"}


def test_num_gpus_alone_is_plain_data_parallel():
    nproc, env = launch_mod.distributed_plan({"model_name": "m", "num_gpus": 2}, gpu_count=4)
    assert nproc == 2 and env == {}


@pytest.mark.parametrize("config,gpus,needle", [
    ({"fsdp2": True}, 1, "at least 2 GPUs"),
    ({"fsdp2": True, "num_gpus": 1}, 4, "at least 2 GPUs"),
    ({"num_gpus": 4}, 2, "only 2"),
    ({"num_gpus": "two"}, 2, "whole number"),
    ({"fsdp2": True, "backend": "cpu"}, 2, "CUDA"),
    ({"fsdp2": True, "method": "grpo", "fast_inference": True}, 2, "fast_inference"),
    ({"fsdp2": True, "task": "embedding"}, 2, "LLM"),
    ({"fsdp2": True, "vision": True}, 2, "LLM"),
])
def test_refusals(config, gpus, needle):
    with pytest.raises(ValueError, match=needle):
        launch_mod.distributed_plan({"model_name": "m", **config}, gpu_count=gpus)


def test_refused_on_mlx(monkeypatch):
    monkeypatch.setattr(launch_mod.backend, "mlx_available", lambda: True)
    with pytest.raises(ValueError, match="CUDA"):
        launch_mod.distributed_plan({"model_name": "m", "fsdp2": True}, gpu_count=2)


def test_method_without_multi_gpu_support_is_refused(monkeypatch):
    monkeypatch.setitem(methods_mod.TRAINING_METHODS, "sft",
                        {**methods_mod.TRAINING_METHODS["sft"], "multi_gpu": False})
    with pytest.raises(ValueError, match="method 'sft'"):
        launch_mod.distributed_plan({"model_name": "m", "fsdp2": True}, gpu_count=2)


def test_visible_gpu_count_reads_cuda_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert launch_mod.visible_gpu_count() == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert launch_mod.visible_gpu_count() == 0


def test_launch_runs_torchrun_with_the_flag(monkeypatch):
    monkeypatch.setattr(launch_mod.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(launch_mod, "_conda_env_ready", lambda: False)
    monkeypatch.setattr(launch_mod, "visible_gpu_count", lambda: 2)
    with patch.object(launch_mod, "_stream") as stream:
        launch_mod.launch({"model_name": "m", "fsdp2": True})
    command, env = stream.call_args.args
    assert command[:2] == [sys.executable, "-u"]
    assert command[2:6] == ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    assert command[-3:] == ["-m", "praisonai_train.train.llm.trainer", "train"]
    assert env["UNSLOTH_FSDP2"] == "1"


def test_launch_refuses_before_starting_anything(monkeypatch):
    monkeypatch.setattr(launch_mod.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(launch_mod, "visible_gpu_count", lambda: 1)
    with patch.object(launch_mod, "_stream") as stream, pytest.raises(ValueError):
        launch_mod.launch({"model_name": "m", "fsdp2": True})
    stream.assert_not_called()


def test_trainer_knows_the_keys():
    from praisonai_train.train.llm.trainer import TrainModel

    assert {"fsdp2", "num_gpus"} <= TrainModel.KNOWN_KEYS


@pytest.mark.parametrize("key", ["merged_save_dir", "huggingface_save", "huggingface_save_gguf",
                                 "ollama_save"])
def test_fsdp2_refuses_a_merged_export_in_the_same_run(key):
    with pytest.raises(ValueError, match=key):
        launch_mod.distributed_plan({"model_name": "m", "fsdp2": True, key: True}, gpu_count=2)


class _Model:
    def __init__(self):
        self.saved = []

    def save_pretrained(self, path):
        self.saved.append(path)


def _trainer_for_save(monkeypatch, rank, fsdp2):
    from praisonai_train.train.llm.trainer import TrainModel

    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "2")
    if fsdp2:
        monkeypatch.setenv("UNSLOTH_FSDP2", "1")
    else:
        monkeypatch.delenv("UNSLOTH_FSDP2", raising=False)
    obj = TrainModel.__new__(TrainModel)
    obj.model = _Model()
    obj.save_final = lambda d: obj.model.save_pretrained(d) or obj.model.saved.append("rank0-extras")
    return obj


def test_fsdp2_every_rank_joins_the_adapter_save(monkeypatch):
    # unsloth: "FSDP2 save: gathering the trainable weights to rank 0, which
    # writes. Every rank must make this call." Rank 0 alone hung forever.
    other = _trainer_for_save(monkeypatch, rank=1, fsdp2=True)
    other.save_after_training("out")
    assert other.model.saved == ["out"]


def test_ddp_other_ranks_do_not_save(monkeypatch):
    other = _trainer_for_save(monkeypatch, rank=1, fsdp2=False)
    other.save_after_training("out")
    assert other.model.saved == []


def test_rank_zero_saves_everything(monkeypatch):
    main = _trainer_for_save(monkeypatch, rank=0, fsdp2=True)
    main.save_after_training("out")
    assert main.model.saved == ["out", "rank0-extras"]


# --- review fixes -----------------------------------------------------------

@pytest.mark.parametrize("visible,count", [
    ("0,-1,1", 1),        # CUDA enumerates up to the first invalid entry
    ("-1", 0),
    ("", 0),
    ("0,1", 2),
    ("1, 0", 2),
    ("0,x,1", 1),
    ("GPU-8a1b,GPU-9c2d", 2),  # UUIDs are valid entries
])
def test_visible_gpu_count_stops_at_the_first_invalid_entry(monkeypatch, visible, count):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert launch_mod.visible_gpu_count() == count


def test_distill_is_refused_on_several_gpus():
    # Distillation under torchrun is untested: the refusal must be real.
    assert methods_mod.TRAINING_METHODS["distill"].get("multi_gpu") is False
    with pytest.raises(ValueError, match="method 'distill'"):
        launch_mod.distributed_plan({"model_name": "m", "method": "distill",
                                     "teacher_model": "t", "num_gpus": 2}, gpu_count=2)


@pytest.mark.parametrize("value", ["1", "true"])
def test_exported_unsloth_fsdp2_counts_as_fsdp2_for_exports(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_FSDP2", value)
    with pytest.raises(ValueError, match="merged_save_dir"):
        launch_mod.distributed_plan({"model_name": "m", "num_gpus": 2,
                                     "merged_save_dir": "out"}, gpu_count=2)


def test_exported_unsloth_fsdp2_on_one_gpu_changes_nothing(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FSDP2", "1")
    assert launch_mod.distributed_plan({"model_name": "m", "merged_save_dir": "out"},
                                       gpu_count=2) is None


def test_plain_ddp_keeps_its_exports(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FSDP2", raising=False)
    nproc, _ = launch_mod.distributed_plan({"model_name": "m", "num_gpus": 2,
                                            "merged_save_dir": "out"}, gpu_count=2)
    assert nproc == 2


_MIG_LIST = ("GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-1111)\n"
             "  MIG 3g.40gb     Device  0: (UUID: MIG-aaaa)\n"
             "  MIG 3g.40gb     Device  1: (UUID: MIG-bbbb)\n"
             "GPU 1: NVIDIA A100-SXM4-80GB (UUID: GPU-2222)\n")


def _nvidia_smi(monkeypatch, out):
    class _Done:
        stdout = out
    monkeypatch.setattr(launch_mod.subprocess, "run", lambda *a, **k: _Done())


def test_mig_instances_refuse_multi_gpu(monkeypatch):
    _nvidia_smi(monkeypatch, _MIG_LIST)
    with pytest.raises(ValueError, match="MIG"):
        launch_mod.distributed_plan({"model_name": "m", "num_gpus": 2}, gpu_count=2)


def test_no_mig_lines_allow_multi_gpu(monkeypatch):
    _nvidia_smi(monkeypatch, "GPU 0: A6000 (UUID: GPU-1)\nGPU 1: A6000 (UUID: GPU-2)\n")
    assert launch_mod.distributed_plan({"model_name": "m", "num_gpus": 2}, gpu_count=2)[0] == 2


def test_mig_does_not_touch_single_gpu_runs(monkeypatch):
    _nvidia_smi(monkeypatch, _MIG_LIST)
    assert launch_mod.distributed_plan({"model_name": "m"}, gpu_count=1) is None


def test_refusal_reaches_the_cli_as_a_clean_error(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import praisonai_train.cli.app as app_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data.jsonl").write_text('{"text": "x"}\n')
    (tmp_path / "c.yaml").write_text("model_name: m\nfsdp2: true\ndataset: data.jsonl\n")
    monkeypatch.setattr(launch_mod, "visible_gpu_count", lambda: 1)
    res = CliRunner().invoke(app_mod.app, ["llm", "-c", "c.yaml"])
    assert res.exit_code == 1, (res.exit_code, repr(res.exception), res.output)
    assert not isinstance(res.exception, ValueError), repr(res.exception)
    assert "at least 2 GPUs" in res.output


def test_torchrun_wraps_the_trainer_with_its_config(monkeypatch, tmp_path):
    monkeypatch.setattr(launch_mod.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(launch_mod, "_conda_env_ready", lambda: False)
    monkeypatch.setattr(launch_mod, "visible_gpu_count", lambda: 2)
    monkeypatch.setattr(launch_mod, "_mig_in_use", lambda: False)
    cfg = tmp_path / "praisonai-train-config.yaml"
    with patch.object(launch_mod, "_stream") as stream:
        launch_mod.launch({"model_name": "m", "num_gpus": 2}, config_path=cfg)
    command = stream.call_args.args[0]
    assert command[2:6] == ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    assert command[-5:] == ["-m", "praisonai_train.train.llm.trainer", "train", "--config", str(cfg)]
