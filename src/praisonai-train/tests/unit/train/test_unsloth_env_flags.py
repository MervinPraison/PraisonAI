"""`env:` (UNSLOTH_* allow-list) and `vllm_standby: true` -> UNSLOTH_VLLM_STANDBY=1.

unsloth reads UNSLOTH_VLLM_STANDBY from os.environ (unsloth_zoo/__init__.py:351,
unsloth/models/vision.py:4773), so it has to be set before the import, in every
rank and on the remote host.
"""

import os
from types import SimpleNamespace

import pytest

from praisonai_train.remote import runner as rr
from praisonai_train.train.llm import env_flags, launch as launch_mod
from praisonai_train.train.llm.trainer import TrainModel
from praisonai_train.train.llm import trainer as trainer_mod


def test_env_mapping_becomes_strings():
    assert env_flags.unsloth_env({"env": {"UNSLOTH_COMPILE_DISABLE": 1, "UNSLOTH_X": True,
                                          "UNSLOTH_Y": False, "UNSLOTH_Z": "abc"}}) == {
        "UNSLOTH_COMPILE_DISABLE": "1", "UNSLOTH_X": "1", "UNSLOTH_Y": "0", "UNSLOTH_Z": "abc"}


def test_vllm_standby_sets_the_flag():
    assert env_flags.unsloth_env({"vllm_standby": True}) == {"UNSLOTH_VLLM_STANDBY": "1"}
    assert env_flags.unsloth_env({"vllm_standby": False}) == {}
    assert env_flags.unsloth_env({}) == {}


@pytest.mark.parametrize("bad", [{"HF_TOKEN": "x"}, {"PATH": "/x"}, {"unsloth_lower": 1},
                                 ["UNSLOTH_A"], {"UNSLOTH_A": [1]},
                                 {"UNSLOTH_É": 1}, {"UNSLOTH_FLAG": "a\0b"}])
def test_anything_but_unsloth_flags_is_refused(bad):
    with pytest.raises(ValueError, match="UNSLOTH_"):
        env_flags.unsloth_env({"env": bad})


def test_standby_and_a_contradicting_env_entry_are_refused():
    with pytest.raises(ValueError, match="UNSLOTH_VLLM_STANDBY"):
        env_flags.unsloth_env({"vllm_standby": True, "env": {"UNSLOTH_VLLM_STANDBY": 0}})


def test_config_load_refuses_a_bad_env_key():
    t = TrainModel.__new__(TrainModel)
    t.config = {"env": {"HF_TOKEN": "x"}}
    with pytest.raises(ValueError, match="UNSLOTH_"):
        t.validate_config()


def test_local_launch_and_torchrun_ranks_get_the_flags(monkeypatch):
    monkeypatch.setattr(launch_mod.importlib.util, "find_spec", lambda n: object())
    monkeypatch.setattr(launch_mod.backend, "mlx_available", lambda: False)
    monkeypatch.setattr(launch_mod, "_conda_env_ready", lambda: False)
    seen = []
    monkeypatch.setattr(launch_mod, "_stream", lambda cmd, env: seen.append((cmd, env)))
    launch_mod.launch({"model_name": "m", "vllm_standby": True, "env": {"UNSLOTH_A": 2}})
    assert seen[0][1]["UNSLOTH_VLLM_STANDBY"] == "1" and seen[0][1]["UNSLOTH_A"] == "2"
    monkeypatch.setattr(launch_mod, "distributed_plan", lambda c: (2, {}))
    launch_mod.launch({"model_name": "m", "vllm_standby": True})
    assert "torch.distributed.run" in seen[1][0] and seen[1][1]["UNSLOTH_VLLM_STANDBY"] == "1"


def test_python_trainer_sets_flags_before_importing_unsloth(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("vllm_standby: true\nenv:\n  UNSLOTH_A: 3\n")
    monkeypatch.delenv("UNSLOTH_VLLM_STANDBY", raising=False)
    monkeypatch.delenv("UNSLOTH_A", raising=False)

    def training_deps():
        assert os.environ["UNSLOTH_VLLM_STANDBY"] == "1"
        assert os.environ["UNSLOTH_A"] == "3"
        raise RuntimeError("stop before loading the training stack")

    monkeypatch.setattr(trainer_mod, "_lazy_import_training_deps", training_deps)
    with pytest.raises(RuntimeError, match="stop before loading the training stack"):
        TrainModel(config_path=cfg)


def test_remote_config_is_checked_before_contacting_host(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("env: {UNSLOTH_INVALID: [1, 2]}\n")
    runner = rr.RemoteRunner.__new__(rr.RemoteRunner)
    with pytest.raises(rr.RemoteError, match="UNSLOTH_INVALID"):
        runner.start(cfg)


def test_remote_launch_ships_the_config_it_validated(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yaml"
    contents = "env: {UNSLOTH_A: 3, UNSLOTH_B: 4}\n"
    cfg.write_text(contents)
    runner = rr.RemoteRunner("worker")
    scripts = []
    shipped = []
    runner.host = SimpleNamespace(
        alias="worker", python="python3", resolve_workdir=lambda: "/runs",
        check=lambda _command: None,
        run=lambda command: scripts.append(command) or rr._Completed(0, "", ""),
    )

    def change_original(expect_gpus):
        cfg.write_text("model_name: updated\n")
        return rr.RemotePreflight(ok=True)

    def ship_config(source, target):
        shipped.append((source, target, source.read_text()))

    monkeypatch.setattr(runner, "preflight", change_original)
    monkeypatch.setattr(runner, "_ship", ship_config)
    runner.start(cfg, run_id="sample", env={"UNSLOTH_B": "7"})
    source, destination, actual = shipped[0]
    assert destination == "/runs/sample/config.yaml"
    assert actual == contents
    assert not source.exists()
    assert "export UNSLOTH_A=3;" in scripts[0]
    assert "export UNSLOTH_B=7;" in scripts[0]


def test_the_remote_launch_exports_the_flags(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("vllm_standby: true\nenv:\n  UNSLOTH_A: 3\n")
    runner = rr.RemoteRunner.__new__(rr.RemoteRunner)
    runner.host = rr.RemoteHost(alias="h", python="python3", workdir="~/w")
    run = rr.RemoteRun(host="h", run_id="r", remote_dir="/w/r", log_path="/w/r/train.log")
    script = runner._launch_script(run, "", env_flags.config_env(cfg))
    assert "export UNSLOTH_VLLM_STANDBY=1;" in script and "export UNSLOTH_A=3;" in script
