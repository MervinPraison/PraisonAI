"""QAT (qat_scheme) validation, routing and the torchao export."""
import types

import pytest
from typer.testing import CliRunner

from praisonai_train.train.llm import qat


@pytest.mark.parametrize("scheme", [None, "int4", "int8", "int8-int4", "phone-deployment",
                                    "cactus", "fp8-int4", "fp8-fp8", "nvfp4", "mxfp8"])
def test_known_schemes_are_accepted(scheme):
    qat.validate_qat_scheme(scheme)


def test_unknown_scheme_is_refused_and_names_the_choices():
    with pytest.raises(ValueError) as err:
        qat.validate_qat_scheme("int3")
    assert "int3" in str(err.value) and "int8-int4" in str(err.value)


def test_config_with_bad_scheme_fails_at_config_load():
    from praisonai_train.train.llm.trainer import TrainModel
    t = TrainModel.__new__(TrainModel)
    t.config = {"model_name": "m", "max_seq_length": 8, "dataset": [{"name": "d"}],
                "qat_scheme": "int3"}
    with pytest.raises(ValueError, match="qat_scheme"):
        t.validate_config()


def test_torchao_save_dir_without_a_scheme_is_refused():
    with pytest.raises(ValueError, match="torchao_save_dir.*qat_scheme"):
        qat.qat_options({"torchao_save_dir": "out"})


def test_lora_qat_goes_to_get_peft_model_not_the_loader():
    # unsloth: from_pretrained takes qat_scheme only with full_finetuning
    load, peft = {"qat_scheme": "int4"}, {}
    qat.route_qat({}, load, peft)
    assert "qat_scheme" not in load and peft == {"qat_scheme": "int4"}


def test_full_finetuning_qat_stays_on_the_loader():
    load, peft = {"qat_scheme": "int4"}, {}
    qat.route_qat({"full_finetuning": True}, load, peft)
    assert load == {"qat_scheme": "int4"} and peft == {}


def test_no_scheme_changes_nothing():
    load, peft = {"a": 1}, {"b": 2}
    qat.route_qat({}, load, peft)
    assert load == {"a": 1} and peft == {"b": 2}


class _Model:
    def __init__(self, tmp, sibling=True):
        self.tmp, self.sibling, self.calls = tmp, sibling, []

    def save_pretrained_torchao(self, target, tokenizer=None, **kw):
        self.calls.append((target, tokenizer, kw))
        import os
        out = target + "-torchao" if self.sibling else target  # unsloth: LoRA writes a sibling
        os.makedirs(out)
        open(os.path.join(out, "model.safetensors"), "w").write("x")


def test_save_torchao_returns_the_folder_unsloth_wrote(tmp_path):
    m = _Model(tmp_path)
    got = qat.save_torchao(m, "tok", str(tmp_path / "q"))
    assert got == str(tmp_path / "q-torchao") and m.calls[0][1] == "tok"


def test_save_torchao_in_place_for_full_models(tmp_path):
    got = qat.save_torchao(_Model(tmp_path, sibling=False), "tok", str(tmp_path / "q"))
    assert got == str(tmp_path / "q")


def test_save_torchao_needs_a_qat_trained_model(tmp_path):
    with pytest.raises(RuntimeError, match="qat_scheme"):
        qat.save_torchao(types.SimpleNamespace(), "tok", str(tmp_path / "q"))


def test_save_torchao_refuses_a_nonempty_target(tmp_path):
    (tmp_path / "q-torchao").mkdir()
    (tmp_path / "q-torchao" / "f").write_text("x")
    with pytest.raises(FileExistsError):
        qat.save_torchao(_Model(tmp_path), "tok", str(tmp_path / "q"))


def test_export_torchao_cli_needs_a_scheme(tmp_path):
    from praisonai_train.cli.commands.train import app
    r = CliRunner().invoke(app, ["export", "torchao", "--model-dir", str(tmp_path)])
    assert r.exit_code == 1 and "qat-scheme" in r.output


def test_export_torchao_cli_refuses_a_bad_scheme(tmp_path):
    from praisonai_train.cli.commands.train import app
    r = CliRunner().invoke(app, ["export", "torchao", "--model-dir", str(tmp_path),
                                 "--qat-scheme", "int3"])
    assert r.exit_code == 1 and "int3" in r.output


def test_reloaded_adapter_gets_qat_through_unsloths_own_helper(monkeypatch):
    from praisonai_train.train.llm.trainer import TrainModel
    seen = {}

    class FastLlamaModel:
        @staticmethod
        def _prepare_for_qat(model, scheme, lora_mode=None, lora_default="base"):
            seen.update(model=model, scheme=scheme, default=lora_default)
            return "qat-model"

    import sys
    pkg = types.ModuleType("unsloth.models.llama")
    pkg.FastLlamaModel = FastLlamaModel
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth.models", types.ModuleType("unsloth.models"))
    monkeypatch.setitem(sys.modules, "unsloth.models.llama", pkg)
    t = TrainModel.__new__(TrainModel)
    t.model, t._qat_scheme = "adapter-model", "int8-int4"
    t.apply_qat_to_loaded()
    assert t.model == "qat-model" and seen["scheme"] == "int8-int4" and seen["model"] == "adapter-model"
    t.model, t._qat_scheme = "plain", None
    t.apply_qat_to_loaded()
    assert t.model == "plain"


def test_export_torchao_cli_reloads_in_16bit(tmp_path, monkeypatch):
    from praisonai_train.cli.commands.train import app
    from praisonai_train.train.llm import trainer as trainer_mod
    seen = {}

    class Fake:
        model = object()

        def load_model(self):
            return "m", "t"

        def attach_loaded(self, *a):
            pass

        def apply_qat_to_loaded(self):
            seen["qat"] = True

        def _saver(self):
            return "tok"

    def for_export(cfg):
        seen["cfg"] = cfg
        return Fake()

    monkeypatch.setattr(trainer_mod.TrainModel, "for_export", staticmethod(for_export))
    monkeypatch.setattr(qat, "save_torchao", lambda m, t, target: target + "-torchao")
    r = CliRunner().invoke(app, ["export", "torchao", "--model-dir", str(tmp_path),
                                 "--qat-scheme", "int4", "--out", str(tmp_path / "o")])
    assert r.exit_code == 0, r.output
    assert seen["cfg"]["qat_scheme"] == "int4" and seen["cfg"]["load_in_4bit"] is False
    assert seen["qat"] is True
