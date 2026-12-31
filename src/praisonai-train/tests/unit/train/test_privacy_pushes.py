"""unsloth's merged pushes and the model-card push go through the privacy
guard: the merged weights are saved here, the folder is checked and its
configs scrubbed, then we upload it. A leak refuses the push."""
import json
import os
import sys
import types

import pytest

from praisonai_train import _hub, _privacy

from .test_multimodal_moe_support import LLAMA_CFG, _trainer


@pytest.fixture(autouse=True)
def _machine(tmp_path, monkeypatch):
    home = tmp_path / "alice"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "config").write_text("Host dgxspark\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.setenv("PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO", "")
    monkeypatch.setattr(_privacy.socket, "gethostname", lambda: "alice-mbp")
    monkeypatch.setattr(_privacy.getpass, "getuser", lambda: "alice")
    return home


@pytest.fixture
def hub(monkeypatch):
    sent = {}

    class HfApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, *a, **k):
            pass

        def upload_folder(self, repo_id, folder_path, ignore_patterns=None, commit_message=None):
            for name in os.listdir(folder_path):
                if name not in (ignore_patterns or []):
                    with open(os.path.join(folder_path, name), "rb") as fh:
                        sent[name] = fh.read()

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=None):
            sent[path_in_repo] = path_or_fileobj

    utils = types.SimpleNamespace(HfHubHTTPError=type("HfHubHTTPError", (Exception,), {}))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=HfApi))
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return sent


class _Merged:
    """Stands in for unsloth's model: save_pretrained_merged writes a folder."""

    def __init__(self, extra=None):
        self.extra, self.saved = extra or {}, []

    def save_pretrained_merged(self, target, saver, **kw):
        self.saved.append((target, kw))
        with open(os.path.join(target, "config.json"), "w") as fh:
            json.dump({"_name_or_path": os.path.expanduser("~/models/base")}, fh)
        with open(os.path.join(target, "model.safetensors"), "wb") as fh:
            fh.write(b"weights")
        for name, text in self.extra.items():
            with open(os.path.join(target, name), "w") as fh:
                fh.write(text)


def test_push_merged_scrubs_configs_and_cleans_up(tmp_path, hub):
    model = _Merged()
    _hub.push_merged(model, None, "me/m", {"output_dir": str(tmp_path)}, save_method="merged_16bit")
    assert hub["model.safetensors"] == b"weights" and b"alice" not in hub["config.json"]
    target, kw = model.saved[0]
    assert kw == {"save_method": "merged_16bit"} and not os.path.exists(target)


def test_push_merged_refuses_a_leak_and_uploads_nothing(tmp_path, hub):
    with pytest.raises(_privacy.PersonalInfoError, match=r"notes\.txt:1 \(host\)"):
        _hub.push_merged(_Merged({"notes.txt": "built on dgxspark"}), None, "me/m",
                         {"output_dir": str(tmp_path)})
    assert hub == {}


def test_push_card_sends_the_scrubbed_card(tmp_path, hub):
    (tmp_path / "README.md").write_text("trained on alice-mbp by alice")
    assert _hub.push_card(str(tmp_path), "me/m") is True
    assert b"alice" not in hub["README.md"]


def test_llm_merged_push_goes_through_the_guard(monkeypatch, tmp_path):
    tm, _, _ = _trainer({"hf_model_name": "me/m", "save_method": "merged_4bit",
                         "output_dir": str(tmp_path)}, LLAMA_CFG, monkeypatch)
    tm.model, tm.hf_tokenizer = object(), object()  # no push_to_hub_merged to call
    calls = []
    monkeypatch.setattr(_hub, "push_merged", lambda *a, **k: calls.append((a[2], k)))
    tm.save_model_merged()
    assert calls == [("me/m", {"save_method": "merged_4bit"})]


@pytest.mark.parametrize("module", ["praisonai_train.train_vision", "praisonai_train.upload_vision"])
def test_vision_merged_pushes_go_through_the_guard(monkeypatch, module):
    import importlib
    mod = importlib.import_module(module)
    cls = mod.TrainVisionModel if module.endswith("train_vision") else mod.UploadVisionModel
    inst = cls.__new__(cls)
    inst.config, inst.model, inst.hf_tokenizer = {"hf_model_name": "me/vlm"}, object(), "tok"
    calls = []
    monkeypatch.setattr(mod, "push_merged", lambda *a, **k: calls.append((a[1:3], k)))
    inst.save_model_merged()
    assert calls == [(("tok", "me/vlm"), {"save_method": "merged_16bit"})]


def test_llm_cli_takes_allow_personal_info(tmp_path):
    from .test_llm_cli_flags import _dry
    assert _dry(["data.jsonl", "--allow-personal-info"])["allow_personal_info"] is True
    assert "allow_personal_info" not in _dry(["data.jsonl"])


class _Compressed(_Merged):
    """unsloth's compressed save_method: the 16-bit merge at target, the quantized
    copy in a sibling ``<target>-<suffix>`` (save.py: sibling = f"{save_directory}-{suffix}")."""

    def save_pretrained_merged(self, target, saver, **kw):
        super().save_pretrained_merged(target, saver, **kw)
        sibling = f"{target}-mxfp4"
        os.makedirs(sibling)
        with open(os.path.join(sibling, "model.safetensors"), "wb") as fh:
            fh.write(b"mxfp4 weights")
        with open(os.path.join(sibling, "config.json"), "w") as fh:
            json.dump({"_name_or_path": os.path.expanduser("~/models/base")}, fh)


def test_push_merged_uploads_the_compressed_copy_and_removes_it(tmp_path, hub):
    model, before = _Compressed(), set(os.listdir(tmp_path))
    _hub.push_merged(model, None, "me/m", {"output_dir": str(tmp_path)}, save_method="mxfp4")
    assert hub["model.safetensors"] == b"mxfp4 weights"  # what save_method asked for
    assert b"/models/base" not in hub["config.json"]     # still through the guard
    assert set(os.listdir(tmp_path)) == before           # no sibling left in output_dir


@pytest.mark.parametrize("failure", ["save", "multiple"])
def test_push_merged_cleans_partial_exports_without_uploading(tmp_path, hub, monkeypatch, failure):
    model = _Compressed()
    save = model.save_pretrained_merged
    before = set(tmp_path.iterdir())

    def partial_save(target, saver, **kwargs):
        save(target, saver, **kwargs)
        if failure == "save":
            raise RuntimeError("quantization failed")
        os.mkdir(f"{target}-fp8")

    monkeypatch.setattr(model, "save_pretrained_merged", partial_save)
    match = "quantization failed" if failure == "save" else "multiple merged export candidates"
    with pytest.raises(RuntimeError, match=match):
        _hub.push_merged(model, None, "me/m", {"output_dir": str(tmp_path)}, save_method="mxfp4")
    assert hub == {}
    assert set(tmp_path.iterdir()) == before
