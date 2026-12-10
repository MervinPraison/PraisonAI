"""GGUF pushes go through the privacy guard: unsloth's push_to_hub_gguf is
replaced by a local save, a check of the GGUF's string metadata (never the
tokenizer vocab) and a scrubbed Modelfile, then our own upload."""
import os
import struct
import sys
import types

import pytest

from praisonai_train import _hub, _privacy

from .test_multimodal_moe_support import LLAMA_CFG, _trainer


def write_gguf(path, meta):
    """A minimal GGUF v3 header: string / string-array / u32 / f32-array values."""
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b
    body = b""
    for key, value in meta.items():
        if isinstance(value, str):
            body += s(key) + struct.pack("<I", 8) + s(value)
        elif isinstance(value, int):
            body += s(key) + struct.pack("<II", 4, value)
        elif value and isinstance(value[0], str):
            body += s(key) + struct.pack("<IIQ", 9, 8, len(value)) + b"".join(s(v) for v in value)
        elif value and isinstance(value[0], list):  # an array of string arrays
            body += s(key) + struct.pack("<IIQ", 9, 9, len(value)) + b"".join(
                struct.pack("<IQ", 8, len(v)) + b"".join(s(x) for x in v) for v in value)
        else:
            body += s(key) + struct.pack("<IIQ", 9, 6, len(value)) + struct.pack(f"<{len(value)}f", *value)
    with open(path, "wb") as fh:
        fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)) + body + b"\0" * 64)


CLEAN = {"general.architecture": "llama", "general.name": "orpheus-tuned", "llama.block_count": 2,
         "tokenizer.ggml.tokens": ["alice", "dgxspark", "hello"], "tokenizer.ggml.scores": [0.5, 0.25]}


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


@pytest.fixture
def hub(monkeypatch):
    sent = {}

    class HfApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, *a, **k):
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, **kw):
            sent[path_in_repo] = path_or_fileobj

    utils = types.SimpleNamespace(HfHubHTTPError=type("HfHubHTTPError", (Exception,), {}))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=HfApi))
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return sent


def test_gguf_metadata_is_read_without_the_vocab(tmp_path):
    write_gguf(tmp_path / "m.gguf", CLEAN)
    meta = dict(_privacy.gguf_metadata(str(tmp_path / "m.gguf")))
    assert meta == {"general.architecture": "llama", "general.name": "orpheus-tuned"}
    _privacy.check_gguf(str(tmp_path / "m.gguf"), {})  # vocab words never refuse


def test_a_path_in_gguf_metadata_refuses(tmp_path):
    write_gguf(tmp_path / "m.gguf", {**CLEAN, "general.source.url": "/Users/alice/models/base"})
    with pytest.raises(_privacy.PersonalInfoError, match=r"m\.gguf general\.source\.url \(path\)"):
        _privacy.check_gguf(str(tmp_path / "m.gguf"), {})


class _GgufModel:
    def __init__(self, meta):
        self.meta, self.saved = meta, []

    def save_pretrained_gguf(self, target, saver, **kw):
        self.saved.append(kw)
        out = f"{target}_gguf"
        os.makedirs(out)
        write_gguf(os.path.join(out, "m.Q4_K_M.gguf"), self.meta)
        write_gguf(os.path.join(out, "m.BF16-intermediate.gguf"), self.meta)
        with open(os.path.join(out, "Modelfile"), "w") as fh:
            fh.write(f"FROM {out}/m.Q4_K_M.gguf\n")


def test_push_gguf_uploads_checked_files_and_cleans_up(tmp_path, hub):
    model = _GgufModel(CLEAN)
    _hub.push_gguf(model, None, "me/m", {"output_dir": str(tmp_path)}, quantization_method="q4_k_m")
    assert set(hub) == {"m.Q4_K_M.gguf", "Modelfile"} and b"alice" not in hub["Modelfile"]
    assert model.saved == [{"quantization_method": "q4_k_m"}]
    assert [p for p in os.listdir(tmp_path) if p.startswith("tmp")] == []


def test_push_gguf_refuses_leaky_metadata_and_uploads_nothing(tmp_path, hub):
    with pytest.raises(_privacy.PersonalInfoError):
        _hub.push_gguf(_GgufModel({**CLEAN, "general.name": "built on dgxspark"}), None, "me/m",
                       {"output_dir": str(tmp_path)})
    assert hub == {}


def test_llm_gguf_pushes_go_through_the_guard(monkeypatch, tmp_path, hub):
    tm, _, _ = _trainer({"hf_model_name": "me/m", "output_dir": str(tmp_path)}, LLAMA_CFG, monkeypatch)
    tm.model, tm.hf_tokenizer = object(), object()  # no push_to_hub_gguf to call
    tm._gguf_preflight = lambda repo: "merged"
    calls = []
    monkeypatch.setattr(_hub, "push_gguf", lambda *a, **k: calls.append(a[2]))
    tm.push_model_gguf()
    assert calls == ["me/m"]
    write_gguf(tmp_path / "x.gguf", {**CLEAN, "general.source.url": "/home/alice/m"})
    with pytest.raises(_privacy.PersonalInfoError):  # the direct route's own upload too
        tm._upload_gguf("me/m", str(tmp_path / "x.gguf"))
    assert hub == {}


@pytest.mark.parametrize("module", ["praisonai_train.train_vision", "praisonai_train.upload_vision"])
def test_vision_gguf_pushes_go_through_the_guard(monkeypatch, module):
    import importlib
    mod = importlib.import_module(module)
    cls = mod.TrainVisionModel if module.endswith("train_vision") else mod.UploadVisionModel
    inst = cls.__new__(cls)
    inst.config, inst.model, inst.hf_tokenizer = {"hf_model_name": "me/vlm"}, object(), "tok"
    calls = []
    monkeypatch.setattr(mod, "push_gguf", lambda *a, **k: calls.append((a[1:3], k)))
    inst.push_model_gguf()
    assert calls == [(("tok", "me/vlm"), {"quantization_method": "q4_k_m"})]


def test_nested_arrays_are_walked_not_skipped(tmp_path):
    write_gguf(tmp_path / "m.gguf", {"general.tags": [["ok", "/home/alice/data"]],
                                     "general.name": "built on dgxspark"})
    meta = _privacy.gguf_metadata(str(tmp_path / "m.gguf"))
    assert ("general.tags", "/home/alice/data") in meta and ("general.name", "built on dgxspark") in meta
    with pytest.raises(_privacy.PersonalInfoError, match="general.tags"):
        _privacy.check_gguf(str(tmp_path / "m.gguf"), {})


@pytest.mark.parametrize("body", [b"not a gguf at all", b"GGUF\x03\0\0\0",  # bad header, truncated
                                  b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"k"
                                  + struct.pack("<I", 77)])  # unknown value type
def test_unreadable_metadata_refuses_unless_allowed(tmp_path, body, caplog):
    (tmp_path / "m.gguf").write_bytes(body)
    with pytest.raises(_privacy.PersonalInfoError, match=r"m\.gguf.*could not read GGUF metadata"):
        _privacy.check_gguf(str(tmp_path / "m.gguf"), {})
    _privacy.check_gguf(str(tmp_path / "m.gguf"), {"allow_personal_info": True})
