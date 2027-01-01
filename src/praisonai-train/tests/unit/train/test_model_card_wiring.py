"""The model card reaches every saved model folder and every Hub upload:
the LLM and vision trainers write it beside the adapter, and after an
unsloth push (which uploads its own README) ours is uploaded on top."""
import sys
import types

import pytest

from praisonai_train import _hub
from .test_multimodal_moe_support import LLAMA_CFG, _ChatMLTok, _Model, _trainer


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


def test_llm_save_final_writes_the_card(monkeypatch, tmp_path):
    tm, _, _ = _trainer({"dataset": [{"name": "org/rows"}]}, LLAMA_CFG, monkeypatch)
    tm.hf_tokenizer, tm.model = _ChatMLTok(), _Model()
    tm.save_final(str(tmp_path))
    card = (tmp_path / "README.md").read_text()
    assert "base_model: org/model" in card and "tags: [praisonai-train, llm]" in card


def test_push_card_uploads_the_readme_over_unsloths(monkeypatch, tmp_path):
    sent = []

    class HfApi:
        def __init__(self, token=None):
            pass

        def upload_file(self, **kw):
            sent.append(kw)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=HfApi))
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils",
                        types.SimpleNamespace(HfHubHTTPError=type("HfHubHTTPError", (Exception,), {})))
    assert _hub.push_card(str(tmp_path), "me/model") is False  # no card, nothing sent
    (tmp_path / "README.md").write_text("card")
    assert _hub.push_card(str(tmp_path), "me/model") is True
    assert sent == [{"path_or_fileobj": b"card", "path_in_repo": "README.md",
                     "repo_id": "me/model"}]


def test_llm_run_pushes_the_card_after_the_merged_push(monkeypatch, tmp_path):
    from praisonai_train.train.llm import trainer as trainer_mod
    tm, _, _ = _trainer({"huggingface_save": True, "hf_model_name": "me/m",
                         "final_model_dir": str(tmp_path)}, LLAMA_CFG, monkeypatch)
    calls = []
    for name in ("print_system_info", "check_gpu", "check_ram", "prepare_model", "train_model",
                 "save_merged_locally"):
        setattr(tm, name, lambda *a, **k: None)
    tm.model = object()
    tm.save_model_merged = lambda: calls.append("merged")
    monkeypatch.setattr(_hub, "push_card", lambda folder, repo, config=None: calls.append((folder, repo, config)))
    tm.run()
    assert calls == ["merged", (str(tmp_path), "me/m", tm.config)]
    assert calls[1][2] is tm.config
    assert trainer_mod  # imported for the patch target


def test_upload_vision_pushes_the_card_after_the_model(monkeypatch, tmp_path):
    from praisonai_train import upload_vision
    up = upload_vision.UploadVisionModel.__new__(upload_vision.UploadVisionModel)
    up.config = {"hf_model_name": "me/vlm", "final_model_dir": str(tmp_path)}
    calls = []
    up.prepare_model = lambda: None
    up.save_model_merged = lambda: calls.append("merged")
    up.push_model_gguf = lambda: calls.append("gguf")
    monkeypatch.setattr(upload_vision, "push_card", lambda folder, repo, config=None: calls.append((folder, repo, config)))
    up.upload("huggingface")
    assert calls == ["merged", (str(tmp_path), "me/vlm", up.config)]
    assert calls[1][2] is up.config


def test_train_vision_run_pushes_the_card_with_config(monkeypatch, tmp_path):
    from praisonai_train import train_vision
    tv = train_vision.TrainVisionModel.__new__(train_vision.TrainVisionModel)
    tv.config = {
        "train": False,
        "huggingface_save": True,
        "hf_model_name": "me/vlm",
        "final_model_dir": str(tmp_path),
    }
    calls = []
    for name in ("print_system_info", "check_gpu", "check_ram"):
        setattr(tv, name, lambda *a, **k: None)
    tv.save_model_merged = lambda: calls.append("merged")
    monkeypatch.setattr(_hub, "push_card", lambda folder, repo, config=None: calls.append((folder, repo, config)))
    tv.run()
    assert calls == ["merged", (str(tmp_path), "me/vlm", tv.config)]
    assert calls[1][2] is tv.config


def test_llm_card_has_no_question_marks_for_unknown_row_counts(monkeypatch, tmp_path):
    """The text LLM trainer passes an empty report; the card must not say '? training rows'."""
    tm, _, _ = _trainer({"dataset": [{"name": "org/rows"}]}, LLAMA_CFG, monkeypatch)
    tm.hf_tokenizer, tm.model = _ChatMLTok(), _Model()
    tm.save_final(str(tmp_path))
    card = (tmp_path / "README.md").read_text()
    assert "?" not in card.split("## Data")[1].split("##")[0]
    assert "`org/rows`." in card
