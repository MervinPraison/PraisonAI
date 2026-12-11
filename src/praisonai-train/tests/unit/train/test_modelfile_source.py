"""P1-6: the Ollama Modelfile comes from unsloth's own templates first."""

import sys
import types

from praisonai_train.train.llm.trainer import TrainModel


def _tm(model_name, tok=None):
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"hf_model_name": "out_model", "model_name": model_name}
    tm.hf_tokenizer = tok
    return tm


def test_unsloth_modelfile_is_used_when_available(monkeypatch):
    seen = {}

    def create_ollama_modelfile(tokenizer, base_model_name, model_location):
        seen.update(tok=tokenizer, base=base_model_name, loc=model_location)
        return 'FROM out_model\nTEMPLATE """<|im_start|>X"""\nPARAMETER stop "<|im_end|>"'

    save = types.ModuleType("unsloth.save")
    save.create_ollama_modelfile = create_ollama_modelfile
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth.save", save)
    tok = object()
    content = _tm("unsloth/Qwen3.5-4B", tok).prepare_modelfile_content()
    assert content.startswith("FROM out_model") and 'TEMPLATE """<|im_start|>X"""' in content
    assert seen == {"tok": tok, "base": "unsloth/Qwen3.5-4B", "loc": "out_model"}


def test_fallback_when_unsloth_has_no_template(monkeypatch):
    save = types.ModuleType("unsloth.save")
    save.create_ollama_modelfile = lambda *a: None
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth.save", save)
    content = _tm("google/gemma-4-E4B-it", object()).prepare_modelfile_content()
    assert "<|turn>model" in content and "<start_of_turn>" not in content


def test_fallback_llava_stop_tokens_spelled_right():
    content = _tm("llava-hf/llava-1.5-7b-hf").prepare_modelfile_content()
    assert "ASSSISTANT" not in content and "PARAMETER stop ASSISTANT:" in content
