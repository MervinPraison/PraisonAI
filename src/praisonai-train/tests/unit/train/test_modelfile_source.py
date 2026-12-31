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


def _template_and_parameters(model_name):
    content = _tm(model_name).prepare_modelfile_content()
    head, template, parameters = content.split('"""')
    assert head == "FROM out_model\nTEMPLATE "
    return template, parameters.strip().splitlines()


def test_fallback_qwen_template_and_stops():
    qwen, qwen_parameters = _template_and_parameters("unsloth/Qwen2.5-7B")
    lines = qwen.splitlines()
    assert len(lines) == 47
    assert lines[:3] == [
        "{{- if .Suffix }}<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>",
        "{{- else if .Messages }}",
        "{{- if or .System .Tools }}<|im_start|>system"]
    assert lines[-1] == "{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}"
    assert qwen_parameters == [
        "SYSTEM You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        "PARAMETER num_ctx 32768", "PARAMETER stop <|im_end|>",
        "PARAMETER stop <|im_start|>", "PARAMETER stop <|endoftext|>"]


def test_fallback_llava_uses_llava_template_not_qwen_chatml():
    llava, llava_parameters = _template_and_parameters("llava-hf/llava-1.5-7b-hf")
    assert "USER: {{ .Content }}" in llava
    assert "ASSISTANT: {{ .Content }}" in llava
    assert "USER: {{ .Prompt }}" in llava
    assert "ASSISTANT: {{ .Response }}" in llava
    assert "</s>" in llava
    assert "{{- if .System }}" in llava
    assert "<|im_start|>" not in llava
    assert "<|im_end|>" not in llava
    assert "<|fim_prefix|>" not in llava
    assert "<tool_call>" not in llava
    # Dedented cleanly to column 0.
    assert not any(line.startswith("    ") for line in llava.splitlines())
    assert llava_parameters == [
        "PARAMETER stop </s>", "PARAMETER stop USER:", "PARAMETER stop ASSISTANT:"]


def test_fallback_chatml_llava_variant_gets_chatml():
    tok = types.SimpleNamespace(
        chat_template="{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    )
    content = _tm("llava-hf/llava-onevision-qwen2-7b-ov-hf", tok).prepare_modelfile_content()
    head, template, parameters = content.split('"""')
    assert head == "FROM out_model\nTEMPLATE "
    assert "<|im_start|>user" in template and "<|im_start|>assistant" in template
    assert "USER:" not in template
    assert "SYSTEM You are Qwen" not in parameters
    assert "PARAMETER stop <|im_end|>" in parameters


def test_hybrid_deepseek_qwen_model_keeps_deepseek_template(monkeypatch):
    """A hybrid-named model like DeepSeek-R1-0528-Qwen3-8B must not be forced
    into ChatML by the 'qwen' substring when 'deepseek' already matched."""
    deepseek_tok = types.SimpleNamespace(
        chat_template="{% for m in messages %}<｜User｜>{{ m.content }}<｜Assistant｜>{% endfor %}"
    )
    for tok in (deepseek_tok, None):
        content = _tm("unsloth/DeepSeek-R1-0528-Qwen3-8B", tok).prepare_modelfile_content()
        assert "<|im_start|>" not in content
        assert "<|im_end|>" not in content
        assert "PARAMETER stop <｜end▁of▁sentence｜>" in content

    # Unsloth's own DeepSeek Modelfile is also preserved rather than rejected.
    save = types.ModuleType("unsloth.save")
    save.create_ollama_modelfile = (
        lambda *a: 'FROM out_model\nTEMPLATE """<｜User｜>{{ .Prompt }}<｜Assistant｜>"""\n'
                   'PARAMETER stop "<｜end▁of▁sentence｜>"\n'
    )
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth.save", save)
    content = _tm("unsloth/DeepSeek-R1-0528-Qwen3-8B", deepseek_tok).prepare_modelfile_content()
    assert "<｜User｜>" in content and "<|im_start|>" not in content and "<|im_end|>" not in content

    # Explicit config chat_template="chatml" still overrides the family fallback.
    save.create_ollama_modelfile = lambda *a: None
    tm = _tm("unsloth/DeepSeek-R1-0528-Qwen3-8B", deepseek_tok)
    tm.config["chat_template"] = "chatml"
    overridden = tm.prepare_modelfile_content()
    assert "<|im_start|>assistant" in overridden and "<|im_end|>" in overridden
