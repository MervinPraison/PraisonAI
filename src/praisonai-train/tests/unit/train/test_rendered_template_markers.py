"""Masking markers checked against what unsloth's templates really render.

The strings below are unsloth 2026.12.4 CHAT_TEMPLATES[name] rendered with
messages [user "Q1", assistant "A1"] (jinja2, add_generation_prompt=False).
A marker that is not in the rendered text masks every label (crash) or the
wrong span (silent).
"""

import pytest

from praisonai_train.train.llm import trainer as trainer_mod

RENDERED = {
    "phi-4": "<|im_start|>user<|im_sep|>Q1<|im_end|><|im_start|>assistant<|im_sep|>A1<|im_end|>",
    "gpt-oss": ("<|start|>system<|message|>You are ChatGPT.<|end|><|start|>user<|message|>Q1<|end|>"
                "<|start|>assistant<|channel|>final<|message|>A1<|return|>"),
    "gemma-4": "<|turn>user\nQ1<turn|>\n<|turn>model\nA1<turn|>\n",
    "gemma-4-thinking": "<|turn>user\nQ1<turn|>\n<|turn>model\nA1<turn|>\n",
    "lfm-2": "<BOS><|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n",
    "llama-3.2": ("<BOS><|start_header_id|>user<|end_header_id|>\n\nQ1<|eot_id|>"
                  "<|start_header_id|>assistant<|end_header_id|>\n\nA1<|eot_id|>"),
    "qwen-2.5-coder": "<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n",
}


@pytest.mark.parametrize("name", sorted(RENDERED))
def test_markers_frame_the_answer_in_the_rendered_template(name):
    markers = trainer_mod.resolve_response_markers(name)
    assert markers, f"{name} has no markers"
    instruction, response = markers
    text = RENDERED[name]
    i, r = text.find(instruction), text.find(response)
    assert i != -1, f"{name}: instruction marker {instruction!r} not rendered"
    assert r > i, f"{name}: response marker {response!r} not after the user turn"
    # Exactly the answer (and its end token) follows the response marker.
    assert text[r + len(response):].startswith("A1")
