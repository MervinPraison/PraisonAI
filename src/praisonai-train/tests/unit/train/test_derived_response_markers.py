"""Masking markers read off the tokenizer's own template, for any family.

No per-model table: the template is rendered with probe text and the turn
openers are cut out of the render. Templates below are trimmed copies of
real ones (ChatML/Qwen, Llama 3, Llama 2/Mistral, harmony, a thinking
template whose generation prompt differs from its history).
"""

import pytest
from jinja2 import Environment

from praisonai_train.train.llm import model_compat as mc

CHATML = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
QWEN_THINK = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.role == 'assistant' and loop.last %}"
              "<think>\n\n</think>\n\n{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}"
              "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}")
LLAMA3 = ("{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n"
          "{{ m.content }}<|eot_id|>{% endfor %}"
          "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")
LLAMA2 = ("{% for m in messages %}{% if m.role == 'user' %}{{ bos_token }}[INST] {{ m.content }} [/INST]"
          "{% else %}{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}")
HARMONY = ("<|start|>system<|message|>sys<|end|>{% for m in messages %}{% if m.role == 'user' %}"
           "<|start|>user<|message|>{{ m.content }}<|end|>{% else %}<|start|>assistant<|channel|>final"
           "<|message|>{{ m.content }}{% if loop.last %}<|return|>{% else %}<|end|>{% endif %}{% endif %}"
           "{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}")


class _Tok:
    bos_token, eos_token = "<s>", "</s>"

    def __init__(self, template, specials):
        self._t = Environment().from_string(template)
        self.all_special_tokens = specials + ["<s>", "</s>"]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        return self._t.render(messages=messages, add_generation_prompt=add_generation_prompt,
                              bos_token=self.bos_token, eos_token=self.eos_token, **kw)


@pytest.mark.parametrize("template,specials,expected", [
    (CHATML, ["<|im_start|>", "<|im_end|>"], ("<|im_start|>user\n", "<|im_start|>assistant\n")),
    (QWEN_THINK, ["<|im_start|>", "<|im_end|>"], ("<|im_start|>user\n", "<|im_start|>assistant\n")),
    (LLAMA3, ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
     ("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n")),
    (LLAMA2, [], ("[INST] ", "[/INST]")),
    (HARMONY, ["<|start|>", "<|message|>", "<|end|>", "<|return|>", "<|channel|>"],
     ("<|start|>user<|message|>", "<|start|>assistant")),
])
def test_markers_come_from_the_template(template, specials, expected):
    assert mc.derive_response_markers(_Tok(template, specials)) == expected


def test_a_template_that_cannot_render_gives_none():
    class Broken:
        def apply_chat_template(self, *a, **k):
            raise ValueError("no template")
    assert mc.derive_response_markers(Broken()) is None


def test_trainer_prefers_config_then_template_then_table(monkeypatch):
    from praisonai_train.train.llm import trainer as trainer_mod
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "org/some-new-model", "chat_template": "own"}
    tm.hf_tokenizer = _Tok(CHATML, ["<|im_start|>", "<|im_end|>"])
    monkeypatch.setattr(trainer_mod, "has_usable_template", lambda tok: True)
    # A model name no table knows still gets markers from its template.
    assert tm._response_markers_for_run() == ("<|im_start|>user\n", "<|im_start|>assistant\n")
    tm.config["response_markers"] = ["USER:", "BOT:"]
    assert tm._response_markers_for_run() == ("USER:", "BOT:")
    tm.config["response_markers"] = ["only-one"]
    with pytest.raises(ValueError, match="two non-empty strings"):
        tm._response_markers_for_run()
