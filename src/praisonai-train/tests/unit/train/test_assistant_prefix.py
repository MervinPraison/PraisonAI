"""Generation prompts end where training's answers begin."""
from praisonai_train.train.llm.model_compat import TrainedPromptTokenizer, assistant_prefix


class Qwen3Like:
    """ChatML that writes an empty think block before a finished answer only."""

    eos_token = "<|im_end|>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        out = ""
        for i, m in enumerate(messages):
            last = i == len(messages) - 1
            body = m["content"]
            if m["role"] == "assistant" and last:
                body = "<think>\n\n</think>\n\n" + body
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out if not tokenize else [ord(c) for c in out]

    def __call__(self, text, **kw):
        return {"input_ids": [ord(c) for c in text]}


class ChatML(Qwen3Like):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")


class Broken:
    def apply_chat_template(self, *a, **k):
        raise ValueError("no template")


MSGS = [{"role": "user", "content": "hi"}]


def test_prefix_is_the_text_training_puts_before_every_answer():
    assert assistant_prefix(Qwen3Like(), MSGS) == "<think>\n\n</think>\n\n"


def test_no_prefix_when_renders_agree_or_fail():
    assert assistant_prefix(ChatML(), MSGS) == ""
    assert assistant_prefix(Broken(), MSGS) == ""


def test_wrapped_tokenizer_prompts_after_the_prefix_and_delegates_the_rest():
    tok = TrainedPromptTokenizer(Qwen3Like())
    prompt = tok.apply_chat_template(MSGS, add_generation_prompt=True, tokenize=False)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # a finished chat renders exactly as training saw it
    full = tok.apply_chat_template(MSGS + [{"role": "assistant", "content": "A"}], tokenize=False)
    assert full == Qwen3Like().apply_chat_template(MSGS + [{"role": "assistant", "content": "A"}])
    assert prompt + "A<|im_end|>\n" == full
    assert tok.eos_token == "<|im_end|>" and tok("ab") == {"input_ids": [97, 98]}
    assert getattr(tok, "tokenizer", tok) is tok  # unsloth's _text_tokenizer keeps the wrapper
