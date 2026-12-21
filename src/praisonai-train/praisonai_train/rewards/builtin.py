"""Built-in GRPO reward functions, named as ``builtin:<name>`` in ``reward_funcs``.

They score the common recipe: the model writes ``<reasoning>...</reasoning>`` then
``<answer>...</answer>``, and the dataset has an ``answer`` column. TRL hands each
function the prompts, the completions and every other dataset column as a keyword
list (trl/trainer/grpo_trainer.py:1542-1543), so ``answer`` arrives as ``answer=[...]``.
"""

import re

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_STRICT = re.compile(r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n?$", re.DOTALL)
_FORMAT_TAGS = re.compile(r"</?(?:reasoning|answer)>")
_SOFT = re.compile(r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>", re.DOTALL)


def _text(completion):
    """A completion is a string, or a list of chat turns whose last one is the reply."""
    if isinstance(completion, list):
        completion = completion[-1].get("content", "") if completion else ""
    return completion or ""


def _extracted(completion):
    found = _ANSWER.findall(_text(completion))
    return found[-1].strip() if found else None


def correctness(prompts, completions, answer=None, **kwargs):
    """2.0 when the <answer> equals the `answer` column ("#### 42" style keeps the 42)."""
    answers = answer or [None] * len(completions)
    return [2.0 if (got := _extracted(c)) is not None and truth is not None
            and got == str(truth).split("####")[-1].strip() else 0.0
            for c, truth in zip(completions, answers)]


def int_answer(prompts, completions, **kwargs):
    """0.5 when the <answer> is a whole number."""
    return [0.5 if (got := _extracted(c)) is not None and got.lstrip("-").isdigit() else 0.0
            for c in completions]


def strict_format(prompts, completions, **kwargs):
    """0.5 for exactly <reasoning>, <answer>, each tag on its own line."""
    scores = []
    for completion in completions:
        text = _text(completion)
        # The block regex can absorb additional tags inside its text matches.
        valid = _STRICT.match(text) and len(_FORMAT_TAGS.findall(text)) == 4
        scores.append(0.5 if valid else 0.0)
    return scores


def soft_format(prompts, completions, **kwargs):
    """0.5 for a <reasoning> block followed by an <answer> block, any spacing."""
    return [0.5 if _SOFT.search(_text(c)) else 0.0 for c in completions]


def xml_count(prompts, completions, **kwargs):
    """0.125 for each of the four tag lines that appears exactly once."""
    marks = ("<reasoning>\n", "\n</reasoning>\n", "\n<answer>\n", "\n</answer>")
    return [sum(0.125 for m in marks if _text(c).count(m) == 1) for c in completions]


BUILTIN = {f.__name__: f for f in (correctness, int_answer, strict_format, soft_format, xml_count)}
