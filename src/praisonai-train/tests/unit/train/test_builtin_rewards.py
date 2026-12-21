"""reward_funcs: [builtin:correctness, ...] -- the GSM8K-style rewards, by name.

TRL (trl/trainer/grpo_trainer.py:1542-1543) passes every other dataset column to
a reward function as a keyword list, so the `answer` column arrives as `answer=[...]`.
"""

import pytest

from praisonai_train import rewards
from praisonai_train.rewards import builtin

GOOD = "<reasoning>\n2+2 is 4\n</reasoning>\n<answer>\n4\n</answer>\n"
CHAT = [{"role": "assistant", "content": GOOD}]


def test_correctness_compares_with_the_answer_column():
    assert builtin.correctness(["p", "p"], [GOOD, "<answer>5</answer>"], answer=["4", "4"]) == [2.0, 0.0]


def test_correctness_reads_chat_completions_and_gsm8k_hash_answers():
    assert builtin.correctness(["p"], [CHAT], answer=["so 2+2\n#### 4"]) == [2.0]


def test_int_answer_rewards_a_whole_number():
    out = builtin.int_answer(["p"] * 3, [GOOD, "<answer>four</answer>", "no tags"])
    assert out == [0.5, 0.0, 0.0]


def test_strict_and_soft_format():
    loose = "<reasoning>x</reasoning> <answer>4</answer>"
    assert builtin.strict_format(["p"] * 2, [GOOD, loose]) == [0.5, 0.0]
    assert builtin.soft_format(["p"] * 2, [GOOD, loose]) == [0.5, 0.5]
    assert builtin.soft_format(["p"], ["plain text"]) == [0.0]


def test_xml_count_gives_a_quarter_point_per_tag_up_to_half():
    assert builtin.xml_count(["p"], [GOOD]) == [0.5]
    assert builtin.xml_count(["p"], ["<reasoning>\nx"]) == [0.125]


def test_builtin_prefix_resolves_and_unknown_names_say_what_exists():
    assert rewards.resolve("builtin:correctness") is builtin.correctness
    with pytest.raises(rewards.RewardError) as e:
        rewards.resolve("builtin:nope")
    assert "correctness" in str(e.value) and "xml_count" in str(e.value)


def test_builtin_mixes_with_other_forms():
    def mine(prompts, completions, **kw):
        return [0.0] * len(completions)
    fns = rewards.resolve_all(["builtin:soft_format", "builtin:correctness", mine])
    assert fns[0] is builtin.soft_format and fns[2] is mine


@pytest.mark.parametrize("reply", [
    GOOD + GOOD,
    GOOD.replace("2+2 is 4", "<reasoning>nested</reasoning>"),
    GOOD.replace("\n4\n", "\n<answer>3</answer>\n4\n"),
])
def test_strict_format_rejects_duplicate_or_nested_blocks(reply):
    assert builtin.strict_format(["p"], [reply]) == [0.0]
    assert builtin.soft_format(["p"], [reply]) == [0.5]
