"""GRPO/RLOO variants as named, validated top-level keys.

TRL 1.x grpo_config.py: loss_type takes grpo|dr_grpo|dapo|bnpo|cispo|sapo|luspo|vespo
(GSPO is importance_sampling_level: sequence, not a loss_type); scale_rewards takes
group|batch|none (True/False accepted). RLOOConfig has no loss_type, delta,
importance_sampling_level or scale_rewards.
"""

import pytest

from praisonai_train.train.llm import rl_options
from praisonai_train.train.llm.trainer import TrainModel


def test_named_keys_become_config_fields_with_types():
    got = rl_options.rl_options({
        "method": "grpo", "loss_type": "dr_grpo", "importance_sampling_level": "sequence",
        "epsilon": "0.2", "epsilon_high": 0.28, "delta": 1.5, "scale_rewards": False,
        "reward_weights": [1, 2], "mask_truncated_completions": True,
        "temperature": 0.9, "top_p": 0.95})
    assert got == {
        "loss_type": "dr_grpo", "importance_sampling_level": "sequence", "epsilon": 0.2,
        "epsilon_high": 0.28, "delta": 1.5, "scale_rewards": "none",
        "reward_weights": [1.0, 2.0], "mask_truncated_completions": True,
        "temperature": 0.9, "top_p": 0.95}


def test_no_keys_means_nothing_is_set():
    assert rl_options.rl_options({"method": "grpo"}) == {}


@pytest.mark.parametrize("key,value,needle", [
    ("loss_type", "gspo", "importance_sampling_level"),
    ("loss_type", "nope", "dapo"),
    ("importance_sampling_level", "word", "sequence"),
    ("scale_rewards", "sometimes", "batch"),
    ("scale_rewards", [], "batch"),
    ("scale_rewards", 1, "batch"),
    ("epsilon", -1, "epsilon"),
    ("epsilon", True, "number"),
    ("epsilon_high", "inf", "finite"),
    ("temperature", float("nan"), "finite"),
    ("top_p", 1.5, "top_p"),
    ("temperature", 0, "temperature"),
    ("mask_truncated_completions", "maybe", "mask_truncated_completions"),
    ("reward_weights", "1,2", "reward_weights"),
])
def test_bad_values_are_refused_with_the_allowed_list(key, value, needle):
    with pytest.raises(ValueError) as e:
        rl_options.rl_options({"method": "grpo", key: value})
    assert key in str(e.value) and needle in str(e.value)


def test_luspo_needs_sequence_level():
    with pytest.raises(ValueError, match="sequence"):
        rl_options.rl_options({"method": "grpo", "loss_type": "luspo"})
    assert rl_options.rl_options({"method": "grpo", "loss_type": "luspo",
                                  "importance_sampling_level": "sequence"})


def test_rloo_refuses_grpo_only_keys_and_takes_shared_ones():
    with pytest.raises(ValueError, match="rloo"):
        rl_options.rl_options({"method": "rloo", "loss_type": "dapo"})
    assert rl_options.rl_options({"method": "rloo", "epsilon": 0.2, "top_p": 0.9}) == {
        "epsilon": 0.2, "top_p": 0.9}


def test_other_methods_refuse_the_keys():
    with pytest.raises(ValueError, match="grpo"):
        rl_options.rl_options({"method": "sft", "epsilon": 0.2})


def test_reward_weights_must_match_reward_count():
    with pytest.raises(ValueError, match="2 reward"):
        rl_options.rl_options({"method": "grpo", "reward_weights": [1.0]}, n_rewards=2)


def test_config_load_refuses_a_bad_value_before_anything_runs():
    t = TrainModel.__new__(TrainModel)
    t.config = {"method": "grpo", "loss_type": "gspo"}
    with pytest.raises(ValueError, match="loss_type"):
        t.validate_config()


def test_keys_are_known_so_no_typo_warning():
    assert set(rl_options.RL_KEYS) <= TrainModel.KNOWN_KEYS
