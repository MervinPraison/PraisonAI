"""`--remote-host` with num_gpus: N must expect N GPUs, not the default 1."""
import pytest

from praisonai_train.remote import settings


def _gpus(config, overrides=None):
    return settings.resolve({"remote": {"host": "box"}, **config}, overrides or {})["gpus"]


def test_no_num_gpus_keeps_one():
    assert _gpus({}) == 1


def test_expected_gpus_follow_num_gpus():
    assert _gpus({"num_gpus": 8}) == 8
    assert _gpus({"num_gpus": "4"}) == 4


def test_fsdp2_with_num_gpus_uses_its_world_size():
    assert _gpus({"fsdp2": True, "num_gpus": 2}) == 2


def test_explicit_flag_wins():
    assert _gpus({"num_gpus": 8}, {"gpus": 2}) == 2


def test_remote_block_gpus_wins_over_num_gpus():
    assert settings.resolve(
        {"remote": {"host": "box", "gpus": 3}, "num_gpus": 8}, {})["gpus"] == 3


@pytest.mark.parametrize("bad", ["all", 0, -1, True, None, 2.5])
def test_unusable_num_gpus_falls_back_to_one(bad):
    assert _gpus({"num_gpus": bad}) == 1
