"""``BotConfig(unknown_user_policy="deny")`` written in Python counts like one in a file."""

import copy
import json
import pickle
from dataclasses import replace

import pytest
import test_channel_access_settings as routes
import yaml
from praisonaiagents.bots import BotConfig
from test_channel_access_settings import _isolated_home  # noqa: F401 - autouse fixture

WRITTEN = BotConfig(unknown_user_policy="deny")


def _assigned():
    config = BotConfig()
    config.unknown_user_policy = "deny"
    return config


def _bot(platform, config):
    from praisonai_bot.bots import SignalBot, WhatsAppBot
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    if platform == "relay":
        return RelayAdapter(routes.MagicMock(), "telegram", config=config)
    return {"whatsapp": WhatsAppBot, "signal": SignalBot}[platform](token="t", config=config)


@pytest.mark.parametrize("config, answered", [
    (BotConfig(), True),
    (replace(BotConfig(), timeout=5), True),
    (copy.deepcopy(BotConfig()), True),
    (pickle.loads(pickle.dumps(BotConfig())), True),
    (BotConfig(unknown_user_policy="allow"), True),
    (WRITTEN, False),
    (replace(WRITTEN, timeout=5), False),
    (copy.deepcopy(WRITTEN), False),
    (_assigned(), False),
])
@pytest.mark.parametrize("platform", ["whatsapp", "signal", "relay"])
def test_a_written_deny_keeps_unknown_users_out(platform, config, answered):
    assert routes._reaches_agent(_bot(platform, config), "15550009") is answered


def test_the_default_is_still_plain_text():
    config = BotConfig()
    assert config.unknown_user_policy == "deny" and config == BotConfig(unknown_user_policy="deny")
    policy = config.to_dict()["unknown_user_policy"]
    assert type(policy) is str
    assert json.dumps(policy) == '"deny"' and yaml.safe_dump({"p": policy}) == "p: deny\n"
    assert "unknown_user_policy='deny'" in repr(config)
