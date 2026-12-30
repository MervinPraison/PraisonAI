"""Unquoted numeric ids in a gateway.yaml channel block.

Telegram, Discord and WhatsApp ids are numbers, so YAML reads
``allowed_users: [123456789]`` or ``home_channel: -1001234567890`` as ints.
The runtime already turns them into strings, so the schema must accept them.
"""

import pytest
import yaml

from praisonai_bot.bots._config_schema import validate_gateway_config

GATEWAY_YAML = """
channels:
  telegram:
    token: x
    allowed_users: [123456789, "987654321"]
    allowlist: 555
    blocklist: [666]
    home_channel: -1001234567890
    approval_channel: 1122334455667788
    aliases:
      ops: -1009876543210
  whatsapp:
    token: x
    phone_number_id: 109876543210987
"""


def test_channel_schema_accepts_numeric_ids():
    config = validate_gateway_config(yaml.safe_load(GATEWAY_YAML), apply_env_substitution=False)

    telegram = config.channels["telegram"]
    assert telegram.allowed_users == ["123456789", "987654321"]
    assert telegram.allowlist == ["555"]
    assert telegram.blocklist == ["666"]
    assert telegram.home_channel == "-1001234567890"
    assert telegram.approval_channel == "1122334455667788"
    assert telegram.aliases == {"ops": "-1009876543210"}
    assert config.channels["whatsapp"].phone_number_id == "109876543210987"


@pytest.mark.parametrize(
    "setting",
    ["allowed_users: [true]", "home_channel: true", "aliases: {ops: true}"],
)
def test_boolean_ids_are_still_rejected(setting):
    raw = yaml.safe_load(f"channels:\n  telegram:\n    token: x\n    {setting}\n")
    with pytest.raises(ValueError):
        validate_gateway_config(raw, apply_env_substitution=False)
