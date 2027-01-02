"""``gateway.trusted_commands`` in config.yaml is a known setting."""

from praisonai_code.cli.configuration.resolver import validate_config_data


def test_the_list_of_gateway_commands_is_known_in_strict_mode():
    data = {"gateway": {"trusted_commands": ["/opt/check"]}}
    assert validate_config_data(data, source="test-config.yaml", strict=True) == []
