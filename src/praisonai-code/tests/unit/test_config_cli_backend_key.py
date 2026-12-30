"""``cli_backend.trusted`` in config.yaml is a known setting."""

from praisonai_code.cli.configuration.resolver import validate_config_data


def test_the_list_of_coding_cli_commands_is_known_in_strict_mode():
    data = {"cli_backend": {"trusted": [{"id": "claude-code", "overrides": {"command": "/opt/claude"}}]}}
    assert validate_config_data(data, source="test-config.yaml", strict=True) == []
