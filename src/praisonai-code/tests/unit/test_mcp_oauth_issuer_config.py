"""``oauth.issuer`` of a remote MCP server survives the config file round trip."""

from praisonai_code.cli.configuration.schema import ConfigSchema


def _oauth(oauth):
    data = {"mcp": {"servers": {"gh": {"url": "https://mcp.example/mcp", "oauth": oauth}}}}
    schema = ConfigSchema.from_dict(data)
    return schema.mcp.servers["gh"].oauth, schema.to_dict()["mcp"]["servers"]["gh"]["oauth"]


def test_issuer_is_read_and_written():
    parsed, written = _oauth({"client_id": "a", "client_secret": "b", "issuer": "https://auth.example"})
    assert parsed.issuer == written["issuer"] == "https://auth.example"


def test_a_config_without_issuer_is_written_as_before():
    parsed, written = _oauth({"client_id": "a"})
    assert parsed.issuer is None
    assert written == {"client_id": "a", "client_secret": None, "scopes": []}
