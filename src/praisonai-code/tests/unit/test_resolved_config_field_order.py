"""Fields added later to ``ResolvedConfig`` go last, so that positional use keeps working."""

from dataclasses import fields

from praisonai_code.cli.configuration.resolver import ResolvedConfig


def test_permissions_enforced_is_the_last_field():
    assert [f.name for f in fields(ResolvedConfig)][-1] == "permissions_enforced"
