"""Messages of the command handlers must survive Rich rendering."""

import importlib

import pytest

MESSAGES = [
    "Run: pip install praisonai[api]",
    "bad pattern [/abc] in file",
    "unknown agent [red]",
    {"detail": "[/abc]"},
]


@pytest.mark.parametrize("message", MESSAGES, ids=["extra", "closing-tag", "style", "not-text"])
@pytest.mark.parametrize(
    ("module", "handler"),
    [
        ("praisonai.cli.features.endpoints", "EndpointsHandler"),
        ("praisonai.cli.features.recipe", "RecipeHandler"),
        ("praisonai.cli.features.serve", "ServeHandler"),
        ("praisonai.cli.features.background", "BackgroundHandler"),
    ],
)
def test_message_helpers_keep_square_brackets(module, handler, message, monkeypatch, capsys):
    """An error text is data, not Rich markup."""
    monkeypatch.setenv("COLUMNS", "200")
    cls = getattr(importlib.import_module(module), handler)
    instance = object.__new__(cls)
    for name in ("_print_error", "_print_success", "_print_info"):
        if hasattr(instance, name):
            getattr(instance, name)(message)
            assert str(message) in capsys.readouterr().out
