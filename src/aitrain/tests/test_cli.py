"""The short command delegates to the installed Train CLI."""

import sys
from unittest.mock import Mock

import pytest
from praisonai_train.cli import app as train_cli

from aitrain.__main__ import main


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], ["--help"]),
        (["--help"], ["--help"]),
        (
            ["llm", "-c", "config.yaml", "--dry-run"],
            ["llm", "-c", "config.yaml", "--dry-run"],
        ),
    ],
)
def test_main_delegates_to_train(monkeypatch, args, expected):
    app = Mock()
    monkeypatch.setattr(train_cli, "app", app)
    monkeypatch.setattr(sys, "argv", ["aitrain", *args])

    main()

    app.assert_called_once_with(args=expected, prog_name="aitrain")
