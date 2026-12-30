"""Legacy CLI dependency errors provide copyable install instructions."""

import importlib.util
import shlex

import pytest


def test_missing_call_module_install_hint_is_valid_shell_syntax(monkeypatch):
    from praisonai_code.cli.legacy.praison_ai import _get_call_module

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        'find_spec',
        lambda name, *args: None if name == 'praisonai.api.call' else find_spec(name, *args),
    )
    with pytest.raises(ImportError) as failure:
        _get_call_module()
    _, _, command = str(failure.value).partition('Install with: ')
    assert shlex.split(command) == ['pip', 'install', 'praisonai[call]']
