"""`praisonai sandbox backends` prints a next step for unavailable backends."""

from praisonai.cli.features.sandbox_cli import SandboxHandler


def test_unavailable_backends_show_install_hint(monkeypatch, capsys):
    from praisonaiagents.sandbox import SandboxManager
    from praisonaiagents.sandbox._sandbox_bridge import sandbox_install_hint

    monkeypatch.setattr(
        SandboxManager,
        "get_available_types",
        lambda self: {
            "subprocess": {"available": True, "requires": []},
            "docker": {
                "available": False,
                "requires": [sandbox_install_hint("docker")],
            },
            "custom": {"available": False, "requires": []},
        },
    )

    SandboxHandler().status()
    out = capsys.readouterr().out

    assert "  subprocess: Available\n" in out
    assert '  docker: Unavailable (pip install "praisonai-sandbox[docker]")' in out
    assert "  custom: Unavailable\n" in out
