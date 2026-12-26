"""`praisonai sandbox backends` prints a next step for unavailable backends."""

import pytest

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


def test_available_ssh_shows_what_it_needs(monkeypatch, capsys):
    pytest.importorskip("praisonai_sandbox")
    from praisonaiagents.sandbox import _sandbox_bridge

    # No cloud SDK is imported and no docker process is started here.
    registry = _sandbox_bridge.get_sandbox_registry().default()
    monkeypatch.setattr(registry, "list_names", lambda: ["ssh"])
    monkeypatch.setattr(
        _sandbox_bridge, "_package_installed", lambda name: name == "asyncssh"
    )

    SandboxHandler().status()

    assert (
        "  ssh: Available (needs host: pass SSHSandbox(host=...) in Python)\n"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize("command", [lambda h: h.run(code="1", sandbox_type="nope"),
                                     lambda h: h.shell(sandbox_type="nope")])
def test_unknown_backend_exits_with_install_hint(command, capsys):
    pytest.importorskip("praisonai_sandbox")

    with pytest.raises(SystemExit) as exit_info:
        command(SandboxHandler())

    assert exit_info.value.code == 2
    out = capsys.readouterr().out
    assert "Error: sandbox 'nope' is unavailable" in out
    assert "--sandbox-type subprocess" in out
