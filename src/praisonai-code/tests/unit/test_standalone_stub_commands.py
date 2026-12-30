"""Regression tests for issue #2837.

Fourteen Typer stub command groups (``agents``, ``workflow``, ``registry`` and
peers) re-entered the legacy ``PraisonAI().main()`` by mutating ``sys.argv``.
On a standalone ``pip install praisonai-code`` (no ``praisonai`` wrapper) the
legacy path imports the wrapper-only ``argparse_builder`` and crashed with a
Rich ``ImportError`` traceback before reaching any feature handler.

The migrated commands route through
``praisonai_code._wrapper_bridge.run_wrapper_command`` which fails fast with a
single-line install hint (exit 1) when the wrapper is absent, and re-enters the
legacy CLI only when the wrapper is installed.

These tests verify:
1. ``run_wrapper_command`` exits 1 with a hint (no traceback) when the wrapper
   is unavailable.
2. The migrated Typer commands do not raise a Rich traceback on standalone.
3. No migrated command module still calls ``PraisonAI().main()``.
"""

import pathlib

import pytest


STUB_MODULES = [
    "agents",
    "workflow",
    "registry",
    "memory",
    "skills",
    "hooks",
    "rules",
    "eval",
    "package",
    "templates",
    "todo",
    "research",
    "commit",
    "call",
]


def test_run_wrapper_command_exits_one_without_traceback(monkeypatch):
    """Standalone (no wrapper) → SystemExit(1) with a hint, not an ImportError."""
    import praisonai_code._wrapper_bridge as bridge

    monkeypatch.setattr(bridge, "wrapper_available", lambda: False)

    with pytest.raises(SystemExit) as excinfo:
        bridge.run_wrapper_command(["list"], feature="agents")

    assert excinfo.value.code == 1


@pytest.mark.parametrize(
    "module_name,argv",
    [
        ("agents", ["list"]),
        ("workflow", ["list"]),
        ("registry", ["list"]),
        ("memory", ["show"]),
        ("skills", ["validate", "example"]),
        ("hooks", ["list"]),
        ("eval", ["accuracy", "agent", "--input", "x", "--expected", "y"]),
        ("templates", ["list"]),
        ("templates", ["run", "example"]),
        ("todo", ["list"]),
        # research/commit/call use an invoke_without_command callback, so the
        # migrated stub runs with an empty argv.
        ("research", []),
        ("commit", []),
        ("call", []),
    ],
)
def test_stub_command_no_traceback_standalone(monkeypatch, module_name, argv):
    """Migrated commands fail fast (exit 1) with no Rich traceback standalone."""
    typer_testing = pytest.importorskip("typer.testing")
    import praisonai_code._wrapper_bridge as bridge

    monkeypatch.setattr(bridge, "wrapper_available", lambda: False)

    module = __import__(
        f"praisonai_code.cli.commands.{module_name}", fromlist=["app"]
    )
    runner = typer_testing.CliRunner()
    result = runner.invoke(module.app, argv)

    assert "Traceback" not in result.output
    assert "argparse_builder" not in result.output
    assert result.exit_code == 1


@pytest.mark.parametrize("module_name,argv", [
    ("rules", ["list"]),
    ("package", ["index", "show"]),
])
def test_natively_migrated_commands_work_without_the_wrapper(
    monkeypatch, tmp_path, module_name, argv
):
    """Commands made *native* to praisonai-code must succeed standalone.

    ``rules`` sat in the stub table above, which asserts exit 1, until
    448b7bb912 made it native (#4337) -- and the table was never updated, so
    this had been red ever since. It is the opposite assertion now: the point
    of that change is that the command works with no wrapper installed.

    HOME is redirected because the command reads the user's real rules
    directory otherwise, which made the outcome depend on whose machine ran it.
    """
    typer_testing = pytest.importorskip("typer.testing")
    import praisonai_code._wrapper_bridge as bridge

    monkeypatch.setattr(bridge, "wrapper_available", lambda: False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    module = __import__(
        f"praisonai_code.cli.commands.{module_name}", fromlist=["app"]
    )
    result = typer_testing.CliRunner().invoke(module.app, argv)

    assert "Traceback" not in result.output
    assert result.exit_code == 0, result.output


def test_no_legacy_main_reentry_in_stub_modules():
    """No migrated command module re-enters ``PraisonAI().main()`` (issue #2837)."""
    base = pathlib.Path(__file__).resolve().parents[2] / (
        "praisonai_code/cli/commands"
    )
    # Catch both the two-line form (``praison = PraisonAI(); praison.main()``)
    # and the direct one-liner (``PraisonAI().main()``) so a regression using
    # either style is detected.
    legacy_patterns = ("praison.main()", "PraisonAI().main()")
    offenders = []
    for name in STUB_MODULES:
        # Read as UTF-8 explicitly: on Windows ``read_text()`` defaults to the
        # locale encoding (cp1252), which raises ``UnicodeDecodeError`` on any
        # multi-byte/UTF-8 byte (e.g. 0x81) present in a command module.
        text = (base / f"{name}.py").read_text(encoding="utf-8")
        if any(pattern in text for pattern in legacy_patterns):
            offenders.append(name)
    assert offenders == [], f"legacy re-entry still present in: {offenders}"
