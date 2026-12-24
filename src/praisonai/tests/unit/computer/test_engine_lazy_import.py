"""The ``praisonai.computer.engine`` package must not import its whole stack eagerly."""

from __future__ import annotations

import json
import subprocess
import sys

_HEAVY = (
    "praisonai.computer.engine.latency",
    "praisonai.computer.engine.motor",
    "praisonai.computer.engine.router",
    "praisonai.computer.engine.decider",
    "praisonai.computer.engine.stream_guard",
)


def _loaded_after(code: str) -> list:
    script = (
        "import json, sys\n"
        f"{code}\n"
        f"print(json.dumps([m for m in {list(_HEAVY)!r} if m in sys.modules]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_local_profiles_import_does_not_load_engine_stack() -> None:
    assert _loaded_after(
        "from praisonai.computer.engine.local_profiles import detect_hardware_profile"
    ) == []


def test_cli_command_module_import_does_not_load_engine_stack() -> None:
    assert _loaded_after("import praisonai.cli.commands.computer") == []


def test_public_names_still_resolve() -> None:
    import praisonai.computer.engine as engine
    from praisonai.computer.engine.latency import ExecutionMode
    from praisonai.computer.engine.router import HybridExecutionRouter

    assert engine.ExecutionMode is ExecutionMode
    assert engine.HybridExecutionRouter is HybridExecutionRouter
    for name in engine.__all__:
        assert getattr(engine, name) is not None
        assert name in dir(engine)


def test_unknown_attribute_raises() -> None:
    import praisonai.computer.engine as engine

    try:
        engine.does_not_exist  # noqa: B018
    except AttributeError:
        return
    raise AssertionError("expected AttributeError")


def test_cli_command_module_still_exports_engine_names() -> None:
    from praisonai.cli.commands.computer import ExecutionMode, detect_hardware_profile
    from praisonai.computer.engine import latency, local_profiles

    assert ExecutionMode is latency.ExecutionMode
    assert detect_hardware_profile is local_profiles.detect_hardware_profile
