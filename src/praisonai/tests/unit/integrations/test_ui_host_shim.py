"""Tests for the ``praisonai.ui_host`` rename and ``praisonai.integration`` shim.

``praisonai.integration`` (singular) was renamed to ``praisonai.ui_host``. It is
unrelated to ``praisonai.integrations`` (plural). The old package must keep
resolving to the exact same module objects so module-level state and mock.patch
targets do not fork between the two paths.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[5]


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    paths = [
        str(REPO_ROOT / "src" / "praisonai"),
        str(REPO_ROOT / "src" / "praisonai-agents"),
        str(REPO_ROOT / "src" / "praisonai-bot"),
        str(REPO_ROOT / "src" / "praisonai-code"),
    ]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _run_python(code: str, tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_canonical_import_is_warning_free_and_lazy(tmp_path):
    _run_python(
        """
import sys
import warnings

warnings.simplefilter("error", DeprecationWarning)

import praisonai.ui_host as ui_host

assert "praisonai.integration" not in sys.modules
assert "praisonai.ui_host.host_app" in sys.modules
assert "praisonai.ui_host.gateway_host" not in sys.modules
assert "praisonai_bot.integration.gateway_host" not in sys.modules

for symbol in (
    "build_host_app",
    "configure_host",
    "create_host_app",
    "is_legacy_host",
    "setup_bridges",
):
    assert hasattr(ui_host, symbol)

from praisonai import build_host_app, configure_host

assert build_host_app is ui_host.build_host_app
assert configure_host is ui_host.configure_host

assert callable(ui_host.run_integrated_gateway)
assert "praisonai.ui_host.gateway_host" in sys.modules

from praisonai import run_integrated_gateway

assert callable(run_integrated_gateway)
""",
        tmp_path,
    )


def test_deprecated_shim_warns_aliases_and_stays_lazy(tmp_path):
    _run_python(
        """
import importlib
import sys
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    shim = importlib.import_module("praisonai.integration")

rename_warnings = [
    w
    for w in caught
    if issubclass(w.category, DeprecationWarning)
    and "praisonai.ui_host" in str(w.message)
]
assert rename_warnings, [str(w.message) for w in caught]
message = str(rename_warnings[0].message)
assert "praisonai.integrations" in message
assert "unrelated" in message

ui_host = importlib.import_module("praisonai.ui_host")
assert shim is ui_host
assert sys.modules["praisonai.integration"] is ui_host
assert shim.build_host_app is ui_host.build_host_app
assert "praisonai.ui_host.gateway_host" not in sys.modules
assert "praisonai_bot.integration.gateway_host" not in sys.modules

resolved = shim.run_integrated_gateway
assert resolved is ui_host.run_integrated_gateway
assert "praisonai.ui_host.gateway_host" in sys.modules
""",
        tmp_path,
    )


def test_deprecated_shim_still_installs_under_warning_error(tmp_path):
    """The rename notice must not defeat the alias when warnings are errors.

    Under ``-W error::DeprecationWarning`` a raising warn() would abort the
    import before the alias is installed, and an older ``praisonai-bot``
    bridge import catches that and skips scheduler / approval setup.
    """
    _run_python(
        """
import importlib
import warnings

warnings.simplefilter("error", DeprecationWarning)

shim = importlib.import_module("praisonai.integration")
ui_host = importlib.import_module("praisonai.ui_host")
assert shim is ui_host
assert shim.build_host_app is ui_host.build_host_app
""",
        tmp_path,
    )


def test_old_submodule_imports_share_canonical_module_objects(tmp_path):
    _run_python(
        """
import importlib
import sys
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    old_host_app = importlib.import_module("praisonai.integration.host_app")

assert any(
    issubclass(w.category, DeprecationWarning) and "praisonai.ui_host" in str(w.message)
    for w in caught
)
assert "praisonai.ui_host.gateway_host" not in sys.modules
assert "praisonai_bot.integration.gateway_host" not in sys.modules

old_schedules = importlib.import_module(
    "praisonai.integration.bridges.schedules_runner"
)
old_hooks = importlib.import_module("praisonai.integration.bridges.hooks_query")
old_context = importlib.import_module("praisonai.integration.context_files")
old_pages = importlib.import_module("praisonai.integration.pages")

new_host_app = importlib.import_module("praisonai.ui_host.host_app")
new_schedules = importlib.import_module(
    "praisonai.ui_host.bridges.schedules_runner"
)
new_hooks = importlib.import_module("praisonai.ui_host.bridges.hooks_query")
new_context = importlib.import_module("praisonai.ui_host.context_files")
new_pages = importlib.import_module("praisonai.ui_host.pages")

assert old_host_app is new_host_app
assert old_schedules is new_schedules
assert old_hooks is new_hooks
assert old_context is new_context
assert old_pages is new_pages

assert old_host_app is importlib.import_module(
    "praisonai_bot.integration.host_app"
)
assert old_context is importlib.import_module(
    "praisonai_bot.integration.context_files"
)

from praisonai.integration import build_host_app, host_app

assert host_app is new_host_app
assert build_host_app is new_host_app.build_host_app

old_gateway = importlib.import_module("praisonai.integration.gateway_host")
new_gateway = importlib.import_module("praisonai.ui_host.gateway_host")
assert old_gateway is new_gateway
assert old_gateway is importlib.import_module(
    "praisonai_bot.integration.gateway_host"
)
""",
        tmp_path,
    )


def test_shim_aliases_package_and_exports_in_process():
    old_pkg = importlib.import_module("praisonai.integration")
    new_pkg = importlib.import_module("praisonai.ui_host")

    assert old_pkg is new_pkg
    for symbol in new_pkg.__all__:
        assert getattr(old_pkg, symbol) is getattr(new_pkg, symbol)


def test_old_and_new_submodules_are_identical_in_process():
    for suffix in (
        "host_app",
        "context_files",
        "bridges.schedules_runner",
    ):
        old_mod = importlib.import_module(f"praisonai.integration.{suffix}")
        new_mod = importlib.import_module(f"praisonai.ui_host.{suffix}")
        assert old_mod is new_mod, suffix


def test_patch_old_dotted_path_targets_canonical_module(monkeypatch):
    from praisonai.ui_host import host_app

    monkeypatch.delenv("PRAISONAI_HOST_LEGACY", raising=False)
    assert host_app.is_legacy_host() is False

    with patch("praisonai.integration.host_app.is_legacy_host", return_value=True):
        assert host_app.is_legacy_host() is True


def test_legacy_alias_waits_for_in_flight_canonical_import(tmp_path):
    """A concurrent canonical import must not be cached while initializing.

    Thread A pauses inside ``praisonai.ui_host.gateway_host``'s loader. Thread B
    imports the legacy dotted path while the canonical module is still in
    ``sys.modules`` with ``__spec__._initializing`` set; the alias must wait for
    the canonical import to finish instead of binding to a half-built module.
    """
    _run_python(
        """
import importlib
import sys
import threading
import time
import warnings
from importlib.machinery import PathFinder

started = threading.Event()
release = threading.Event()


class SlowLoader:
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        if hasattr(self.inner, "create_module"):
            return self.inner.create_module(spec)
        return None

    def exec_module(self, module):
        started.set()
        assert release.wait(5), "slow loader release timeout"
        self.inner.exec_module(module)


class SlowFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "praisonai.ui_host.gateway_host":
            spec = PathFinder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = SlowLoader(spec.loader)
            return spec
        return None


sys.meta_path.insert(0, SlowFinder())

canonical = {}
errors = []


def import_canonical():
    try:
        canonical["module"] = importlib.import_module("praisonai.ui_host.gateway_host")
    except BaseException as exc:
        errors.append(exc)


t = threading.Thread(target=import_canonical)
t.start()
assert started.wait(5), "canonical import never started"

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import praisonai.integration
assert "praisonai.integration.gateway_host" not in sys.modules, (
    "initializing module was cached as a legacy alias"
)

legacy = {}


def import_legacy():
    try:
        legacy["module"] = importlib.import_module("praisonai.integration.gateway_host")
    except BaseException as exc:
        errors.append(exc)


b = threading.Thread(target=import_legacy)
b.start()
time.sleep(0.2)
assert b.is_alive(), "legacy import returned before canonical import completed"
release.set()
t.join(5)
b.join(5)
assert not t.is_alive() and not b.is_alive()
assert not errors, errors
assert legacy["module"] is canonical["module"]
assert legacy["module"] is sys.modules["praisonai.ui_host.gateway_host"]
""",
        tmp_path,
    )
