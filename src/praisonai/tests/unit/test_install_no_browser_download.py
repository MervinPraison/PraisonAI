"""Regression guard for #4824: install must not force-download browsers.

Installing PraisonAI must not launch a browser download. These tests verify
that the obsolete wrapper ``setup.py`` stays absent and that the legacy
``build.py`` and ``post_install.py`` hooks remain inert.
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

WRAPPER_PKG = Path(__file__).resolve().parents[2] / "praisonai"
POST_INSTALL = WRAPPER_PKG / "setup" / "post_install.py"
BUILD = WRAPPER_PKG / "setup" / "build.py"


def _calls(source: str):
    return [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
    ]


def _code_only(source: str) -> str:
    """Return source with comments and string literals stripped.

    Guidance text (comments/docstrings that mention ``playwright install``)
    is intentionally allowed; only executable install-time side-effects are
    forbidden.
    """
    out: list[str] = []
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for tok in tokens:
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            continue
        out.append(tok.string)
    return " ".join(out)


def test_wrapper_has_no_shadowed_setup_module():
    assert not (WRAPPER_PKG / "setup.py").exists()


def test_post_install_main_is_noop():
    """post_install.main() must not spawn processes or download browsers."""
    source = POST_INSTALL.read_text()
    assert "subprocess" not in _code_only(source)
    for call in _calls(source):
        func = call.func
        name = getattr(func, "attr", getattr(func, "id", ""))
        assert name not in {"run", "call", "check_call", "Popen", "system"}, (
            f"post_install.py must not invoke {name}(...)"
        )


def test_build_hook_is_passthrough():
    """build.build(setup_kwargs) must be a pure pass-through shim."""
    source = BUILD.read_text()
    code = _code_only(source)
    assert "subprocess" not in code
    assert "playwright" not in code

    ns: dict = {}
    exec(compile(ast.parse(source), str(BUILD), "exec"), ns)  # noqa: S102
    sentinel = {"marker": object()}
    assert ns["build"](sentinel) is sentinel
