#!/usr/bin/env python3
"""Headless CLI entrypoint for the PraisonAI desktop engine.

Delegates to ``engine/cli.py`` while preserving all module-level symbols and
monkeypatch seams expected by ``engine/test_cli.py`` and
``engine/tests/test_security_hardening.py`` (including ``spec_from_file_location``).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

HERE = pathlib.Path(__file__).resolve().parent
ENGINE = HERE / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))


def _load_engine_cli_module():
    mod_name = "_praisonai_desktop_engine_cli"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, ENGINE / "cli.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_engine_cli = _load_engine_cli_module()
client = _engine_cli._client
server = _engine_cli.server


def _hooks() -> Dict[str, Any]:
    return globals()


def _required_floor() -> Optional[str]:
    return _engine_cli._required_floor()


def _lockfile_fields(home: Optional[str] = None) -> Optional[Dict[str, str]]:
    return _engine_cli._lockfile_fields(home=home)


def _load_engine_token(home: Optional[str] = None) -> str:
    return _engine_cli._load_engine_token(home=home)


def _auth_headers(home: Optional[str] = None, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = dict(extra or {})
    tok = _load_engine_token(home)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _http_json(url: str, timeout: float = 4.0, home: Optional[str] = None) -> Optional[Dict[str, Any]]:
    return _engine_cli._http_json(url, timeout=timeout, home=home, hooks=_hooks())


_http_json._is_default_cli_wrapper = True  # type: ignore[attr-defined]


def _live_port(home: Optional[str] = None) -> Optional[str]:
    return _engine_cli._live_port(home=home, hooks=_hooks())


_live_port._is_default_cli_wrapper = True  # type: ignore[attr-defined]


def _iter_sse(resp: Iterable[bytes]) -> Iterable[Tuple[str, Dict[str, Any]]]:
    return _engine_cli._iter_sse(resp)


def _answer_approval(port: str, payload: Mapping[str, Any], choice: str, home: Optional[str] = None) -> None:
    _engine_cli._answer_approval(port, payload, choice, home=home, hooks=_hooks())


def cmd_engine_start(args: Any) -> int:
    return _engine_cli.cmd_engine_start(args, hooks=_hooks())


def cmd_engine_health(args: Any) -> int:
    return _engine_cli.cmd_engine_health(args, hooks=_hooks())


def cmd_engine_stop(args: Any) -> int:
    return _engine_cli.cmd_engine_stop(args, hooks=_hooks())


def cmd_chat(args: Any) -> int:
    return _engine_cli.cmd_chat(args, hooks=_hooks())


def cmd_chats(args: Any) -> int:
    return _engine_cli.cmd_chats(args, hooks=_hooks())


def cmd_approve(args: Any) -> int:
    return _engine_cli.cmd_approve(args, hooks=_hooks())


def cmd_doctor(args: Any) -> int:
    return _engine_cli.cmd_doctor(args, hooks=_hooks())


def cmd_settings(args: Any) -> int:
    return _engine_cli.cmd_settings(args, hooks=_hooks())


def cmd_logs(args: Any) -> int:
    return _engine_cli.cmd_logs(args, hooks=_hooks())


def cmd_computer(args: Any) -> int:
    return _engine_cli.cmd_computer(args, hooks=_hooks())


def cmd_api(args: Any) -> int:
    return _engine_cli.cmd_api(args, hooks=_hooks())


def build_parser():
    return _engine_cli.build_parser(
        bindings={
            "cmd_engine_start": cmd_engine_start,
            "cmd_engine_health": cmd_engine_health,
            "cmd_engine_stop": cmd_engine_stop,
            "cmd_chat": cmd_chat,
            "cmd_chats": cmd_chats,
            "cmd_approve": cmd_approve,
            "cmd_doctor": cmd_doctor,
            "cmd_settings": cmd_settings,
            "cmd_logs": cmd_logs,
            "cmd_computer": cmd_computer,
            "cmd_api": cmd_api,
        }
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _engine_cli.main(argv, parser_builder=build_parser)


if __name__ == "__main__":
    raise SystemExit(main())
