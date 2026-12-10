"""The Connect hub: `praisonai connect` from the desktop app.

The engine owns no connect logic. It calls praisonai-mcp's own helpers, so
these tests check the wiring the engine adds on top:

  * nothing is written to a client config without `confirm: true`;
  * a client is named by catalog id, never by a path from the request;
  * the user's file (its diff) is never echoed -- it can hold other keys;
  * the routes sit behind the same origin gate as every other route;
  * an install without praisonai-mcp answers 503, it does not crash.

Run: .venv/bin/python -m unittest discover -s engine -p 'test_*.py'
"""
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

_HOME = tempfile.mkdtemp(prefix="praison-connect-")
os.environ["PRAISONAI_DESKTOP_HOME"] = _HOME
os.environ["PRAISONAI_KEYCHAIN_SERVICE"] = "ai.praison.desktop.test.connect." + str(os.getpid())

_spec = importlib.util.spec_from_file_location(
    "engine_server_connect", pathlib.Path(__file__).with_name("server.py"))
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

SECRET = "sk-other-server-" + "x" * 24


# --------------------------------------------------------------------------
# A stand-in for praisonai_mcp's connect helpers, with the same names.
class _ConfigError(Exception):
    pass


class _Plan:
    def __init__(self, path, before, after):
        self.path, self.before, self.after = path, before, after

    @property
    def changed(self):
        return self.before != self.after

    @property
    def diff(self):
        return (self.before or "") + "\n---\n" + self.after


def _fake_api():
    clients = {"cursor": types.SimpleNamespace(
        id="cursor", label="Cursor", path=".cursor/mcp.json", note="", docs="")}

    def get_client(cid):
        try:
            return clients[cid]
        except KeyError:
            raise KeyError(f"Unknown client {cid!r}. Known: cursor") from None

    def config_path(client, home):
        return pathlib.Path(home) / client.path

    def read(path):
        return path.read_text() if path.exists() else None

    def plan_write(client, spec, home):
        path = config_path(client, home)
        before = read(path)
        if before and before.startswith("//"):
            raise _ConfigError("comments would be lost")
        data = json.loads(before) if before else {"mcpServers": {}}
        data["mcpServers"][spec.name] = {"command": spec.command}
        return _Plan(path, before, json.dumps(data, indent=1))

    def plan_remove(client, home, name):
        path = config_path(client, home)
        before = read(path)
        if not before or name not in json.loads(before).get("mcpServers", {}):
            return None
        data = json.loads(before)
        data["mcpServers"].pop(name)
        return _Plan(path, before, json.dumps(data, indent=1))

    def apply(plan):
        plan.path.parent.mkdir(parents=True, exist_ok=True)
        backup = None
        if plan.before is not None:
            backup = plan.path.with_name(plan.path.name + ".bak")
            backup.write_text(plan.before)
        plan.path.write_text(plan.after)
        return backup

    catalog = types.SimpleNamespace(
        get_client=get_client, config_path=config_path,
        local_spec=lambda: types.SimpleNamespace(name="praisonai", command="praisonai-mcp"),
        deeplink=lambda c, s: "cursor://install", command=lambda c, s: None,
        snippet=lambda c, s: '{"mcpServers": {"praisonai": {}}}')
    config_io = types.SimpleNamespace(
        ConfigError=_ConfigError, plan_write=plan_write,
        plan_remove=plan_remove, apply=apply)
    probe = types.SimpleNamespace(verify=lambda spec: types.SimpleNamespace(
        ok=True, tools=7, server="praisonai", error=""))
    cli = types.SimpleNamespace(status_rows=lambda home: [
        {"id": "cursor", "label": "Cursor", "group": "editor",
         "status": "connected" if read(pathlib.Path(home) / ".cursor/mcp.json") else "installed",
         "config_path": str(pathlib.Path(home) / ".cursor/mcp.json"),
         "last_active": None, "plaintext_secrets": []}])
    return cli, catalog, config_io, probe


class _Http(unittest.TestCase):
    """Drive the real Handler over a real socket, with HOME in a temp folder."""

    def setUp(self):
        self.home = pathlib.Path(tempfile.mkdtemp(prefix="praison-connect-home-"))
        self._old_home = os.environ.get("HOME")
        os.environ["HOME"] = str(self.home)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = self._old_home

    def call(self, method, path, body=None, origin=None):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = origin
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}")


class ConnectRoutesWithFakeHelpers(_Http):

    def setUp(self):
        super().setUp()
        self._orig = server._connect_api
        server._connect_api = _fake_api
        self.cfg = self.home / ".cursor" / "mcp.json"

    def tearDown(self):
        server._connect_api = self._orig
        super().tearDown()

    def test_clients_lists_the_cli_rows(self):
        status, body = self.call("GET", "/connect/clients")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual([c["id"] for c in body["clients"]], ["cursor"])
        self.assertFalse(self.cfg.parent.exists())

    def test_install_without_confirm_writes_nothing(self):
        status, body = self.call("POST", "/connect/install", {"client": "cursor"})
        self.assertEqual(status, 200)
        self.assertTrue(body["changed"])
        self.assertFalse(body["applied"])
        self.assertIn("snippet", body["guide"])
        self.assertFalse(self.cfg.exists(), "a preview wrote the client config")

    def test_only_a_literal_true_confirms(self):
        self.call("POST", "/connect/install", {"client": "cursor", "confirm": "yes"})
        self.assertFalse(self.cfg.exists())

    def test_install_with_confirm_writes_and_backs_up(self):
        self.cfg.parent.mkdir(parents=True)
        self.cfg.write_text(json.dumps({"mcpServers": {"other": {"env": {"KEY": SECRET}}}}))
        status, body = self.call("POST", "/connect/install",
                                 {"client": "cursor", "confirm": True})
        self.assertEqual(status, 200)
        self.assertTrue(body["applied"])
        self.assertIn("praisonai", json.loads(self.cfg.read_text())["mcpServers"])
        self.assertTrue(pathlib.Path(body["backup"]).is_file())

    def test_the_users_file_is_never_echoed(self):
        """Another server's key in the same file must not reach the page."""
        self.cfg.parent.mkdir(parents=True)
        self.cfg.write_text(json.dumps({"mcpServers": {"other": {"env": {"KEY": SECRET}}}}))
        for confirm in (False, True):
            _, body = self.call("POST", "/connect/install",
                                {"client": "cursor", "confirm": confirm})
            self.assertNotIn(SECRET, json.dumps(body))
            self.assertNotIn("diff", body)

    def test_remove_round_trip(self):
        self.call("POST", "/connect/install", {"client": "cursor", "confirm": True})
        _, body = self.call("POST", "/connect/remove", {"client": "cursor", "confirm": True})
        self.assertTrue(body["applied"])
        self.assertNotIn("praisonai", json.loads(self.cfg.read_text())["mcpServers"])
        _, again = self.call("POST", "/connect/remove", {"client": "cursor", "confirm": True})
        self.assertFalse(again["changed"])

    def test_an_unknown_client_is_404_and_no_path_is_accepted(self):
        for client in ("nope", "../../.ssh/authorized_keys", None):
            status, body = self.call("POST", "/connect/install",
                                     {"client": client, "confirm": True})
            self.assertEqual(status, 404, client)
            self.assertFalse(body["ok"])
        self.assertEqual(list(self.home.rglob("*")), [])

    def test_a_file_that_cannot_be_changed_safely_is_400(self):
        self.cfg.parent.mkdir(parents=True)
        self.cfg.write_text("// user comment\n{}")
        status, body = self.call("POST", "/connect/install",
                                 {"client": "cursor", "confirm": True})
        self.assertEqual(status, 400)
        self.assertIn("comments", body["error"])
        self.assertEqual(self.cfg.read_text(), "// user comment\n{}")

    def test_verify_reports_the_handshake(self):
        status, body = self.call("POST", "/connect/verify", {})
        self.assertEqual(status, 200)
        self.assertEqual((body["ok"], body["tools"]), (True, 7))

    def test_a_web_page_cannot_write_a_client_config(self):
        for method, path in (("GET", "/connect/clients"), ("POST", "/connect/install"),
                             ("POST", "/connect/remove"), ("POST", "/connect/verify")):
            status, _ = self.call(method, path, {"client": "cursor", "confirm": True}
                                  if method == "POST" else None,
                                  origin="https://evil.example")
            self.assertEqual(status, 403, path)
        self.assertFalse(self.cfg.exists())


class ConnectWithoutPraisonaiMcp(_Http):
    """An engine without praisonai-mcp says so instead of failing."""

    def setUp(self):
        super().setUp()
        self._saved = {k: v for k, v in sys.modules.items()
                       if k == "praisonai_mcp" or k.startswith("praisonai_mcp.")}
        for k in self._saved:
            del sys.modules[k]
        sys.modules["praisonai_mcp"] = None      # makes the import raise ImportError

    def tearDown(self):
        del sys.modules["praisonai_mcp"]
        sys.modules.update(self._saved)
        super().tearDown()

    def test_every_route_answers_503(self):
        for method, path in (("GET", "/connect/clients"), ("POST", "/connect/install"),
                             ("POST", "/connect/verify")):
            status, body = self.call(method, path, {"client": "cursor"}
                                     if method == "POST" else None)
            self.assertEqual(status, 503, path)
            self.assertIn("praisonai-mcp>=0.2.11", body["error"])


def _real_mcp_available() -> bool:
    repo_pkg = pathlib.Path(__file__).resolve().parents[2] / "praisonai-mcp"
    if repo_pkg.is_dir() and str(repo_pkg) not in sys.path:
        sys.path.append(str(repo_pkg))
    try:
        from praisonai_mcp.cli.commands import connect  # noqa: F401
        from praisonai_mcp.connect import catalog, config_io, probe  # noqa: F401
    except Exception:  # missing typer/rich/praisonaiagents in a bare runner
        return False
    return True


@unittest.skipUnless(_real_mcp_available(), "praisonai-mcp (and typer) not importable")
class ConnectWithRealHelpers(_Http):
    """The real praisonai-mcp helpers, against a temp HOME."""

    def test_catalog_count_matches_the_cli(self):
        from praisonai_mcp.cli.commands import connect as cli
        status, body = self.call("GET", "/connect/clients")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertFalse((self.home / ".cursor").exists())
        self.assertEqual(len(body["clients"]), len(cli.status_rows(self.home)))
        self.assertGreaterEqual(len(body["clients"]), 3)

    def test_cursor_install_and_remove(self):
        cfg = self.home / ".cursor" / "mcp.json"
        _, preview = self.call("POST", "/connect/install", {"client": "cursor"})
        self.assertFalse(cfg.exists())
        self.assertTrue(preview["guide"].get("snippet"))
        _, body = self.call("POST", "/connect/install", {"client": "cursor", "confirm": True})
        self.assertTrue(body["applied"])
        self.assertIn("praisonai", json.loads(cfg.read_text())["mcpServers"])
        _, clients = self.call("GET", "/connect/clients")
        row = next(c for c in clients["clients"] if c["id"] == "cursor")
        self.assertEqual(row["status"], "connected")
        _, gone = self.call("POST", "/connect/remove", {"client": "cursor", "confirm": True})
        self.assertTrue(gone["applied"])
        self.assertNotIn("praisonai", json.loads(cfg.read_text()).get("mcpServers", {}))


if __name__ == "__main__":
    unittest.main()
