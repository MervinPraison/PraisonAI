"""The workspace pane: one folder the user opened, read-only, beside the chat.

What is pinned here is the boundary, not the layout: nothing is reachable
before a folder is opened, no path escapes that folder (``..``, absolute
paths, a sibling sharing its prefix, a symlink), previews keep read_file's
200 KB cap, and the command runner is off until the user turns it on, has no
shell, is bounded in time and output, and never sees the provider keys this
engine exported.

The shared ``resolve_inside`` helper from praisonaiagents is the one under
test. CI runs this file with a bare interpreter, so when the package cannot be
imported (its dependencies are not installed) the helper's own module is
loaded from the checkout instead of a copy of it.
"""

import importlib.util
import json
import os
import pathlib
import shutil
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_HOME = tempfile.mkdtemp(prefix="praison-workspace-test-")
os.environ["PRAISONAI_DESKTOP_HOME"] = _HOME
os.environ.setdefault("PRAISONAI_KEYCHAIN_SERVICE", "ai.praison.desktop.test")

import server                                            # noqa: E402

_STUBBED = []


def _ensure_path_safety():
    """Make praisonaiagents.tools.path_safety importable, using the real file."""
    try:
        import praisonaiagents.tools.path_safety  # noqa: F401
        return
    except ImportError:
        pass
    src = server._SOURCE
    target = src / "praisonaiagents" / "tools" / "path_safety.py" if src else None
    if target is None or not target.is_file():
        raise unittest.SkipTest("praisonaiagents path_safety is not available")
    for name in [k for k in sys.modules if k.startswith("praisonaiagents")]:
        sys.modules.pop(name, None)
    for name in ("praisonaiagents", "praisonaiagents.tools"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        sys.modules[name] = pkg
        _STUBBED.append(name)
    spec = importlib.util.spec_from_file_location(
        "praisonaiagents.tools.path_safety", target)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["praisonaiagents.tools.path_safety"] = mod
    _STUBBED.append("praisonaiagents.tools.path_safety")


def setUpModule():
    _ensure_path_safety()


def tearDownModule():
    for name in _STUBBED:
        sys.modules.pop(name, None)
    shutil.rmtree(_HOME, ignore_errors=True)


def _py(code: str) -> str:
    """A command line running `code` with this interpreter, on any platform."""
    return f'"{sys.executable}" -c "{code}"'


class WorkspacePane(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        try:
            server.WORKSPACE_PATH.unlink()
        except FileNotFoundError:
            pass
        self.base = pathlib.Path(tempfile.mkdtemp(prefix="ws-", dir=_HOME)).resolve()
        self.root = self.base / "proj"
        (self.root / "src").mkdir(parents=True)
        # Bytes, so Windows newline translation cannot change what is read back.
        (self.root / "README.md").write_bytes(b"# hello\n")
        (self.root / "src" / "app.py").write_bytes(b"print('hi')\n")
        (self.base / "secret.txt").write_text("outside", encoding="utf-8")
        (self.base / "proj-evil").mkdir()
        (self.base / "proj-evil" / "x.txt").write_text("sibling", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    # -- helpers ---------------------------------------------------------

    def _req(self, method, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
            headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}")

    def _get(self, path):
        return self._req("GET", path)

    def _post(self, path, body):
        return self._req("POST", path, body)

    def _open(self, terminal=False):
        status, data = self._post("/workspace", {"root": str(self.root),
                                                 "terminal": terminal})
        self.assertEqual(status, 200, data)
        return data

    # -- opening a folder ------------------------------------------------

    def test_nothing_is_reachable_before_a_folder_is_opened(self):
        status, data = self._get("/workspace")
        self.assertEqual((status, data["root"], data["terminal"]), (200, "", False))
        status, _ = self._get("/workspace/list?path=")
        self.assertEqual(status, 409)
        status, _ = self._get("/workspace/preview?path=README.md")
        self.assertEqual(status, 409)

    def test_open_folder_rejects_bad_roots(self):
        for bad in ("", "relative/dir", str(self.base / "missing"),
                    str(self.root / "README.md"),
                    pathlib.Path(tempfile.gettempdir()).resolve().anchor,
                    str(pathlib.Path.home())):
            status, data = self._post("/workspace", {"root": bad})
            self.assertEqual(status, 400, f"{bad!r} was accepted: {data}")
        self.assertEqual(server.load_workspace()["root"], "")

    def test_terminal_flag_needs_a_real_true(self):
        self._open()
        _, data = self._post("/workspace", {"terminal": "yes"})
        self.assertFalse(data["terminal"])

    # -- listing and preview ---------------------------------------------

    def test_list_shows_folders_first_with_relative_paths(self):
        self._open()
        status, data = self._get("/workspace/list?path=")
        self.assertEqual(status, 200, data)
        self.assertEqual([e["name"] for e in data["entries"]], ["src", "README.md"])
        self.assertEqual(data["entries"][0]["path"], "src")
        _, sub = self._get("/workspace/list?path=src")
        self.assertEqual([e["path"] for e in sub["entries"]], ["src/app.py"])

    def test_preview_returns_text(self):
        self._open()
        status, data = self._get("/workspace/preview?path=src/app.py")
        self.assertEqual(status, 200, data)
        self.assertEqual(data["text"], "print('hi')\n")
        # read_file passes absolute paths; one inside the folder is fine.
        status, _ = self._get("/workspace/preview?path="
                              + urllib.request.quote(str(self.root / "README.md")))
        self.assertEqual(status, 200)

    def test_paths_outside_the_folder_are_refused(self):
        self._open()
        escapes = ["../secret.txt", "..", "src/../../secret.txt",
                   "../proj-evil/x.txt", str(self.base / "secret.txt"),
                   "../../../../../../etc/passwd", "~"]
        for rel in escapes:
            q = urllib.request.quote(rel)
            for route in ("list", "preview"):
                status, data = self._get(f"/workspace/{route}?path={q}")
                self.assertEqual(status, 400, f"{route} {rel!r} escaped: {data}")
                self.assertNotIn("outside", json.dumps(data.get("text", "")))

    def test_symlink_out_of_the_folder_is_refused(self):
        self._open()
        link = self.root / "link"
        try:
            os.symlink(self.base / "secret.txt", link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available here")
        status, _ = self._get("/workspace/preview?path=link")
        self.assertEqual(status, 400)

    def test_large_and_binary_files_get_a_friendly_error(self):
        self._open()
        (self.root / "big.txt").write_bytes(b"a" * (server.WORKSPACE_PREVIEW_MAX + 1))
        (self.root / "blob.bin").write_bytes(b"\x00\x01\x02")
        status, data = self._get("/workspace/preview?path=big.txt")
        self.assertEqual(status, 413)
        self.assertIn("too large", data["error"])
        status, data = self._get("/workspace/preview?path=blob.bin")
        self.assertEqual(status, 413)
        self.assertIn("Binary", data["error"])
        status, _ = self._get("/workspace/preview?path=src")
        self.assertEqual(status, 400)

    # -- command runner --------------------------------------------------

    def test_run_is_refused_until_the_terminal_is_enabled(self):
        self._open(terminal=False)
        marker = self.root / "ran.txt"
        status, _ = self._post("/workspace/run", {
            "command": _py(f"open(r'{marker}', 'w').write('x')")})
        self.assertEqual(status, 403)
        self.assertFalse(marker.exists())

    def test_run_executes_inside_the_folder(self):
        self._open(terminal=True)
        status, data = self._post("/workspace/run", {
            "command": _py("import os; print(os.getcwd())"), "cwd": "src"})
        self.assertEqual(status, 200, data)
        self.assertTrue(data["ok"], data)
        self.assertEqual(data["exit_code"], 0)
        self.assertEqual(pathlib.Path(data["output"].strip()).resolve(),
                         (self.root / "src").resolve())

    def test_run_cwd_cannot_leave_the_folder(self):
        self._open(terminal=True)
        status, _ = self._post("/workspace/run", {
            "command": _py("print(1)"), "cwd": ".."})
        self.assertEqual(status, 400)

    def test_run_reports_a_nonzero_exit(self):
        self._open(terminal=True)
        _, data = self._post("/workspace/run", {
            "command": _py("import sys; sys.exit(3)")})
        self.assertEqual((data["ok"], data["exit_code"]), (False, 3))

    def test_run_is_bounded_in_time(self):
        self._open(terminal=True)
        old = server.WORKSPACE_RUN_TIMEOUT_S
        server.WORKSPACE_RUN_TIMEOUT_S = 1
        try:
            _, data = self._post("/workspace/run", {
                "command": _py("import time; time.sleep(30)")})
        finally:
            server.WORKSPACE_RUN_TIMEOUT_S = old
        self.assertTrue(data["timed_out"], data)
        self.assertFalse(data["ok"])

    def test_run_is_bounded_in_output(self):
        self._open(terminal=True)
        old = server.WORKSPACE_RUN_OUTPUT_MAX
        server.WORKSPACE_RUN_OUTPUT_MAX = 1000
        try:
            _, data = self._post("/workspace/run", {
                "command": _py("import sys; sys.stdout.write('x' * 500000)")})
        finally:
            server.WORKSPACE_RUN_OUTPUT_MAX = old
        self.assertTrue(data["truncated"], data)
        self.assertLessEqual(len(data["output"]), 1000)

    def test_run_does_not_use_a_shell(self):
        self._open(terminal=True)
        _, data = self._post("/workspace/run", {
            "command": _py("import sys; print(sys.argv[1:])") + " a;b $HOME"})
        self.assertIn("'a;b'", data["output"])
        self.assertIn("'$HOME'", data["output"])

    def test_engine_exported_secrets_do_not_reach_the_command(self):
        self._open(terminal=True)
        server._export("PRAISONAI_WS_TEST_SECRET", "sk-should-not-leak")
        try:
            _, data = self._post("/workspace/run", {
                "command": _py("import os; print(os.environ.get("
                               "'PRAISONAI_WS_TEST_SECRET', 'absent'))")})
        finally:
            server._unset_if_ours("PRAISONAI_WS_TEST_SECRET")
        self.assertNotIn("sk-should-not-leak", data["output"])
        self.assertIn("absent", data["output"])

    def test_a_foreign_origin_cannot_run_commands(self):
        self._open(terminal=True)
        marker = self.root / "ran.txt"
        status, _ = self._req("POST", "/workspace/run", {
            "command": _py(f"open(r'{marker}', 'w').write('x')")},
            headers={"Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
