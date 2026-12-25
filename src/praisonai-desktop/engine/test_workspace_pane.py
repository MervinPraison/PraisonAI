"""The workspace pane: one folder the user opened, read-only, beside the chat.

Verify folder selection, path containment and bounded text previews.

The shared ``resolve_inside`` helper from praisonaiagents is the one under
test. CI runs this file with a bare interpreter, so when the package cannot be
imported (its dependencies are not installed) the helper's own module is
loaded from the checkout instead of a copy of it.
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
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import server                                            # noqa: E402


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
    modules = {}
    for name in ("praisonaiagents", "praisonaiagents.tools"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        modules[name] = pkg
    spec = importlib.util.spec_from_file_location(
        "praisonaiagents.tools.path_safety", target)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    modules[spec.name] = mod
    unittest.enterModuleContext(patch.dict(sys.modules, modules))


def setUpModule():
    _ensure_path_safety()


class WorkspacePane(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, args=(0.01,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.base = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(server, "WORKSPACE_PATH", self.base / "workspace.json"))
        self.root = self.base / "proj"
        (self.root / "src").mkdir(parents=True)
        # Bytes, so Windows newline translation cannot change what is read back.
        (self.root / "README.md").write_bytes(b"# hello\n")
        (self.root / "src" / "app.py").write_bytes(b"print('hi')\n")
        (self.base / "secret.txt").write_text("outside", encoding="utf-8")
        (self.base / "proj-evil").mkdir()
        (self.base / "proj-evil" / "x.txt").write_text("sibling", encoding="utf-8")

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

    def _open(self):
        status, data = self._post("/workspace", {"root": str(self.root)})
        self.assertEqual(status, 200, data)
        return data

    # -- opening a folder ------------------------------------------------

    def test_nothing_is_reachable_before_a_folder_is_opened(self):
        status, data = self._get("/workspace")
        self.assertEqual((status, data["root"]), (200, ""))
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

    def test_older_state_keeps_only_the_open_folder(self):
        server.WORKSPACE_PATH.write_text(
            json.dumps({"root": str(self.root), "terminal": True}), encoding="utf-8"
        )
        status, data = self._get("/workspace")
        self.assertEqual((status, data), (200, {"ok": True, "root": str(self.root)}))
        self._open()
        self.assertEqual(json.loads(server.WORKSPACE_PATH.read_text()), {"root": str(self.root)})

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
        # read_file tool cards may carry an absolute path inside the folder.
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

    def test_workspace_only_accepts_folder_selection(self):
        self._open()
        with patch.object(server.subprocess, "Popen") as popen:
            status, _ = self._post("/workspace/run", {})
        self.assertEqual(status, 404)
        popen.assert_not_called()

    def test_workspace_applies_the_engine_origin_guard(self):
        self._open()
        status, _ = self._req("GET", "/workspace/preview?path=README.md",
                              headers={"Origin": "https://example.invalid"})
        self.assertEqual(status, 403)


if __name__ == "__main__":
    unittest.main(verbosity=2)
