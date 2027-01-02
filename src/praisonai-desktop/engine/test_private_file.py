"""The private files of the engine are written the same way.

Three callers: the run journal (``run.json``), the settings of Computer Use
and the engine token. Runs under both ``python engine/test_private_file.py``
(matching ``.github/workflows/desktop.yml``) and ``pytest``.
"""

import json
import os
import pathlib
import shutil
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import computer  # noqa: E402
import server  # noqa: E402


class _PrivateFileContract:
    """What every caller promises. Subclasses give ``target``, ``write``, ``read``."""

    require_mode = False

    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="praison-private-file-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.setup_caller()

    def leftovers(self):
        return [p.name for p in self.dir.rglob("*.tmp")]

    def assert_private(self):
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o600)

    def test_content_mode_and_no_leftover(self):
        self.write("first")
        self.assertEqual(self.read(), "first")
        os.chmod(self.target, 0o644)
        self.write("second")
        self.assertEqual(self.read(), "second")
        self.assert_private()
        self.assertEqual(self.leftovers(), [])

    def test_link_at_the_target_is_replaced_not_followed(self):
        outside = self.dir / "outside"
        outside.write_text("untouched", encoding="utf-8")
        if self.target.exists():
            self.target.unlink()
        try:
            self.target.symlink_to(outside)
        except OSError:
            self.skipTest("this system does not allow symbolic links")
        self.write("new")
        self.assertFalse(self.target.is_symlink())
        self.assertEqual(self.read(), "new")
        self.assertEqual(outside.read_text(encoding="utf-8"), "untouched")

    def test_failed_swap_keeps_the_old_file(self):
        self.write("old")
        before = self.target.read_bytes()
        with mock.patch.object(os, "replace", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.write("new")
        self.assertEqual(self.target.read_bytes(), before)
        self.assertEqual(self.leftovers(), [])

    def test_refused_mode(self):
        self.write("old")
        before = self.target.read_bytes()
        refuse = mock.patch.object(os, "fchmod", side_effect=OSError("no modes here"), create=True)
        with refuse:
            if self.require_mode:
                with self.assertRaisesRegex(OSError, "no modes here"):
                    self.write("new")
                self.assertEqual(self.target.read_bytes(), before)
            else:
                self.write("new")
                self.assertEqual(self.read(), "new")
        self.assertEqual(self.leftovers(), [])

    def test_windows_reader_holding_the_old_file(self):
        self.write("old")
        real_replace = os.replace
        calls = []

        def busy_twice(src, dst):
            calls.append(src)
            if len(calls) <= 2:
                # Faked only from here: pathlib cannot build paths under another name.
                os.name = "nt"
                raise PermissionError("another program has the file open")
            return real_replace(src, dst)

        # The patch of os.name puts the real name back afterwards.
        with mock.patch.object(os, "name", os.name), mock.patch.object(os, "replace", busy_twice):
            self.write("new")
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.read(), "new")
        self.assertEqual(self.leftovers(), [])


class RunJournalFile(_PrivateFileContract, unittest.TestCase):
    def setup_caller(self):
        self.journal = computer._StdlibRunJournal("run-private", root_dir=self.dir / "runs")
        self.target = self.journal.run_meta_path

    def write(self, value):
        self.journal.update_metadata({"goal": value})

    def read(self):
        return json.loads(self.target.read_text(encoding="utf-8"))["metadata"]["goal"]


class ComputerSettingsFile(_PrivateFileContract, unittest.TestCase):
    def setup_caller(self):
        self.manager = computer.ComputerManager(self.dir / "data")
        self.manager.data_dir.mkdir(parents=True, exist_ok=True)
        self.target = self.manager._config_path

    def write(self, value):
        self.manager._last_granted_cdhash = value
        self.manager._save_config()

    def read(self):
        return json.loads(self.target.read_text(encoding="utf-8"))["last_granted_cdhash"]


class EngineTokenFile(_PrivateFileContract, unittest.TestCase):
    require_mode = True

    def setup_caller(self):
        self.target = self.dir / "engine.token"

    def write(self, value):
        self.assertEqual(server.write_engine_token(token=value, path=self.target), self.target)

    def read(self):
        return self.target.read_text(encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
