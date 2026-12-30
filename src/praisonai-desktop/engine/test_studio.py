"""Tests for Creative Studio persistence and timeline export."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio  # noqa: E402


class BuildImageKwargsTests(unittest.TestCase):
    def test_flare_low_cost_defaults(self):
        kw = studio.build_image_kwargs("openai/gpt-image-2.5-flare-2026-09-08")
        self.assertEqual(kw["quality"], "low")
        self.assertEqual(kw["size"], "1024x1024")
        self.assertEqual(kw["n"], 1)

    def test_retired_models_excluded_from_defaults(self):
        image_ids = [m["id"] for m in studio.IMAGE_MODELS]
        self.assertNotIn("openai/dall-e-3", image_ids)
        self.assertNotIn("openai/dall-e-2", image_ids)
        video_ids = [m["id"] for m in studio.DEFAULT_MODELS]
        self.assertNotIn("openai/sora-2", video_ids)
        self.assertNotIn("openai/sora-2-pro", video_ids)
        hinted = [m for h in studio.credential_hints().values() for m in h["models"]]
        for model_id in video_ids + hinted:
            self.assertFalse(model_id.startswith("gemini/veo-"), model_id)
        openai_hint_models = studio.credential_hints()["openai"]["models"]
        self.assertNotIn("openai/dall-e-3", openai_hint_models)
        self.assertNotIn("openai/sora-2", openai_hint_models)
        self.assertNotIn("openai/sora-2-pro", openai_hint_models)
        # Explicit dall-e-3 backward-compat kwarg mapping remains intact
        kw = studio.build_image_kwargs("openai/dall-e-3", quality="high")
        self.assertEqual(kw["quality"], "hd")


class VideoModelCompatibilityTests(unittest.TestCase):
    def test_studio_rejects_retired_model_ids_before_queuing(self):
        models = (
            "openai/sora-2",
            "openai/sora-2-pro",
            "gemini/veo-3.1-generate-preview",
            "gemini/veo-3.1-fast-generate-preview",
            "gemini/veo-3.1-lite-generate-preview",
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch("studio.threading.Thread") as thread:
            manager = studio.StudioManager(Path(tmp))
            project_id = manager.create_project("Clips")["id"]
            for model in models:
                with self.subTest(model=model), self.assertRaisesRegex(ValueError, "has been retired"):
                    manager.start_generate(project_id, kind="video", model=f" {model} ", prompt="a cat")
            thread.assert_not_called()

    def test_studio_preserves_supported_video_models(self):
        models = ("azure/sora-2", "vertex_ai/veo-3.1-generate-001", "runwayml/gen4_turbo")
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch("studio.threading.Thread") as thread,
            mock.patch("studio.vertex_sign_in", return_value={}) as sign_in,
        ):
            manager = studio.StudioManager(Path(tmp))
            project_id = manager.create_project("Clips")["id"]
            for model in models:
                with self.subTest(model=model):
                    job, = manager.start_generate(project_id, kind="video", model=model, prompt="a cat")
                    self.assertEqual(job.model, model)
            self.assertEqual(thread.call_count, len(models))
            sign_in.assert_called_once_with()


class VertexSetupTests(unittest.TestCase):
    def test_vertex_job_keeps_the_sign_in_it_was_asked_for_with(self):
        """Read from ~/.praisonai/.env at the request, also when it waits for a slot."""
        seen = []

        def call(answer):
            def run(**params):
                seen.append([params.get("vertex_credentials"), params.get("vertex_project")])
                return answer
            return run

        videos = SimpleNamespace(
            video_generation=call({"id": "video_1"}),
            video_status=call({"status": "completed"}),
            video_content=call(b"mp4"),
        )
        fakes = {"litellm": SimpleNamespace(videos=videos), "litellm.videos": videos}
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".praisonai" / ".env"
            env_file.parent.mkdir()
            line = "GOOGLE_APPLICATION_CREDENTIALS=/keys/google.json\nVERTEXAI_PROJECT={}\n"
            env_file.write_text(line.format("first"), encoding="utf-8")
            mgr = studio.StudioManager(Path(tmp))
            mgr._active = studio.MAX_CONCURRENT_JOBS
            with mock.patch.dict(sys.modules, fakes), \
                    mock.patch.dict(os.environ, {}, clear=True), \
                    mock.patch("pathlib.Path.home", return_value=Path(tmp)):
                (job,) = mgr.start_generate(
                    mgr.create_project("Veo")["id"],
                    kind="video", model="vertex_ai/veo-3.1-generate-001", prompt="a cat",
                )
                env_file.write_text(line.format("second"), encoding="utf-8")
                self.assertEqual((job.status, seen), ("queued", []))
                mgr._release_slot()
                deadline = time.monotonic() + 10
                while job.finished_at is None and time.monotonic() < deadline:
                    time.sleep(0.02)
        self.assertEqual((job.status, job.error), ("completed", None))
        self.assertEqual(seen, [["/keys/google.json", "first"]] * 3)
        self.assertNotIn("/keys/google.json", json.dumps(job.summary()))


class StudioProjectTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.mgr = studio.StudioManager(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_and_list_projects(self):
        p = self.mgr.create_project("Demo")
        listed = self.mgr.list_projects()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["id"], p["id"])
        self.assertEqual(listed[0]["name"], "Demo")

    def test_add_image_asset(self):
        p = self.mgr.create_project("Refs")
        import base64

        png = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        asset = self.mgr.add_image_asset(p["id"], "x.png", png)
        self.assertEqual(asset["type"], "image")
        full = self.mgr.get_project(p["id"])
        self.assertEqual(len(full["assets"]), 1)

    def test_concurrent_asset_appends_do_not_clobber(self):
        import base64
        import threading

        p = self.mgr.create_project("Race")
        png = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()

        def _add(i):
            self.mgr.add_image_asset(p["id"], f"img{i}.png", png)

        threads = [threading.Thread(target=_add, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        full = self.mgr.get_project(p["id"])
        self.assertEqual(len(full["assets"]), 8)

    def test_reader_serialized_against_concurrent_replacement(self):
        """Models the Windows PermissionError: a reader must not touch project.json
        while a writer is mid-replacement. Readers and writers share one reentrant
        lock, so an unlocked read window can no longer exist.

        The writer runs a *real* ``_save_project`` paused at ``os.replace`` (the
        exact WinError-32 window), and the reader is released by an event the
        instant the replacement window opens — so there is no fixed-sleep gap,
        and dropping the write lock in production would re-expose the race.
        """
        import threading

        p = self.mgr.create_project("Race")
        pid = p["id"]
        project = self.mgr._load_project(pid)

        real_read_text = Path.read_text
        real_replace = os.replace
        replacement_in_progress = threading.Event()
        reader_entered = threading.Event()

        def guarded_read_text(self, *args, **kwargs):
            if self.name == "project.json" and replacement_in_progress.is_set():
                raise PermissionError(
                    "[WinError 32] project.json is being replaced"
                )
            return real_read_text(self, *args, **kwargs)

        def guarded_replace(src, dst, *args, **kwargs):
            # Open the replacement window, release the reader, and hold it open
            # until the reader has actually reached its guarded read — proving
            # serialization rather than relying on a timing margin.
            if str(dst).endswith("project.json"):
                replacement_in_progress.set()
                reader_entered.wait(2)
                try:
                    return real_replace(src, dst, *args, **kwargs)
                finally:
                    replacement_in_progress.clear()
            return real_replace(src, dst, *args, **kwargs)

        errors: list = []

        def hold_write():
            # Real production write path: serialized under the write lock.
            self.mgr._save_project(dict(project))

        def do_read():
            # Wait for the replacement window, then mark entry and read. If the
            # reader is serialized it blocks on the shared lock until replace
            # finishes; if not, guarded_read_text raises the WinError-32 model.
            replacement_in_progress.wait(2)
            reader_entered.set()
            try:
                self.mgr.get_project(pid)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        with mock.patch.object(Path, "read_text", guarded_read_text), \
                mock.patch.object(os, "replace", guarded_replace):
            writer = threading.Thread(target=hold_write)
            reader = threading.Thread(target=do_read)
            writer.start()
            reader.start()
            writer.join()
            reader.join()

        self.assertEqual(errors, [], f"reader raced the replacement: {errors}")

    def test_timeline_and_single_clip_export(self):
        p = self.mgr.create_project("Export")
        proj_path = self.mgr.root / p["id"] / "project.json"
        data = json.loads(proj_path.read_text(encoding="utf-8"))
        rel = "outputs/fake.mp4"
        out = self.mgr.root / p["id"] / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake-mp4")
        aid = "asset_test123"
        data["assets"] = [
            {"id": aid, "type": "video", "path": rel, "prompt": "test"}
        ]
        data["timeline"] = [aid]
        proj_path.write_text(json.dumps(data), encoding="utf-8")
        result = self.mgr.export_timeline(p["id"], "out.mp4")
        self.assertTrue(Path(result["path"]).is_file())


if __name__ == "__main__":
    unittest.main()
