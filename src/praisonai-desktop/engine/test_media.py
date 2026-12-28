"""Tests for media supervisor (no network)."""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import media


class MediaSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="desktop-media-"))
        self.sup = media.MediaSupervisor(self.home)

    def test_app_csp_allows_local_video_data_urls(self):
        conf_path = Path(media.__file__).parent.parent / "src-tauri" / "tauri.conf.json"
        csp = json.loads(conf_path.read_text(encoding="utf-8"))["app"]["security"]["csp"]
        media_policy = next(part.strip() for part in csp.split(";") if part.strip().startswith("media-src "))
        self.assertEqual(media_policy, "media-src 'self' data:")

    def test_capabilities(self):
        caps = self.sup.capabilities()
        self.assertTrue(caps["image"])
        self.assertEqual(caps["image_models"][0], "gpt-image-2.5-flare")
        self.assertNotIn("dall-e-2", caps["image_models"])
        self.assertIn("video_models", caps)

    def test_generate_image_default_model_saves_b64_json(self):
        image = b"\x89PNG\r\n\x1a\nfake-flare-png"
        encoded = base64.b64encode(image).decode()
        response = io.BytesIO(json.dumps({"data": [{"b64_json": encoded}]}).encode())
        with patch("media.urllib.request.urlopen", return_value=response) as request:
            result = self.sup.generate_image(
                "a watercolor lighthouse",
                settings={"api_key": "sk-test-openai"},
            )
        request.assert_called_once()
        req = request.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.openai.com/v1/images/generations")
        self.assertEqual(req.get_header("Authorization"), "Bearer sk-test-openai")
        self.assertEqual(
            json.loads(req.data),
            {
                "model": "gpt-image-2.5-flare",
                "prompt": "a watercolor lighthouse",
                "n": 1,
                "size": "1024x1024",
            },
        )
        self.assertEqual(result["model"], "gpt-image-2.5-flare")
        self.assertEqual(Path(result["path"]).read_bytes(), image)
        self.assertEqual(result["data_url"], "data:image/png;base64," + encoded)

    def test_video_models_include_multiple_providers(self):
        models = self.sup.list_video_models()
        providers = {m["provider"] for m in models}
        self.assertIn("replicate", providers)
        self.assertIn("openai", providers)
        self.assertIn("gemini", providers)
        for m in models:
            self.assertIn("id", m)
            self.assertIn("display_name", m)
            self.assertIn("configured", m)

    def test_video_models_configured_reflects_env(self):
        import os

        saved = {
            k: os.environ.pop(k, None)
            for k in ("REPLICATE_API_TOKEN", "REPLICATE_API_KEY")
        }
        try:
            os.environ["REPLICATE_API_TOKEN"] = "r8_test"
            by_id = {m["id"]: m for m in self.sup.list_video_models()}
            self.assertTrue(by_id["replicate/minimax/video-01"]["configured"])
        finally:
            os.environ.pop("REPLICATE_API_TOKEN", None)
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_minimax_is_preset_not_sole_path(self):
        ids = [m["id"] for m in self.sup.list_video_models()]
        self.assertIn("replicate/minimax/video-01", ids)
        self.assertGreater(len(ids), 1)

    def test_generate_video_rejects_unknown_model(self):
        with self.assertRaises(ValueError):
            self.sup.generate_video("a cat", settings={}, model="replicate/bogus/model")

    def test_generate_video_rejects_arbitrary_replicate_id(self):
        with self.assertRaises(ValueError):
            self.sup.generate_video(
                "a cat", settings={}, model="replicate/minimax/video-99"
            )

    def test_generate_video_sdk_success_returns_data_url(self):
        import sys
        import types

        payload = b"\x00\x00fake-mp4"

        class _FakeAgent:
            def __init__(self, *a, **k):
                pass

            def start(self, prompt, wait=True, output=None, **k):
                Path(output).write_bytes(payload)
                return payload

        fake_mod = types.ModuleType("praisonaiagents")
        fake_mod.VideoAgent = _FakeAgent
        saved = sys.modules.get("praisonaiagents")
        sys.modules["praisonaiagents"] = fake_mod
        try:
            res = self.sup.generate_video(
                "a cat", settings={}, model="openai/sora-2"
            )
        finally:
            if saved is not None:
                sys.modules["praisonaiagents"] = saved
            else:
                sys.modules.pop("praisonaiagents", None)

        self.assertIsNone(res["url"])
        self.assertTrue(res["data_url"].startswith("data:video/mp4;base64,"))
        self.assertTrue(Path(res["path"]).is_file())

    def test_generate_video_sdk_failure_raises(self):
        import sys
        import types

        class _Status:
            status = "failed"

        class _FakeAgent:
            def __init__(self, *a, **k):
                pass

            def start(self, prompt, wait=True, output=None, **k):
                return _Status()

        fake_mod = types.ModuleType("praisonaiagents")
        fake_mod.VideoAgent = _FakeAgent
        saved = sys.modules.get("praisonaiagents")
        sys.modules["praisonaiagents"] = fake_mod
        try:
            with self.assertRaises(RuntimeError):
                self.sup.generate_video(
                    "a cat", settings={}, model="openai/sora-2"
                )
        finally:
            if saved is not None:
                sys.modules["praisonaiagents"] = saved
            else:
                sys.modules.pop("praisonaiagents", None)

    def test_generate_image_requires_key(self):
        import os

        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with self.assertRaises(ValueError):
                self.sup.generate_image("a cat", settings={})
        finally:
            if old is not None:
                os.environ["OPENAI_API_KEY"] = old


class MiniMaxImageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="desktop-minimax-image-")
        self.addCleanup(self.tmp.cleanup)
        self.sup = media.MediaSupervisor(Path(self.tmp.name))
        self.env = patch.dict(os.environ, {"MINIMAX_API_KEY": "test-key"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_catalog_contains_image_model(self):
        self.assertIn(media.MINIMAX_IMAGE_MODEL, self.sup.capabilities()["image_models"])

    def test_h3_regional_requests_save_inline_png(self):
        image = b"generated-png"
        encoded = base64.b64encode(image).decode()
        for region, host, model in [
            ("global_en", "api.minimax.io", "MiniMax-H3-Image"),
            ("cn_zh", "api.minimax.cn", "MiniMax-H3-Image-Highspeed"),
        ]:
            model_id = f"minimax/{model}"
            self.assertIn(model_id, self.sup.capabilities()["image_models"])
            response = io.BytesIO(json.dumps({"data": [{"b64_json": encoded}]}).encode())
            with self.subTest(region=region), patch.dict(os.environ, {"MINIMAX_IMAGE_REGION": region}), patch(
                "media.urllib.request.urlopen", return_value=response,
            ) as request:
                result = self.sup.generate_image("a lighthouse", settings={}, model=model_id, size="2720x1536")
                request.assert_called_once()
                req = request.call_args.args[0]
                self.assertEqual(req.full_url, f"https://{host}/v1/images/generations")
                self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
                self.assertGreaterEqual(request.call_args.kwargs["timeout"], 600)
                self.assertEqual(json.loads(req.data), {
                    "model": model, "prompt": "a lighthouse", "size": "2720x1536",
                    "n": 1, "response_format": "b64_json", "output_format": "png",
                })
                self.assertEqual(Path(result["path"]).read_bytes(), image)
                self.assertEqual(result["data_url"], "data:image/png;base64," + encoded)

    def test_h3_http_failures_expose_image_or_request_errors(self):
        cases = [
            ({"error": {"message": "no image generated"}, "padding": "x" * 500,
              "data": [{"error": {"message": "output image failed content safety check"}}]},
             "output image failed content safety check"),
            ({"error": {"message": "invalid prompt"}}, "invalid prompt"),
        ]
        for payload, expected in cases:
            body = io.BytesIO(json.dumps(payload).encode())
            error = media.urllib.error.HTTPError("https://example.com", 422, "Rejected", {}, body)
            with self.subTest(expected=expected), patch("media.urllib.request.urlopen", side_effect=error) as request:
                with self.assertRaisesRegex(RuntimeError, expected):
                    self.sup.generate_image("a lighthouse", settings={}, model="minimax/MiniMax-H3-Image")
                request.assert_called_once()

    def test_h3_timeout_reports_unknown_outcome_without_repeating_request(self):
        for error in (TimeoutError(), media.urllib.error.URLError(TimeoutError())):
            with self.subTest(error=error), patch("media.urllib.request.urlopen", side_effect=error) as request:
                with self.assertRaisesRegex(RuntimeError, "outcome is unknown"):
                    self.sup.generate_image("a lighthouse", settings={}, model="minimax/MiniMax-H3-Image")
                request.assert_called_once()

    def test_h3_per_image_error_is_reported_without_retry_or_save(self):
        payload = {"data": [{"error": {"code": "1027", "message": "image rejected"}}]}
        with patch("media.urllib.request.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())) as request:
            with self.assertRaisesRegex(RuntimeError, "image rejected"):
                self.sup.generate_image("a lighthouse", settings={}, model="minimax/MiniMax-H3-Image")
            request.assert_called_once()
        self.assertEqual(list((self.sup.out / "images").iterdir()), [])

    def test_regional_requests_save_images_and_map_dimensions(self):
        image = b"generated-image"
        for region, endpoint in media.MINIMAX_IMAGE_ENDPOINTS.items():
            with self.subTest(region=region), patch.dict(os.environ, {"MINIMAX_IMAGE_REGION": region}):
                payload = {
                    "base_resp": {"status_code": 0},
                    "data": {"image_urls": ["https://example.com/generated.png"]},
                }
                with patch("media.urllib.request.urlopen", side_effect=[
                    io.BytesIO(json.dumps(payload).encode()), io.BytesIO(image),
                ]) as request:
                    result = self.sup.generate_image(
                        "a lighthouse", settings={"api_key": "unrelated-key"},
                        model=media.MINIMAX_IMAGE_MODEL, size="1792x1024",
                    )
                req = request.call_args_list[0].args[0]
                self.assertEqual(req.full_url, endpoint)
                self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
                self.assertEqual(json.loads(req.data), {
                    "model": media.MINIMAX_IMAGE_MODEL.split("/", 1)[1],
                    "prompt": "a lighthouse", "width": 1792, "height": 1024,
                    "n": 1, "response_format": "url",
                })
                self.assertEqual(Path(result["path"]).read_bytes(), image)
                self.assertEqual(result["url"], "https://example.com/generated.png")
                self.assertEqual(result["model"], media.MINIMAX_IMAGE_MODEL)
                self.assertEqual(result["data_url"], "data:image/png;base64," + base64.b64encode(image).decode())

    def test_base64_response_is_saved_without_download(self):
        image = b"generated-image"
        payload = {
            "base_resp": {"status_code": 0},
            "data": {"image_base64": [base64.b64encode(image).decode()]},
        }
        with patch("media.urllib.request.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())) as request:
            result = self.sup.generate_image("a lighthouse", settings={}, model=media.MINIMAX_IMAGE_MODEL)
        request.assert_called_once()
        self.assertEqual(Path(result["path"]).read_bytes(), image)
        self.assertIsNone(result["url"])

    def test_application_error_and_empty_output_fail_without_saving(self):
        for payload, message in [
            ({"base_resp": {"status_code": 1004, "status_msg": "Authentication failed"}}, "Authentication failed"),
            ({"base_resp": {"status_code": 0}, "data": {"image_urls": []}}, "returned no images"),
            ({"data": {}}, "generation failed"),
        ]:
            with self.subTest(payload=payload), patch("media.urllib.request.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())) as request:
                with self.assertRaisesRegex(RuntimeError, message):
                    self.sup.generate_image("a lighthouse", settings={}, model=media.MINIMAX_IMAGE_MODEL)
                request.assert_called_once()
        self.assertEqual(list((self.sup.out / "images").iterdir()), [])

    def test_malformed_payload_shapes_fail_without_saving(self):
        for payload in ["error", [1, 2, 3], {"base_resp": "error"}, {"base_resp": [1]},
                        {"base_resp": {"status_code": 0}, "data": [1]}]:
            with self.subTest(payload=payload), patch(
                "media.urllib.request.urlopen",
                return_value=io.BytesIO(json.dumps(payload).encode()),
            ):
                with self.assertRaises(RuntimeError):
                    self.sup.generate_image(
                        "a lighthouse", settings={}, model=media.MINIMAX_IMAGE_MODEL
                    )
        self.assertEqual(list((self.sup.out / "images").iterdir()), [])

    def test_empty_download_fails_without_saving(self):
        payload = {
            "base_resp": {"status_code": 0},
            "data": {"image_urls": ["https://example.com/generated.png"]},
        }
        with patch("media.urllib.request.urlopen", side_effect=[
            io.BytesIO(json.dumps(payload).encode()), io.BytesIO(b""),
        ]):
            with self.assertRaisesRegex(RuntimeError, "empty"):
                self.sup.generate_image(
                    "a lighthouse", settings={}, model=media.MINIMAX_IMAGE_MODEL
                )
        self.assertEqual(list((self.sup.out / "images").iterdir()), [])

    def test_key_loaded_from_praison_env_when_absent(self):
        import pathlib

        home = pathlib.Path(self.tmp.name)
        env_dir = home / ".praisonai"
        env_dir.mkdir(parents=True, exist_ok=True)
        (env_dir / ".env").write_text("MINIMAX_API_KEY=from-dotenv\n", encoding="utf-8")
        image = b"generated-image"
        payload = {
            "base_resp": {"status_code": 0},
            "data": {"image_base64": [base64.b64encode(image).decode()]},
        }
        with patch.dict(os.environ, {}, clear=True), \
                patch("pathlib.Path.home", return_value=home), \
                patch("media.urllib.request.urlopen",
                      return_value=io.BytesIO(json.dumps(payload).encode())) as request:
            result = self.sup.generate_image(
                "a lighthouse", settings={}, model=media.MINIMAX_IMAGE_MODEL
            )
        req = request.call_args_list[0].args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer from-dotenv")
        self.assertEqual(pathlib.Path(result["path"]).read_bytes(), image)

    def test_requires_dedicated_key(self):
        with patch.dict(os.environ, {}, clear=True), patch("media.urllib.request.urlopen") as request:
            with self.assertRaisesRegex(ValueError, "MINIMAX_API_KEY"):
                self.sup.generate_image("a lighthouse", settings={"api_key": "unrelated-key"}, model=media.MINIMAX_IMAGE_MODEL)
            request.assert_not_called()

    def test_unknown_region_is_rejected_before_request(self):
        with patch.dict(os.environ, {"MINIMAX_IMAGE_REGION": "unknown"}), patch("media.urllib.request.urlopen") as request:
            with self.assertRaisesRegex(ValueError, "MINIMAX_IMAGE_REGION"):
                self.sup.generate_image("a lighthouse", settings={}, model=media.MINIMAX_IMAGE_MODEL)
            request.assert_not_called()

    def test_invalid_sizes_and_models_are_rejected_before_request(self):
        with patch("media.urllib.request.urlopen") as request:
            for size in ("auto", "1x1024", "1025x1024", "4096x1024", "1024x1024x1024"):
                with self.subTest(size=size), self.assertRaises(ValueError):
                    self.sup.generate_image("a lighthouse", settings={}, model=media.MINIMAX_IMAGE_MODEL, size=size)
            with self.assertRaisesRegex(ValueError, "Unknown MiniMax image model"):
                self.sup.generate_image("a lighthouse", settings={}, model="minimax/unknown")
            request.assert_not_called()


def _artifact(content):
    return nullcontext(SimpleNamespace(
        status_code=200,
        raise_for_status=Mock(),
        iter_bytes=Mock(return_value=iter((content,))),
    ))


def _json_response(payload):
    return io.BytesIO(json.dumps(payload).encode())


class YirMediaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="desktop-yir-")
        self.addCleanup(self.tmp.cleanup)
        self.url_safety = SimpleNamespace(safe_stream=Mock(), UnsafeURLError=ValueError)
        optional_modules = {
            "httpx": SimpleNamespace(HTTPError=type("HTTPError", (Exception,), {})),
            "praisonaiagents.tools.url_safety": self.url_safety,
        }
        for patcher in (
            patch.dict(sys.modules, optional_modules),
            patch.dict(os.environ, {"YIR_API_KEY": "yir-key", "PRAISONAI_DESKTOP_VERSION": "1.2.3"}, clear=True),
            patch("pathlib.Path.home", return_value=Path(self.tmp.name)),
            patch("media.time.sleep"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sup = media.MediaSupervisor(Path(self.tmp.name))

    def test_image_job_is_submitted_polled_and_saved(self):
        image = b"generated-png"
        done = {"id": "job_1", "status": "succeeded",
                "result": {"files": [{"url": "https://files.example/a.png"}]}}
        with patch("media.urllib.request.urlopen", side_effect=[
            _json_response({"id": "job_1", "status": "queued"}),
            _json_response({"id": "job_1", "status": "running"}),
            _json_response(done),
        ]) as request, patch.object(
            self.url_safety, "safe_stream", return_value=_artifact(image)
        ) as stream:
            result = self.sup.generate_image(
                "a lighthouse", settings={}, model="yir/google/nano-banana-2", size="1792x1024"
            )
        submit, poll = request.call_args_list[0].args[0], request.call_args_list[1].args[0]
        self.assertEqual(submit.full_url, "https://gateway.yir.ai/v1/images/generations")
        self.assertEqual(submit.get_header("Authorization"), "Bearer yir-key")
        self.assertEqual(submit.get_header("User-agent"), "praisonai-desktop/1.2.3")
        self.assertTrue(submit.get_header("Idempotency-key"))
        self.assertEqual(json.loads(submit.data), {
            "model": "google/nano-banana-2",
            "input": {"type": "text", "prompt": "a lighthouse"},
            "parameters": {"aspect_ratio": "16:9"},
        })
        self.assertEqual(poll.full_url, "https://gateway.yir.ai/v1/jobs/job_1")
        self.assertEqual(poll.get_method(), "GET")
        self.assertEqual(poll.get_header("User-agent"), "praisonai-desktop/1.2.3")
        stream.assert_called_once_with("https://files.example/a.png", timeout=120, allow_local=False)
        self.assertEqual(result["provider_job_id"], "job_1")
        self.assertEqual(Path(result["path"]).read_bytes(), image)
        self.assertEqual(result["data_url"], "data:image/png;base64," + base64.b64encode(image).decode())
        self.assertIn("yir/google/nano-banana-2", self.sup.capabilities()["image_models"])

    def test_video_job_downloads_result(self):
        by_id = {m["id"]: m for m in self.sup.list_video_models()}
        self.assertTrue(by_id["yir/bytedance/seedance-2.0-mini"]["configured"])
        done = {"id": "job_2", "status": "succeeded",
                "result": {"files": [{"url": "https://files.example/v.mp4"}]}}
        with patch("media.urllib.request.urlopen", side_effect=[
            _json_response(done),
        ]) as request, patch.object(
            self.url_safety, "safe_stream", return_value=_artifact(b"mp4-bytes")
        ) as stream:
            result = self.sup.generate_video("a drone shot", settings={}, model="yir/bytedance/seedance-2.0-mini")
        submit = request.call_args_list[0].args[0]
        self.assertEqual(submit.full_url, "https://gateway.yir.ai/v1/videos/generations")
        self.assertEqual(json.loads(submit.data)["model"], "bytedance/seedance-2.0-mini")
        stream.assert_called_once_with("https://files.example/v.mp4", timeout=300, allow_local=False)
        self.assertEqual(result["provider_job_id"], "job_2")
        self.assertEqual(Path(result["path"]).read_bytes(), b"mp4-bytes")
        self.assertEqual(result["data_url"], "data:video/mp4;base64," + base64.b64encode(b"mp4-bytes").decode())

    def test_video_model_is_configured_from_praison_env(self):
        env_dir = Path(self.tmp.name) / ".praisonai"
        env_dir.mkdir()
        (env_dir / ".env").write_text("OPENAI_API_KEY=\nYIR_API_KEY=from-dotenv\n", encoding="utf-8")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "live-key"}, clear=True):
            sup = media.MediaSupervisor(Path(self.tmp.name))
            by_id = {m["id"]: m for m in sup.list_video_models()}
            self.assertTrue(by_id["yir/bytedance/seedance-2.0-mini"]["configured"])
            self.assertEqual(os.environ["OPENAI_API_KEY"], "live-key")
            self.assertNotIn("YIR_API_KEY", os.environ)
            (env_dir / ".env").unlink()
            by_id = {m["id"]: m for m in sup.list_video_models()}
            self.assertFalse(by_id["yir/bytedance/seedance-2.0-mini"]["configured"])

    def test_dotenv_rotation_ignores_the_copy_loaded_by_channels(self):
        import bots

        env_file = Path(self.tmp.name) / ".praisonai" / ".env"
        env_file.parent.mkdir()
        env_file.write_text("YIR_API_KEY=previous-value\n", encoding="utf-8")
        with patch.dict(os.environ, {}, clear=True):
            bots.load_dotenv_file(env_file)
            sup = media.MediaSupervisor(Path(self.tmp.name), inherited_yir_key="")
            self.assertEqual(os.environ["YIR_API_KEY"], "previous-value")
            self.assertEqual(sup._yir_key(), "previous-value")
            env_file.write_text("YIR_API_KEY=current-value\n", encoding="utf-8")
            done = {"id": "job", "status": "succeeded",
                    "result": {"files": [{"url": "https://files.example/a.png"}]}}
            with patch("media.urllib.request.urlopen", return_value=_json_response(done)) as request, \
                    patch.object(self.url_safety, "safe_stream", return_value=_artifact(b"png")):
                sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
            self.assertEqual(request.call_args.args[0].get_header("Authorization"), "Bearer current-value")

            env_file.unlink()
            with patch("media.urllib.request.urlopen") as request, \
                    self.assertRaisesRegex(ValueError, "YIR_API_KEY"):
                sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
            request.assert_not_called()

    def test_older_sdk_stops_image_and_video_before_submission(self):
        old_sdk = SimpleNamespace(UnsafeURLError=ValueError)
        with patch.dict(sys.modules, {"praisonaiagents.tools.url_safety": old_sdk}), patch(
            "media.urllib.request.urlopen"
        ) as request:
            for generate, model in (
                (self.sup.generate_image, "yir/openai/gpt-image-2"),
                (self.sup.generate_video, "yir/bytedance/seedance-2.0-mini"),
            ):
                with self.subTest(model=model), self.assertRaisesRegex(
                    RuntimeError, "praisonaiagents.*1[.]8[.]8"
                ):
                    generate("a lighthouse", settings={}, model=model)
            request.assert_not_called()

    def test_retry_without_job_id_keeps_charge_warning(self):
        with patch("media.urllib.request.urlopen", side_effect=[
            TimeoutError("timed out"), _json_response({"status": "queued"}),
        ]) as submit, self.assertRaisesRegex(
            RuntimeError, "no job id.*may still have accepted the job"
        ):
            self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
        self.assertEqual(submit.call_count, 2)

    def test_download_retry_does_not_submit_another_job(self):
        done = {"id": "job_3", "status": "succeeded",
                "result": {"files": [{"url": "https://files.example/a.png"}]}}
        with patch("media.urllib.request.urlopen", return_value=_json_response(done)) as submit, patch.object(
            self.url_safety, "safe_stream",
            side_effect=[TimeoutError("timed out"), _artifact(b"png")],
        ) as stream:
            result = self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(stream.call_count, 2)
        self.assertEqual(result["provider_job_id"], "job_3")
        self.assertEqual(Path(result["path"]).read_bytes(), b"png")

    def test_timed_out_submission_reuses_its_idempotency_key(self):
        done = {"id": "job_4", "status": "succeeded",
                "result": {"files": [{"url": "https://files.example/a.png"}]}}
        with patch("media.urllib.request.urlopen", side_effect=[
            media.urllib.error.URLError(TimeoutError("timed out")), _json_response(done),
        ]) as submit, patch.object(
            self.url_safety, "safe_stream", return_value=_artifact(b"png")
        ):
            self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
        first, retry = (call.args[0] for call in submit.call_args_list)
        self.assertTrue(first.get_header("Idempotency-key"))
        self.assertEqual(first.get_header("Idempotency-key"), retry.get_header("Idempotency-key"))
        self.assertEqual(first.data, retry.data)

    def test_artifact_limit_preserves_job_id_and_leaves_no_file(self):
        done = {"id": "job_5", "status": "succeeded",
                "result": {"files": [{"url": "https://files.example/a.png"}]}}
        with patch("media.YIR_ARTIFACT_LIMIT", 2, create=True), patch(
            "media.urllib.request.urlopen", return_value=_json_response(done)
        ), patch.object(self.url_safety, "safe_stream", return_value=_artifact(b"png")):
            with self.assertRaisesRegex(RuntimeError, "job_5.*size limit"):
                self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
        self.assertEqual(list((self.sup.out / "images").iterdir()), [])

    def test_uncertain_submit_failure_warns_about_charge(self):
        for error in (media.urllib.error.URLError(TimeoutError("timed out")),
                      media.urllib.error.HTTPError("https://gateway.yir.ai", 502, "Bad Gateway", {}, io.BytesIO(b""))):
            with self.subTest(error=error), patch("media.urllib.request.urlopen", side_effect=error), \
                    self.assertRaisesRegex(RuntimeError, "may still have accepted the job"):
                self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")

    def test_truncated_poll_response_keeps_job_id(self):
        with patch("media.urllib.request.urlopen", side_effect=[
            _json_response({"id": "job_9", "status": "queued"}), io.BytesIO(b'{"id": "job_9", "sta'),
        ]), self.assertRaisesRegex(RuntimeError, "job job_9 may still complete and be charged"):
            self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")

    def test_cut_short_bodies_keep_job_id_and_charge_warning(self):
        class _CutShort(io.BytesIO):
            def read(self, *args):
                raise http.client.IncompleteRead(b'{"id"', 100)

        with patch("media.urllib.request.urlopen", side_effect=[
            _json_response({"id": "job_9", "status": "queued"}), _CutShort(),
        ]), self.assertRaisesRegex(RuntimeError, "job job_9 may still complete and be charged"):
            self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
        error = media.urllib.error.HTTPError("https://gateway.yir.ai", 502, "Bad Gateway", {}, _CutShort())
        with patch("media.urllib.request.urlopen", side_effect=error), \
                self.assertRaisesRegex(RuntimeError, "may still have accepted the job"):
            self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")

    def test_poll_failure_keeps_job_id_and_charge_warning(self):
        error = media.urllib.error.URLError(TimeoutError("timed out"))
        with patch("media.urllib.request.urlopen", side_effect=[
            _json_response({"id": "job_9", "status": "queued"}), error,
        ]), self.assertRaisesRegex(RuntimeError, "job job_9 may still complete and be charged"):
            self.sup.generate_video("a drone shot", settings={}, model="yir/bytedance/seedance-2.0-mini")

    def test_failed_and_empty_jobs_raise_without_saving(self):
        for job, message in [
            ({"id": "j", "status": "failed", "error": {"code": "YIR_INPUT_REJECTED", "message": "prompt rejected"}},
             "failed: prompt rejected"),
            ({"id": "j", "status": "succeeded", "result": {"files": []}}, "returned no files"),
            ({"status": "queued"}, "no job id"),
        ]:
            with self.subTest(job=job), patch("media.urllib.request.urlopen", return_value=_json_response(job)),                     self.assertRaisesRegex(RuntimeError, message):
                self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
        self.assertEqual(list((self.sup.out / "images").iterdir()), [])

    def test_http_error_message_is_surfaced(self):
        body = io.BytesIO(json.dumps({"error": {"code": "YIR_UNAUTHORIZED", "message": "invalid key"}}).encode())
        error = media.urllib.error.HTTPError("https://gateway.yir.ai", 401, "Unauthorized", {}, body)
        with patch("media.urllib.request.urlopen", side_effect=error), self.assertRaisesRegex(RuntimeError, "invalid key"):
            self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")

    def test_unfinished_job_reports_possible_charge(self):
        with patch("media.urllib.request.urlopen", return_value=_json_response({"id": "j", "status": "running"})),                 patch("media.time.monotonic", side_effect=[0, 1000]),                 self.assertRaisesRegex(RuntimeError, "may still complete and be charged"):
            self.sup.generate_video("a drone shot", settings={}, model="yir/bytedance/seedance-2.0-mini")

    def test_key_size_and_model_are_checked_before_request(self):
        with patch("media.urllib.request.urlopen") as request:
            with self.assertRaisesRegex(ValueError, "Unknown Yir image model"):
                self.sup.generate_image("a lighthouse", settings={}, model="yir/unknown")
            with self.assertRaisesRegex(ValueError, "size must be one of"):
                self.sup.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2", size="512x512")
            unconfigured = media.MediaSupervisor(Path(self.tmp.name), inherited_yir_key="")
            with self.assertRaisesRegex(ValueError, "YIR_API_KEY"):
                unconfigured.generate_image("a lighthouse", settings={}, model="yir/openai/gpt-image-2")
            request.assert_not_called()


class HaryAIMediaTests(unittest.TestCase):
    MODEL = "haryai/doubao-seedance-2-6-flash-261215"
    CREATED = {"id": "task_1"}
    RUNNING = {"id": "task_1", "status": "running"}
    DONE = {"id": "task_1", "status": "succeeded", "content": {"video_url": "https://api.haryai.com/files/task_1.mp4"}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="desktop-haryai-")
        self.addCleanup(self.tmp.cleanup)
        self.http_error = type("HTTPError", (Exception,), {})
        self.stream = Mock(side_effect=lambda *_, **__: _artifact(b"mp4-bytes"))
        self.clock = 0
        for patcher in (
            patch.dict(sys.modules, {
                "httpx": SimpleNamespace(HTTPError=self.http_error),
                "praisonaiagents.tools.url_safety": SimpleNamespace(safe_stream=self.stream),
            }),
            patch.dict(os.environ, {"HARYAI_API_KEY": "haryai-key"}, clear=True),
            patch("pathlib.Path.home", return_value=Path(self.tmp.name)),
            patch("media.time.monotonic", side_effect=lambda: self.clock),
            patch("media.time.sleep", side_effect=self._sleep),
            patch.dict(media.HARYAI_PENDING, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sup = media.MediaSupervisor(Path(self.tmp.name))

    def _sleep(self, seconds):
        self.clock += seconds

    def _generate(self, *answers):
        """Run one generation against these answers. Return its result or error, and the requests it sent."""
        answers = [_json_response(a) if isinstance(a, dict) else a for a in answers]
        with patch("media.urllib.request.urlopen", side_effect=answers) as request:
            try:
                outcome = self.sup.generate_video("a drone shot", settings={}, model=self.MODEL)
            except (ValueError, RuntimeError) as exc:
                outcome = exc
        return outcome, [call.args[0] for call in request.call_args_list]

    @staticmethod
    def _refusal(code, message="Say no"):
        body = json.dumps({"error": {"code": "some_code", "message": message}}).encode()
        return media.urllib.error.HTTPError("https://api.haryai.com", code, "Error", {}, io.BytesIO(body))

    def test_clip_is_submitted_polled_and_saved(self):
        result, (submit, *polls) = self._generate(self.CREATED, self.RUNNING, self.DONE)
        self.assertEqual((submit.get_method(), submit.full_url),
                         ("POST", "https://api.haryai.com/api/v3/contents/generations/tasks"))
        self.assertEqual(json.loads(submit.data), {
            "model": "doubao-seedance-2-6-flash-261215", "content": [{"type": "text", "text": "a drone shot"}],
            "resolution": "720p", "ratio": "16:9", "duration": 5,
        })
        self.assertEqual([(p.get_method(), p.full_url) for p in polls], [("GET", submit.full_url + "/task_1")] * 2)
        for request in (submit, *polls):
            # urllib copies request.headers to a redirect's target, never these.
            self.assertEqual(request.unredirected_hdrs["Authorization"], "Bearer haryai-key")
            self.assertNotIn("Authorization", request.headers)
        self.stream.assert_called_once_with(self.DONE["content"]["video_url"], timeout=300, allow_local=False)
        self.assertEqual(result["provider_job_id"], "task_1")
        self.assertEqual(Path(result["path"]).read_bytes(), b"mp4-bytes")
        self.assertEqual(media.HARYAI_PENDING, {})
        self.assertEqual(media.LOOPLING_RUNNING, {})

    def test_models_read_the_current_key(self):
        def configured():
            return {m["configured"] for m in self.sup.list_video_models() if m["provider"] == "haryai"}

        # Last in the picker: the tab preselects the first configured model.
        self.assertEqual([m["id"] for m in media.VIDEO_MODELS[-2:]], [self.MODEL, "haryai/doubao-seedance-2-6-261215"])
        self.assertEqual(configured(), {True})
        env_file = Path(self.tmp.name) / ".praisonai" / ".env"
        env_file.parent.mkdir()
        env_file.write_text("HARYAI_API_KEY=from-dotenv\n", encoding="utf-8")
        self.sup = media.MediaSupervisor(Path(self.tmp.name), inherited_haryai_key="")
        self.assertEqual(configured(), {True})
        env_file.write_text("", encoding="utf-8")
        self.assertEqual(configured(), {False})
        error, requests = self._generate()
        self.assertRegex(str(error), "HARYAI_API_KEY")
        self.assertEqual(requests, [])

    def test_refusal_is_final_and_unknown_outcome_warns_about_a_charge(self):
        for code in (400, 401, 402, 403, 429):
            with self.subTest(code=code):
                error, requests = self._generate(self._refusal(code))
                self.assertEqual((str(error), len(requests)), ("HaryAI: Say no", 1))
        for answer in (self._refusal(502), TimeoutError("timed out"), io.BytesIO(b"<html>")):
            with self.subTest(answer=answer):
                error, requests = self._generate(answer)
                self.assertRegex(str(error), "may have started and may be charged")
                self.assertEqual(len(requests), 1)
        self.assertEqual(media.HARYAI_PENDING, {})

    def test_unsaved_clip_is_collected_without_a_new_order(self):
        with patch("media.HARYAI_WAIT_SECONDS", 15):
            late, _ = self._generate(self.CREATED, *[self.RUNNING] * 10)
        self.assertRegex(str(late), "task_1 is not finished.*same model, prompt and API key")
        offline, requests = self._generate(*[media.urllib.error.URLError("offline")] * 6)
        self.assertRegex(str(offline), "task_1 may still finish.*same model, prompt and API key")
        self.assertEqual({r.get_method() for r in requests}, {"GET"})
        self.stream.side_effect = self.http_error("503 for " + self.DONE["content"]["video_url"])
        unsaved, _ = self._generate(self.DONE)
        self.assertRegex(str(unsaved), "task_1 is ready but was not saved")
        self.assertNotIn("files/", str(unsaved))
        self.stream.side_effect = [_artifact(b"mp4-bytes")]
        result, (poll,) = self._generate(self.DONE)
        self.assertEqual((poll.get_method(), result["provider_job_id"]), ("GET", "task_1"))

    def test_a_missing_task_or_expired_link_does_not_block_the_next_clip(self):
        gone, _ = self._generate(self.CREATED, self._refusal(404, "Task not found"))
        self.assertRegex(str(gone), "Task not found.*no longer has task task_1")
        self.assertEqual(media.HARYAI_PENDING, {})
        expired = _artifact(b"")
        expired.enter_result.status_code = 404
        self.stream.side_effect = [expired]
        late, _ = self._generate(self.CREATED, self.DONE)
        self.assertRegex(str(late), "link of HaryAI task task_1 has expired")
        self.assertEqual(media.HARYAI_PENDING, {})

    def test_failed_task_is_not_charged_and_not_repeated(self):
        for error, reason in (({"code": "x", "message": "The render stopped."}, "The render stopped"), (None, "no reason given")):
            with self.subTest(error=error):
                failed = {"id": "task_1", "status": "failed", "error": error}
                outcome, _ = self._generate(self.CREATED, failed)
                self.assertRegex(str(outcome), f"failed, not charged: {reason}")
                self.assertEqual(media.HARYAI_PENDING, {})

    def test_missing_package_is_named_before_any_order(self):
        with patch.dict(sys.modules, {"praisonaiagents.tools.url_safety": None}):
            error, requests = self._generate()
        self.assertRegex(str(error), "Update the Desktop engine")
        self.assertEqual(requests, [])


class LooplingMediaTests(unittest.TestCase):
    MODEL = "loopling/seedance-2.6-flash"
    QUEUED = {
        "id": "vgen_1", "object": "video.generation", "status": "queued", "model": "seedance-2.6-flash",
        "created_at": "2026-12-23T08:00:00.000Z", "estimated_seconds": 138, "deadline_at": "2026-12-23T08:30:00.000Z",
    }
    DONE = {
        "id": "vgen_1", "object": "video.generation", "status": "succeeded", "usd_payg_charged": 0.4,
        "video": {"url": "https://files.example/vgen_1.mp4?signature=x", "content_type": "video/mp4"},
    }
    NOW = 1798012800  # 2026-12-23T08:00:00Z

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="desktop-loopling-")
        self.addCleanup(self.tmp.cleanup)
        self.http_error = type("HTTPError", (Exception,), {})
        self.stream = Mock(side_effect=lambda *_, **__: _artifact(b"mp4-bytes"))
        self.clock = self.NOW
        for patcher in (
            patch.dict(sys.modules, {
                "httpx": SimpleNamespace(HTTPError=self.http_error),
                "praisonaiagents.tools.url_safety": SimpleNamespace(safe_stream=self.stream),
            }),
            patch.dict(os.environ, {"LOOPLING_API_KEY": "loopling-key"}, clear=True),
            patch("pathlib.Path.home", return_value=Path(self.tmp.name)),
            patch("media.time.time", side_effect=lambda: self.clock),
            patch("media.time.sleep", side_effect=self._sleep),
            patch.dict(media.LOOPLING_PENDING, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sup = media.MediaSupervisor(Path(self.tmp.name))

    def _sleep(self, seconds):
        self.clock += seconds

    def _generate(self, *answers):
        """Run one generation against these answers. Return its result or error, and the requests it sent."""
        answers = [_json_response(a) if isinstance(a, dict) else a for a in answers]
        with patch("media.urllib.request.urlopen", side_effect=answers) as request:
            try:
                outcome = self.sup.generate_video("a drone shot", settings={}, model=self.MODEL)
            except (ValueError, RuntimeError) as exc:
                outcome = exc
        return outcome, [call.args[0] for call in request.call_args_list]

    @staticmethod
    def _refusal(code, message="Say no", envelope=True):
        body = json.dumps({"error": {"type": "some_error", "code": "some_code", "message": message}}) if envelope else "<html>"
        return media.urllib.error.HTTPError("https://loopling.ai", code, "Error", {}, io.BytesIO(body.encode()))

    @staticmethod
    def _key(request):
        return request.get_header("Idempotency-key")

    def test_clip_is_submitted_polled_and_saved(self):
        result, (submit, *polls) = self._generate(self.QUEUED, {**self.QUEUED, "status": "running"}, self.DONE)
        self.assertEqual(submit.full_url, "https://loopling.ai/v1/video/generations")
        self.assertEqual(submit.get_method(), "POST")
        self.assertEqual(json.loads(submit.data), {
            "model": "seedance-2.6-flash", "prompt": "a drone shot", "resolution": "720p", "duration": 5,
            "aspect_ratio": "16:9", "metadata": {"client": "praisonai"},
        })
        self.assertTrue(self._key(submit))
        for poll in polls:
            self.assertEqual((poll.get_method(), poll.full_url), ("GET", submit.full_url + "/vgen_1"))
            self.assertIsNone(self._key(poll))
        for request in (submit, *polls):
            # urllib copies request.headers to a redirect's target, never these.
            self.assertEqual(request.unredirected_hdrs["Authorization"], "Bearer loopling-key")
            self.assertNotIn("Authorization", request.headers)
        self.stream.assert_called_once_with(self.DONE["video"]["url"], timeout=300, allow_local=False)
        self.assertEqual(result["provider_job_id"], "vgen_1")
        self.assertEqual(Path(result["path"]).read_bytes(), b"mp4-bytes")
        self.assertTrue(result["data_url"].startswith("data:video/mp4;base64,"))

    def test_models_follow_the_others_and_read_the_current_key(self):
        def configured():
            return {m["configured"] for m in self.sup.list_video_models() if m["provider"] == "loopling"}

        providers = [m["provider"] for m in media.VIDEO_MODELS if m["provider"] != "haryai"]
        self.assertEqual(providers[-3:], ["loopling"] * 3)
        self.assertNotIn("loopling", providers[:-3])
        self.assertEqual(configured(), {True})
        env_file = Path(self.tmp.name) / ".praisonai" / ".env"
        env_file.parent.mkdir()
        env_file.write_text("LOOPLING_API_KEY=from-dotenv\n", encoding="utf-8")
        # Channels copies the file's key into the environment. It must not outlive the file's own.
        self.sup = media.MediaSupervisor(Path(self.tmp.name), inherited_loopling_key="")
        self.assertEqual(configured(), {True})
        env_file.write_text("", encoding="utf-8")
        self.assertEqual(configured(), {False})
        error, requests = self._generate()
        self.assertRegex(str(error), "LOOPLING_API_KEY")
        self.assertEqual(requests, [])

    def test_unknown_outcome_is_collected_with_the_same_key(self):
        cut_short = Mock(__enter__=Mock(return_value=Mock(read=Mock(side_effect=http.client.IncompleteRead(b"{")))), __exit__=Mock(return_value=False))
        for answer in (TimeoutError("timed out"), media.urllib.error.URLError("reset"), cut_short, io.BytesIO(b"<html>"),
                       self._refusal(409), self._refusal(500), self._refusal(502, envelope=False)):
            with self.subTest(answer=answer):
                error, (lost,) = self._generate(answer)
                self.assertRegex(str(error), "may still render and be charged.*same model, prompt and API key")
                # Two first requests at once can each build a supervisor.
                self.sup = media.MediaSupervisor(Path(self.tmp.name))
                # A refusal of the repeat says nothing about the first submission.
                error, (refused,) = self._generate(self._refusal(402))
                self.assertRegex(str(error), "Say no.*may still render and be charged")
                result, (repeat, _) = self._generate(self.QUEUED, self.DONE)
                self.assertEqual(result["provider_job_id"], "vgen_1")
                self.assertEqual({self._key(lost)}, {self._key(refused), self._key(repeat)})
                self.assertEqual(lost.data, repeat.data)
                _, (another,) = self._generate(self.DONE)
                self.assertNotEqual(self._key(another), self._key(repeat))

    def test_refusal_is_final_and_shows_the_message(self):
        for code in (400, 401, 402, 403, 404, 422, 429, 502, 503):
            with self.subTest(code=code):
                error, (first,) = self._generate(self._refusal(code, "x" * 500))
                self.assertEqual(str(error), f"loopling: {'x' * 400} (some_error)")
                _, (second,) = self._generate(self.DONE)
                self.assertNotEqual(self._key(first), self._key(second))

    def test_failed_download_is_collected_without_a_new_clip(self):
        folder = Path(self.tmp.name) / media.OUTPUT_ROOT / "videos"
        with patch("media.YIR_ARTIFACT_LIMIT", 65536):
            for failure in (self.http_error("503 for " + self.DONE["video"]["url"]), [_artifact(b"")], [_artifact(b"x" * 65537)]):
                with self.subTest(failure=failure):
                    self.stream.side_effect = failure
                    error, (first,) = self._generate(self.DONE)
                    self.assertRegex(str(error), "vgen_1 is ready but was not saved.*same model, prompt and API key")
                    self.assertNotIn("signature", str(error))
                    self.assertEqual(list(folder.iterdir()), [])
                    self.stream.side_effect = [_artifact(b"mp4-bytes")]
                    result, (second,) = self._generate(self.DONE)
                    self.assertEqual(self._key(first), self._key(second))
                    Path(result["path"]).unlink()

    def test_half_a_file_is_not_left_behind(self):
        write_bytes = Path.write_bytes

        def full_disk(path, raw):
            self.assertEqual(path.parent.name, "videos")  # it may be a link to another disk, where no rename reaches
            write_bytes(path, raw[:3])
            raise OSError("No space left on device")

        with patch.object(Path, "write_bytes", full_disk):
            error, (first,) = self._generate(self.DONE)
        self.assertRegex(str(error), "vgen_1 is ready but was not saved.*same model, prompt and API key")
        self.assertEqual([p for p in self.sup.out.rglob("*") if p.is_file()], [])
        with patch.object(Path, "write_bytes", full_disk), patch.object(Path, "unlink", side_effect=PermissionError("busy")):
            with self.assertRaisesRegex(OSError, "No space left"):
                self.sup._save_video(b"mp4-bytes", model=self.MODEL, prompt="a drone shot", job_id="vgen_1")
        self.assertEqual(self.sup.list_recent("video"), [])
        _, (second,) = self._generate(self.DONE)
        self.assertEqual(self._key(first), self._key(second))

    def test_the_same_request_meanwhile_waits_for_that_clip(self):
        joined, others = threading.Event(), []

        class Watched(media.Future):
            def result(self, timeout=None):
                joined.set()
                return super().result(timeout)

        def again_in_another_window(seconds):
            if not others:
                other = media.MediaSupervisor(Path(self.tmp.name))
                others.append(pool.submit(other.generate_video, "a drone shot", settings={}, model=self.MODEL))
                self.assertTrue(joined.wait(10))
            self._sleep(seconds)

        for ending in ([self.DONE], [{"id": "vgen_1", "status": "failed"}], [self._refusal(401) for _ in range(6)]):
            joined.clear()
            others.clear()
            with self.subTest(ending=ending), ThreadPoolExecutor(1) as pool, patch("media.Future", Watched), \
                    patch("media.time.sleep", side_effect=again_in_another_window):
                outcome, (order, *polls) = self._generate(self.QUEUED, *ending)
                self.assertIs(others[0].exception(10) or others[0].result(), outcome)
                self.assertEqual([self._key(poll) for poll in polls], [None] * len(ending))
                self.assertEqual(media.LOOPLING_RUNNING, {})
        _, (repeat,) = self._generate(self.DONE)
        self.assertEqual(self._key(order), self._key(repeat))

    def test_missing_package_is_named_before_any_order(self):
        with patch.dict(sys.modules, {"praisonaiagents.tools.url_safety": None}):
            error, requests = self._generate()
        self.assertRegex(str(error), "Update the Desktop engine")
        self.assertEqual(requests, [])

    def test_ended_without_a_clip_is_not_charged_and_not_repeated(self):
        for status, extra in (("failed", {"error": {"code": "provider_failed", "message": "The render did not finish."}}), ("cancelled", {})):
            with self.subTest(status=status):
                error, (first, _) = self._generate(self.QUEUED, {"id": "vgen_1", "status": status, **extra})
                self.assertRegex(str(error), f"{status}, not charged: (The render did not finish|no reason given)")
                _, (second,) = self._generate(self.DONE)
                self.assertNotEqual(self._key(first), self._key(second))
        self.assertEqual(self.stream.call_count, 2)

    def test_missing_deadline_stops_polling_and_keeps_the_idempotency_key(self):
        no_deadline = {**self.QUEUED, "deadline_at": None}
        with patch("media.time.monotonic", side_effect=lambda: self.clock), \
             patch("media.LOOPLING_FALLBACK_WAIT_SECONDS", 15):
            outcome, (first, *polls) = self._generate(no_deadline, *[no_deadline] * 5)
        self.assertIsInstance(outcome, RuntimeError)
        self.assertRegex(str(outcome), "vgen_1.*stopped waiting.*same model, prompt and API key")
        self.assertEqual(len(polls), 1)
        result, (retry,) = self._generate(self.DONE)
        self.assertEqual(result["provider_job_id"], "vgen_1")
        self.assertEqual(self._key(first), self._key(retry))

    def test_non_numeric_estimate_uses_the_normal_poll_interval(self):
        queued = {**self.QUEUED, "estimated_seconds": "unknown"}
        outcome, requests = self._generate(queued, self.DONE)
        self.assertEqual(outcome["provider_job_id"], "vgen_1")
        self.assertEqual(self.clock - self.NOW, 5)
        self.assertEqual(len(requests), 2)

    def test_string_shaped_failure_is_reported_as_a_failed_clip(self):
        failed = {"id": "vgen_1", "status": "failed", "error": "The render stopped."}
        outcome, requests = self._generate(self.QUEUED, failed)
        self.assertIsInstance(outcome, RuntimeError)
        self.assertRegex(str(outcome), "failed, not charged: The render stopped")
        self.assertEqual(len(requests), 2)

    def test_polling_outlasts_errors_and_follows_a_later_deadline(self):
        later = {**self.QUEUED, "status": "running", "deadline_at": "2026-12-23T10:00:00.000Z"}
        hiccup = media.urllib.error.URLError("offline")
        result, requests = self._generate(self.QUEUED, *[hiccup] * 5, *[later] * 400, self.DONE)
        self.assertEqual(result["provider_job_id"], "vgen_1")
        self.assertGreater(self.clock - self.NOW, 3600)
        self.assertEqual(sum(bool(self._key(r)) for r in requests), 1)

    def test_abandoned_wait_names_the_clip_and_collects_it_later(self):
        lost, (first, *_) = self._generate(self.QUEUED, *[self._refusal(401) for _ in range(6)])
        self.assertRegex(str(lost), "Say no.*vgen_1 may still finish and be charged.*same model, prompt and API key")
        late, (second, *_) = self._generate(self.QUEUED, *[self.QUEUED] * 500)
        self.assertRegex(str(late), "vgen_1 is past its deadline.*same model, prompt and API key")
        self.assertGreaterEqual(self.clock - self.NOW, 31 * 60)
        result, (third,) = self._generate(self.DONE)
        self.assertEqual(result["provider_job_id"], "vgen_1")
        self.assertEqual({self._key(first)}, {self._key(second), self._key(third)})


if __name__ == "__main__":
    unittest.main()
