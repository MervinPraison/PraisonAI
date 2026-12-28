"""Image and video generation for the desktop engine."""

from __future__ import annotations

import base64
import contextlib
import http.client
import itertools
import json
import os
import pathlib
import time
import urllib.parse
import urllib.error
import urllib.request
import uuid
from concurrent.futures import Future
from datetime import datetime

OUTPUT_ROOT = "media-output"

MINIMAX_IMAGE_MODEL = "minimax/image-01"
MINIMAX_H3_IMAGE_MODELS = ("minimax/MiniMax-H3-Image", "minimax/MiniMax-H3-Image-Highspeed")
MINIMAX_H3_IMAGE_ENDPOINTS = {
    "global_en": "https://api.minimax.io/v1/images/generations",
    "cn_zh": "https://api.minimax.cn/v1/images/generations",
}
MINIMAX_IMAGE_ENDPOINTS = {
    "global_en": "https://api.minimax.io/v1/image_generation",
    "cn_zh": "https://api.minimaxi.com/v1/image_generation",
}

YIR_API_BASE = "https://gateway.yir.ai/v1"
YIR_ARTIFACT_LIMIT = 128 * 1024 * 1024
YIR_IMAGE_MODELS = ("yir/google/nano-banana-2", "yir/openai/gpt-image-2")
# Yir image models take an aspect ratio rather than exact pixels.
YIR_ASPECT_RATIOS = {"1024x1024": "1:1", "1792x1024": "16:9", "1024x1792": "9:16"}

HARYAI_VIDEO_API = "https://api.haryai.com/api/v3/contents/generations/tasks"
HARYAI_WAIT_SECONDS = 45 * 60
# By (key, model, prompt): the task of a clip that was started and is not saved yet.
HARYAI_PENDING: dict[tuple[str, str, str], str] = {}

LOOPLING_VIDEO_API = "https://loopling.ai/v1/video/generations"
LOOPLING_FALLBACK_WAIT_SECONDS = 30 * 60
# Both by (key, model, prompt): the request making that clip now, and the Idempotency-Key of a clip whose outcome is open.
LOOPLING_RUNNING: dict[tuple[str, str, str], Future] = {}
LOOPLING_PENDING: dict[tuple[str, str, str], str] = {}

# Video model catalog. Each entry declares the env key that unlocks it, so the
# desktop can show a model picker instead of the old hardcoded Replicate path.
# Replicate stays a preset (not the sole path); SDK providers route through
# praisonaiagents.VideoAgent, so the engine never reimplements provider HTTP.
VIDEO_MODELS = [
    {
        "id": "replicate/minimax/video-01",
        "display_name": "MiniMax video-01 (Replicate)",
        "provider": "replicate",
        "env": ("REPLICATE_API_TOKEN", "REPLICATE_API_KEY"),
    },
    {
        "id": "openai/sora-2",
        "display_name": "OpenAI Sora 2",
        "provider": "openai",
        "env": ("OPENAI_API_KEY",),
    },
    {
        "id": "gemini/veo-3.1-lite-generate-preview",
        "display_name": "Google Veo 3.1 Lite",
        "provider": "gemini",
        "env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    },
    {
        "id": "gemini/veo-3.1-generate-preview",
        "display_name": "Google Veo 3.1",
        "provider": "gemini",
        "env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    },
    {
        "id": "yir/bytedance/seedance-2.0-mini",
        "display_name": "Seedance 2.0 Mini (Yir)",
        "provider": "yir",
        "env": ("YIR_API_KEY",),
    },
    *(
        {"id": f"loopling/{model}", "display_name": f"{name} (loopling)", "provider": "loopling", "env": ("LOOPLING_API_KEY",)}
        for model, name in (("seedance-2.6-flash", "Seedance 2.6 Flash"), ("kling-4.0", "Kling 4.0"), ("happywan", "HappyWan"))
    ),
    *(
        {"id": f"haryai/{model}", "display_name": f"{name} (HaryAI)", "provider": "haryai", "env": ("HARYAI_API_KEY",)}
        for model, name in (("doubao-seedance-2-6-flash-261215", "Seedance 2.6 Flash"), ("doubao-seedance-2-6-261215", "Seedance 2.6"))
    ),
]


class MediaSupervisor:
    """Generate images and optional video from settings/env keys."""

    def __init__(self, home: pathlib.Path, *, inherited_yir_key: str | None = None, inherited_loopling_key: str | None = None,
                 inherited_haryai_key: str | None = None):
        self.home = home
        if inherited_yir_key is None:
            inherited_yir_key = os.environ.get("YIR_API_KEY", "")
        self._inherited_yir_key = inherited_yir_key.strip()
        if inherited_loopling_key is None:
            inherited_loopling_key = os.environ.get("LOOPLING_API_KEY", "")
        self._inherited_loopling_key = inherited_loopling_key.strip()
        if inherited_haryai_key is None:
            inherited_haryai_key = os.environ.get("HARYAI_API_KEY", "")
        self._inherited_haryai_key = inherited_haryai_key.strip()
        self.out = home / OUTPUT_ROOT
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "images").mkdir(exist_ok=True)
        (self.out / "videos").mkdir(exist_ok=True)

    def list_video_models(self) -> list[dict]:
        """Catalog of video models with `configured` set from available env keys."""
        import os

        models = []
        for m in VIDEO_MODELS:
            models.append(
                {
                    "id": m["id"],
                    "display_name": m["display_name"],
                    "provider": m["provider"],
                    "configured": (
                        bool(self._yir_key()) if m["provider"] == "yir"
                        else bool(self._loopling_key()) if m["provider"] == "loopling"
                        else bool(self._haryai_key()) if m["provider"] == "haryai"
                        else any(os.environ.get(k) for k in m["env"])
                    ),
                }
            )
        return models

    def capabilities(self) -> dict:
        import os

        return {
            "image": True,
            "image_models": ["gpt-image-2.5-flare", MINIMAX_IMAGE_MODEL, *MINIMAX_H3_IMAGE_MODELS, *YIR_IMAGE_MODELS],
            "video": bool(os.environ.get("REPLICATE_API_TOKEN") or os.environ.get("REPLICATE_API_KEY")),
            "video_models": self.list_video_models(),
            "video_hint": (
                "Set a provider key in ~/.praisonai/.env for video generation "
                "(REPLICATE_API_TOKEN for MiniMax, OPENAI_API_KEY for Sora, "
                "GEMINI_API_KEY for Veo, YIR_API_KEY for Seedance, LOOPLING_API_KEY for loopling, "
                "HARYAI_API_KEY for HaryAI)."
            ),
        }

    def _openai_key(self, settings: dict) -> str:
        key = str(settings.get("api_key") or "").strip()
        if key:
            return key
        import os

        return str(os.environ.get("OPENAI_API_KEY") or "").strip()

    def _yir_key(self) -> str:
        return self._inherited_yir_key or _dotenv_key("YIR_API_KEY")

    def _loopling_key(self) -> str:
        return self._inherited_loopling_key or _dotenv_key("LOOPLING_API_KEY")

    def _haryai_key(self) -> str:
        return self._inherited_haryai_key or _dotenv_key("HARYAI_API_KEY")

    def generate_image(
        self,
        prompt: str,
        *,
        settings: dict,
        model: str = "gpt-image-2.5-flare",
        size: str = "1024x1024",
    ) -> dict:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        if model.startswith("yir/"):
            if model not in YIR_IMAGE_MODELS:
                raise ValueError(f"Unknown Yir image model: {model!r}")
            if size not in YIR_ASPECT_RATIOS:
                raise ValueError(f"Yir image size must be one of: {', '.join(YIR_ASPECT_RATIOS)}")
            job_id, raw = self._yir_media(
                "images", model, prompt, {"aspect_ratio": YIR_ASPECT_RATIOS[size]},
                wait=600, timeout=120,
            )
            result = self._save_image(None, None, model=model, prompt=prompt, raw=raw)
            return {**result, "provider_job_id": job_id}
        is_h3 = model in MINIMAX_H3_IMAGE_MODELS
        if model.startswith("minimax/"):
            req = self._minimax_image_request(prompt, model=model, size=size)
        else:
            api_key = self._openai_key(settings)
            if not api_key:
                raise ValueError("OpenAI API key required (Settings or OPENAI_API_KEY)")

            body = json.dumps(
                {"model": model, "prompt": prompt, "n": 1, "size": size}
            ).encode()
            req = urllib.request.Request(
                "https://api.openai.com/v1/images/generations",
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
        try:
            with urllib.request.urlopen(req, timeout=600 if is_h3 else 120) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            if is_h3:
                try:
                    error_body = json.loads(detail)
                except ValueError:
                    error_body = None
                if isinstance(error_body, dict):
                    errors = error_body.get("data")
                    item = errors[0] if isinstance(errors, list) and errors else None
                    for error in (item.get("error") if isinstance(item, dict) else None, error_body.get("error")):
                        if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
                            detail = error["message"]
                            break
            raise RuntimeError(detail[:400] or str(exc)) from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            if is_h3 and isinstance(getattr(exc, "reason", exc), TimeoutError):
                raise RuntimeError(
                    "MiniMax H3 timed out. The outcome is unknown. Generation may still "
                    "complete and be charged. Sending another request may incur another charge."
                ) from exc
            raise

        if model == MINIMAX_IMAGE_MODEL:
            status = payload.get("base_resp") if isinstance(payload, dict) else None
            if not isinstance(status, dict) or status.get("status_code") != 0:
                msg = status.get("status_msg") if isinstance(status, dict) else None
                raise RuntimeError(msg or "MiniMax image generation failed")
            data = payload.get("data")
            if not isinstance(data, dict):
                raise RuntimeError("MiniMax image generation returned no images")
            urls = data.get("image_urls")
            b64s = data.get("image_base64")
            url = urls[0] if isinstance(urls, list) and urls else None
            b64 = b64s[0] if isinstance(b64s, list) and b64s else None
            if not url and not b64:
                raise RuntimeError("MiniMax image generation returned no images")
        else:
            items = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(items, list) or not items or not isinstance(items[0], dict):
                raise RuntimeError("image API returned no image data")
            item = items[0]
            if isinstance(item.get("error"), dict):
                raise RuntimeError(item["error"].get("message") or "image generation failed")
            url = item.get("url")
            b64 = item.get("b64_json")
        return self._save_image(url, b64, model=model, prompt=prompt)

    def _save_image(
        self, url: str | None, b64: str | None, *,
        model: str, prompt: str, raw: bytes | None = None,
    ) -> dict:
        file_id = f"img_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        local_path = self.out / "images" / f"{file_id}.png"

        if raw is not None:
            local_path.write_bytes(raw)
        elif b64:
            local_path.write_bytes(base64.b64decode(b64))
        elif url:
            with urllib.request.urlopen(url, timeout=120) as img:
                local_path.write_bytes(img.read())
        else:
            raise RuntimeError("image API returned no url or b64_json")

        if raw is None:
            raw = local_path.read_bytes()
        if not raw:
            local_path.unlink(missing_ok=True)
            raise RuntimeError("image download was empty")
        data_url = "data:image/png;base64," + base64.b64encode(raw).decode()

        return {
            "id": file_id,
            "path": str(local_path),
            "url": url,
            "data_url": data_url,
            "model": model,
            "prompt": prompt,
        }

    def _minimax_image_request(
        self, prompt: str, *, model: str, size: str
    ) -> urllib.request.Request:
        import os

        if model != MINIMAX_IMAGE_MODEL and model not in MINIMAX_H3_IMAGE_MODELS:
            raise ValueError(f"Unknown MiniMax image model: {model!r}")
        api_key = str(os.environ.get("MINIMAX_API_KEY") or "").strip()
        if not api_key:
            # The desktop engine does not load ~/.praisonai/.env at startup, so a
            # key placed there (per INSTALL.md) is invisible to a fresh Images
            # request. Reuse the bots loader (MINIMAX_API_KEY is a credential key
            # it force-loads) before failing, matching the gateway/bot path.
            try:
                import bots

                bots.load_dotenv_file(pathlib.Path.home() / ".praisonai" / ".env")
                api_key = str(os.environ.get("MINIMAX_API_KEY") or "").strip()
            except Exception:  # noqa: BLE001 - key stays empty, handled below
                pass
        if not api_key:
            raise ValueError("MiniMax API key required (MINIMAX_API_KEY)")
        region = str(os.environ.get("MINIMAX_IMAGE_REGION") or "global_en").strip()
        if region not in MINIMAX_IMAGE_ENDPOINTS:
            raise ValueError("MINIMAX_IMAGE_REGION must be global_en or cn_zh")
        payload = {"model": model.split("/", 1)[1], "prompt": prompt, "n": 1}
        if model in MINIMAX_H3_IMAGE_MODELS:
            # The desktop saves and previews PNGs. Request the matching bytes inline.
            payload.update(size=size, response_format="b64_json", output_format="png")
            endpoint = MINIMAX_H3_IMAGE_ENDPOINTS[region]
        else:
            try:
                width, height = (int(part) for part in size.split("x"))
            except (ValueError, AttributeError) as exc:
                raise ValueError("MiniMax image size must be WIDTHxHEIGHT") from exc
            if any(value < 512 or value > 2048 or value % 8 for value in (width, height)):
                raise ValueError("MiniMax image dimensions must be 512-2048 and divisible by 8")
            payload.update(width=width, height=height, response_format="url")
            endpoint = MINIMAX_IMAGE_ENDPOINTS[region]
        return urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    def _yir_media(
        self, kind: str, model: str, prompt: str, parameters: dict, *, wait: int, timeout: int,
    ) -> tuple[str, bytes]:
        # Check the installed engine before submitting a billable job.
        try:
            import httpx
            from praisonaiagents.tools.url_safety import UnsafeURLError, safe_stream
        except ImportError:
            raise RuntimeError(
                "Yir requires praisonaiagents 1.8.8 or later with httpx. Update the Desktop engine."
            ) from None

        job_id, url = self._yir_job(kind, model, prompt, parameters, wait=wait)
        for attempt in range(2):
            try:
                with safe_stream(url, timeout=timeout, allow_local=False) as response:
                    response.raise_for_status()
                    data = bytearray()
                    for chunk in response.iter_bytes(chunk_size=65536):
                        if len(data) + len(chunk) > YIR_ARTIFACT_LIMIT:
                            raise RuntimeError(f"Yir job {job_id} artifact exceeds the size limit")
                        data.extend(chunk)
                if not data:
                    raise RuntimeError(f"Yir job {job_id} returned an empty artifact")
                return job_id, bytes(data)
            except UnsafeURLError:
                raise RuntimeError(f"Yir job {job_id} artifact URL was refused") from None
            except (httpx.HTTPError, OSError):
                if attempt:
                    raise RuntimeError(f"Yir job {job_id} completed but its artifact could not be downloaded") from None
                time.sleep(1)

    def _yir_job(self, kind: str, model: str, prompt: str, parameters: dict, *, wait: int) -> tuple[str, str]:
        """Submit and poll a Yir job. Return the job ID with its first result URL."""
        import os

        api_key = self._yir_key()
        if not api_key:
            raise ValueError("Yir API key required (YIR_API_KEY)")
        # Lets Yir identify which integration a request comes from; carries no user data.
        version = os.environ.get("PRAISONAI_DESKTOP_VERSION")
        headers = {"Authorization": f"Bearer {api_key}",
                   "User-Agent": f"praisonai-desktop/{version}" if version else "praisonai-desktop"}
        body = {"model": model.split("/", 1)[1], "input": {"type": "text", "prompt": prompt}, "parameters": parameters}
        request = urllib.request.Request(
            f"{YIR_API_BASE}/{kind}/generations", data=json.dumps(body).encode(), method="POST",
            headers={**headers, "Content-Type": "application/json", "Idempotency-Key": uuid.uuid4().hex},
        )
        uncertain = ". Yir may still have accepted the job and may charge for it; check your Yir jobs before retrying."
        try:
            job = _yir_call(request, uncertain=uncertain)
        except RuntimeError as exc:
            cause = exc.__cause__
            retry = (
                cause.code >= 500 if isinstance(cause, urllib.error.HTTPError)
                else isinstance(cause, (OSError, http.client.HTTPException))
            )
            if not retry:
                raise
            time.sleep(1)
            job = _yir_call(request, uncertain=uncertain, previous_uncertain=True)
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise RuntimeError(f"Yir returned no job id{uncertain}")
        poll_url = f"{YIR_API_BASE}/jobs/{urllib.parse.quote(job_id, safe='')}"
        deadline = time.monotonic() + wait
        while job.get("status") not in ("succeeded", "failed", "cancelled"):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Yir job {job_id} did not finish within {wait}s (status: {job.get('status')}). "
                    "It may still complete and be charged."
                )
            time.sleep(3)
            try:
                job = _yir_call(urllib.request.Request(poll_url, headers=headers))
            except RuntimeError as exc:
                raise RuntimeError(f"{exc} (job {job_id} may still complete and be charged)") from exc
        if job["status"] != "succeeded":
            error = job.get("error") if isinstance(job.get("error"), dict) else {}
            raise RuntimeError(f"Yir job {job['status']}: {error.get('message') or 'no detail provided'}")
        result = job.get("result")
        files = result.get("files") if isinstance(result, dict) else None
        url = files[0].get("url") if isinstance(files, list) and files and isinstance(files[0], dict) else None
        if not isinstance(url, str) or not url:
            raise RuntimeError(f"Yir job {job_id} returned no files")
        return job_id, url

    def generate_video(
        self,
        prompt: str,
        *,
        settings: dict,  # noqa: ARG002
        model: str = "replicate/minimax/video-01",
    ) -> dict:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        model = (model or "replicate/minimax/video-01").strip()
        known = {m["id"] for m in VIDEO_MODELS}
        if model not in known:
            raise ValueError(
                f"Unknown video model {model!r}. Choose one of: {', '.join(sorted(known))}"
            )
        if model == "replicate/minimax/video-01":
            return self._generate_video_replicate(prompt)
        if model.startswith("yir/"):
            return self._generate_video_yir(prompt, model=model)
        if model.startswith("loopling/"):
            return self._generate_video_loopling(prompt, model=model)
        if model.startswith("haryai/"):
            return self._generate_video_haryai(prompt, model=model)
        return self._generate_video_sdk(prompt, model=model)

    def _generate_video_sdk(self, prompt: str, *, model: str) -> dict:
        """Route SDK-capable providers (Sora, Veo) through VideoAgent so the
        engine never reimplements provider HTTP."""
        try:
            from praisonaiagents import VideoAgent
        except ImportError as exc:
            raise RuntimeError(
                "praisonaiagents with litellm is required for this provider. "
                "Install with: pip install 'praisonaiagents[llm]'"
            ) from exc

        file_id = f"vid_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        local_path = self.out / "videos" / f"{file_id}.mp4"
        try:
            agent = VideoAgent(llm=model, verbose=False)
            # On success start() returns the video bytes and writes `output`.
            # On a failed/incomplete generation it returns the status object
            # WITHOUT writing the file, so we must inspect the result and the
            # file before reporting success — otherwise a failed job would show
            # a "saved" notification pointing at a nonexistent path.
            result = agent.start(prompt, wait=True, output=str(local_path))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(str(exc)) from exc

        if not isinstance(result, (bytes, bytearray)):
            status = getattr(result, "status", "failed")
            raise RuntimeError(
                f"Video generation did not complete (status: {status})"
            )
        if not local_path.is_file() or local_path.stat().st_size == 0:
            raise RuntimeError("Video generation reported success but wrote no file")

        # SDK providers return no hosted URL, so the file is the only artifact.
        # Mirror generate_image()'s data_url so the Video tab can preview it in
        # place -- without this the UI (which reveals the player only on a url)
        # showed a "saved" toast and nothing to watch. Reusing the existing
        # base64 pattern keeps this lightweight: no new route or job store.
        data_url = (
            "data:video/mp4;base64,"
            + base64.b64encode(local_path.read_bytes()).decode()
        )

        return {
            "id": file_id,
            "path": str(local_path),
            "url": None,
            "data_url": data_url,
            "model": model,
            "prompt": prompt,
        }

    def _generate_video_yir(self, prompt: str, *, model: str) -> dict:
        job_id, raw = self._yir_media("videos", model, prompt, {}, wait=900, timeout=300)
        return self._save_video(raw, model=model, prompt=prompt, job_id=job_id)

    def _generate_video_loopling(self, prompt: str, *, model: str) -> dict:
        api_key = self._loopling_key()
        if not api_key:
            raise ValueError("loopling API key required (LOOPLING_API_KEY)")
        return self._one_order((api_key, model, prompt), self._loopling_clip)

    def _generate_video_haryai(self, prompt: str, *, model: str) -> dict:
        api_key = self._haryai_key()
        if not api_key:
            raise ValueError("HaryAI API key required (HARYAI_API_KEY)")
        return self._one_order((api_key, model, prompt), self._haryai_clip)

    @staticmethod
    def _one_order(clip: tuple[str, str, str], make) -> dict:
        # The same request while its clip is being made, say after a reload, waits for that clip and orders none.
        mine = Future()
        running = LOOPLING_RUNNING.setdefault(clip, mine)
        if running is mine:
            try:
                mine.set_result(make(*clip))
            except BaseException as exc:
                mine.set_exception(exc)
            finally:
                del LOOPLING_RUNNING[clip]
        return running.result()

    def _haryai_clip(self, api_key: str, model: str, prompt: str) -> dict:
        try:  # before the submission, so a missing package cannot cost a clip
            import httpx
            from praisonaiagents.tools.url_safety import safe_stream
        except ImportError:
            raise RuntimeError("HaryAI requires praisonaiagents 1.8.8 or later with httpx. Update the Desktop engine.") from None
        clip = (api_key, model, prompt)
        again = "To collect it without a second charge, generate again with the same model, prompt and API key before quitting the app."
        if clip not in HARYAI_PENDING:
            body = {"model": model.split("/", 1)[1], "content": [{"type": "text", "text": prompt}],
                    "resolution": "720p", "ratio": "16:9", "duration": 5}
            HARYAI_PENDING[clip] = _haryai_call(api_key, body=body)["id"]
        task_id, misses, job = HARYAI_PENDING[clip], 0, {}
        deadline = time.monotonic() + HARYAI_WAIT_SECONDS
        while True:
            try:
                job, misses = _haryai_call(api_key, f"/{task_id}"), 0
            except LookupError as exc:  # the task is gone, so the next press may start a new one
                del HARYAI_PENDING[clip]
                raise RuntimeError(f"{exc}. HaryAI no longer has task {task_id}; generating again starts a new clip") from exc
            except (ValueError, RuntimeError) as exc:
                misses += 1
                if misses > 5:
                    raise RuntimeError(f"{exc}. Task {task_id} may still finish and be charged. {again}") from exc
            if job.get("status") in ("succeeded", "failed"):
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"HaryAI task {task_id} is not finished and Desktop stopped waiting. {again}")
            time.sleep(10)
        if job["status"] == "failed":
            del HARYAI_PENDING[clip]
            error = job.get("error") if isinstance(job.get("error"), dict) else {}
            raise RuntimeError(f"HaryAI task failed, not charged: {str(error.get('message') or 'no reason given')[:400]}")
        try:
            with safe_stream(str((job.get("content") or {}).get("video_url")), timeout=300, allow_local=False) as response:
                if response.status_code in (403, 404, 410):  # the link lasts 24 hours
                    del HARYAI_PENDING[clip]
                    raise RuntimeError(f"The download link of HaryAI task {task_id} has expired; generating again starts a new clip")
                response.raise_for_status()
                raw = b"".join(itertools.islice(response.iter_bytes(chunk_size=65536), YIR_ARTIFACT_LIMIT // 65536 + 1))
            if not 0 < len(raw) <= YIR_ARTIFACT_LIMIT:
                raise ValueError("empty or over the size limit")
            saved = self._save_video(raw, model=model, prompt=prompt, job_id=task_id)
        except (httpx.HTTPError, OSError, ValueError):  # their text can hold the download link
            raise RuntimeError(f"HaryAI task {task_id} is ready but was not saved. {again}") from None
        del HARYAI_PENDING[clip]
        return saved

    def _loopling_clip(self, api_key: str, model: str, prompt: str) -> dict:
        try:  # before the submission, so a missing package cannot cost a clip
            import httpx
            from praisonaiagents.tools.url_safety import safe_stream
        except ImportError:
            raise RuntimeError(
                "loopling requires praisonaiagents 1.8.8 or later with httpx. Update the Desktop engine."
            ) from None
        body = {"model": model.split("/", 1)[1], "prompt": prompt, "resolution": "720p", "duration": 5,
                "aspect_ratio": "16:9", "metadata": {"client": "praisonai"}}
        again = "To collect it without a second charge, generate again with the same model, prompt and API key before quitting the app."
        # loopling answers a used Idempotency-Key with the clip it started. Keep the key until that clip is settled.
        clip = (api_key, model, prompt)
        unsettled = clip in LOOPLING_PENDING
        key = LOOPLING_PENDING.setdefault(clip, uuid.uuid4().hex)
        try:
            job = _loopling_call(api_key, body=body, headers={"Idempotency-Key": key})
        except (ValueError, RuntimeError) as exc:
            if isinstance(exc, ValueError) and not unsettled:
                LOOPLING_PENDING.pop(clip, None)
                raise
            raise RuntimeError(f"{exc}. The clip may still render and be charged. {again}") from exc
        job_id, misses = job["id"], 0
        provider_deadline = None
        fallback_deadline = time.monotonic() + LOOPLING_FALLBACK_WAIT_SECONDS
        while job.get("status") not in ("succeeded", "failed", "cancelled"):
            deadline = job.get("deadline_at")
            if isinstance(deadline, str):
                with contextlib.suppress(ValueError):
                    parsed = datetime.fromisoformat(deadline.replace("Z", "+00:00"))
                    if parsed.tzinfo is not None:
                        provider_deadline = parsed.timestamp()
            estimate = job.get("estimated_seconds")
            delay = max(5, min(estimate, 600) / 10) if type(estimate) in (int, float) and estimate > 0 else 5
            if provider_deadline is None:
                remaining = fallback_deadline - time.monotonic()
                if remaining <= delay:
                    if remaining > 0:
                        time.sleep(remaining)
                    raise RuntimeError(
                        f"loopling clip {job_id} has no deadline and Desktop stopped waiting. {again}"
                    )
            elif time.time() - 60 > provider_deadline:
                raise RuntimeError(f"loopling clip {job_id} is past its deadline. {again}")
            time.sleep(delay)
            try:
                job, misses = _loopling_call(api_key, f"/{job_id}"), 0
            except (ValueError, RuntimeError) as exc:
                misses += 1
                if misses > 5:
                    raise RuntimeError(f"{exc}. Clip {job_id} may still finish and be charged. {again}") from exc
        if job["status"] != "succeeded":
            LOOPLING_PENDING.pop(clip, None)
            reason = job.get("error")
            if isinstance(reason, dict):
                reason = reason.get("message")
            if not isinstance(reason, str) or not reason:
                reason = "no reason given"
            raise RuntimeError(f"loopling clip {job['status']}, not charged: {reason[:400]}")
        try:
            with safe_stream(str((job.get("video") or {}).get("url")), timeout=300, allow_local=False) as response:
                response.raise_for_status()
                raw = b"".join(itertools.islice(response.iter_bytes(chunk_size=65536), YIR_ARTIFACT_LIMIT // 65536 + 1))
            if not 0 < len(raw) <= YIR_ARTIFACT_LIMIT:
                raise ValueError("empty or over the size limit")
            saved = self._save_video(raw, model=model, prompt=prompt, job_id=job_id)
        except (httpx.HTTPError, OSError, ValueError):  # their text can hold the signed URL
            raise RuntimeError(f"loopling clip {job_id} is ready but was not saved. {again}") from None
        LOOPLING_PENDING.pop(clip, None)
        return saved

    def _save_video(self, raw: bytes, *, model: str, prompt: str, job_id: str) -> dict:
        file_id = f"vid_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        local_path = self.out / "videos" / f"{file_id}.mp4"
        part = local_path.with_suffix(".part")  # list_recent skips it, so the tab never shows half a clip
        try:
            part.write_bytes(raw)
            part.replace(local_path)
        except OSError:
            with contextlib.suppress(OSError):  # the write's own error counts
                part.unlink(missing_ok=True)
            raise
        # Like the SDK path: the app CSP blocks remote media, so preview from a data URL.
        data_url = "data:video/mp4;base64," + base64.b64encode(raw).decode()
        return {"id": file_id, "path": str(local_path), "url": None, "data_url": data_url,
                "model": model, "prompt": prompt, "provider_job_id": job_id}

    def _generate_video_replicate(self, prompt: str) -> dict:
        import os

        token = os.environ.get("REPLICATE_API_TOKEN") or os.environ.get("REPLICATE_API_KEY")
        if not token:
            raise ValueError(
                "Video generation needs REPLICATE_API_TOKEN in ~/.praisonai/.env"
            )

        body = json.dumps({"input": {"prompt": prompt}}).encode()
        create = urllib.request.Request(
            "https://api.replicate.com/v1/models/minimax/video-01/predictions",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Prefer": "wait=120",
            },
        )
        try:
            with urllib.request.urlopen(create, timeout=180) as resp:
                pred = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode()[:400]
            raise RuntimeError(detail or str(exc)) from exc

        output = pred.get("output")
        if isinstance(output, list):
            output = output[0] if output else None
        if not output:
            raise RuntimeError(pred.get("error") or "video generation produced no output")

        file_id = f"vid_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        local_path = self.out / "videos" / f"{file_id}.mp4"
        with urllib.request.urlopen(str(output), timeout=300) as vid:
            local_path.write_bytes(vid.read())

        return {
            "id": file_id,
            "path": str(local_path),
            "url": str(output),
            "model": "replicate/minimax/video-01",
            "prompt": prompt,
        }

    def list_recent(self, kind: str, *, limit: int = 12) -> list[dict]:
        sub = "images" if kind == "image" else "videos"
        folder = self.out / sub
        if not folder.is_dir():
            return []
        files = [p for p in folder.iterdir() if p.suffix != ".part"]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        out: list[dict] = []
        for fp in files[:limit]:
            out.append(
                {
                    "name": fp.name,
                    "path": str(fp),
                    "modified": int(fp.stat().st_mtime),
                }
            )
        return out


def _dotenv_key(name: str) -> str:
    """Read the current Desktop dotenv value without changing process state."""
    try:
        lines = (pathlib.Path.home() / ".praisonai" / ".env").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError, RuntimeError):  # RuntimeError: no home directory
        return ""
    key = ""
    for line in lines:
        k, sep, value = line.strip().partition("=")
        if sep and k.strip() == name:
            key = value.strip().strip('"').strip("'")
    return key


def _yir_call(
    req: urllib.request.Request, uncertain: str = "", *, previous_uncertain: bool = False,
) -> dict:
    """Send one Yir request. `uncertain` is appended when the server may have acted on it."""
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            job = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode(errors="replace")
        except (OSError, http.client.HTTPException):  # error body cut short
            detail = ""
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        suffix = uncertain if exc.code >= 500 or previous_uncertain else ""
        raise RuntimeError(f"Yir: {str(detail)[:400] or exc}{suffix}") from exc
    except (OSError, ValueError, http.client.HTTPException) as exc:  # network, timeout, cut-short or non-JSON body
        raise RuntimeError(f"Yir request failed: {exc}{uncertain}") from exc
    if not isinstance(job, dict):
        raise RuntimeError(f"Malformed Yir job response{uncertain}")
    return job


def _haryai_call(api_key: str, path: str = "", *, body: dict | None = None) -> dict:
    """Send one HaryAI request. ValueError: refused, nothing charged. LookupError: no such task. RuntimeError: outcome unknown."""
    headers = {"User-Agent": "praisonai-desktop", "Content-Type": "application/json"}
    req = urllib.request.Request(HARYAI_VIDEO_API + path, json.dumps(body).encode() if body else None, headers)
    req.add_unredirected_header("Authorization", f"Bearer {api_key}")
    unknown = ". The clip may have started and may be charged; check the HaryAI dashboard before generating again" if body else ""
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            job = json.loads(resp.read())
            return {**job, "id": str(job["id"])}
    except urllib.error.HTTPError as exc:
        try:
            message = str(json.loads(exc.read())["error"]["message"])[:400]
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            message = str(exc)
        if exc.code < 500:
            raise (LookupError if exc.code == 404 and not body else ValueError)(f"HaryAI: {message}") from exc
        raise RuntimeError(f"HaryAI: {message}{unknown}") from exc
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        raise RuntimeError(f"HaryAI request failed: {exc!r}{unknown}") from exc


def _loopling_call(api_key: str, path: str = "", *, body: dict | None = None, headers: dict | None = None) -> dict:
    """Send one loopling request. ValueError: refused, nothing charged. RuntimeError: outcome unknown."""
    headers = {"User-Agent": "praisonai-desktop", "Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(LOOPLING_VIDEO_API + path, json.dumps(body).encode() if body else None, headers)
    req.add_unredirected_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            job = json.loads(resp.read())
            return {**job, "id": str(job["id"])}
    except urllib.error.HTTPError as exc:
        try:
            error = json.loads(exc.read())["error"]
            message = f"loopling: {str(error['message'])[:400]} ({error['type']})"
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            raise RuntimeError(f"loopling: {exc}") from exc
        raise (RuntimeError if exc.code in (409, 500) else ValueError)(message) from exc
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        raise RuntimeError(f"loopling request failed: {exc!r}") from exc
