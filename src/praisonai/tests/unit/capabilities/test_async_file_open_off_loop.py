"""Async capability wrappers must open file paths off the event-loop thread."""

import asyncio
import importlib
import io
import sys
import threading
import types

import pytest


class _Resp:
    text = "ok"
    id = "file-1"
    data = []


def _fake_litellm():
    async def _call(**kwargs):
        return _Resp()

    mod = types.ModuleType("litellm")
    mod.atranscription = _call
    mod.acreate_file = _call
    mod.aimage_edit = _call
    mod.aocr = _call
    return mod


def _install_open_recorder(monkeypatch, module):
    calls = []

    def fake_open(path, mode="r", *args, **kwargs):
        calls.append((path, threading.get_ident()))
        return io.BytesIO(b"data")

    monkeypatch.setattr(module, "open", fake_open, raising=False)
    return calls


def _run(coro_factory):
    loop_thread = {}

    async def main():
        loop_thread["id"] = threading.get_ident()
        return await coro_factory()

    asyncio.run(main())
    return loop_thread["id"]


@pytest.fixture(autouse=True)
def _litellm(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", _fake_litellm())


def test_atranscribe_opens_path_off_loop(monkeypatch):
    from praisonai.capabilities import audio

    calls = _install_open_recorder(monkeypatch, audio)
    loop_id = _run(lambda: audio.atranscribe("clip.mp3"))
    assert [p for p, _ in calls] == ["clip.mp3"]
    assert all(tid != loop_id for _, tid in calls)


def test_afile_create_opens_path_off_loop(monkeypatch):
    from praisonai.capabilities import files

    calls = _install_open_recorder(monkeypatch, files)
    loop_id = _run(lambda: files.afile_create("data.jsonl"))
    assert [p for p, _ in calls] == ["data.jsonl"]
    assert all(tid != loop_id for _, tid in calls)


def test_aimage_edit_opens_image_and_mask_off_loop(monkeypatch):
    from praisonai.capabilities import images

    calls = _install_open_recorder(monkeypatch, images)
    loop_id = _run(
        lambda: images.aimage_edit(
            "img.png", "make it blue", model="openai/gpt-image-1", mask="mask.png"
        )
    )
    assert [p for p, _ in calls] == ["img.png", "mask.png"]
    assert all(tid != loop_id for _, tid in calls)


def test_aimage_edit_closes_image_when_mask_cannot_open(monkeypatch):
    from praisonai.capabilities import images

    image = io.BytesIO(b"image")

    def fake_open(path, mode):
        if path == "mask.png":
            raise FileNotFoundError(path)
        return image

    monkeypatch.setattr(images, "open", fake_open, raising=False)
    with pytest.raises(FileNotFoundError, match="mask.png"):
        asyncio.run(images.aimage_edit("img.png", "edit", mask="mask.png"))

    assert image.closed


def test_cancelled_atranscribe_closes_file_returned_by_worker(monkeypatch):
    from praisonai.capabilities import audio

    async def run():
        loop = asyncio.get_running_loop()
        opened = asyncio.Event()
        closed = asyncio.Event()
        release = threading.Event()

        class TrackedFile(io.BytesIO):
            def close(self):
                super().close()
                closed.set()

        handle = TrackedFile(b"audio")

        def fake_open(path, mode):
            loop.call_soon_threadsafe(opened.set)
            assert release.wait(timeout=5)
            return handle

        monkeypatch.setattr(audio, "open", fake_open, raising=False)
        request = asyncio.create_task(audio.atranscribe("clip.mp3"))
        try:
            await asyncio.wait_for(opened.wait(), timeout=5)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        finally:
            release.set()

        await asyncio.wait_for(closed.wait(), timeout=5)
        assert handle.closed

    asyncio.run(run())


def test_aocr_reads_document_off_loop(monkeypatch):
    # Importing ``praisonai.capabilities.ocr`` puts the module, not the function, on the package.
    ocr = importlib.import_module("praisonai.capabilities.ocr")

    calls = _install_open_recorder(monkeypatch, ocr)
    loop_id = _run(lambda: ocr.aocr("scan.pdf"))
    assert [p for p, _ in calls] == ["scan.pdf"]
    assert all(tid != loop_id for _, tid in calls)


@pytest.mark.parametrize("module, name, twin, args", [
    ("search", "search", "asearch", ("news",)),
    ("skills", "skill_list", "askill_list", ()),
    ("skills", "skill_load", "askill_load", ("pdf",)),
])
def test_blocking_twin_runs_off_loop(monkeypatch, module, name, twin, args):
    module = importlib.import_module(f"praisonai.capabilities.{module}")
    threads = []
    monkeypatch.setattr(module, name, lambda **kwargs: threads.append(threading.get_ident()) or "answer")
    loop_id = _run(lambda: getattr(module, twin)(*args))
    assert len(threads) == 1 and threads[0] != loop_id


def test_aocr_reads_document_off_loop(monkeypatch):
    # Importing ``praisonai.capabilities.ocr`` puts the module, not the function, on the package.
    ocr = importlib.import_module("praisonai.capabilities.ocr")

    calls = _install_open_recorder(monkeypatch, ocr)
    loop_id = _run(lambda: ocr.aocr("scan.pdf"))
    assert [p for p, _ in calls] == ["scan.pdf"]
    assert all(tid != loop_id for _, tid in calls)


@pytest.mark.parametrize("module, name, twin, args", [
    ("search", "search", "asearch", ("news",)),
    ("skills", "skill_list", "askill_list", ()),
    ("skills", "skill_load", "askill_load", ("pdf",)),
])
def test_blocking_twin_runs_off_loop(monkeypatch, module, name, twin, args):
    module = importlib.import_module(f"praisonai.capabilities.{module}")
    threads = []
    monkeypatch.setattr(module, name, lambda **kwargs: threads.append(threading.get_ident()) or "answer")
    loop_id = _run(lambda: getattr(module, twin)(*args))
    assert len(threads) == 1 and threads[0] != loop_id


def test_aocr_reads_path_off_loop(monkeypatch):
    from praisonai.capabilities import ocr

    calls = _install_open_recorder(monkeypatch, ocr)
    loop_id = _run(lambda: ocr.aocr("scan.pdf"))
    assert [p for p, _ in calls] == ["scan.pdf"]
    assert all(tid != loop_id for _, tid in calls)
