"""Async capability wrappers must open file paths off the event-loop thread."""

import asyncio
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
