"""Tests for core long-reply file-upload fallback (Issue #9117)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Union

import pytest

from praisonaiagents.bots import (
    BasePlatformAdapter,
    PlatformCapabilities,
    SendResult,
)


class _FileCapableAdapter(BasePlatformAdapter):
    """Minimal BasePlatformAdapter subclass supporting media uploads."""

    def __init__(
        self,
        caps: PlatformCapabilities,
        *,
        media_error: Optional[Exception] = None,
        media_result: Any = None,
    ) -> None:
        self.capabilities = caps
        self._media_error = media_error
        self._media_result = media_result
        self.sent_chunks: List[str] = []
        self.sent_replies: List[Optional[str]] = []
        self.uploaded_files: List[Dict[str, Any]] = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def get_chat_info(self, chat_id: Any) -> Dict[str, Any]:
        return {"id": chat_id}

    async def send(
        self,
        chat_id: Any,
        content: Union[str, Dict[str, Any]],
        *,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        self.sent_chunks.append(str(content))
        self.sent_replies.append(reply_to)
        return SendResult(
            ok=True,
            message_id=f"msg-{len(self.sent_chunks)}",
            chat_id=chat_id,
        )

    async def send_media(
        self,
        chat_id: Any,
        path: str,
        *,
        caption: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Any:
        # Read file content and record path while TemporaryDirectory is still alive.
        with open(path, "r", encoding="utf-8") as fh:
            body = fh.read()
        self.uploaded_files.append(
            {
                "chat_id": chat_id,
                "path": path,
                "basename": os.path.basename(path),
                "body": body,
                "caption": caption,
                "thread_id": thread_id,
            }
        )
        if self._media_error is not None:
            raise self._media_error
        return self._media_result


class TestPlatformCapabilitiesMaxSplitMessages:
    def test_default_is_zero_unbounded(self):
        caps = PlatformCapabilities()
        assert caps.max_split_messages == 0

    def test_to_dict_from_dict_roundtrip(self):
        caps = PlatformCapabilities(supports_media=True, max_split_messages=8)
        data = caps.to_dict()
        assert data["max_split_messages"] == 8
        restored = PlatformCapabilities.from_dict(data)
        assert restored.max_split_messages == 8
        assert restored.supports_media is True

    def test_from_dict_missing_key_defaults_to_zero(self):
        restored = PlatformCapabilities.from_dict({"max_message_length": 2000})
        assert restored.max_split_messages == 0

    def test_positional_backward_compat_preserved(self):
        caps = PlatformCapabilities(4096, "codepoints", True, False)
        assert caps.max_message_length == 4096
        assert caps.supports_edit is True
        assert caps.supports_typing is False
        assert caps.max_split_messages == 0

    @pytest.mark.parametrize("bad_value", [True, False, -5, "invalid", None, 3.5])
    def test_from_dict_sanitizes_invalid_max_split_messages(self, bad_value):
        restored = PlatformCapabilities.from_dict({"max_split_messages": bad_value})
        assert restored.max_split_messages == 0


class TestBasePlatformAdapterDeliverAsFile:
    @pytest.mark.asyncio
    async def test_uploads_file_when_chunks_exceed_ceiling(self):
        caps = PlatformCapabilities(
            max_message_length=20,
            supports_typing=False,
            supports_media=True,
            max_split_messages=3,
        )
        adapter = _FileCapableAdapter(
            caps,
            media_result=SendResult(ok=True, message_id="file-1", chat_id="c1"),
        )
        reply = "\n\n".join(f"Paragraph {i} body" for i in range(6))

        result = await adapter.deliver(
            "c1", reply, metadata={"thread_id": "t99"}, typing=False
        )

        assert result.ok is True
        assert result.message_id == "file-1"
        assert result.metadata["delivered_as"] == "file"
        assert result.metadata["chunks"] > 3
        assert adapter.sent_chunks == []
        assert len(adapter.uploaded_files) == 1
        uploaded = adapter.uploaded_files[0]
        assert uploaded["chat_id"] == "c1"
        assert uploaded["basename"] == "reply.md"
        assert uploaded["body"] == reply
        assert uploaded["thread_id"] == "t99"
        assert "Full reply attached" in uploaded["caption"]
        # Temp directory must be cleaned up once deliver() returns.
        assert not os.path.exists(uploaded["path"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["queued", "duplicate"])
    async def test_native_media_delivery_status_and_details_are_preserved(self, status):
        native = SendResult(
            message_id="file-1",
            message_ids=["file-1", "receipt-2"],
            chat_id="c1",
            queued=status == "queued",
            duplicate=status == "duplicate",
            metadata={"transport": "native"},
        )
        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=True,
            max_split_messages=2,
        )
        adapter = _FileCapableAdapter(caps, media_result=native)
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(4))

        result = await adapter.deliver("c1", reply, typing=False)

        assert result.status == status
        assert result.message_ids == ["file-1", "receipt-2"]
        assert result.metadata["transport"] == "native"
        assert result.metadata["delivered_as"] == "file"
        assert native.metadata == {"transport": "native"}
        assert adapter.sent_chunks == []

    @pytest.mark.asyncio
    async def test_explicit_reply_preserves_original_message_reference(self):
        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=True,
            max_split_messages=2,
        )
        adapter = _FileCapableAdapter(caps)
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(4))

        result = await adapter.deliver("c1", reply, reply_to="origin", typing=False)

        assert result.ok is True
        assert adapter.uploaded_files == []
        assert adapter.sent_replies == ["origin", None, None, None]

    @pytest.mark.asyncio
    async def test_within_ceiling_uses_text_chunks(self):
        caps = PlatformCapabilities(
            max_message_length=20,
            supports_typing=False,
            supports_media=True,
            max_split_messages=5,
        )
        adapter = _FileCapableAdapter(caps)
        reply = "first paragraph\n\nsecond paragraph\n\nthird paragraph"

        result = await adapter.deliver("c1", reply, typing=False)

        assert result.ok is True
        assert adapter.uploaded_files == []
        assert len(adapter.sent_chunks) == 3
        assert "\n\n".join(adapter.sent_chunks) == reply

    @pytest.mark.asyncio
    async def test_zero_ceiling_keeps_unbounded_chunks(self):
        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=True,
            max_split_messages=0,
        )
        adapter = _FileCapableAdapter(caps)
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(6))

        result = await adapter.deliver("c1", reply, typing=False)

        assert result.ok is True
        assert adapter.uploaded_files == []
        assert len(adapter.sent_chunks) == 6

    @pytest.mark.asyncio
    async def test_supports_media_false_uses_text_chunks(self):
        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=False,
            max_split_messages=2,
        )
        adapter = _FileCapableAdapter(caps)
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(5))

        result = await adapter.deliver("c1", reply, typing=False)

        assert result.ok is True
        assert adapter.uploaded_files == []
        assert len(adapter.sent_chunks) == 5

    @pytest.mark.asyncio
    async def test_upload_exception_logs_warning_and_falls_back_to_chunks(self, caplog):
        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=True,
            max_split_messages=2,
        )
        adapter = _FileCapableAdapter(caps, media_error=RuntimeError("upload 500"))
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(5))

        with caplog.at_level(logging.WARNING):
            result = await adapter.deliver("c1", reply, typing=False)

        assert result.ok is True
        assert len(adapter.uploaded_files) == 1
        assert not os.path.exists(adapter.uploaded_files[0]["path"])
        assert len(adapter.sent_chunks) == 5
        assert "\n\n".join(adapter.sent_chunks) == reply
        assert any("falling back" in rec.message for rec in caplog.records)

    @pytest.mark.asyncio
    async def test_upload_false_falls_back_to_chunks(self):
        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=True,
            max_split_messages=2,
        )
        adapter = _FileCapableAdapter(caps, media_result=False)
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(4))

        result = await adapter.deliver("c1", reply, typing=False)

        assert result.ok is True
        assert len(adapter.sent_chunks) == 4

    @pytest.mark.asyncio
    async def test_oversize_file_falls_back_to_chunks(self):
        # Construct a reply > 1 MiB split into > 2 chunks.
        adapter = _FileCapableAdapter(
            PlatformCapabilities(
                max_message_length=500_000,
                supports_typing=False,
                supports_media=True,
                max_split_messages=2,
                max_file_size_mb=1,
            )
        )
        reply = "a" * (1024 * 1024 + 100)

        result = await adapter.deliver("c1", reply, typing=False)

        assert result.ok is True
        assert adapter.uploaded_files == []
        assert "".join(adapter.sent_chunks) == reply

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_cap", [True, -5, "invalid"])
    async def test_non_int_or_bool_or_negative_max_split_does_not_crash_or_upload(
        self, bad_cap
    ):
        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=True,
            max_split_messages=bad_cap,  # type: ignore[arg-type]
        )
        adapter = _FileCapableAdapter(caps)
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(4))

        result = await adapter.deliver("c1", reply, typing=False)

        assert result.ok is True
        assert adapter.uploaded_files == []
        assert len(adapter.sent_chunks) == 4

    @pytest.mark.asyncio
    async def test_reply_to_forwarded_when_send_media_accepts_it(self):
        class _ReplyAwareFileAdapter(_FileCapableAdapter):
            async def send_media(
                self,
                chat_id: Any,
                path: str,
                *,
                caption: Optional[str] = None,
                thread_id: Optional[str] = None,
                reply_to: Optional[str] = None,
            ) -> Any:
                with open(path, "r", encoding="utf-8") as fh:
                    body = fh.read()
                self.uploaded_files.append(
                    {
                        "chat_id": chat_id,
                        "path": path,
                        "body": body,
                        "caption": caption,
                        "thread_id": thread_id,
                        "reply_to": reply_to,
                    }
                )
                return SendResult(ok=True, message_id="file-reply-1", chat_id=chat_id)

        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=True,
            max_split_messages=2,
        )
        adapter = _ReplyAwareFileAdapter(caps)
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(4))

        result = await adapter.deliver("c1", reply, reply_to="origin", typing=False)

        assert result.ok is True
        assert result.message_id == "file-reply-1"
        assert result.metadata["delivered_as"] == "file"
        assert adapter.sent_chunks == []
        assert len(adapter.uploaded_files) == 1
        assert adapter.uploaded_files[0]["reply_to"] == "origin"

    @pytest.mark.asyncio
    async def test_post_upload_tempdir_cleanup_error_does_not_duplicate_chunks(
        self, monkeypatch, caplog
    ):
        import shutil

        def _failing_rmtree(path, ignore_errors=False, *args, **kwargs):
            raise PermissionError("Windows handle still locked")

        monkeypatch.setattr(shutil, "rmtree", _failing_rmtree)
        caps = PlatformCapabilities(
            max_message_length=10,
            supports_typing=False,
            supports_media=True,
            max_split_messages=2,
        )
        adapter = _FileCapableAdapter(
            caps,
            media_result=SendResult(ok=True, message_id="file-9", chat_id="c1"),
        )
        reply = "\n\n".join(f"chunk {i:02d}" for i in range(5))

        with caplog.at_level(logging.WARNING):
            result = await adapter.deliver("c1", reply, typing=False)

        assert result.ok is True
        assert result.message_id == "file-9"
        assert result.metadata["delivered_as"] == "file"
        assert len(adapter.uploaded_files) == 1
        assert adapter.sent_chunks == []
        assert any("cleanup failed" in rec.message for rec in caplog.records)
