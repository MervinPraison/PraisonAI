"""Unit tests for multimodal image token accounting and rolling hysteresis eviction."""

from __future__ import annotations

import base64
import struct

import pytest

from praisonaiagents.context.optimizer import SmartOptimizer, evict_old_images
from praisonaiagents.context.tokens import (
    _INLINE_IMAGE_TOKEN_ESTIMATE,
    estimate_image_tokens,
    estimate_message_tokens,
    estimate_messages_tokens,
)


def _make_png_bytes(width: int, height: int, pad_bytes: int = 0) -> bytes:
    """Build a minimal valid PNG header with given dimensions (zero PIL needed)."""
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    header = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    if pad_bytes:
        header += b"\x00" * pad_bytes
    return header


def _make_jpeg_bytes(width: int, height: int, app0_size: int = 16) -> bytes:
    """Build a minimal valid JPEG header (SOI + APP0 + SOF0) using stdlib struct."""
    app0_body = b"JFIF\x00" + b"\x00" * max(0, app0_size - 5)
    app0 = b"\xff\xe0" + struct.pack(">H", len(app0_body) + 2) + app0_body
    sof0_body = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_body) + 2) + sof0_body
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def _make_png_part(width: int, height: int, detail: str | None = None, pad_bytes: int = 0) -> dict:
    b64 = base64.b64encode(_make_png_bytes(width, height, pad_bytes=pad_bytes)).decode("ascii")
    image_url: dict = {"url": f"data:image/png;base64,{b64}"}
    if detail is not None:
        image_url["detail"] = detail
    return {"type": "image_url", "image_url": image_url}


class TestImageTokenAccounting:
    def test_low_detail_always_85(self):
        part = _make_png_part(3840, 2160, detail="low")
        assert estimate_image_tokens(part) == 85
        assert estimate_image_tokens({"type": "image", "width": 2048, "height": 2048, "detail": "low"}) == 85

    def test_unparseable_payload_falls_back_to_85(self):
        part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{'AAAA' * 10_000}"}}
        assert estimate_image_tokens(part) == _INLINE_IMAGE_TOKEN_ESTIMATE == 85

    def test_png_header_tile_estimates(self):
        # 512x512 -> 1 tile -> 85 + 170 = 255
        p512 = _make_png_part(512, 512)
        assert estimate_image_tokens(p512) == 255

        # Cruising 1280x720 auto/default -> <= 768 (765), not flat 85 and not raw base64 size
        p720_auto = _make_png_part(1280, 720, pad_bytes=100_000)
        tokens_auto = estimate_image_tokens(p720_auto)
        assert 85 < tokens_auto <= 768
        assert tokens_auto == 765

        # 1280x720 high -> 3x2 = 6 tiles -> 85 + 170*6 = 1105
        p720_high = _make_png_part(1280, 720, detail="high")
        assert estimate_image_tokens(p720_high) == 1105

        # 4K high -> capped at 2048
        p4k_high = _make_png_part(3840, 2160, detail="high")
        assert estimate_image_tokens(p4k_high) == 2048

    def test_jpeg_header_and_raw_bytes_image_part(self):
        jpeg_bytes = _make_jpeg_bytes(1280, 720, app0_size=256)
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        jpeg_part = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}}
        assert estimate_image_tokens(jpeg_part) == 1105

        raw_part = {"type": "image", "data": _make_png_bytes(512, 512), "mime": "image/png"}
        assert estimate_image_tokens(raw_part) == 255

        anthropic_part = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": b64,
            },
        }
        assert estimate_image_tokens(anthropic_part) == 765

    def test_explicit_dimensions_and_message_integration(self):
        text_only = {"role": "user", "content": [{"type": "text", "text": "Look"}]}
        with_img = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Look"},
                {"type": "image", "width": 1280, "height": 720, "detail": "high"},
            ],
        }
        delta = estimate_message_tokens(with_img) - estimate_message_tokens(text_only)
        assert delta == 1105


class TestEvictOldImages:
    def _build_conversation(self, count: int, width: int = 1280, height: int = 720, detail: str = "high"):
        messages = [
            {"role": "system", "content": "You are a computer-use assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Initial goal with reference screenshot"},
                    _make_png_part(width, height, detail=detail),
                ],
            },
        ]
        for idx in range(count):
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Turn {idx + 1}"},
                    _make_png_part(width, height, detail=detail),
                ],
            })
        return messages

    def test_rolling_eviction_preserves_prefix_and_newest(self):
        messages = self._build_conversation(count=6)
        updated, evicted = evict_old_images(messages, max_retained_images=3, anchor_prefix_count=1)

        assert evicted == 3
        # System + anchor prefix untouched and identical objects (KV-cache stability)
        assert updated[0] is messages[0]
        assert updated[1] is messages[1]
        assert updated[1]["content"][1]["type"] == "image_url"

        # Oldest 3 evictable images (indices 2, 3, 4; seq=2, 3, 4 because anchor had seq=1) replaced
        assert updated[2]["content"][1] == {"type": "text", "text": "[screenshot evicted — seq=2]"}
        assert updated[3]["content"][1] == {"type": "text", "text": "[screenshot evicted — seq=3]"}
        assert updated[4]["content"][1] == {"type": "text", "text": "[screenshot evicted — seq=4]"}

        # Newest 3 images retained verbatim (identity preserved)
        assert updated[5] is messages[5]
        assert updated[6] is messages[6]
        assert updated[7] is messages[7]

        # Original input list never mutated
        assert messages[2]["content"][1]["type"] == "image_url"

    def test_hysteresis_compaction_90_to_65(self):
        # 5 evictable images (each 1105 tokens) + 1 anchor image (1105 tokens) ~= 6680 tokens
        messages = self._build_conversation(count=5, width=1280, height=720, detail="high")
        total = estimate_messages_tokens(messages)

        # Dead-band: total is at ~80% of budget (< 90% high-water) -> zero evictions
        budget_above = int(total / 0.80)
        unchanged, evicted_none = evict_old_images(
            messages,
            max_retained_images=3,
            anchor_prefix_count=1,
            high_water_ratio=0.90,
            low_water_ratio=0.65,
            token_budget=budget_above,
        )
        assert evicted_none == 0
        assert estimate_messages_tokens(unchanged) == total

        # Crossing > 90% high-water -> batch evicts down to <= 65% low-water
        budget_trigger = int(total / 0.95)
        compacted, evicted_count = evict_old_images(
            messages,
            max_retained_images=4,
            anchor_prefix_count=1,
            high_water_ratio=0.90,
            low_water_ratio=0.65,
            token_budget=budget_trigger,
        )
        assert evicted_count >= 2
        assert estimate_messages_tokens(compacted) <= int(budget_trigger * 0.65)
        # Anchor prefix still untouched
        assert compacted[0] is messages[0]
        assert compacted[1] is messages[1]

    def test_smart_optimizer_opt_in_max_retained_images(self):
        messages = self._build_conversation(count=5, width=1280, height=720, detail="high")
        total = estimate_messages_tokens(messages)

        # Opt-in image eviction satisfies budget without dropping text turns
        opt = SmartOptimizer(preserve_recent=2, max_retained_images=1)
        target = total - 3000
        result_msgs, opt_res = opt.optimize(messages, target_tokens=target)

        assert len(result_msgs) == len(messages)
        assert opt_res.optimized_tokens <= target
        assert opt_res.tokens_saved >= 3000
        # Anchor image preserved; old turn images evicted
        assert result_msgs[1]["content"][1]["type"] == "image_url"
        assert "[screenshot evicted — seq=" in result_msgs[2]["content"][1]["text"]

    def test_smart_optimizer_default_no_image_eviction_knob(self):
        opt = SmartOptimizer()
        assert opt.max_retained_images is None
