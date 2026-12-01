"""
Presentation rendering implementations for messaging platforms.

Converts portable MessagePresentation objects into platform-specific
interactive UI components (Telegram inline keyboards, Slack blocks, etc).
"""

from __future__ import annotations

import dataclasses
import json
import logging
from typing import Any, Dict, List, Optional, Protocol, TYPE_CHECKING, runtime_checkable

if TYPE_CHECKING:
    from praisonaiagents.bots.presentation import (
        MessagePresentation,
        PresentationBlock,
        PresentationButton,
        PresentationLimits,
        BlockType,
        ActionType,
    )
    from praisonaiagents.bots.protocols import CallbackPayloadStoreProtocol

logger = logging.getLogger(__name__)


@runtime_checkable
class PresentationRenderer(Protocol):
    """Protocol every channel presentation renderer implements.

    A renderer converts a portable :class:`MessagePresentation` into a native,
    platform-specific payload. It must run ``adapt_presentation`` against its
    own :meth:`get_limits` before mapping blocks to native widgets so that
    capability-driven degradation (button overflow, unsupported selects/web
    apps, label truncation) is applied uniformly.
    """

    @staticmethod
    def get_limits() -> "PresentationLimits":
        """Return this channel's capability limits."""
        ...

    @staticmethod
    def render(presentation: "MessagePresentation") -> Dict[str, Any]:
        """Render *presentation* into a native, platform-specific payload."""
        ...


class TelegramPresentationRenderer:
    """Renders presentations as Telegram inline keyboards."""

    # Telegram limits callback_data to 64 *bytes* (UTF-8), not characters.
    _CALLBACK_MAX_BYTES = 64

    @staticmethod
    def _truncate_callback_data(value: str) -> str:
        """Truncate callback_data to Telegram's 64-byte UTF-8 limit.

        Slicing by characters can still exceed 64 bytes for non-ASCII input,
        which makes Telegram reject the whole inline keyboard. This truncates on
        a UTF-8 boundary so the payload always fits.
        """
        encoded = value.encode("utf-8")
        if len(encoded) <= TelegramPresentationRenderer._CALLBACK_MAX_BYTES:
            return value
        return encoded[: TelegramPresentationRenderer._CALLBACK_MAX_BYTES].decode(
            "utf-8", "ignore"
        )

    @staticmethod
    def get_limits() -> "PresentationLimits":
        """Get Telegram-specific presentation limits."""
        from praisonaiagents.bots.presentation import PresentationLimits
        return PresentationLimits.telegram()
    
    @staticmethod
    def render(
        presentation: "MessagePresentation",
        callback_store: Optional["CallbackPayloadStoreProtocol"] = None,
    ) -> Dict[str, Any]:
        """Render a presentation for Telegram.
        
        Args:
            presentation: The presentation to render
            callback_store: Optional store that persists overflowing
                ``reply``/``select`` values under a short ``@<ref>`` so long
                option values round-trip losslessly past Telegram's 64-byte
                inline-callback cap. Pass the same instance the inbound registry
                was created with (see ``TelegramBot``).
            
        Returns:
            Dict with 'text' and optional 'reply_markup'
        """
        from praisonaiagents.bots.presentation import (
            BlockType,
            PresentationLimits,
            adapt_presentation,
        )
        
        presentation = adapt_presentation(
            presentation,
            PresentationLimits.telegram(),
            callback_store=callback_store,
        )
        
        text_parts = []
        inline_keyboard = []
        
        for block in presentation.blocks:
            if block.type == BlockType.TEXT or block.type == "text":
                if block.text:
                    text_parts.append(block.text)
            
            elif block.type == BlockType.CONTEXT or block.type == "context":
                if block.text:
                    text_parts.append(f"_{block.text}_")
            
            elif block.type == BlockType.DIVIDER or block.type == "divider":
                text_parts.append("—" * 20)
            
            elif block.type == BlockType.BUTTONS or block.type == "buttons":
                if block.buttons:
                    # Telegram allows multiple buttons per row
                    # We'll put up to 3 buttons per row for better layout
                    current_row = []
                    for button in block.buttons:
                        if len(current_row) >= 3:
                            inline_keyboard.append(current_row)
                            current_row = []
                        
                        # Label is pre-truncated by adapt_presentation()
                        label = button.label
                        
                        # Create button data based on action type
                        button_data = {"text": label}
                        
                        if button.url:
                            button_data["url"] = button.url
                        elif button.action:
                            if button.action.type == "url" and button.action.url:
                                button_data["url"] = button.action.url
                            elif button.action.type == "web_app" and button.action.web_app_url:
                                button_data["web_app"] = {"url": button.action.web_app_url}
                            elif button.action.type == "command" and button.action.command:
                                # For commands, we use callback data
                                button_data["callback_data"] = (
                                    TelegramPresentationRenderer._truncate_callback_data(
                                        f"cmd:{button.action.command}"
                                    )
                                )
                            elif button.action.type == "callback" and button.action.value:
                                button_data["callback_data"] = (
                                    TelegramPresentationRenderer._truncate_callback_data(
                                        button.action.value
                                    )
                                )
                        
                        if "callback_data" not in button_data and "url" not in button_data and "web_app" not in button_data:
                            # Fallback to callback data with label
                            button_data["callback_data"] = (
                                TelegramPresentationRenderer._truncate_callback_data(label)
                            )
                        
                        current_row.append(button_data)
                    
                    if current_row:
                        inline_keyboard.append(current_row)
            
            # Note: SELECT blocks are converted to BUTTONS by adapt_presentation()
            # before this loop runs (Telegram has supports_select=False), so no
            # separate SELECT branch is needed here.
        
        result = {"text": "\n\n".join(text_parts) if text_parts else "\u200B"}  # Zero-width space if no text
        
        if inline_keyboard:
            result["reply_markup"] = {"inline_keyboard": inline_keyboard}
        
        return result


class SlackPresentationRenderer:
    """Renders presentations as Slack blocks."""
    
    @staticmethod
    def get_limits() -> "PresentationLimits":
        """Get Slack-specific presentation limits."""
        from praisonaiagents.bots.presentation import PresentationLimits
        return PresentationLimits.slack()
    
    @staticmethod
    def render(presentation: "MessagePresentation") -> Dict[str, Any]:
        """Render a presentation for Slack.
        
        Args:
            presentation: The presentation to render
            
        Returns:
            Dict with 'blocks' for Slack Block Kit
        """
        from praisonaiagents.bots.presentation import (
            BlockType,
            PresentationLimits,
            adapt_presentation,
        )
        
        presentation = adapt_presentation(presentation, PresentationLimits.slack())
        
        blocks = []
        
        for block in presentation.blocks:
            if block.type == BlockType.TEXT or block.type == "text":
                if block.text:
                    blocks.append({
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": block.text[:3000]
                        }
                    })
            
            elif block.type == BlockType.CONTEXT or block.type == "context":
                if block.text:
                    blocks.append({
                        "type": "context",
                        "elements": [{
                            "type": "mrkdwn",
                            "text": block.text[:3000]
                        }]
                    })
            
            elif block.type == BlockType.DIVIDER or block.type == "divider":
                blocks.append({"type": "divider"})
            
            elif block.type == BlockType.BUTTONS or block.type == "buttons":
                if block.buttons:
                    # Presentation is pre-adapted to Slack limits (priority-aware)
                    elements = []
                    for button in block.buttons:
                        button_element = {
                            "type": "button",
                            "text": {
                                "type": "plain_text",
                                "text": button.label
                            }
                        }
                        
                        # Handle action
                        if button.url:
                            button_element["url"] = button.url
                        elif button.action:
                            if button.action.type == "url" and button.action.url:
                                button_element["url"] = button.action.url
                            elif button.action.type == "command" and button.action.command:
                                button_element["value"] = button.action.command
                                button_element["action_id"] = f"cmd_{hash(button.action.command) % 10000}"
                            elif button.action.type == "callback" and button.action.value:
                                button_element["value"] = button.action.value
                                button_element["action_id"] = f"cb_{hash(button.action.value) % 10000}"
                        
                        # Handle style
                        if button.style == "primary":
                            button_element["style"] = "primary"
                        elif button.style == "danger":
                            button_element["style"] = "danger"
                        
                        elements.append(button_element)
                    
                    if elements:
                        blocks.append({
                            "type": "actions",
                            "elements": elements
                        })
            
            elif block.type == BlockType.SELECT or block.type == "select":
                if block.options:
                    options = []
                    for option in block.options[:100]:
                        opt = {
                            "text": {
                                "type": "plain_text",
                                "text": option.label[:75]
                            },
                            "value": option.value[:75]
                        }
                        if option.description:
                            opt["description"] = {
                                "type": "plain_text",
                                "text": option.description[:75]
                            }
                        options.append(opt)
                    
                    if options:
                        blocks.append({
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": block.placeholder or "Select an option"
                            },
                            "accessory": {
                                "type": "static_select",
                                "placeholder": {
                                    "type": "plain_text",
                                    "text": block.placeholder or "Select..."
                                },
                                "options": options,
                                "action_id": block.action_id or "select_1"
                            }
                        })
        
        return {"blocks": blocks}



_BODY_SEPARATOR = "\n\n"


def _guard_clipped_approval(
    presentation: MessagePresentation,
    limit: int,
    text_parts_of: Any,
) -> tuple[MessagePresentation, str | None]:
    """Keep an approval card deny-only when the renderer clips its body.

    ``adapt_presentation`` checks each text block against the channel limit,
    but a renderer joins the blocks (with separators and wrappers) and clips
    the result to its own body limit. A card whose blocks each fit can still
    lose the end of the action text, so the granting ``/approve`` buttons must
    go there too.

    ``text_parts_of(blocks)`` returns the body parts the renderer builds from
    ``blocks``. When the joined body would exceed ``limit`` and the card has a
    grant button, or already carries the approval-disabled note, the grant
    buttons and the note block are removed from the returned presentation and
    the note text is returned, for :func:`_clip_keeping_note` to put back at the
    end of the clipped body. Otherwise the presentation is returned unchanged
    with ``None``.
    """
    try:
        from praisonaiagents.bots.presentation import (
            APPROVAL_TRUNCATED_NOTE,
            BlockType,
            _is_approval_grant_button,
        )
    except ImportError:  # older core without the deny-only downgrade
        return presentation, None

    if len(_BODY_SEPARATOR.join(text_parts_of(presentation.blocks))) <= limit:
        return presentation, None

    def _type(block: PresentationBlock) -> str:
        return block.type.value if hasattr(block.type, "value") else block.type

    has_grant = any(
        _type(b) == BlockType.BUTTONS.value
        and any(_is_approval_grant_button(btn) for btn in (b.buttons or []))
        for b in presentation.blocks
    )
    has_note = any(
        _type(b) == BlockType.CONTEXT.value and b.text == APPROVAL_TRUNCATED_NOTE
        for b in presentation.blocks
    )
    if not has_grant and not has_note:
        return presentation, None

    blocks = []
    for block in presentation.blocks:
        if _type(block) == BlockType.CONTEXT.value and block.text == APPROVAL_TRUNCATED_NOTE:
            continue
        if _type(block) == BlockType.BUTTONS.value and block.buttons:
            kept = [b for b in block.buttons if not _is_approval_grant_button(b)]
            if not kept:
                continue
            block = dataclasses.replace(block, buttons=kept)
        blocks.append(block)
    return dataclasses.replace(presentation, blocks=blocks), APPROVAL_TRUNCATED_NOTE


def _clip_keeping_note(text_parts: list[str], limit: int, note: str) -> str:
    """Join ``text_parts`` clipped to ``limit`` with ``note`` kept whole at the end."""
    room = limit - len(note) - len(_BODY_SEPARATOR)
    head = _BODY_SEPARATOR.join(p for p in text_parts if p)
    if room <= 0 or not head:
        return note[:limit]
    return head[:room] + _BODY_SEPARATOR + note


def _discord_text_parts(blocks: list[PresentationBlock]) -> list[str]:
    """The body parts Discord builds from ``blocks`` (see ``render``)."""
    parts: list[str] = []
    for block in blocks:
        btype = block.type.value if hasattr(block.type, "value") else block.type
        if btype == "text" and block.text:
            parts.append(block.text)
        elif btype == "context" and block.text:
            parts.append(f"*{block.text}*")
        elif btype == "divider":
            parts.append("—" * 20)
    return parts


def _whatsapp_text_parts(blocks: list[PresentationBlock]) -> list[str]:
    """The body parts WhatsApp builds from ``blocks`` (see ``render``)."""
    parts: list[str] = []
    for block in blocks:
        btype = block.type.value if hasattr(block.type, "value") else block.type
        if btype in ("text", "context") and block.text:
            parts.append(block.text)
        elif btype == "divider":
            parts.append("—" * 20)
    return parts


class DiscordPresentationRenderer:
    """Renders presentations as Discord components."""

    # Discord message content cap.
    _MAX_CONTENT = 2000
    
    @staticmethod
    def get_limits() -> "PresentationLimits":
        """Get Discord-specific presentation limits."""
        from praisonaiagents.bots.presentation import PresentationLimits
        return PresentationLimits.discord()
    
    @staticmethod
    def render(presentation: "MessagePresentation") -> Dict[str, Any]:
        """Render a presentation for Discord.
        
        Args:
            presentation: The presentation to render
            
        Returns:
            Dict with 'content' and optional 'components'
        """
        from praisonaiagents.bots.presentation import (
            BlockType,
            PresentationLimits,
            adapt_presentation,
        )
        
        presentation = adapt_presentation(presentation, PresentationLimits.discord())
        presentation, note = _guard_clipped_approval(
            presentation, DiscordPresentationRenderer._MAX_CONTENT, _discord_text_parts
        )
        
        text_parts = []
        components = []
        
        for block in presentation.blocks:
            if block.type == BlockType.TEXT or block.type == "text":
                if block.text:
                    text_parts.append(block.text)
            
            elif block.type == BlockType.CONTEXT or block.type == "context":
                if block.text:
                    text_parts.append(f"*{block.text}*")
            
            elif block.type == BlockType.DIVIDER or block.type == "divider":
                text_parts.append("—" * 20)
            
            elif block.type == BlockType.BUTTONS or block.type == "buttons":
                if block.buttons:
                    # Discord allows up to 5 buttons per row, 5 rows max
                    action_rows = []
                    current_row = []
                    
                    for button in block.buttons:  # Pre-capped by adapt_presentation()
                        if len(current_row) >= 5:
                            action_rows.append({
                                "type": 1,  # ACTION_ROW
                                "components": current_row
                            })
                            current_row = []
                        
                        button_component = {
                            "type": 2,  # BUTTON
                            "label": button.label[:80]
                        }
                        
                        # Handle style
                        style_map = {
                            "primary": 1,
                            "secondary": 2,
                            "success": 3,
                            "danger": 4,
                        }
                        button_component["style"] = style_map.get(button.style, 2)
                        
                        # Handle action
                        if button.url:
                            button_component["style"] = 5  # LINK style
                            button_component["url"] = button.url
                        elif button.action:
                            if button.action.type == "url" and button.action.url:
                                button_component["style"] = 5
                                button_component["url"] = button.action.url
                            else:
                                # For commands and callbacks, use custom_id
                                if button.action.type == "command" and button.action.command:
                                    button_component["custom_id"] = f"cmd:{button.action.command[:80]}"
                                elif button.action.type == "callback" and button.action.value:
                                    button_component["custom_id"] = button.action.value[:100]
                        
                        if "custom_id" not in button_component and "url" not in button_component:
                            button_component["custom_id"] = f"btn_{hash(button.label) % 10000}"
                        
                        if button.disabled:
                            button_component["disabled"] = True
                        
                        current_row.append(button_component)
                    
                    if current_row:
                        action_rows.append({
                            "type": 1,
                            "components": current_row
                        })
                    
                    components.extend(action_rows)
            
            elif block.type == BlockType.SELECT or block.type == "select":
                if block.options:
                    select_menu = {
                        "type": 3,  # STRING_SELECT
                        "custom_id": block.action_id or f"select_{hash(str(block.options)) % 10000}",
                        "placeholder": block.placeholder or "Select an option",
                        "options": []
                    }
                    
                    for option in block.options[:25]:
                        opt = {
                            "label": option.label[:100],
                            "value": option.value[:100]
                        }
                        if option.description:
                            opt["description"] = option.description[:100]
                        if option.emoji:
                            opt["emoji"] = {"name": option.emoji}
                        if option.default:
                            opt["default"] = True
                        select_menu["options"].append(opt)
                    
                    components.append({
                        "type": 1,
                        "components": [select_menu]
                    })
        
        limit = DiscordPresentationRenderer._MAX_CONTENT
        if note:
            content = _clip_keeping_note(text_parts, limit, f"*{note}*")
        else:
            content = "\n\n".join(text_parts)[:limit] if text_parts else "\u200B"
        result = {"content": content}
        
        if components:
            result["components"] = components[:5]  # Max 5 action rows
        
        if presentation.ephemeral:
            result["flags"] = 64  # EPHEMERAL flag
        
        return result


class WhatsAppPresentationRenderer:
    """Renders presentations as WhatsApp Cloud API interactive messages.

    WhatsApp natively supports two interactive shapes:

    * ``interactive.type == "button"`` — up to 3 tappable reply buttons.
    * ``interactive.type == "list"`` — a menu whose rows map to select
      options (up to 10). Used for ``select`` blocks and for button rows that
      overflow the 3-button reply limit.

    The returned payload is the ``interactive`` object (plus a ``body`` text)
    ready to nest under ``{"type": "interactive", "interactive": ...}``. When a
    presentation has no interactive block, a plain ``{"text": ...}`` payload is
    returned so callers can fall back to a text send.
    """

    # WhatsApp reply buttons: at most 3 per message.
    _MAX_REPLY_BUTTONS = 3
    # WhatsApp list rows: at most 10 across all sections.
    _MAX_LIST_ROWS = 10
    # Reply-button id / list-row id cap (Cloud API rejects ids > 256 chars).
    _MAX_ID_LEN = 256

    @staticmethod
    def get_limits() -> "PresentationLimits":
        """Get WhatsApp-specific presentation limits."""
        from praisonaiagents.bots.presentation import PresentationLimits
        return PresentationLimits.whatsapp()

    @staticmethod
    def _body_limit(presentation: MessagePresentation) -> int:
        """The body cap of the message shape ``render`` picks for ``presentation``.

        Reply-button messages (1 to 3 tappable buttons, no select) cap the body
        at 1024 characters; text and list messages at 4096.
        """
        has_select = False
        tappable = 0
        for block in presentation.blocks:
            btype = block.type.value if hasattr(block.type, "value") else block.type
            if btype == "select" and block.options:
                has_select = True
            elif btype == "buttons" and block.buttons:
                for b in block.buttons:
                    action = b.action
                    atype = None
                    if action is not None:
                        atype = action.type.value if hasattr(action.type, "value") else action.type
                    if not b.url and not (atype == "url" and action.url):
                        tappable += 1
        if not has_select and 0 < tappable <= WhatsAppPresentationRenderer._MAX_REPLY_BUTTONS:
            return 1024
        return 4096

    @staticmethod
    def _button_id(button: "PresentationButton") -> str:
        """Derive a stable reply id (callback/reply/command value) for a button."""
        action = button.action
        value: Optional[str] = None
        if action is not None:
            atype = action.type.value if hasattr(action.type, "value") else action.type
            if atype == "command" and action.command:
                value = f"cmd:{action.command}"
            elif action.value:
                value = action.value
            elif action.url:
                value = action.url
        if not value:
            value = button.label
        return value[: WhatsAppPresentationRenderer._MAX_ID_LEN]

    @staticmethod
    def render(presentation: "MessagePresentation") -> Dict[str, Any]:
        """Render a presentation for WhatsApp Cloud API.

        Returns one of:
        * ``{"text": <str>}`` — no interactive content.
        * ``{"text": <body>, "interactive": {...}}`` — a native interactive
          message (button or list), where ``interactive`` is the Cloud API
          ``interactive`` object.
        """
        from praisonaiagents.bots.presentation import (
            BlockType,
            PresentationLimits,
            adapt_presentation,
        )

        presentation = adapt_presentation(presentation, PresentationLimits.whatsapp())
        presentation, note = _guard_clipped_approval(
            presentation,
            WhatsAppPresentationRenderer._body_limit(presentation),
            _whatsapp_text_parts,
        )

        text_parts: List[str] = []
        buttons: List["PresentationButton"] = []
        select_block: Optional["PresentationBlock"] = None

        for block in presentation.blocks:
            btype = block.type.value if hasattr(block.type, "value") else block.type
            if btype in (BlockType.TEXT, "text"):
                if block.text:
                    text_parts.append(block.text)
            elif btype in (BlockType.CONTEXT, "context"):
                if block.text:
                    text_parts.append(block.text)
            elif btype in (BlockType.DIVIDER, "divider"):
                text_parts.append("—" * 20)
            elif btype in (BlockType.BUTTONS, "buttons"):
                if block.buttons:
                    buttons.extend(block.buttons)
            elif btype in (BlockType.SELECT, "select"):
                # adapt_presentation keeps selects for WhatsApp (supports_select
                # is True); render the first select as a list message.
                if block.options and select_block is None:
                    select_block = block

        # Full body for text/list paths (WhatsApp allows up to 4096 chars for
        # text and list-message bodies). Reply-button messages have a tighter
        # 1024-char body cap, applied separately in that branch below.
        body = ("\n\n".join(p for p in text_parts if p) or "\u200b")[:4096]
        if note:
            body = _clip_keeping_note(text_parts, 4096, note)

        # Link buttons (url actions) cannot be reply buttons; keep them as text
        # links appended to the body so the URL is still reachable.
        url_lines: List[str] = []

        def _is_url_button(btn: "PresentationButton") -> bool:
            if btn.url:
                return True
            action = btn.action
            if action is not None:
                atype = action.type.value if hasattr(action.type, "value") else action.type
                return atype == "url" and bool(action.url)
            return False

        tappable = [b for b in buttons if not _is_url_button(b)]
        for b in buttons:
            if _is_url_button(b):
                link = b.url or (b.action.url if b.action else None)
                if link:
                    url_lines.append(f"{b.label}: {link}")

        # Prefer a native select list; otherwise map buttons to button/list.
        if select_block is not None and select_block.options:
            rows = []
            for option in select_block.options[: WhatsAppPresentationRenderer._MAX_LIST_ROWS]:
                row = {
                    "id": (option.value or option.label)[: WhatsAppPresentationRenderer._MAX_ID_LEN],
                    "title": option.label[:24],
                }
                if option.description:
                    row["description"] = option.description[:72]
                rows.append(row)
            # A list message can only surface the select options as rows, so any
            # non-URL tappable buttons that accompany the select would otherwise
            # be dropped. Inline their labels into the body so they remain
            # visible (URL buttons are already carried in the footer below).
            list_body = body
            if tappable:
                tappable_lines = "\n".join(f"• {b.label}" for b in tappable)
                list_body = (body + "\n\n" + tappable_lines)[:4096]
            interactive = {
                "type": "list",
                "body": {"text": list_body},
                "action": {
                    "button": (select_block.placeholder or "Select")[:20],
                    "sections": [{"title": "Options", "rows": rows}],
                },
            }
            result: Dict[str, Any] = {"text": list_body, "interactive": interactive}
            if url_lines:
                result["interactive"]["footer"] = {"text": "\n".join(url_lines)[:60]}
            return result

        if tappable:
            if len(tappable) <= WhatsAppPresentationRenderer._MAX_REPLY_BUTTONS:
                reply_buttons = [
                    {
                        "type": "reply",
                        "reply": {
                            "id": WhatsAppPresentationRenderer._button_id(b),
                            "title": b.label[:20],  # reply-button title hard cap
                        },
                    }
                    for b in tappable
                ]
                interactive = {
                    "type": "button",
                    # Reply-button messages cap the body at 1024 chars (tighter
                    # than the 4096 allowed for text/list bodies).
                    "body": {
                        "text": _clip_keeping_note(text_parts, 1024, note)
                        if note
                        else body[:1024]
                    },
                    "action": {"buttons": reply_buttons},
                }
            else:
                # Overflow: promote reply buttons into a list message.
                rows = []
                for b in tappable[: WhatsAppPresentationRenderer._MAX_LIST_ROWS]:
                    rows.append({
                        "id": WhatsAppPresentationRenderer._button_id(b),
                        "title": b.label[:24],
                    })
                interactive = {
                    "type": "list",
                    "body": {"text": body},
                    "action": {
                        "button": "Choose",
                        "sections": [{"title": "Options", "rows": rows}],
                    },
                }
            result = {"text": body, "interactive": interactive}
            if url_lines:
                result["interactive"]["footer"] = {"text": "\n".join(url_lines)[:60]}
            return result

        # No interactive content: plain text (append any url links).
        if url_lines:
            body = (body + "\n\n" + "\n".join(url_lines))[:4096]
        return {"text": body}


# The four built-in renderers, registered through the core registration seam
# (``praisonaiagents.bots.presentation.register_presentation_renderer``) so a
# pip-installed channel plugin plugs in a native renderer *the same way* — no
# framework-source edit required. Resolution goes through the core registry, so
# built-in and plugin renderers are indistinguishable to ``render_for``.
_BUILTIN_RENDERERS: Dict[str, type] = {
    "telegram": TelegramPresentationRenderer,
    "slack": SlackPresentationRenderer,
    "discord": DiscordPresentationRenderer,
    "whatsapp": WhatsAppPresentationRenderer,
}


def _register_builtin_renderers() -> None:
    """Register the built-in renderers through the core seam.

    Two safeguards keep this non-destructive and backward compatible:

    - **Older cores**: if the installed ``praisonaiagents`` predates the
      registration seam, the import below fails; we swallow it and return so
      module import still succeeds. ``get_renderer`` then falls back to the
      local ``_BUILTIN_RENDERERS`` map, so Telegram/Slack/Discord/WhatsApp
      presentations keep rendering natively.
    - **Plugin overrides win**: a channel plugin may register a custom renderer
      for a built-in platform before this module is first imported. We only fill
      an *empty* registry slot, so a prior plugin registration is never
      clobbered by the built-in — honouring the "plugins can supersede
      built-ins" contract.
    """
    try:
        from praisonaiagents.bots.presentation import (
            get_presentation_renderer,
            register_presentation_renderer,
        )
    except ImportError:
        return

    for platform, renderer in _BUILTIN_RENDERERS.items():
        if get_presentation_renderer(platform) is None:
            register_presentation_renderer(platform, renderer)


_register_builtin_renderers()


def get_renderer(platform: str) -> Optional[type]:
    """Return the registered renderer class for *platform*, or ``None``.

    Resolves through the core registry so plugin-registered renderers are
    visible here too, then falls back to the built-in map for resilience if the
    installed core predates the registration seam.
    """
    try:
        from praisonaiagents.bots.presentation import get_presentation_renderer

        renderer = get_presentation_renderer(platform)
        if renderer is not None:
            return renderer
    except ImportError:
        pass
    # Older-core fallback: match the registry's case-insensitive lookup so a
    # mixed-case built-in id ("Telegram") still resolves natively.
    key = platform.strip().lower() if isinstance(platform, str) else ""
    return _BUILTIN_RENDERERS.get(key)


def fallback_text(presentation: "MessagePresentation") -> Dict[str, Any]:
    """Flatten a presentation to a plain-text payload for channels without a
    native renderer.

    Text/context/divider blocks become lines; buttons and select options are
    listed as readable text (with any URLs inlined) so the content is never
    silently dropped.
    """
    from praisonaiagents.bots.presentation import BlockType

    # table_to_markdown / chart_to_text were added to the core in a later
    # release than this package's minimum praisonaiagents pin. Import them
    # defensively so text-only presentations still render on older cores; if
    # they are missing, fall back to a compact inline renderer for those blocks.
    try:
        from praisonaiagents.bots.presentation import (
            chart_to_text,
            table_to_markdown,
        )
    except ImportError:
        def table_to_markdown(columns: List[str], rows: List[List[str]]) -> str:
            def _cell(value: Any) -> str:
                return str(value).replace("|", "\\|").replace("\n", " ")

            header = [_cell(c) for c in columns]
            ncols = len(header)
            out = ["| " + " | ".join(header) + " |",
                   "| " + " | ".join(["---"] * ncols) + " |"]
            for row in rows:
                cells = [_cell(c) for c in row][:ncols]
                cells += [""] * (ncols - len(cells))
                out.append("| " + " | ".join(cells) + " |")
            return "\n".join(out)

        def chart_to_text(
            chart_kind: Optional[str],
            series: List[Dict[str, Any]],
            caption: Optional[str] = None,
        ) -> str:
            kind = chart_kind or "chart"
            out = [caption or f"{kind.capitalize()} chart"]
            for entry in series or []:
                label = str(entry.get("label", "series"))
                points = entry.get("points", []) or []
                out.append(f"{label}: " + ", ".join(str(p) for p in points))
            return "\n".join(out)

    lines: List[str] = []
    for block in presentation.blocks:
        btype = block.type.value if hasattr(block.type, "value") else block.type
        if btype in (BlockType.TEXT, "text", BlockType.CONTEXT, "context"):
            if block.text:
                lines.append(block.text)
        elif btype in (BlockType.DIVIDER, "divider"):
            lines.append("—" * 20)
        elif btype in (BlockType.BUTTONS, "buttons"):
            for b in (block.buttons or []):
                url = b.url or (b.action.url if b.action else None)
                lines.append(f"• {b.label}" + (f": {url}" if url else ""))
        elif btype in (BlockType.SELECT, "select"):
            for o in (block.options or []):
                lines.append(f"• {o.label}")
        elif btype == "table":
            columns = getattr(block, "columns", None)
            if columns:
                lines.append(table_to_markdown(columns, getattr(block, "rows", None) or []))
        elif btype == "chart":
            lines.append(
                chart_to_text(
                    getattr(block, "chart_kind", None),
                    getattr(block, "series", None) or [],
                    block.text,
                )
            )
    return {"text": "\n".join(lines) if lines else "\u200b"}


def render_for(platform: str, presentation: "MessagePresentation") -> Dict[str, Any]:
    """Render *presentation* for *platform* through the renderer registry.

    Resolves the platform's registered :class:`PresentationRenderer` through the
    core registry (so plugin-registered renderers resolve identically to
    built-ins) and returns its native payload. Channels with no registered
    renderer fall back to :func:`fallback_text` so interactive content still
    degrades gracefully to readable plain text rather than being dropped.
    """
    renderer = get_renderer(platform)
    if renderer is not None:
        return renderer.render(presentation)
    return fallback_text(presentation)
