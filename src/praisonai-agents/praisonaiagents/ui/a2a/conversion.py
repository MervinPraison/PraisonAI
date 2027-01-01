"""
A2A Message Conversion

Convert between A2A protocol messages and PraisonAI internal format.
"""

import json
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from praisonaiagents.ui.a2a.types import (
    Message,
    Role,
    TextPart,
    FilePart,
    DataPart,
    Artifact,
)
from praisonaiagents.ui.protocols import A2UI_LEGACY_MIME_TYPE, a2ui_mime_type_for, is_a2ui_mime_type


def a2a_to_praisonai_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """
    Convert A2A messages to PraisonAI/OpenAI chat format.
    
    Handles all A2A Part types:
    - TextPart → {"type": "text", "text": ...}
    - FilePart → {"type": "image_url", "image_url": {"url": ...}}
    - DataPart → {"type": "text", "text": json.dumps(data)}
    
    Returns multimodal content list when non-text parts present,
    plain string content when text-only.
    
    Args:
        messages: List of A2A Message objects
        
    Returns:
        List of dicts in OpenAI chat format {"role": ..., "content": ...}
    """
    result = []
    
    for msg in messages:
        # Map A2A role to OpenAI role
        role = "user" if msg.role == Role.USER else "assistant"
        
        content_parts = []
        has_non_text = False
        
        for part in msg.parts:
            if isinstance(part, TextPart):
                content_parts.append({"type": "text", "text": part.text})
            elif isinstance(part, FilePart) and part.file_uri:
                has_non_text = True
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": part.file_uri},
                })
            elif isinstance(part, DataPart):
                has_non_text = True
                content_parts.append({
                    "type": "text",
                    "text": json.dumps(part.data),
                })
            elif hasattr(part, 'text'):
                content_parts.append({"type": "text", "text": part.text})
        
        # Use multimodal list format when non-text parts present,
        # plain string otherwise (backwards compat)
        if has_non_text:
            content = content_parts
        else:
            content = " ".join(p["text"] for p in content_parts)
        
        result.append({
            "role": role,
            "content": content,
        })
    
    return result


def praisonai_to_a2a_message(
    response: str,
    message_id: Optional[str] = None,
    context_id: Optional[str] = None,
    task_id: Optional[str] = None,
) -> Message:
    """
    Convert PraisonAI response to A2A Message.
    
    Args:
        response: Text response from agent
        message_id: Optional message ID (auto-generated if not provided)
        context_id: Optional context ID
        task_id: Optional task ID
        
    Returns:
        A2A Message object
    """
    msg_id = message_id or f"msg-{uuid.uuid4().hex[:12]}"
    
    return Message(
        message_id=msg_id,
        role=Role.AGENT,
        parts=[TextPart(text=response)],
        context_id=context_id,
        task_id=task_id,
    )


def find_a2ui_tool_result(
    chat_history: Optional[List[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """Return the last A2UI tool result of the current turn, if any."""
    if not chat_history:
        return None
    for msg in reversed(chat_history):
        if msg.get("role") == "user":
            return None  # older surfaces answered an earlier message
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if content is None:
            continue
        data: Any = content if isinstance(content, dict) else None
        if data is None:
            try:
                data = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                continue
        if isinstance(data, dict) and is_a2ui_mime_type(data.get("mime_type")):
            return data
    return None


def chat_in_turn(
    agent: Any, user_input: str, *, wanted: Optional[Callable[[], bool]] = None,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """Return the agent's reply and its history as it was when that turn ended.

    Read later, the history can already hold the turn of another request. It is
    empty when the turn left none, such as when a guardrail refused the input.
    A turn no longer wanted after the wait returns (None, []) without calling
    the agent. A turn cut while running raises on every model route.
    """
    from praisonaiagents.agent.chat_mixin import _chat_or_raise_if_cut
    from praisonaiagents.agent.turn_lock import serial_turn

    @serial_turn
    def turn(agent):
        if wanted is not None and not wanted():
            return None, []
        before = (getattr(agent, "chat_history", None) or [None])[-1]
        response = _chat_or_raise_if_cut(agent, user_input)
        history = list(getattr(agent, "chat_history", None) or [])
        return response, history if history and history[-1] is not before else []

    return turn(agent)


def create_a2ui_artifact(
    result: Dict[str, Any],
    artifact_id: Optional[str] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Artifact:
    """Create an A2A Artifact with the DataPart(s) of an A2UI tool result."""
    art_id = artifact_id or f"art-{uuid.uuid4().hex[:12]}"
    messages = result.get("messages")
    a2ui_part = result.get("a2ui_part")
    if messages is None:
        messages = a2ui_part.get("messages", [a2ui_part]) if isinstance(a2ui_part, dict) else []
    mime_type = a2ui_mime_type_for(messages)
    # Since v0.9 the data is the list of messages. v0.8 has one message per part.
    payloads = messages if mime_type == A2UI_LEGACY_MIME_TYPE else [messages]

    return Artifact(
        artifact_id=art_id,
        name=name,
        description=description,
        parts=[DataPart(data=data, metadata={"mimeType": mime_type}) for data in payloads],
    )


def create_response_artifact(
    content: str,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    artifact_id: Optional[str] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Artifact:
    """Build artifact from response text, preferring A2UI DataPart when present in history."""
    a2ui = find_a2ui_tool_result(chat_history)
    if a2ui:
        return create_a2ui_artifact(
            a2ui, artifact_id=artifact_id, name=name, description=description
        )
    return create_artifact(
        content, artifact_id=artifact_id, name=name, description=description
    )


def create_artifact(
    content: str,
    artifact_id: Optional[str] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Artifact:
    """
    Create an A2A Artifact from response content.
    
    Args:
        content: Text content for the artifact
        artifact_id: Optional artifact ID (auto-generated if not provided)
        name: Optional artifact name
        description: Optional artifact description
        
    Returns:
        A2A Artifact object
    """
    art_id = artifact_id or f"art-{uuid.uuid4().hex[:12]}"
    
    return Artifact(
        artifact_id=art_id,
        name=name,
        description=description,
        parts=[TextPart(text=content)],
    )


def extract_user_input(messages: List[Message]) -> str:
    """
    Extract the last user input from a list of messages.
    
    Handles all Part types: TextPart text is included directly,
    FilePart URIs noted, DataPart serialized to JSON.
    
    Args:
        messages: List of A2A Message objects
        
    Returns:
        Text content of the last user message, or empty string if none
    """
    # Find the last user message
    for msg in reversed(messages):
        if msg.role == Role.USER:
            content_parts = []
            for part in msg.parts:
                if isinstance(part, TextPart):
                    content_parts.append(part.text)
                elif isinstance(part, FilePart) and part.file_uri:
                    content_parts.append(f"[file: {part.file_uri}]")
                elif isinstance(part, DataPart):
                    content_parts.append(json.dumps(part.data))
                elif hasattr(part, 'text'):
                    content_parts.append(part.text)
            return " ".join(content_parts)
    
    return ""

