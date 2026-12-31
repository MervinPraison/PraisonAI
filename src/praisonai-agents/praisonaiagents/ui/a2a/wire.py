"""
A2A 1.0 JSON (JSON-RPC binding).

The models in ``types.py`` keep their Python names and values. This module turns
them into the JSON of A2A 1.0: enum names of the proto file, one ``Part`` shape,
``task``/``statusUpdate``/``artifactUpdate`` wrappers and the 1.0 agent card.
Requests with the earlier method names (``message/send``) are answered as before.
"""

import base64
import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from praisonaiagents.ui.a2a.types import (
    AgentCard, Artifact, DataPart, FilePart, Message, Role, Task, TaskStatus,
)

PROTOCOL_VERSION = "1.0"

# A2A error codes (specification section 5.4)
TASK_NOT_FOUND = -32001
PUSH_NOT_SUPPORTED = -32003
UNSUPPORTED_OPERATION = -32004
CONTENT_TYPE_NOT_SUPPORTED = -32005
VERSION_NOT_SUPPORTED = -32009

# 1.0 method name -> the earlier name. The name of a request decides the answer's shape.
METHODS = {
    "SendMessage": "message/send",
    "SendStreamingMessage": "message/stream",
    "GetTask": "tasks/get",
    "ListTasks": "tasks/list",
    "CancelTask": "tasks/cancel",
    "SubscribeToTask": "tasks/resubscribe",
    "GetExtendedAgentCard": "agent/getExtendedCard",
    "CreateTaskPushNotificationConfig": "tasks/pushNotificationConfig/set",
    "GetTaskPushNotificationConfig": "tasks/pushNotificationConfig/get",
    "ListTaskPushNotificationConfigs": "tasks/pushNotificationConfig/list",
    "DeleteTaskPushNotificationConfig": "tasks/pushNotificationConfig/delete",
}

_TEXT_MODES = ["text/plain"]


def _clean(data: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in data.items() if value is not None}


def is_supported_version(version: Optional[str]) -> bool:
    """The ``A2A-Version`` header: empty means 0.3, patch numbers do not count."""
    return not version or ".".join(version.strip().split(".")[:2]) in ("0.3", "1.0")


def params_problem(params: Dict[str, Any]) -> Optional[str]:
    """What is wrong with the options of a request, or None."""
    config = params.get("configuration") or {}
    if not isinstance(config, dict):
        return "configuration must be an object"
    for length in (params.get("historyLength"), config.get("historyLength")):
        if length is not None and (type(length) is not int or length < 0):  # True is no number
            return "historyLength must be 0 or more"
    return None


def role_from_wire(role: str) -> str:
    """``ROLE_USER`` (1.0) and ``user`` (0.3) are the same role."""
    return role[len("ROLE_"):].lower() if role.startswith("ROLE_") else role


def _state(state: Any) -> str:
    name = "CANCELED" if state.name == "CANCELLED" else state.name  # the spec's spelling
    return f"TASK_STATE_{name}"


def _part(part: Any) -> Dict[str, Any]:
    if isinstance(part, FilePart):
        raw = base64.b64encode(part.file_bytes).decode() if part.file_bytes else None
        content = _clean({"url": part.file_uri, "raw": raw, "mediaType": part.media_type, "filename": part.name})
    elif isinstance(part, DataPart):
        content = {"data": part.data}  # null is a value here
    else:
        content = {"text": part.text}
    return {**content, **_clean({"metadata": part.metadata})}


def _message(message: Message, context_id: Optional[str]) -> Dict[str, Any]:
    return _clean({
        **message.model_dump(by_alias=True, include={"message_id", "task_id", "metadata"}),
        "contextId": message.context_id or context_id,
        "role": "ROLE_USER" if message.role == Role.USER else "ROLE_AGENT",
        "parts": [_part(p) for p in message.parts],
        "extensions": list(message.extensions) if message.extensions else None,
        "referenceTaskIds": message.reference_task_ids,
    })


def _artifact(artifact: Artifact) -> Dict[str, Any]:
    return _clean({
        **artifact.model_dump(by_alias=True, include={"artifact_id", "name", "description", "metadata"}),
        "parts": [_part(p) for p in artifact.parts],
        "extensions": list(artifact.extensions) if artifact.extensions else None,
    })


def _status(status: TaskStatus, context_id: Optional[str]) -> Dict[str, Any]:
    return _clean({
        "state": _state(status.state),
        "message": _message(status.message, context_id) if status.message else None,
        # "All times are UTC", written with Z and no other offset.
        "timestamp": status.timestamp.replace("+00:00", "Z") if status.timestamp else None,
    })


def task_to_wire(task: Task, history_length: Optional[int] = None, artifacts: bool = True) -> Dict[str, Any]:
    """Return the 1.0 JSON of a task. ``history_length`` 0 leaves the history out."""
    history = task.history or []
    if history_length is not None:
        history = history[-history_length:] if history_length > 0 else []
    return _clean({
        "id": task.id,
        "contextId": task.context_id,
        "status": _status(task.status, task.context_id),
        "artifacts": [_artifact(a) for a in task.artifacts or []] or None if artifacts else None,
        "history": [_message(m, task.context_id) for m in history] or None,
        "metadata": task.metadata,
    })


def card_to_wire(card: AgentCard) -> Dict[str, Any]:
    """Return the agent card with the 1.0 fields next to the earlier ones."""
    data = card.model_dump(by_alias=True, exclude_none=True)
    data["supportedInterfaces"] = [
        {"url": card.url, "protocolBinding": "JSONRPC", "protocolVersion": PROTOCOL_VERSION},
    ]
    description = data.setdefault("description", card.name)
    data.setdefault("defaultInputModes", _TEXT_MODES)
    data.setdefault("defaultOutputModes", _TEXT_MODES)
    # Required, with at least one entry: an agent without tools has itself to offer.
    data.setdefault("skills", [{"id": "chat", "name": card.name, "description": description, "tags": ["chat"]}])
    for skill in data["skills"]:
        skill.setdefault("tags", ["skill"])
    provider = data.get("provider")
    if provider and not (provider.get("organization") and provider.get("url")):
        provider.setdefault("organization", provider.get("name", card.name))
        provider.setdefault("url", card.url)
    for scheme in data.get("securitySchemes", {}).values():
        for old, new in _SCHEME_NAMES.items():
            if old in scheme:
                scheme[new] = dict(scheme[old])
        if "apiKeySecurityScheme" in scheme:
            scheme["apiKeySecurityScheme"]["location"] = scheme["apiKeySecurityScheme"].pop("in")
    if card.security:
        data["securityRequirements"] = [
            {"schemes": {name: {"list": scopes} for name, scopes in requirement.items()}}
            for requirement in card.security
        ]
    return data


_SCHEME_NAMES = {
    "apiKey": "apiKeySecurityScheme",
    "http": "httpAuthSecurityScheme",
    "oauth2": "oauth2SecurityScheme",
    "openIdConnect": "openIdConnectSecurityScheme",
    "mutualTls": "mtlsSecurityScheme",
}


def list_tasks_to_wire(tasks: List[Task], params: Dict[str, Any]) -> Dict[str, Any]:
    """Return a ``ListTasksResponse``: newest first, filtered and paged. Raises ValueError."""
    def key(task: Task) -> Tuple[str, str]:
        return (task.status.timestamp or "", task.id)

    size = params.get("pageSize")
    size = 50 if size is None else size
    if not isinstance(size, int) or not 1 <= size <= 100:
        raise ValueError("pageSize must be between 1 and 100")
    if params.get("status"):
        tasks = [t for t in tasks if _state(t.status.state) == params["status"]]
    if params.get("statusTimestampAfter"):
        after = datetime.fromisoformat(params["statusTimestampAfter"].replace("Z", "+00:00"))
        tasks = [t for t in tasks if t.status.timestamp and datetime.fromisoformat(t.status.timestamp) >= after]
    tasks = sorted(tasks, key=key, reverse=True)
    total = len(tasks)
    if params.get("pageToken"):
        cursor = tuple(params["pageToken"].split("|", 1))
        if len(cursor) != 2:
            raise ValueError("pageToken is not valid")
        tasks = [t for t in tasks if key(t) < cursor]
    page = tasks[:size]
    return {
        "tasks": [
            task_to_wire(t, params.get("historyLength"), artifacts=bool(params.get("includeArtifacts")))
            for t in page
        ],
        "nextPageToken": "|".join(key(page[-1])) if len(tasks) > size else "",
        "pageSize": size,
        "totalSize": total,
    }


class A2AWireEncoder:
    """Stream events as 1.0 ``StreamResponse`` objects in JSON-RPC responses."""

    opens_with_task = True

    def __init__(self, request_id: Any, history_length: Optional[int] = None):
        self.request_id = request_id
        self.history_length = history_length

    def _encode(self, result: Dict[str, Any]) -> str:
        body = {"jsonrpc": "2.0", "id": self.request_id, "result": result}
        return f"data: {json.dumps(body, default=str)}\n\n"

    def encode_task(self, task: Task) -> str:
        return self._encode({"task": task_to_wire(task, self.history_length)})

    def encode_task_status(self, event) -> str:
        return self._encode({"statusUpdate": _clean({
            "taskId": event.task_id, "contextId": event.context_id,
            "status": _status(event.status, event.context_id), "metadata": event.metadata,
        })})

    def encode_task_artifact(self, event) -> str:
        return self._encode({"artifactUpdate": _clean({
            "taskId": event.task_id, "contextId": event.context_id, "artifact": _artifact(event.artifact),
            "append": event.append, "lastChunk": event.last_chunk, "metadata": event.metadata,
        })})

    def encode_done(self) -> str:
        return ""  # 1.0 ends a stream by closing it
