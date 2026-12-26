"""Run turns of WebSocket sessions in their own processes, so that a stuck one can be killed.

Selected with ``gateway.executor: {kind: subprocess}`` in ``gateway.yaml``. The
process is ``_turn_worker``. It builds the agent again from the loaded config.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sys
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Set

from praisonaiagents.gateway.protocols import TurnPlacement, WorkerWedgedError

logger = logging.getLogger(__name__)

_POLL_SECONDS = 0.2
# For a worker that has answered, to end by itself. The core waits up to 5
# seconds for MCP servers and commands to stop, and a kill would leave them running.
_EXIT_SECONDS = 8.0


def session_history(session: Any, content: str) -> List[Dict[str, str]]:
    """Return the messages before the current one (``content``) as chat history.

    A message that arrived later is still queued, so it is left out. An answer
    that was given while other messages waited follows the message it answers.
    """
    agents = {session.agent_id, "assistant"}
    messages = session.get_messages()
    current = getattr(session, "_turn_message_id", None)
    if current is None:  # a queue restored after a restart has only the text
        current = next((
            m.message_id for m in reversed(messages)
            if m.sender_id not in agents and str(m.content) == content
        ), None)
    asked = {m.message_id for m in messages if m.sender_id not in agents}
    answers: Dict[str, List[Any]] = {}
    for message in messages:
        if message.sender_id in agents and message.reply_to in asked:
            answers.setdefault(message.reply_to, []).append(message)

    ordered, reached = [], False
    for message in messages:
        if message.sender_id in agents:
            if message.reply_to not in asked:
                ordered.append(message)
            continue
        reached = reached or (current is not None and message.message_id == current)
        if not reached:
            ordered += [message, *answers.get(message.message_id, ())]
    return [
        {"role": "assistant" if m.sender_id in agents else "user", "content": str(m.content)}
        for m in ordered
    ]


async def _exchange(process: asyncio.subprocess.Process, payload: bytes) -> bytes:
    try:
        process.stdin.write(payload)
        await process.stdin.drain()
    except ConnectionError:
        logger.debug("The turn worker ended before it had read its request")
    process.stdin.close()
    return await process.stdout.read()


class SubprocessTurnExecutor:
    """A ``TurnExecutorProtocol`` that gives every turn a new process.

    Args:
        get_config: Returns the config that the gateway runs with now.
    """

    def __init__(self, get_config: Callable[[], Optional[Mapping[str, Any]]]) -> None:
        self._get_config = get_config
        self._epochs: Dict[str, int] = {}
        self._in_process: Set[Any] = set()
        self._spent: Dict[Any, float] = {}  # USD by agent, for ``max_budget``

    def _command(self) -> List[str]:
        # ``-m`` alone would search the working directory first, and would miss a
        # path that the gateway added at run time. So the worker gets our path.
        safe_path = ["-P"] if sys.version_info >= (3, 11) else []
        return [
            sys.executable, *safe_path, "-c",
            f"import sys; sys.path[:] = {[str(path) for path in sys.path]!r}; "
            "from praisonai_bot.gateway._turn_worker import main; main()",
        ]

    async def place(self, session_id: str) -> TurnPlacement:
        return TurnPlacement(session_id, "subprocess", self._epochs.get(session_id, 0))

    async def execute_turn(
        self,
        placement: TurnPlacement,
        turn: Callable[[], Awaitable[Any]],
        *,
        cancel_token: Any = None,
        limits: Any = None,
    ) -> Any:
        # The gateway's ``turn`` calls ``run_request``.
        return await turn()

    async def teardown(self, placement: TurnPlacement, *, reason: str) -> None:
        self._epochs[placement.session_id] = placement.epoch + 1

    def can_run(self, agent_id: Any) -> bool:
        """Whether a worker can build this agent, which takes an entry under ``agents:``."""
        if agent_id in ((self._get_config() or {}).get("agents") or {}):
            return True
        if agent_id not in self._in_process:
            self._in_process.add(agent_id)
            logger.warning(
                "Agent '%s' is not under 'agents:' in the gateway config, so its turns "
                "run in the gateway process and gateway.executor does not apply", agent_id,
            )
        return False

    async def run_request(
        self,
        request: Mapping[str, Any],
        *,
        cancel_token: Any = None,
        limits: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Run one turn in a new worker and return its result.

        Raises:
            WorkerWedgedError: It took longer than ``wall_seconds``, or ended without a result.
            InterruptedError: ``cancel_token`` was set.
            RuntimeError: The turn itself failed.
        """
        from praisonaiagents.permissions.user_rules import get_user_permissions
        from praisonaiagents.utils.process import end_async_process, ends_with_program

        config = self._get_config() or {}
        limits = limits or {}
        agent_id = request["agent_id"]
        # This holds API keys. It goes through stdin and into no argument or log.
        payload = json.dumps({
            **request,
            "agent": config["agents"][agent_id],
            "default_model": (config.get("provider") or {}).get("model"),
            "guardrails": (config.get("guardrails") or {}).get("registry"),
            "mcp_servers": config.get("mcp_servers"),
            "hooks_outbound": (config.get("gateway") or {}).get("hooks_outbound"),
            "permissions": get_user_permissions(),
            "spent": self._spent.get(agent_id, 0.0),
            "limits": dict(limits),
        }, default=str).encode()

        loop = asyncio.get_running_loop()
        wall_seconds = limits.get("wall_seconds")
        deadline = loop.time() + wall_seconds if wall_seconds else math.inf
        process = await asyncio.create_subprocess_exec(
            *self._command(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        exchange = asyncio.ensure_future(_exchange(process, payload))
        try:
            with ends_with_program(process):
                ended = False
                while not (await asyncio.wait({exchange}, timeout=_POLL_SECONDS))[0]:
                    if cancel_token is not None and cancel_token.is_set():
                        reason = getattr(cancel_token, "reason", None) or "user"
                        raise InterruptedError(f"Turn cancelled: {reason}")
                    if loop.time() >= deadline:
                        raise WorkerWedgedError(f"no answer within {wall_seconds:g} seconds")
                    if ended:  # and a process that it forked still holds the pipe
                        raise WorkerWedgedError("it ended and left a process behind")
                    ended = process.returncode is not None
                exit_deadline = loop.time() + _EXIT_SECONDS
                while process.returncode is None and loop.time() < exit_deadline:
                    await asyncio.sleep(0.02)
            try:
                # The worker writes one line. Python itself may have printed before it.
                reply = json.loads(exchange.result().strip().rpartition(b"\n")[2])
                succeeded, value = reply["ok"], reply["result" if reply["ok"] else "error"]
            except (ValueError, KeyError, TypeError):
                raise WorkerWedgedError(
                    f"it ended without a result (exit code {process.returncode})"
                ) from None
        except WorkerWedgedError as exc:
            logger.warning(
                "The turn worker of session %s was given up: %s", request.get("session_id"), exc
            )
            exc._turn_used_tools = True  # nobody knows, so a client must not repeat the turn
            raise
        finally:
            exchange.cancel()
            await end_async_process(process)
        self._spent[agent_id] = self._spent.get(agent_id, 0.0) + reply.get("cost", 0.0)
        if succeeded:
            return value
        failure = RuntimeError(value)
        failure._turn_error_payload = reply.get("details")  # what the client gets
        raise failure
