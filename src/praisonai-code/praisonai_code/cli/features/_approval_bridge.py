"""Approval resolution for the standalone ``praisonai-code`` hot path.

The common backends (``console``/``plan``/``accept-edits``/``bypass``/``auto``/
``agent``/``none``) resolve locally against the core SDK and the local
``InteractiveCLIApprovalBackend`` — no wrapper package required. Channel bot
backends (``slack``/``telegram``/``discord``/``webhook``/``http``/``secure``/
``presentation``) live in the optional wrapper (``pip install praisonai``) and
are delegated there only when requested.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import warnings
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Iterator, List, Optional

logger = logging.getLogger(__name__)

# Backends that require praisonai-bot (channel approval handlers).
_WRAPPER_BACKENDS = frozenset(
    {"slack", "telegram", "discord", "webhook", "http", "secure", "presentation"}
)


def resolve_approval_backend(
    value: Optional[str],
    non_interactive: bool = False,
    permissions_config: Optional[dict] = None,
) -> Optional[Any]:
    """Resolve a CLI ``--approval`` value to an approval backend instance.

    Standalone-capable backends are built locally; channel bot backends are
    delegated to the wrapper package when available.
    """
    if value is None:
        return None

    if isinstance(value, bool):
        value = "true" if value else "false"

    name = str(value).lower().strip()

    if name in ("none", "false", "no", "0"):
        return None

    if name in ("true", "console", "yes", "1"):
        from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend
        return InteractiveCLIApprovalBackend(
            non_interactive=non_interactive, permissions_config=permissions_config
        )

    if name == "stream":
        from praisonai_code.cli.approval_backend import StreamApprovalBackend
        return StreamApprovalBackend(permissions_config=permissions_config)

    if name == "auto":
        from praisonaiagents.approval.backends import AutoApproveBackend
        return AutoApproveBackend()

    if name in ("plan", "accept-edits", "bypass"):
        from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend
        from praisonaiagents.permissions import PermissionMode
        mode = {
            "plan": PermissionMode.PLAN,
            "accept-edits": PermissionMode.ACCEPT_EDITS,
            "bypass": PermissionMode.BYPASS,
        }[name]
        return InteractiveCLIApprovalBackend(
            permission_mode=mode,
            non_interactive=non_interactive,
            permissions_config=permissions_config,
        )

    if name == "agent":
        from praisonaiagents.approval import AgentApproval
        from praisonaiagents import Agent
        reviewer = Agent(
            name="approval-reviewer",
            instructions=(
                "You are a security reviewer. Only approve low-risk read "
                "operations. Deny anything destructive. Respond with exactly "
                "one word: APPROVE or DENY"
            ),
        )
        return AgentApproval(approver_agent=reviewer)

    if name in _WRAPPER_BACKENDS:
        from praisonai_code._bot_bridge import import_bot_module

        mod = import_bot_module("praisonai_bot.cli.approval_backends")
        return mod.resolve_channel_approval_backend(name)

    from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend  # noqa: F401
    valid = (
        "console, stream, plan, accept-edits, bypass, auto, agent, none, "
        + ", ".join(sorted(_WRAPPER_BACKENDS))
    )
    raise ValueError(
        f"Unknown approval backend: {value!r}. Valid options: {valid}"
    )


def resolve_approval_config(
    backend_name: Optional[str] = None,
    all_tools: bool = False,
    timeout: Optional[str] = None,
    non_interactive: bool = False,
    permissions_config: Optional[dict] = None,
    ready_answers_only: bool = False,
    implied_by_rules: bool = False,
) -> Optional[Any]:
    """Build an approval value for ``Agent(approval=...)``.

    Returns the plain backend when no extra flags are set (backward
    compatible), otherwise an :class:`ApprovalConfig`. ``ready_answers_only``
    is for a console that rules imply: it does not wait on a silent stdin. With
    ``implied_by_rules``, ``PRAISONAI_AUTO_APPROVE`` approves only what it does
    in a run without rules, or what a rule names.
    """
    backend = resolve_approval_backend(
        backend_name,
        non_interactive=non_interactive,
        permissions_config=permissions_config,
    )
    if backend is None:
        return None
    if ready_answers_only:
        backend.ready_answers_only = True
    if implied_by_rules:
        backend.implied_by_rules = True

    parsed_timeout: Optional[float] = 0  # 0 = use backend default
    if timeout is not None:
        if str(timeout).lower() == "none":
            parsed_timeout = None  # indefinite
        else:
            try:
                parsed_timeout = float(timeout)
            except ValueError:
                logger.warning(
                    "Invalid --approval-timeout value: %r, using backend default",
                    timeout,
                )
                parsed_timeout = 0

    if not all_tools and parsed_timeout == 0 and not permissions_config:
        return backend

    from praisonaiagents.approval.protocols import ApprovalConfig
    return ApprovalConfig(
        backend=backend,
        all_tools=all_tools,
        timeout=parsed_timeout,
        permissions=permissions_config,
    )


def resolve_run_approval(
    approval: Optional[str],
    *,
    all_tools: bool = False,
    timeout: Optional[str] = None,
    permissions_config: Optional[dict] = None,
) -> Optional[Any]:
    """Approval value for a single-agent run, shared by every output mode.

    A permission policy with no explicit ``--approval`` uses the console backend
    so its rules are enforced. Without a terminal that backend fails closed: an
    unmatched ``ask`` rule denies instead of reading piped stdin as consent.
    """
    if not (approval or permissions_config):
        return None
    non_interactive = approval is None and not (sys.stdin and sys.stdin.isatty())
    return resolve_approval_config(
        approval or "console",
        all_tools=all_tools,
        timeout=timeout,
        non_interactive=non_interactive,
        permissions_config=permissions_config,
        implied_by_rules=non_interactive,
    )


_command_has_rules = False  # a running command applied its rules, flags included


def apply_user_permissions(flag_rules: Optional[dict] = None, ctx: Optional[Any] = None) -> None:
    """Apply the user's permission rules to every agent this process builds.

    ``flag_rules`` (``--allow``/``--deny``/``--permissions``) are layered over
    the ``permissions`` section of the resolved config, which is loaded when the
    first agent is built. With the command's ``ctx``, the previous rules are
    restored when the command ends; until then a call without one changes nothing.
    """
    global _command_has_rules
    if ctx is None and _command_has_rules:
        return
    try:
        folder: Optional[str] = os.getcwd()  # the run may move to a worktree before it builds an agent
    except OSError:
        folder = None

    def load() -> dict:
        from praisonai_code.cli.commands.run import _permissions_from_config
        from praisonai_code.cli.configuration.resolver import ConfigResolver

        config_rules = None
        try:  # own resolver: the shared one keeps the folder it was first used in
            with warnings.catch_warnings():  # commands that use the config show its warnings
                warnings.simplefilter("ignore")
                config_rules = _permissions_from_config(ConfigResolver(folder).resolve())
        except Exception as e:  # noqa: BLE001 -- commands that need no config still run
            logger.warning("No permission rules read from the config, which could not be loaded: %s", e)
        return {**(config_rules or {}), **(flag_rules or {})}

    try:
        from praisonaiagents.permissions.user_rules import set_user_permissions
    except ImportError:  # older core: rules reach agents through ``approval`` only
        if load():
            logger.warning("Upgrade praisonaiagents to apply permission rules to every agent.")
        return

    previous = set_user_permissions(load)
    if ctx is not None:
        outer, _command_has_rules = _command_has_rules, True

        def restore() -> None:
            global _command_has_rules
            _command_has_rules = outer
            set_user_permissions(previous)

        ctx.call_on_close(restore)


_calls_lock = threading.Lock()
_calls = 0  # legacy calls running now
_restore_after_calls: List[Callable[[], None]] = []


@contextmanager
def user_permissions_for_call() -> Iterator[None]:
    """Apply the user's config rules until the call ends, then restore the previous ones.

    A command that applied its own rules keeps them. Calls that overlap in
    several threads share the rules; the last one to end restores them.
    """
    global _calls
    with _calls_lock:
        if not _calls and not _command_has_rules:
            apply_user_permissions(ctx=SimpleNamespace(call_on_close=_restore_after_calls.append))
        _calls += 1
    try:
        yield
    finally:
        with _calls_lock:
            _calls -= 1
            if not _calls and _restore_after_calls:
                _restore_after_calls.pop()()
