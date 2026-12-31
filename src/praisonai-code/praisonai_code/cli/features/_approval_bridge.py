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
import re
import sys
import threading
import warnings
from contextlib import contextmanager, suppress
from functools import lru_cache
from itertools import chain, combinations
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

# Backends that require praisonai-bot (channel approval handlers).
_WRAPPER_BACKENDS = frozenset(
    {"slack", "telegram", "discord", "webhook", "http", "secure", "presentation"}
)


def resolve_approval_backend(
    value: Optional[str],
    non_interactive: bool = False,
    permissions_config: Optional[dict] = None,
    project_dir: Optional[str] = None,
) -> Optional[Any]:
    """Resolve a CLI ``--approval`` value to an approval backend instance.

    ``project_dir`` is where "always allow" answers count (default: the current folder).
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
            project_dir, non_interactive=non_interactive, permissions_config=permissions_config
        )

    if name == "stream":
        from praisonai_code.cli.approval_backend import StreamApprovalBackend
        return StreamApprovalBackend(project_dir=project_dir, permissions_config=permissions_config)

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
            project_dir,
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


_active: List[Callable[[], dict]] = []  # rules of the commands and calls running now, newest last
_active_lock = threading.RLock()
_rules_before: Any = None  # what this process had before the first of them


def running_command() -> Optional[Callable[[], dict]]:
    """The rules of the newest command running in this process: an identity for it."""
    newest = _active[-1:]  # no lock: the config is loaded while the core holds its own
    return newest[0] if newest else None


def _hold_rules(rules: Callable[[], dict]) -> Callable[[], None]:
    """Apply ``rules`` until the returned function is called.

    Commands may overlap and end in any order: each removes only its own rules,
    and the newest of those that remain apply.
    """
    global _rules_before
    from praisonaiagents.permissions.user_rules import set_user_permissions

    with _active_lock:
        if rules is not running_command():
            previous = set_user_permissions(rules)
            if not _active:
                _rules_before = previous
        _active.append(rules)

    def release() -> None:
        with _active_lock:
            newest = running_command()
            _active.remove(rules)
            if running_command() is not newest:
                set_user_permissions(_active[-1] if _active else _rules_before)

    return release


def _opened(folder: Optional[str], sources: tuple, left_out: tuple) -> List[str]:
    """The config files of the sources that were *left_out*."""
    from praisonai_code.cli.configuration.resolver import ConfigResolver

    names: List[str] = []
    for source in left_out:
        needed = (source, "global") if source == "managed" else (source,)  # the user's config names the managed one
        resolver = ConfigResolver(folder, skip=tuple(s for s in sources if s not in needed))
        with warnings.catch_warnings(), suppress(Exception):
            warnings.simplefilter("ignore")
            resolver.resolve()
        names += resolver.opened
    return names


def _refuse_without_rules(left_out: Dict[str, str]) -> None:
    """Raise for a config that was *left_out* although it has a ``permissions`` section."""
    for source, problem in left_out.items():
        text: Optional[bytes] = os.environ.get(source, "").encode("utf-8", "replace")  # the variable with a config in it
        if not text:
            try:
                with open(source, "rb") as f:
                    text = f.read().replace(b"\0", b"")  # as in UTF-16
            except FileNotFoundError:
                pass
            except OSError:
                text = None  # nobody can tell whether it has rules
        if text is None or re.search(
                rb"""(?m)^[^#\n]*\bpermissions["']?[ \t]*[:=]|^[ \t]*\[[ \t]*["']?permissions["']?[ \t]*[].]""", text):
            from praisonaiagents.permissions.config_rules import PermissionRulesError
            raise PermissionRulesError(f"The permission rules in {source} cannot be read: {problem}")


def _user_rules(flag_rules: Optional[dict] = None) -> Callable[[], dict]:
    """Loader of the config's rules under ``flag_rules``; it reads the config once."""
    try:
        folder: Optional[str] = os.getcwd()  # the run may move to a worktree before it builds an agent
    except OSError:
        folder = None

    @lru_cache(maxsize=None)
    def load() -> dict:
        from praisonai_code.cli.commands.run import _layer_flag_rules
        from praisonai_code.cli.configuration.resolver import ConfigResolver
        try:
            from praisonaiagents.permissions.config_rules import PermissionRulesError as Unreadable
        except ImportError:  # older core, which cannot read any rules: a config without rules still works
            Unreadable = ImportError

        # A file that cannot be loaded does not switch off the rules of the others.
        # The managed one goes before the user's own, which names it.
        sources = ("env", "personal", "project", "managed", "global")
        reason = ""
        for skip in chain.from_iterable(combinations(sources, n) for n in range(len(sources))):
            try:  # own resolver: the shared one keeps the folder it was first used in
                with warnings.catch_warnings():  # commands that use the config show its warnings
                    warnings.simplefilter("ignore")
                    resolver = ConfigResolver(folder, skip=skip)
                    rules = _layer_flag_rules(resolver.resolve(), flag_rules) or {}
            except Unreadable:
                raise
            except Exception as e:  # noqa: BLE001 -- commands that need no config still run
                if not skip:
                    reason = str(e)
                    logger.warning("No permission rules read from the config file that could not be loaded: %s", e)
                continue
            _refuse_without_rules({
                **{name: reason for name in _opened(folder, sources, skip) if name not in resolver.opened},
                **resolver.unread})
            for source, problem in resolver.unread.items():
                logger.warning("No permission rules read from %s, which could not be loaded: %s", source, problem)
            return rules
        return dict(flag_rules or {})

    return load


def apply_user_permissions(flag_rules: Optional[dict] = None, ctx: Optional[Any] = None) -> None:
    """Apply the user's permission rules to every agent this process builds.

    ``flag_rules`` (``--allow``/``--deny``/``--permissions``) are layered over
    the ``permissions`` section of the resolved config, which is loaded when the
    first agent is built. With the command's ``ctx``, the rules last until the
    command ends; until then a call without one changes nothing.
    """
    if os.environ.get("PRAISONAI_KANBAN_SERVED"):  # a card that was made for someone else
        mark_served_to_others()
    if ctx is None and _active:
        return
    load = _user_rules(flag_rules)
    try:
        from praisonaiagents.permissions.user_rules import set_user_permissions
    except ImportError:  # older core: rules reach agents through ``approval`` only
        if load():
            logger.warning("Upgrade praisonaiagents to apply permission rules to every agent.")
        return

    if ctx is None:
        set_user_permissions(load)
    else:
        ctx.call_on_close(_hold_rules(load))


def check_user_permissions() -> None:
    """End the command now if the rules of the config cannot be read, not when the first agent is built."""
    try:
        from praisonaiagents.permissions.user_rules import get_user_permissions
    except ImportError:  # older core
        return
    try:
        get_user_permissions()
    except (ImportError, ValueError) as exc:  # ImportError: a core that cannot read the rules
        import typer
        raise typer.BadParameter(str(exc)) from exc


def mark_served_to_others() -> None:
    """Keep the default approval for every agent of this process, because others call them.

    What the user allows in their own rules answers on their command line, not
    for the callers of a server. Their ``deny`` and ``ask`` rules still hold.
    """
    try:
        from praisonaiagents.permissions.user_rules import let_user_rules_approve
    except ImportError:  # older core: an allow rule answers no default approval
        return
    let_user_rules_approve(False)


@contextmanager
def user_permissions_for_call() -> Iterator[None]:
    """Apply the user's config rules until the call ends.

    A call made while a command or another call runs shares the rules of the
    newest one, flags included, and keeps them if that one ends first. The rules
    are those of the process, because a call builds agents in worker threads
    too: an agent that other code builds in another thread meanwhile gets them.
    """
    release: List[Callable[[], None]] = []
    with _active_lock:  # no command may end between the check and the hold
        if _active:
            release.append(_hold_rules(_active[-1]))
        else:
            apply_user_permissions(ctx=SimpleNamespace(call_on_close=release.append))
    try:
        yield
    finally:
        for end in release:
            end()


def attach_file_permissions(agent: Any, agent_config: Any, file_config: Any) -> None:
    """Apply the permission rules a YAML file declares to ``agent``.

    See :func:`praisonaiagents.permissions.manager.attach_file_permissions`.
    Core releases without it keep reading ``approval.permissions`` only.
    """
    try:
        from praisonaiagents.permissions.manager import attach_file_permissions as attach
    except ImportError:
        if (agent_config or {}).get("permissions") or file_config.get("permissions"):
            logger.warning("Upgrade praisonaiagents to apply the 'permissions' of this file to every agent.")
        return
    attach(agent, agent_config, file_config)


def note_ignored_file_permissions(path: str) -> None:
    """Say that an older core does not apply the ``permissions`` of a workflow file."""
    try:
        from praisonaiagents.permissions.manager import attach_file_permissions  # noqa: F401
        return
    except ImportError:
        import yaml
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (OSError, ValueError, yaml.YAMLError):  # the run itself reports it
        return
    data = data if isinstance(data, dict) else {}
    agents = data.get("agents") or data.get("roles")
    blocks = [data, *(agents.values() if isinstance(agents, dict) else ())]
    if any(isinstance(block, dict) and block.get("permissions") for block in blocks):
        logger.warning("Upgrade praisonaiagents to apply the 'permissions' of this file to every agent.")
