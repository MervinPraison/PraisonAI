"""
Interactive CLI approval backend for PraisonAI.

Provides interactive prompts for tool approval with persistent rules.
"""

import asyncio
import contextlib
import copy
import hashlib
import json
import logging
import os
import sys
import threading
import uuid
from typing import Optional, Dict, Any

from praisonaiagents.approval import ApprovalRequest, ApprovalDecision
from praisonaiagents.permissions import (
    PermissionManager,
    PermissionRule,
    PermissionAction,
    PermissionResult,
    PermissionMode,
)

logger = logging.getLogger(__name__)


def user_permissions_dir(project_dir: Optional[str] = None) -> str:
    """Per-project permission store under the user's PraisonAI home.

    Rules and "always" approvals are kept out of the project tree, so a cloned
    repository cannot ship its own ``.praisonai/permissions`` approvals.
    """
    from praisonaiagents.paths import get_permissions_dir

    root = os.path.realpath(project_dir or os.getcwd())
    if os.path.isdir(os.path.join(root, ".praisonai", "permissions")):
        logger.warning(
            "Ignoring %s/.praisonai/permissions: permission rules are read from "
            "the user store only.", root,
        )
    key = hashlib.sha256(root.encode()).hexdigest()[:16]
    return str(get_permissions_dir() / "projects" / key)


#: What a prompt returns when nobody could answer it. Compared by identity, so it is
#: built here: Python shares one object between equal literals of a module.
_NO_ANSWER = tuple([False, False, "command", None])


def _visible_name(name: Any) -> str:
    """A name or a pattern on one line, so that it cannot pass for another line of the prompt."""
    return _visible(name).replace("\n", "\\n")


def _visible(value: Any) -> str:
    """*value* as text, with control codes as escapes, so that it cannot rewrite the prompt."""
    text = str(value).replace("\r\n", "\n")
    return "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in text)


class InteractiveCLIApprovalBackend:
    """
    Interactive CLI backend for tool approvals.
    
    Provides terminal prompts with options to:
    - Allow once
    - Always allow (persist as rule)
    - Deny
    
    Integrates with PermissionManager for persistent project-scoped rules.
    """
    
    #: Take a piped answer, but deny instead of waiting on a silent stdin. Set
    #: where permission rules, not a named backend, caused the prompt.
    ready_answers_only = False

    #: Ask with the prompt of an agent that has no backend, once the rules left
    #: the call open. Set where rules were added to a run that uses that prompt.
    default_prompt = False

    def __init__(
        self,
        project_dir: Optional[str] = None,
        permission_mode: PermissionMode = PermissionMode.DEFAULT,
        non_interactive: bool = False,
        permissions_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the interactive CLI approval backend.
        
        Args:
            project_dir: Project directory for scoped permissions
            permission_mode: Permission mode (default, accept_edits, dont_ask, bypass, plan)
            non_interactive: Whether to auto-approve/deny without prompting
            permissions_config: Declarative permission rules from YAML/CLI/Python
        """
        self.project_dir = project_dir or os.getcwd()
        self.permission_mode = permission_mode
        self.non_interactive = non_interactive
        
        # Per-project rules, stored in the user's home (never the project tree)
        permissions_dir = user_permissions_dir(self.project_dir)
        self.permission_manager = PermissionManager(storage_dir=permissions_dir)
        
        # Load declarative permissions if provided
        if permissions_config:
            self.permission_manager.load_rules_from_config(permissions_config, priority_base=75)
    
    @staticmethod
    def _subject(request: ApprovalRequest) -> Any:
        """What a rule ``<tool>:<text>`` names: the command, the file, else the first argument.

        The core sends the arguments in the order the tool declares them.
        """
        from praisonaiagents.approval.utils import build_permission_target

        args = request.arguments or {}
        if "command" in args:
            command = args["command"]
            return command.strip() if isinstance(command, str) else command
        kind, _, path = build_permission_target(request.tool_name, args).partition(":")
        return path if kind != "tool" else next(iter(args.values()), None)

    def _build_target_string(self, request: ApprovalRequest) -> str:
        """Build target string for permission check."""
        subject = self._subject(request)
        if "command" in (request.arguments or {}) or isinstance(subject, str) and len(subject) < 100:
            return f"{request.tool_name}:{subject}"
        # Use wildcard for consistency with permission patterns
        return f"{request.tool_name}:*"

    @staticmethod
    def _arguments(request: ApprovalRequest) -> Dict[str, Any]:
        """The arguments under the names dispatch reads them by: ``Command=`` is ``command``."""
        return {str(k).strip().rstrip("=").strip().lower(): v for k, v in (request.arguments or {}).items()}

    @staticmethod
    def _call_target(request: ApprovalRequest) -> Optional[str]:
        """Target for a command with its ``cwd`` and ``env``, ``None`` where it has neither."""
        from praisonaiagents.approval.utils import build_call_target
        from praisonaiagents.tools import shell_tools

        args = InteractiveCLIApprovalBackend._arguments(request)
        run = {k: args[k] for k in ("cwd", "env") if args.get(k)}
        if "cwd" in run:
            env = run.get("env")
            cwd = shell_tools._resolve_cwd(
                str(run["cwd"]), shell_tools._build_subprocess_env(env if isinstance(env, dict) else None))
            run["cwd"] = os.path.realpath(cwd)
            if run["cwd"] == os.path.realpath(os.getcwd()):
                del run["cwd"]
        if not run:
            return None
        subject = InteractiveCLIApprovalBackend._subject(request)
        return build_call_target(request.tool_name, {"command": subject, **run})

    def _allow_pattern(self, request: ApprovalRequest, scope: str = "command") -> str:
        """The pattern that "always allow" saves: with a ``cwd`` or ``env``, this very call."""
        call = self._call_target(request) if scope == "command" else None
        return call or self._create_pattern(request, scope=scope)

    _SHOWN_CHARACTERS = 300  # of each argument; ``[v]`` shows the rest

    def _format_tool_call(self, request: ApprovalRequest) -> str:
        """Format a tool call for display."""
        tool_name = request.tool_name
        args = request.arguments
        
        # Format arguments nicely
        if args:
            arg_strs = []
            for key, value in args.items():
                shown = repr(value)
                if len(shown) > self._SHOWN_CHARACTERS:
                    hidden = len(shown) - self._SHOWN_CHARACTERS
                    shown = f"{shown[:self._SHOWN_CHARACTERS]}... ({hidden:,} more characters)"
                arg_strs.append(f"{_visible_name(key)}={shown}")
            args_display = ", ".join(arg_strs)
        else:
            args_display = ""
        
        return f"{_visible_name(tool_name)}({args_display})"
    
    def _prompt_user(self, request: ApprovalRequest) -> tuple[bool, bool, str, Optional[str]]:
        """
        Prompt user for approval decision.

        Returns:
            Tuple of ``(approved, persist_as_always, scope, deny_reason)`` where
            ``scope`` is ``"command"`` (narrow, command-prefix) or ``"tool"``
            (explicit blanket ``tool:*``) and ``deny_reason`` is optional
            steering feedback captured on denial (``None`` when absent).
        """
        if self.non_interactive:
            # In non-interactive mode, we're only here if the check returned ASK
            # (ALLOW/DENY are handled in request_approval), so default to deny
            return _NO_ANSWER
        
        # Interactive prompt
        tool_display = self._format_tool_call(request)
        risk_color = {
            "critical": "\033[91m",  # Red
            "high": "\033[93m",      # Yellow
            "medium": "\033[96m",    # Cyan
            "low": "\033[92m",       # Green
        }.get(request.risk_level, "\033[0m")
        
        print(f"\n{risk_color}⚠ Tool Approval Required{chr(27)}[0m")
        print(f"Tool: {tool_display}")
        print(f"Risk: {request.risk_level}")
        if request.agent_name:
            print(f"Agent: {_visible_name(request.agent_name)}")

        # Show a preview of the actual change for file-mutating tools so the
        # user approves the concrete change, not just a tool name.
        preview = self._render_preview(request)
        if preview:
            title, _, body = preview.lstrip("\n").partition("\n")
            print("\n" + _visible_name(title) + (_visible("\n" + body).replace("\n", "\n    ") if body else ""))

        # Compute the narrow pattern once so the user can see exactly what a
        # persisted "always" will grant.
        narrow_pattern = self._allow_pattern(request)

        print("\nOptions:")
        print("  [a] Allow once (or o)")
        print(f"  [A] Always allow this command ({_visible_name(narrow_pattern)})")
        tool = _visible_name(request.tool_name)
        print(f"  [T] Always allow ALL uses of {tool} ({tool}:*)")
        print("  [d] Deny (or n, Enter)")
        print("  [D] Always deny (persist rule)")
        cut = any(len(repr(v)) > self._SHOWN_CHARACTERS for v in (request.arguments or {}).values())
        if cut:
            print("  [v] View the whole call")
        
        while True:
            try:
                choice = self._read_answer("\nYour choice: ")
                
                if choice == "v" and cut:
                    self._print_whole_call(request)
                elif choice in ("a", "o"):
                    return (True, False, "command", None)
                elif choice == "A":
                    return (True, True, "command", None)
                elif choice == "T":
                    return (True, True, "tool", None)
                elif choice in ("", "n", "N"):
                    return (False, False, "command", None)
                elif choice == "d":
                    return (False, False, "command", self._prompt_deny_reason())
                elif choice == "D":
                    return (False, True, "command", self._prompt_deny_reason())
                else:
                    print("Invalid choice. Please enter a, A, T, d, or D.")
            except (EOFError, KeyboardInterrupt) as exc:
                print("\n\nApproval cancelled.")
                if self.ready_answers_only and isinstance(exc, EOFError) and not (
                        sys.stdin and sys.stdin.isatty()):
                    return _NO_ANSWER
                return (False, False, "command", None)

    @staticmethod
    def _print_whole_call(request: ApprovalRequest) -> None:
        """Print every argument in full, with control codes as escapes."""
        for key, value in (request.arguments or {}).items():
            print(f"  {_visible_name(key)}: " + _visible(value).replace("\n", "\n    "))

    def _read_answer(self, prompt: str) -> str:
        if self.ready_answers_only:
            from praisonaiagents.approval import backends
            try:
                # Older cores have no such reader and wait.
                return getattr(backends, "read_ready_line", input)(prompt).strip()
            except TimeoutError as exc:
                logger.warning("No answer on stdin (no terminal), so the tool call is denied.")
                raise EOFError from exc
        return input(prompt).strip()

    def _prompt_deny_reason(self) -> Optional[str]:
        """Optionally capture a denial reason to steer the agent.

        Returns the trimmed reason string, or ``None`` if the user provides no
        feedback (blank input) or input is unavailable.
        """
        try:
            reason = self._read_answer("Reason for denial (optional, steers the agent): ")
        except (EOFError, KeyboardInterrupt):
            return None
        return reason or None

    def _render_preview(self, request: ApprovalRequest) -> Optional[str]:
        """Render a change preview for file-mutating tools.

        For built-in file tools (``edit_file``/``write_file``/``apply_patch`` …)
        a pre-apply unified diff is computed against the workspace (relative
        paths resolve under ``--workspace``, not the launch cwd). Otherwise the
        ``request.context["diff"]`` attached by the core chokepoint is used,
        and finally argument sniffing. For a shell command it names the folders
        outside the workspace. Returns ``None`` when there is nothing
        meaningful to preview.
        """
        from praisonai_code.cli.interactive.events import workspace_diff_preview

        tool_name = request.tool_name
        args = request.arguments or {}

        base_dir = os.environ.get("PRAISONAI_WORKSPACE") or self.project_dir
        diff = workspace_diff_preview(tool_name, args, base_dir=base_dir)
        if not (isinstance(diff, str) and diff.strip()):
            context = request.context if isinstance(request.context, dict) else {}
            diff = context.get("diff")
        if isinstance(diff, str) and diff.strip():
            return f"\nPreview (diff):\n{diff}"

        if tool_name not in ("edit", "write", "apply_patch"):
            return self._outside_workspace_line(request, base_dir)

        # Prefer an already-computed diff if the caller supplied one.
        diff = args.get("diff") or args.get("patch")
        if isinstance(diff, str) and diff.strip():
            return f"\nPreview (diff):\n{diff}"

        if tool_name == "write":
            content = args.get("content") or args.get("text")
            path = args.get("path") or args.get("file_path") or ""
            if isinstance(content, str):
                shown = content if len(content) <= 2000 else (
                    f"{content[:2000]}\n... ({len(content) - 2000:,} more characters)")
                header = f" to {_visible_name(path)}" if path else ""
                return f"\nPreview (content{header}):\n{shown}"

        return None

    def _outside_workspace_line(self, request: ApprovalRequest, workspace: str) -> Optional[str]:
        """Say which folders outside *workspace* a shell command touches, if any.

        A hint for the person who approves, not protection. Never raises, because
        the prompt must always appear.
        """
        args = self._arguments(request)
        command = args.get("command")
        if not isinstance(command, str):
            return None
        try:
            view = copy.copy(self.permission_manager)
            view.workspace_root = os.path.realpath(workspace)
            folders = view.outside_workspace(command, args.get("cwd"), args.get("env"))
            if folders is None:
                return "Could not work out which folders this command touches."
            # A line break or escape code in a name must not look like part of the prompt.
            shown = "".join(c if c.isprintable() else "?" for c in ", ".join(folders))
            return f"Outside the workspace: {shown}" if shown else None
        except Exception:  # noqa: BLE001 - older cores have no such method
            logger.debug("Could not look for folders outside the workspace", exc_info=True)
            return None

    def _create_pattern(self, request: ApprovalRequest, scope: str = "command") -> str:
        """Create a permission pattern from the request.

        Derives the *narrowest reasonable* persisted pattern so that approving a
        single command does not silently grant unrestricted use of a tool.

        Args:
            request: The approval request.
            scope: ``"command"`` (default) derives a command-prefix scope for
                shell tools (e.g. ``bash:git status *``) and a per-argument
                scope for other tools. ``"tool"`` is the explicit, clearly
                labelled "allow all uses of this tool" choice which emits the
                blanket ``tool_name:*`` pattern.

        Returns:
            A permission glob pattern. For ``scope="command"`` the result is
            **never** the blanket ``tool_name:*``; malformed, missing, or
            oversized arguments fall back to a literal (single-use) target so
            the persisted rule can only match the exact invocation the user
            approved, preserving a fail-closed posture. Only the explicit
            ``scope="tool"`` choice emits ``tool_name:*``.
        """
        tool_name = request.tool_name

        # Explicit, clearly-labelled "always allow all uses of this tool" only.
        if scope == "tool":
            return f"{tool_name}:*"

        # Shell tools: derive a reusable command-prefix scope via the shared
        # core helper so declarative (YAML/--allow) and interactive rules scope
        # identically. Unknown/compound commands stay literal (fail-closed).
        if tool_name in ("bash", "shell") and "command" in request.arguments:
            command = self._subject(request)
            if isinstance(command, str) and command:
                from praisonaiagents.permissions import derive_pattern

                return derive_pattern(f"{tool_name}:{command}")
            # Missing/blank/non-string command: fall back to a literal,
            # single-use target rather than the blanket ``tool:*`` grant.
            return f"{tool_name}:{command}"

        # Other tools: the literal value that rules name, whatever its type or
        # length. This never over-grants beyond the specific invocation the user
        # approved (and, on the deny path, never over-denies the entire tool).
        if request.arguments:
            return f"{tool_name}:{self._subject(request)}"

        # No arguments at all: match only the bare (argument-less) invocation,
        # never the wildcard. ``scope="tool"`` above remains the sole path to
        # ``tool_name:*``.
        return f"{tool_name}:"
    
    def _decision_from_mode(self, request: ApprovalRequest) -> Optional[ApprovalDecision]:
        """
        Check if permission mode provides an immediate decision.
        
        Returns None if mode doesn't apply, otherwise returns the decision.
        """
        # BYPASS mode: unconditional allow
        if self.permission_mode == PermissionMode.BYPASS:
            return ApprovalDecision(
                approved=True,
                reason="Bypassed by permission mode",
                approver="permission_mode"
            )
        
        # PLAN mode: unconditional deny for every tool that may change something
        if self._plan_forbids(request):
            from praisonaiagents.approval import utils

            if request.tool_name not in getattr(utils, "READ_APPROVAL_TOOLS", ()):  # these are asked about
                return ApprovalDecision(
                    approved=False,
                    reason="Blocked by plan mode",
                    approver="permission_mode"
                )
        
        # ACCEPT_EDITS mode: unconditional allow for the file tools
        if self.permission_mode == PermissionMode.ACCEPT_EDITS:
            from praisonaiagents.approval import utils

            # Older cores have no such list.
            if request.tool_name.lower() in getattr(
                    utils, "FILE_EDIT_TOOLS", ("edit", "write", "edit_file", "write_file")):
                return ApprovalDecision(
                    approved=True,
                    reason="Auto-approved edit by permission mode",
                    approver="permission_mode"
                )
        
        # DONT_ASK mode in non-interactive: deny all asks
        if self.permission_mode == PermissionMode.DONT_ASK and self.non_interactive:
            return ApprovalDecision(
                approved=False,
                reason="Denied by don't-ask mode",
                approver="permission_mode"
            )
        
        return None
    
    def _plan_forbids(self, request: ApprovalRequest) -> bool:
        """Whether plan mode keeps an allow rule from approving this call: it may change something."""
        if self.permission_mode != PermissionMode.PLAN:
            return False
        from praisonaiagents import Agent
        from praisonaiagents.approval import get_approval_registry

        return (not Agent._is_read_only_tool(request.tool_name)
                or request.risk_level in ("high", "critical")
                or get_approval_registry().is_required(request.tool_name, request.agent_name))

    async def _ask(self, request: ApprovalRequest) -> tuple[bool, bool, str, Optional[str]]:
        """Ask for a decision; the TTY prompt runs in a thread to avoid blocking."""
        from praisonaiagents.approval import backends

        # Older cores leave the prompt on the current stdout.
        visible = getattr(backends, "prompt_on_terminal", contextlib.nullcontext)

        # One question at a time reads stdin, else a line meant for two is awaited by both.
        lock = getattr(backends, "_console_prompt_lock", None) if self.ready_answers_only else None

        def _prompt():
            with lock or contextlib.nullcontext(), visible():
                return self._prompt_user(request)

        toolkit = sys.modules.get("prompt_toolkit.application")
        app = toolkit.get_app_or_none() if toolkit else None
        if app is None or not app.is_running:
            return await asyncio.get_running_loop().run_in_executor(None, _prompt)

        # The full-screen chat reads the same keys, so it has to pause for the answer.
        async def _paused():
            return await toolkit.run_in_terminal(_prompt, in_executor=True)

        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_paused(), app.loop))

    def _rules_for(self, request: ApprovalRequest) -> PermissionManager:
        """The manager whose rules answer *request*.

        An "always allow" of a command was given for the call that was shown. It is
        left out for the same command with another ``cwd`` or with ``env``.
        """
        call = self._call_target(request)
        if call is None:
            return self.permission_manager
        manager = copy.copy(self.permission_manager)
        manager._rules = [
            r for r in manager._rules
            if r.pattern in (call, f"{request.tool_name}:*") or r.action != PermissionAction.ALLOW
            or r.description != f"User allowed {request.tool_name}"
        ]
        return manager

    def _check_call(
        self, request: ApprovalRequest, first: PermissionResult, manager: PermissionManager
    ) -> PermissionResult:
        """Refine the *first* result with the other ways rules name a call.

        Rules are usually written for ``bash:<command>``, ``read:<path>`` or just the
        tool. The narrowest one that matches decides, and ``*`` only if no other does.
        An allow of a command must stay inside the project; what else it does not
        cover is decided by :meth:`PermissionManager.uncovered`.
        """
        from praisonaiagents.approval import utils
        from praisonaiagents.approval.utils import build_permission_target, read_tool_paths

        name, agent = request.tool_name, request.agent_name
        call = self._call_target(request)
        if call and any(r.pattern == call for r in manager._rules):
            saved = manager.check(call, agent_name=agent)
            if saved.rule is not None and saved.rule.pattern == call:
                return saved
        args = self._arguments(request)
        target = build_permission_target(name, request.arguments)
        allowed = first.action == PermissionAction.ALLOW
        shell = next((t for t in (target, first.target) if t.startswith(("bash:", "shell:"))), None)
        stored = first.rule is None and first.approved is not None or first.rule is not None and any(
            r is first.rule for r in manager._rules if r.id not in manager._declared_ids)
        bounded = copy.copy(manager)
        workspace = request.context.get("workspace") if isinstance(request.context, dict) else None
        started = {"workspace": workspace} if workspace else {}  # not known to an older core
        bounded.workspace_root = os.path.realpath(workspace or self.project_dir)

        def covered(result: PermissionResult) -> PermissionResult:
            """An allow, unless it leaves a question about a command or a file open."""
            paths = read_tool_paths(name, args)
            # Older cores have no ``reaches_contents``.
            shows = getattr(utils, "reaches_contents", utils.READ_CONTENT_TOOLS.__contains__)(name)
            if paths and result.action == PermissionAction.ALLOW and not stored:
                # Under every spelling of the file, as the agent judged it.
                read = manager.resolve_read_action(
                    paths, agent, read_file=name.endswith("read_file"), contents=shows,
                    call_targets=(name, f"tool:{name}"), consume=False, root=os.environ.get("PRAISONAI_WORKSPACE"))
                if read in (PermissionAction.ASK, PermissionAction.DENY):
                    return PermissionResult(action=read, target=target, reason=f"A rule about reads covers {target}")
                for written in utils.patch_targets(name, args) if name in ("copy_file", "move_file") else ():
                    if not written.startswith("write:") or not hasattr(manager, "_weighed_by_name"):
                        continue  # an older core names no destination
                    with manager._set_aside(manager._weighed_by_name(name, written)):
                        write = manager.check(written, agent)
                    if write.rule is not None and write.action != PermissionAction.ALLOW:
                        return write
            if shell is None or result.action != PermissionAction.ALLOW or (
                    stored and first.rule is not None and first.rule.pattern == f"{name}:*"):
                return result
            # An answer that was saved for a command also covers the paths in it.
            return bounded.uncovered(name, shell.partition(":")[2], args, agent, paths=not stored, **started) or result

        if not first.needs_approval if first.rule is None else not (
                first.rule.matches(target) or allowed and first.rule.matches(name)):
            if allowed and first.rule and first.rule.id in manager._declared_ids:
                own = manager.user_rules_only()  # a file does not lift the user's ``ask``
                rule = own.check(first.target, agent).rule is None and (
                    own.check_call(name, target, agent, request.arguments if shell is None else None).rule
                    or own._user_rule(agent, lambda r: r.matches(name) or r.matches(f"tool:{name}")))
                if rule and rule.action == PermissionAction.ASK:
                    return PermissionResult(
                        action=rule.action, rule=rule, target=target, reason=rule.description)
            if allowed and first.rule and not stored:
                earlier = self._check_earlier_rules(manager, first.rule, name, target, agent)
                if earlier is not None:
                    return earlier
            return covered(first)  # a saved answer, or a rule on ``<tool>:<first argument>``

        # For a read, the rules on its paths count and not those on its name.
        result = (bounded.check_call(name, target, agent, request.arguments, **started) if read_tool_paths(name) is None
                  else (manager if allowed else bounded).check(target, agent_name=agent))
        if allowed:
            if result.rule is None and not first.rule.matches(target) and manager.resolve_tool_action(
                    name, agent, consume=False) == PermissionAction.ASK:  # another rule on the name is stricter
                return PermissionResult(action=PermissionAction.ASK, target=target, reason=f"A rule asks about {name}")
            return covered(result if result.rule or first.rule.matches(target) else first)
        if result.action == PermissionAction.ALLOW and self.permission_mode == PermissionMode.PLAN:
            return first  # plan mode asks
        return result if shell else covered(result)

    @staticmethod
    def _check_earlier_rules(
        manager: PermissionManager, rule: PermissionRule, name: str, target: str, agent: Optional[str]
    ) -> Optional[PermissionResult]:
        """An ask or deny about ``bash:<command>`` that is listed before *rule*.

        *rule* allows the same call under another name (``execute_command:<command>``),
        and the first rule that names a call decides.
        """
        view = copy.copy(manager)
        view._approvals = []
        for kind in ("_user_rules", "_rules"):
            rules = [r for r in getattr(manager, kind) if kind == "_user_rules" or r.id in manager._declared_ids]
            place = next((i for i, r in enumerate(rules) if r.pattern == rule.pattern), len(rules))
            setattr(view, kind, rules[:place])
        if not (view._user_rules or view._rules):
            return None
        result = view.check(target, agent)
        return result if result.rule is not None and result.action != PermissionAction.ALLOW else None

    def _stays_denied(self, request: ApprovalRequest, result: PermissionResult) -> bool:
        """Whether nobody can be asked about a call that a run without these rules refuses."""
        if not (getattr(self, "implied_by_rules", False) or self.default_prompt):
            return False
        terminal = sys.stdin and sys.stdin.isatty()
        if terminal and any(s and s.isatty() for s in (sys.__stdout__, sys.__stderr__)):
            return False  # the question can be seen and answered
        if result.rule is not None and not terminal:
            return False  # an answer may be on the pipe
        from praisonaiagents import Agent

        return request.tool_name in Agent._resolve_default_deny_set()

    async def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        """
        Request approval for a tool execution.
        
        First checks permission modes, then existing rules, then prompts if needed.
        """
        # Check permission mode first (takes precedence)
        mode_decision = self._decision_from_mode(request)
        # The ``ask`` rule of an agent that was handed to: only a person allows the call.
        ask_rule = isinstance(request.context, dict) and request.context.get("ask_rule") is True
        if mode_decision is not None and not (ask_rule and mode_decision.approved):
            return mode_decision
        
        # Build target string for permission check
        target = self._build_target_string(request)
        
        # Check existing permissions
        manager = self._rules_for(request)
        result = manager.check(target, agent_name=request.agent_name)
        # An older core matches rules against ``<tool>:<first argument>`` only.
        if hasattr(manager, "check_call"):
            result = self._check_call(request, result, manager)

        answered = not ask_rule or result.approved is not None or any(  # what the user answered before
            r is result.rule for r in manager._rules if r.id not in manager._declared_ids)
        if result.action == PermissionAction.ALLOW and answered and not _serves_others() \
                and not self._plan_forbids(request):
            return ApprovalDecision(
                approved=True,
                reason="Allowed by rule",
                approver="permission_rule",
                metadata={"rule_id": result.rule.id if result.rule else None}
            )
        elif result.action == PermissionAction.DENY:
            return ApprovalDecision(
                approved=False,
                reason="Denied by rule",
                approver="permission_rule",
                metadata={"rule_id": result.rule.id if result.rule else None}
            )
        
        stays_denied = self._stays_denied(request, result)
        if self.default_prompt and not self.non_interactive and not stays_denied:
            from praisonaiagents.approval import ConsoleBackend
            return await ConsoleBackend().request_approval(request)

        answer = _NO_ANSWER if stays_denied else await self._ask(request)
        approved, persist, scope, deny_reason = answer
        
        # If user wants to persist the decision
        if persist:
            pattern = (self._allow_pattern if approved else self._create_pattern)(request, scope=scope)
            action = PermissionAction.ALLOW if approved else PermissionAction.DENY
            
            # Create and add the rule
            rule = PermissionRule(
                pattern=pattern,
                action=action,
                description=f"User {'allowed' if approved else 'denied'} {request.tool_name}",
                agent_name=request.agent_name,
                priority=100,  # User rules have high priority
            )
            self.permission_manager.add_rule(rule)

        # Surface any denial feedback so the agent can steer instead of just
        # aborting. A denied approval with a reason becomes a correction.
        metadata: Dict[str, Any] = {"persistent": persist}
        if not approved and deny_reason:
            metadata["feedback"] = deny_reason

        reason_text = "User decision" + (" (persisted)" if persist else "")
        if not approved and deny_reason:
            reason_text = f"User denied: {deny_reason}"
        elif answer is _NO_ANSWER:
            reason_text = ("Plan mode is read-only, and there is no terminal to ask for approval"
                           if self._plan_forbids(request) else
                           "No terminal to ask for approval, and allow rules do not answer in this process"
                           if _serves_others() else
                           "No terminal to ask for approval; add an allow rule or name an --approval backend")

        return ApprovalDecision(
            approved=approved,
            reason=reason_text,
            approver="user",
            metadata=metadata,
            feedback=deny_reason if not approved else None,
        )
    
    def set_permission_mode(self, mode: PermissionMode):
        """Update the permission mode."""
        self.permission_mode = mode
    
    def get_permission_manager(self) -> PermissionManager:
        """Get the underlying permission manager for direct access."""
        return self.permission_manager


_STREAM_DECISIONS = {
    "allow": (True, False), "allow-once": (True, False), "always": (True, True),
}


class _ApprovalReplyStream:
    """Route replies from a single input stream to every waiting request."""

    def __init__(self, stream):
        self.stream = stream
        self._lock = threading.Lock()
        self._waiters: Dict[str, Any] = {}
        self._reader: Optional[threading.Thread] = None
        self._eof = False

    def register(self, request_id, loop, future) -> bool:
        with self._lock:
            if self._eof:
                return False
            self._waiters[request_id] = (loop, future)
            if self._reader is None:
                self._reader = threading.Thread(
                    target=self._read_replies, name="approval-replies", daemon=True
                )
                self._reader.start()
        return True

    def discard(self, request_id):
        with self._lock:
            self._waiters.pop(request_id, None)

    def _read_replies(self) -> None:
        try:
            for line in iter(self.stream.readline, ""):
                try:
                    msg = json.loads(line)
                except ValueError:
                    logger.debug("Ignoring non-JSON approval reply line")
                    continue
                if not isinstance(msg, dict) or msg.get("type") != "approval.reply":
                    continue
                request_id = msg.get("request_id")
                if not isinstance(request_id, str):
                    continue
                with self._lock:
                    waiter = self._waiters.get(request_id)
                if waiter:
                    self._resolve(waiter, msg)
        except (OSError, ValueError):
            logger.debug("Approval reply stream closed or unreadable")
        finally:
            with self._lock:
                self._eof = True
                waiters = list(self._waiters.values())
            for waiter in waiters:
                self._resolve(waiter, None)

    @staticmethod
    def _resolve(waiter: Any, msg: Optional[dict]) -> None:
        loop, future = waiter

        def _set() -> None:
            if not future.done():
                future.set_result(msg)

        try:
            loop.call_soon_threadsafe(_set)
        except RuntimeError:
            logger.debug("Approval waiter loop closed before reply arrived")

def _serves_others() -> bool:
    """Whether the agents of this process work for others, whom no allow of the user covers."""
    try:
        from praisonaiagents.permissions.user_rules import user_rules_approve
    except ImportError:  # older core
        return False
    return not user_rules_approve()


class StreamApprovalBackend(InteractiveCLIApprovalBackend):
    """Headless approvals over NDJSON (``--approval stream``).

    Mode and rule checks are unchanged. An ``ask`` is written to stdout as an
    ``approval.request`` event and answered by one stdin line::

        {"type": "approval.reply", "request_id": "...",
         "decision": "allow-once" | "always" | "deny", "reason": "..."}

    A ``reason`` on a denial steers the agent. Unknown decisions deny, and so
    does end of input.
    """

    _stdin_lock = threading.Lock()
    _stdin_channel: Optional[_ApprovalReplyStream] = None

    def __init__(self, replies=None, events=None, **kwargs):
        super().__init__(**kwargs)
        self._events = events
        if replies is not None:
            self._channel = _ApprovalReplyStream(replies)
        else:
            # A workflow can have multiple backends with different permission
            # rules. Only one reader should own their shared process stdin.
            with StreamApprovalBackend._stdin_lock:
                channel = StreamApprovalBackend._stdin_channel
                if channel is None or channel.stream is not sys.stdin:
                    channel = _ApprovalReplyStream(sys.stdin)
                    StreamApprovalBackend._stdin_channel = channel
                self._channel = channel

    def _emit_request(self, request_id: str, request: ApprovalRequest) -> None:
        from praisonai_code.cli.output.console import StreamEvent, get_output_controller
        from praisonai_code.cli.output.event_bridge import SCHEMA_VERSION

        preview = self._render_preview(request)
        event = StreamEvent(event_type="approval.request", agent_id=request.agent_name, data={
            "schema_version": SCHEMA_VERSION,
            "request_id": request_id,
            "tool": request.tool_name,
            "args": request.arguments,
            "risk_level": request.risk_level,
            "pattern": self._allow_pattern(request),
            "preview": preview.strip() if preview else None,
        })
        # stdout is redirected during an NDJSON run; the client reads the real one.
        out = self._events or get_output_controller().event_stream or sys.stdout
        out.write(event.to_json() + "\n")
        out.flush()

    async def _ask(self, request: ApprovalRequest) -> tuple[bool, bool, str, Optional[str]]:
        request_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        if not self._channel.register(request_id, loop, future):
            return (False, False, "command", None)
        try:
            self._emit_request(request_id, request)
            msg = await future
        finally:
            self._channel.discard(request_id)
        if msg is None:
            return (False, False, "command", None)
        approved, persist = _STREAM_DECISIONS.get(str(msg.get("decision")), (False, False))
        reason = msg.get("reason")
        reason = (reason.strip() or None) if isinstance(reason, str) else None
        return (approved, persist, "command", None if approved else reason)
