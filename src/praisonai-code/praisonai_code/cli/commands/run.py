"""
Run command group for PraisonAI CLI.

Provides agent execution commands.
"""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Dict, Optional, List

import typer
from typer.core import TyperGroup

from ..output.console import get_output_controller, OutputMode
from ..state.identifiers import get_current_context
from ..configuration.resolver import resolve_config
from ..utils.env_utils import scopes_no_plugins

_JOB_COMMANDS = frozenset({"submit", "status", "result", "cancel", "list", "stream"})
_force_direct_prompt = ContextVar("force_direct_prompt", default=False)


@contextmanager
def _direct_prompt_mode():
    """Keep explicit prompt routing local to this invocation and its context."""
    token = _force_direct_prompt.set(True)
    try:
        yield
    finally:
        _force_direct_prompt.reset(token)


class _RunGroup(TyperGroup):
    """``praisonai run submit|status|result|cancel|list|stream`` manage jobs on a
    jobs server. Every other argument is a prompt or a file for ``run_main``."""

    def parse_args(self, ctx, args):
        if args and args[0] in _JOB_COMMANDS and not _force_direct_prompt.get():
            from ..features.jobs import handle_run_command

            handle_run_command(list(args))
            ctx.exit(0)
        return super().parse_args(ctx, args)


app = typer.Typer(help="Run agents", cls=_RunGroup)


_FRAMEWORK_HELP = "Framework: praisonai, crewai, autogen"

_ALLOW_LOCAL_TOOLS_ENV = "PRAISONAI_ALLOW_LOCAL_TOOLS"
# Set while a modern ``run <file>.yaml`` is delegating to the legacy
# ``PraisonAI`` executor. The legacy ``run`` dispatch branch reads it to avoid
# re-invoking this same Typer ``run`` app (which would recurse infinitely).
_IN_MODERN_RUN_ENV = "PRAISONAI_IN_MODERN_RUN"
DEFAULT_MAX_TOKENS = 16000


def _resolve_max_tokens(
    model: Optional[str],
    requested: Optional[int],
    *,
    output: Any = None,
) -> int:
    """Resolve the output budget against the selected model's known limit.

    LiteLLM metadata is optional and best-effort. Unknown models retain the
    historical default, while an omitted budget uses the known model limit and
    an explicit oversized value is capped with a diagnostic.
    """
    explicit = requested is not None
    value = DEFAULT_MAX_TOKENS if requested is None else requested
    if not model or value <= 0:
        return value

    try:
        from praisonaiagents.llm.model_capabilities import max_output_tokens

        ceiling = max_output_tokens(model)
    except Exception:
        ceiling = None

    if not ceiling or ceiling <= 0:
        return value
    if not explicit:
        # A known limit is authoritative.  Returning the full ceiling avoids
        # retaining the historical 16k cap on models that can emit more.
        return ceiling
    if value <= ceiling:
        return value

    message = (
        f"--max-tokens {value} exceeds {model}'s output limit ({ceiling}); "
        f"clamping to {ceiling}"
    )
    if output is not None:
        output_mode = getattr(getattr(output, "mode", None), "value", None)
        if output_mode == "stream-json" and hasattr(output, "emit_event"):
            # stream-json is an NDJSON protocol: never use print_json(), whose
            # indentation emits a multi-line object and corrupts framing.
            output.emit_event(
                "warning",
                message=message,
                data={"code": "max_tokens_clamped"},
            )
        elif getattr(output, "is_json_mode", False) and hasattr(output, "print_json"):
            # ``print_warning`` intentionally suppresses human text in JSON
            # mode. Emit a structured diagnostic so automation can see that
            # the requested value was lowered without corrupting stderr.
            output.print_json({"warning": message, "code": "max_tokens_clamped"})
        else:
            output.print_warning(message)
    return ceiling


def _llm_spec_with_max_tokens(
    llm_spec: Any,
    model: Optional[str],
    max_tokens: Optional[int],
    *,
    explicit: bool = False,
) -> Any:
    """Add a resolved output budget to an LLM spec without losing options."""
    if max_tokens is None:
        return llm_spec
    spec = dict(llm_spec) if isinstance(llm_spec, dict) else {}
    if not spec.get("model"):
        spec["model"] = llm_spec if isinstance(llm_spec, str) else model
    if not spec.get("model"):
        if not explicit and max_tokens == DEFAULT_MAX_TOKENS:
            return llm_spec  # nobody asked for a limit: the agent picks its own model
        from praisonaiagents import Agent

        spec["model"] = Agent._get_default_model()
    spec["max_tokens"] = max_tokens
    return spec


def _run_succeeded(result: Any) -> bool:
    """Whether an agent run result represents a genuine success.

    The public ``Agent.start``/``run`` surface collapses failures (swallowed
    LLM/auth error, guardrail block, tool failure, ``max_iter`` without
    completion) to a falsy result (``None``/empty), while a real answer is a
    non-empty string. Treat a falsy result as failure so ``praisonai run`` can
    exit non-zero and emit a machine-readable outcome instead of reporting
    success unconditionally.
    """
    if result is None:
        return False
    if isinstance(result, str):
        # YAML failures carry a nonempty diagnostic. A successful agent
        # may produce exactly the same text, so use the workflow status.
        return getattr(result, "workflow_status", None) != "failed" and bool(result.strip())
    return True


def _start_agent(agent: Any, prompt: str) -> Any:
    """``agent.start(prompt)``; a turn that a limit or a cancel cut raises on every model route."""
    from praisonaiagents.agent.chat_mixin import chat_or_raise_if_cut

    return chat_or_raise_if_cut(agent, prompt, _method="start")


def _suppress_agent_display_errors_cm(enabled: bool):
    """Bracket agent runs; no-op when the installed SDK lacks the helper."""
    from contextlib import nullcontext

    if not enabled:
        return nullcontext()
    try:
        from praisonaiagents.main import suppress_agent_display_errors
    except ImportError:
        return nullcontext()
    return suppress_agent_display_errors(True)


def _wrapper_result_text(result: Any) -> Optional[str]:
    """Text rendered for wrapper return-only paths (e.g. vision)."""
    if result is None:
        return None
    if hasattr(result, "output"):
        out = result.output
        return str(out) if out not in (None, "") else None
    text = str(result).strip()
    return text or None


def _run_was_truncated(agent: Any) -> bool:
    """Whether the agent's last run stopped by hitting the step/iteration limit.

    A non-empty finalisation summary is still returned when a run exhausts its
    ``max_steps``/``max_iter`` budget, so string-emptiness alone reports a
    *truncated* run as success. The core already records the terminal reason on
    the agent via ``last_stop_reason`` (``"max_steps"`` on truncation), so
    consult it to distinguish a genuine completion from a wrapped-up one.

    Best-effort: any agent without the accessor (or a raising one) is treated as
    not-truncated so the completed/failed contract is preserved unchanged.
    """
    if agent is None:
        return False
    try:
        return getattr(agent, "last_stop_reason", None) == "max_steps"
    except Exception:
        return False


# Provider-side terminal reasons the core records on ``agent.last_stop_reason``
# from the LLM ``finish_reason``/refusal signal. Kept in lockstep with the core
# ``run_outcome.PROVIDER_BLOCK_REASONS`` taxonomy; unknown reasons are ignored so
# the completed/failed contract is preserved when the core reports nothing new.
_BLOCK_REASON_MESSAGES = {
    "content_filtered": (
        "Run blocked: the provider's content filter blocked the response.",
        "The model provider blocked this response with a content filter. "
        "Rephrase the request or adjust provider safety settings.",
    ),
    "refused": (
        "Run refused: the model declined to answer (safety refusal).",
        "The model refused to answer. Rephrase the request or try a different "
        "model.",
    ),
    "length_truncated": (
        "Run truncated: the response hit the model's output length limit.",
        "The response was cut off by the model's output length limit. "
        "Re-run with a higher --max-tokens.",
    ),
}


def _run_block_reason(agent: Any) -> Optional[str]:
    """Return a provider block/refusal/truncation reason for the last run.

    The core records a distinct terminal reason on ``agent.last_stop_reason``
    when the provider ``finish_reason``/refusal signalled a content filter,
    refusal, or length cutoff. Returns that reason when recognised, else None so
    the existing completed/failed/max_steps contract is unchanged.

    Best-effort: any agent without the accessor (or a raising one) yields None.
    """
    if agent is None:
        return None
    try:
        reason = getattr(agent, "last_stop_reason", None)
    except Exception:
        return None
    return reason if reason in _BLOCK_REASON_MESSAGES else None


def _emit_json_outcome(json_stdout: bool, status: str, value: Any) -> None:
    """Print the one-line ``{result, status}`` envelope for a ``--output json`` run.

    ``json_stdout`` is the run-scoped decision that stdout belongs to this
    envelope rather than to human output. It is threaded through rather than
    recomputed so the exception handler shares one definition with the normal
    result path, which is the only way every outcome is covered by construction.
    """
    if not json_stdout:
        return
    import json

    print(json.dumps({
        "result": str(value) if value else None,
        "status": status,
    }))


def _report_run_blocked(
    output: Any, result: Any, reason: str, *, suppress_human: bool = False
) -> None:
    """Report a provider-blocked/refused/truncated run distinctly and exit 2.

    Mirrors ``_report_run_truncated``: any partial text is preserved in the
    emitted result, but the *status* is the specific reason so ``--output json``
    consumers and CI can branch on *why* nothing usable came back. Exits with
    code 2 (an incomplete run), distinct from a hard failure (exit 1) and a
    clean completion (exit 0).

    ``suppress_human`` keeps the human notice off stdout when the caller has
    already printed a machine-readable envelope there.
    """
    message, remediation = _BLOCK_REASON_MESSAGES[reason]
    text = str(result) if result else None
    output.emit_result(
        message=message,
        data={"status": reason, "result": text},
    )
    if not suppress_human and not getattr(output, "is_json_mode", False):
        output.print_warning(f"{message} {remediation}")
    raise typer.Exit(2)


def _report_run_failure(output: Any, *, suppress_human: bool = False) -> None:
    """Report an agent-run failure and exit non-zero.

    Mirrors the existing arg-error exit convention (``typer.Exit(1)``) but for a
    *run* failure: emits a machine-readable outcome under ``--output json`` and
    prints a human-facing error, so CI/scripts can branch on the exit code and
    the JSON ``status`` instead of scraping stderr.

    ``suppress_human`` sends the human error to stderr instead of
    ``output.print_error``. That controller renders a Rich panel onto **stdout**
    whenever Rich is available, which would leave a script parsing
    ``run --output json`` with a panel behind the envelope.
    """
    message = "Run failed: the agent did not produce a result."
    output.emit_result(
        message=message,
        data={"status": "failed", "result": None},
    )
    output.emit_error(message=message, data={"status": "failed"})
    if suppress_human:
        typer.echo(message, err=True)
        typer.echo(
            "Re-run with --verbose to see the underlying error, "
            "or check credentials with: praisonai setup",
            err=True,
        )
    else:
        output.print_error(
            message,
            code="run_failed",
            remediation=(
                "Re-run with --verbose to see the underlying error, "
                "or check credentials with: praisonai setup"
            ),
        )
    raise typer.Exit(1)


def _report_run_truncated(
    output: Any, result: Any, *, suppress_human: bool = False
) -> None:
    """Report a step-limit-truncated run distinctly from a genuine completion.

    The finalisation summary is a real (non-empty) answer, so it is preserved in
    the emitted result; only the *status* changes to ``"truncated"`` so
    ``--output json`` consumers and CI can branch on an incomplete run. A
    one-line stderr notice tells an interactive user the answer is a wrap-up, not
    a finished task. Exits with code 2 to distinguish truncation (exit 2) from a
    hard failure (exit 1) and a clean completion (exit 0).

    ``suppress_human`` keeps that notice off stdout when the caller has already
    printed a machine-readable envelope there.
    """
    text = str(result) if result else None
    output.emit_result(
        message="Run truncated: hit the step/iteration limit before completing.",
        data={"status": "truncated", "result": text},
    )
    if not suppress_human and not getattr(output, "is_json_mode", False):
        output.print_warning(
            "Run hit the step/iteration limit; the answer above is a summary of "
            "partial progress, not a completed task. Raise the budget with "
            "ExecutionConfig(max_steps=...) on the agent (or `execution: "
            "{max_steps: ...}` in the YAML) and re-run."
        )
    raise typer.Exit(2)


def _is_yaml_file(target: Optional[str]) -> bool:
    """Return True when ``target`` is an existing YAML file path.

    Case-insensitive on the extension so uppercase paths (e.g. ``AGENTS.YAML``)
    are recognised as file targets. Shared by the stdin-ingestion gate and the
    downstream file/prompt routing so both decisions stay in lockstep.
    """
    import os
    if _force_direct_prompt.get():
        return False
    return bool(
        target
        and os.path.exists(target)
        and target.lower().endswith((".yaml", ".yml"))
    )


def _read_prompt_files(files: List[str], output) -> Dict[str, str]:
    """Return the text of each ``--file``, or exit with 1 when one is unusable.

    ``prepend_attachments`` warns and goes on, which suits a chat. A one-shot run
    would pay for an answer about a file the model never saw. Each file is read
    once, so a pipe works too: ``--file <(git diff)``.
    """
    from pathlib import Path

    contents: Dict[str, str] = {}
    for name in files:
        if name in contents:
            continue
        try:
            contents[name] = Path(name).read_text(encoding="utf-8")
            problem = None if contents[name].strip() else "the file is empty"
        except FileNotFoundError:
            problem = "file not found"
        except (OSError, ValueError) as exc:  # ValueError: the text is not UTF-8
            problem = f"cannot read the file: {exc}"
        if problem:
            output.print_error(f"--file {name}: {problem}")
            raise typer.Exit(1)
    return contents


# Structured modes and the core Agent output preset each one uses. Only
# ``actions`` maps onto a core preset: its status module prints the final content
# to stdout itself. The others keep the agent display silent because the CLI owns
# their wire format, and the core presets that look like a match are not usable
# here — the core ``json`` preset routes its JSONL to stderr
# (praisonaiagents.output.status defaults to sys.stderr "to not interfere with
# agent output"), and the core ``stream`` preset makes ``Agent.start()`` return a
# generator that nothing in this path consumes.
_STRUCTURED_AGENT_PRESETS = {
    "actions": "actions",
    "json": "silent",
    "stream": "silent",
    "stream-json": "silent",
}

# Structured output modes always run in-process via the Agent path, so they
# never need the wrapper's handle_direct_prompt. Derived from the preset map so
# the two lists cannot drift.
_IN_PROCESS_OUTPUT_MODES = tuple(_STRUCTURED_AGENT_PRESETS)

# Human-readable text output modes: the CLI default plus explicit selectors.
_TEXT_OUTPUT_MODES = (None, "plain", "verbose", "silent")

# Text modes whose Agent preset leaves the agent itself silent, so the CLI
# prints the final answer (mirrors the wrapper text path's ``print(result)``).
# ``verbose`` renders the response through the agent's own display instead.
_SILENT_STYLE_TEXT_MODES = (None, "plain", "silent")


def _direct_prompt_needs_wrapper(
    target: Optional[str],
    *,
    agent: Optional[str],
    command: Optional[str],
    output_mode: Optional[str],
) -> bool:
    """True when a text prompt run takes the wrapper's handle_direct_prompt path.

    Structured modes (``_IN_PROCESS_OUTPUT_MODES``) always run in-process via the
    Agent path, so they never need the wrapper. Human-readable text modes
    (``plain``/``verbose``/``silent``/default) delegate to the wrapper's
    ``handle_direct_prompt`` **when the wrapper is installed**; on a standalone
    install they render in-process instead (see
    ``_text_run_renders_in_process`` and ``_require_wrapper_for_default_run``).
    """
    if agent or command or not target or _is_yaml_file(target):
        return False
    return output_mode not in _IN_PROCESS_OUTPUT_MODES


def _text_run_renders_in_process(
    output_mode: Optional[str],
    *,
    image: Optional[List[str]],
) -> bool:
    """True when a human-readable text run renders in-process (issue #5644).

    Text modes delegate to the wrapper's ``handle_direct_prompt`` when the
    wrapper is installed (unchanged). On a standalone install they render
    in-process from the same Agent loop the structured modes already use, so
    ``pip install praisonai-code`` alone yields a working default run. The
    ``praisonaiagents`` import is function-local, exactly like the structured
    modes, so the C7 hot-path import gate is unaffected.

    ``--image`` is the one wrapper-only feature of this path (the vision
    handling lives in the wrapper), so an image run keeps its targeted gate.
    """
    if output_mode not in _TEXT_OUTPUT_MODES:
        return False
    if image:
        return False
    from praisonai_code._wrapper_bridge import wrapper_available

    return not wrapper_available()


def _agent_text_preset(output_mode: Optional[str]) -> str:
    """Map a human-readable text mode to the core Agent output preset."""
    if output_mode == "verbose":
        return "verbose"
    # default/plain/silent are silent-style: the agent prints nothing itself,
    # so the CLI prints the final text (see ``_prints_final_text``).
    return "minimal"


def _prints_final_text(output_mode: Optional[str]) -> bool:
    """True when the CLI must print the final answer itself.

    Silent-style text presets leave the agent silent, so the final text is
    printed by the CLI (as the wrapper text path does). The structured modes
    other than ``actions`` also keep the agent silent (see
    ``_STRUCTURED_AGENT_PRESETS``) and reach here through the same print, while
    ``actions`` renders via the core status module and ``verbose`` via the agent
    display.
    """
    return output_mode in _SILENT_STYLE_TEXT_MODES or (
        output_mode in _STRUCTURED_AGENT_PRESETS and output_mode != "actions"
    )


def _structured_agent_preset(output_mode: str) -> str:
    """Map a structured output mode to the core Agent output preset."""
    return _STRUCTURED_AGENT_PRESETS[output_mode]


def _require_wrapper_for_default_run(
    target: Optional[str],
    *,
    agent: Optional[str] = None,
    command: Optional[str] = None,
    output_mode: Optional[str] = None,
    image: Optional[List[str]] = None,
) -> None:
    """Fail fast with a targeted hint before credential/setup checks.

    Text runs (default/plain/verbose/silent) render in-process when the wrapper
    is absent (issue #5644), so they no longer gate here. The wrapper's vision
    path (``--image``) is the remaining wrapper-only feature of the
    direct-prompt flow; on a standalone install it gates with a hint that
    points to the in-process ``--output actions`` alternative.

    Every image run that can reach here needs the wrapper: the combinations that
    are rejected outright (``--agent``, ``--profile``, a YAML target) fail
    earlier with their own error, and what remains — a direct prompt or a
    ``--command`` prompt, under any output mode — falls through to the wrapper's
    vision handling because the in-process Agent path cannot carry an
    attachment. Gating on ``image`` alone keeps that hint reachable for all of
    them; the predicate that used to guard it excluded the structured modes and
    ``--command``, whose runs then failed with the bare wrapper import error
    instead.
    """
    if not image:
        return
    from praisonai_code._wrapper_bridge import wrapper_available

    if wrapper_available():
        return
    output = get_output_controller()
    output.print_error(
        "--image requires the praisonai wrapper. "
        "Install with: pip install praisonai\n"
        "Standalone alternative: praisonai-code run --output actions \"your prompt\""
    )
    raise typer.Exit(1)


def _wire_run_agent_config(
    agent_config: Dict[str, Any],
    *,
    model: Optional[str],
    max_tokens: Optional[int],
    max_tokens_explicit: bool = False,
    tools: Optional[str],
    toolset: Optional[str],
    mcp: Optional[str],
    mcp_env: Optional[str],
    mcp_servers: Optional[List[dict]],
    memory: bool = False,
    approval: Optional[str],
    approve_all_tools: bool,
    approval_timeout: Optional[str],
    permissions_config: Optional[dict],
    session_id: Optional[str],
    auto_save_name: Optional[str],
    no_rules: bool,
    instructions: Optional[List[str]],
    verbose: Any,
) -> None:
    """Wire the shared agent surface (tools/MCP/session/instructions/approval).

    Shared by the ``--output actions`` fast path and the standalone text run
    (both served by the same in-process Agent branch of ``_run_prompt``) so a
    standalone ``praisonai-code`` install reaches full parity: ``--tools``/
    ``--toolset``, configured MCP servers, ``--session``/``--continue``
    continuity, and explicitly selected ``--instructions`` all reach the agent
    instead of being silently dropped.
    """
    from ..state.project_sessions import build_cli_memory_config

    agent_config["llm"] = _llm_spec_with_max_tokens(
        agent_config.get("llm") or model,
        model,
        max_tokens,
        explicit=max_tokens_explicit,
    )

    if approval or permissions_config:
        from praisonai_code.cli.features._approval_bridge import resolve_run_approval
        agent_config["approval"] = resolve_run_approval(
            approval,
            all_tools=approve_all_tools,
            timeout=approval_timeout,
            permissions_config=permissions_config,
        )

    memory_cfg = build_cli_memory_config(session_id=session_id, auto_save=auto_save_name)
    if memory_cfg is not None:
        agent_config["memory"] = memory_cfg
    elif memory:
        # --memory without session flags: honour it as a plain cross-session
        # memory rather than silently dropping the flag (the wrapper text path
        # sets MemoryConfig for it).
        agent_config["memory"] = True

    selected_tools = _merge_tools_by_name([], _resolve_tools_arg(tools, verbose=verbose))
    if toolset:
        from praisonai_code.tool_resolver import resolve_toolsets as _resolve_toolsets
        toolset_names = [t.strip() for t in toolset.split(",") if t.strip()]
        if toolset_names:
            selected_tools = _merge_tools_by_name(
                selected_tools, _resolve_toolsets(toolset_names)
            )
    selected_tools = _merge_tools_by_name(
        selected_tools, _auto_discover_project_tools(selected_tools, verbose=verbose)
    )
    if selected_tools:
        agent_config["tools"] = _merge_tools_by_name(
            list(agent_config.get("tools", [])),
            selected_tools,
            prefer_incoming=True,
        )

    # Last, so that an MCP tool never takes the name of another tool.
    if mcp or mcp_servers:
        existing_tools = list(agent_config.get("tools", []))
        mcp_tools = _build_mcp_tools(
            mcp, mcp_env, mcp_servers, verbose=verbose, existing_tools=existing_tools
        )
        if mcp_tools:
            agent_config["tools"] = existing_tools + mcp_tools

    _wire_subtree_context_hook(
        agent_config, no_rules=no_rules, instructions=instructions
    )


def _line_of(text: str, entry: Any) -> str:
    """``", line N"`` for the first place in the YAML or JSON *text* that holds *entry*, else nothing."""
    import yaml

    try:
        nodes = [yaml.compose(text)]
    except yaml.YAMLError:
        return ""
    seen = set()
    while nodes:
        node = nodes.pop(0)
        if id(node) in seen:  # a YAML alias may lead back to a node around it
            continue
        seen.add(id(node))
        if isinstance(node, yaml.ScalarNode):
            if node.value == str(entry):
                return f", line {node.start_mark.line + 1}"
        elif node is not None:
            nodes[:0] = [part for item in node.value for part in (item if isinstance(item, tuple) else (item,))]
    return ""


def _read_permissions_file(path: str) -> dict:
    """The rules of a ``--permissions`` file (YAML or JSON). One that cannot be read ends the command."""
    import json
    import yaml

    from praisonaiagents.permissions.config_rules import PermissionRulesError, read_permission_rules

    text = ""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        return read_permission_rules(json.loads(text) if path.endswith(".json") else yaml.safe_load(text))
    except PermissionRulesError as e:
        raise typer.BadParameter(f"--permissions {path}{_line_of(text, e.entry)}: {e}") from e
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise typer.BadParameter(f"--permissions {path} cannot be read: {e}") from e


def _parse_permissions(allow: Optional[List[str]], deny: Optional[List[str]], permissions_file: Optional[str], default: Optional[str]) -> Optional[dict]:
    """Parse permission flags into a config dict.
    
    Args:
        allow: Pattern to allow
        deny: Pattern to deny
        permissions_file: Path to permissions file (YAML or JSON)
        default: Default action (allow/deny/ask)
        
    Returns:
        Dict mapping patterns to actions, or None if no permissions specified

    Raises:
        typer.BadParameter: for a file or an action that cannot be read, so that
            nothing runs without the rules the user asked for
    """
    if not any([allow, deny, permissions_file, default]):
        return None
    
    config = _read_permissions_file(permissions_file) if permissions_file else {}
    
    # Add CLI patterns (override file config)
    if allow:
        for pattern in allow:
            config[pattern] = "allow"
    if deny:
        for pattern in deny:
            config[pattern] = "deny"
    if "*" in config:
        config["*"] = config.pop("*")  # the file's default comes after the flags
    
    # Add default pattern if specified
    if default:
        action = default.strip().lower()
        if action not in _RULE_ACTIONS:
            raise typer.BadParameter(f"--permission-default must be allow, deny or ask, got {default!r}")
        config["*"] = action
    
    return config if config else None


def _plan_permission_conflicts(
    approval: Optional[str],
    allow: Optional[List[str]],
    deny: Optional[List[str]],
    permission_default: Optional[str],
) -> List[str]:
    """Return the permission flags that contradict ``--plan``.

    ``--plan`` is a self-contained read-only preset (``PermissionMode.PLAN``);
    combining it with an explicit approval backend or bespoke allow/deny rules
    is unenforceable, so the caller fails closed. Returns the human-readable
    flag names that were set, or an empty list when ``--plan`` may proceed.
    """
    return [
        name
        for name, value in (
            ("--approval", approval),
            ("--allow", allow),
            ("--deny", deny),
            ("--permission-default", permission_default),
        )
        if value
    ]


def _mcp_server_to_command(server: dict) -> Optional[tuple]:
    """Convert a resolved MCP server config entry to a (command, env) pair.

    Supports the project ``config.yaml`` schema where a server is declared as
    either ``command: ["npx", "-y", "@playwright/mcp"]`` (list) or
    ``command: "npx -y @playwright/mcp"`` (string), with optional ``args`` and
    ``env`` keys. Remote servers and disabled servers return None.

    Returns:
        Tuple of (command_string, env_string) suitable for ``args.mcp`` /
        ``args.mcp_env``, or None if the server cannot be expressed that way.
    """
    if not isinstance(server, dict):
        return None
    if server.get("enabled") is False:
        return None
    # Only local (stdio) servers map to the command-string CLI path.
    if server.get("type") == "remote" or server.get("url"):
        return None

    command = server.get("command")
    args = server.get("args") or []

    import shlex

    if isinstance(command, list):
        parts = [str(p) for p in command]
    elif isinstance(command, str) and command:
        parts = shlex.split(command)
    else:
        return None

    if args:
        parts = parts + [str(a) for a in args]
    if not parts:
        return None

    # Quote each token so values with spaces/metacharacters survive the
    # downstream ``shlex.split`` in the MCP handler.
    command_str = " ".join(shlex.quote(part) for part in parts)

    env = server.get("env") or {}
    env_str = None
    if isinstance(env, dict) and env:
        # The downstream parser splits env on commas, so a comma inside a value
        # would corrupt it. Skip such entries with a warning rather than
        # silently producing wrong env vars.
        safe_pairs = []
        for k, v in env.items():
            v_str = str(v)
            if "," in v_str:
                import warnings
                warnings.warn(
                    f"MCP env var '{k}' contains a comma and cannot be passed "
                    "via the command-string CLI path; skipping it.",
                    stacklevel=2,
                )
                continue
            safe_pairs.append(f"{k}={v_str}")
        if safe_pairs:
            env_str = ",".join(safe_pairs)

    return command_str, env_str


def _collect_mcp_servers_from_config(config) -> List[dict]:
    """Collect all enabled MCP servers from resolved config.

    Returns a list of normalized server dicts (both local stdio and remote
    URL servers). The structured list is handed to the core MCP client, which
    already supports stdio, SSE, HTTP-stream and websocket transports — so a
    project that declares multiple and/or remote servers gets every enabled
    one wired, not just the first stdio one.

    Returns:
        List of server config dicts (possibly empty).
    """
    mcp = getattr(config, "mcp", None) or {}
    if not isinstance(mcp, dict):
        return []
    servers = mcp.get("servers") or {}
    if not isinstance(servers, dict):
        return []

    collected: List[dict] = []
    for name, server in servers.items():
        if not isinstance(server, dict):
            continue
        if server.get("enabled") is False:
            continue
        entry = dict(server)
        entry.setdefault("name", name)
        collected.append(entry)
    return collected


def _tool_name(tool) -> Optional[str]:
    """The name under which the model calls *tool*."""
    if isinstance(tool, str):
        return tool.strip() or None
    if getattr(tool, "__original_name__", None):
        return tool.__name__  # an MCP tool that was renamed; ``name`` is the one its server knows
    return getattr(tool, "name", None) or getattr(tool, "__name__", None)


def _merge_tools_by_name(
    existing: list,
    incoming: list,
    *,
    prefer_incoming: bool = False,
) -> list:
    """Merge *incoming* tools into *existing* without duplicate advertised names.

    Tools with a resolvable name (``_tool_name``) are deduplicated by name;
    unnamed objects fall back to object identity. When *prefer_incoming* is
    True, an incoming tool with the same name replaces the existing entry
    in place so explicit ``--tools`` can override default tools without
    triggering ``DuplicateToolNameError``.
    """
    merged: list = []
    name_to_idx: Dict[str, int] = {}
    seen_ids: set = set()

    for tool in existing:
        if getattr(tool, "_offered_by_server", None):
            # Preserve saved MCP server tools so _rename_clashing_mcp_tools can
            # offer them under their server-prefixed name if a user tool shares
            # the bare name.
            if id(tool) in seen_ids:
                continue
            seen_ids.add(id(tool))
            merged.append(tool)
            continue
        name = _tool_name(tool)
        if name:
            if name in name_to_idx:
                continue
            name_to_idx[name] = len(merged)
        else:
            if id(tool) in seen_ids:
                continue
            seen_ids.add(id(tool))
        merged.append(tool)

    seen_incoming_names: set = set()
    for tool in incoming:
        name = _tool_name(tool)
        if name:
            if name in seen_incoming_names:
                continue
            seen_incoming_names.add(name)
            if name in name_to_idx:
                if prefer_incoming:
                    merged[name_to_idx[name]] = tool
                continue
            name_to_idx[name] = len(merged)
        else:
            if id(tool) in seen_ids:
                continue
            seen_ids.add(id(tool))
        merged.append(tool)

    return merged


def _rename_mcp_tool(tool, server: str, taken: set):
    """Offer *tool* under the free name ``<server>_<tool>``, as ``MCP`` does for a tool prefix.

    The server is still asked for the tool's own name, and what restricts that
    name restricts the tool. If it needs approval, the tool still needs it.
    """
    from praisonaiagents import MCP
    from praisonaiagents.approval import get_approval_registry

    limit = 64  # what providers accept in a tool name
    original = _tool_name(tool)
    prefix = (MCP._sanitize_prefix(server) or "mcp")[:max(1, limit - 4 - len(original))]
    base = f"{prefix}_{original}"
    name, number = base[:limit], 2
    while name in taken:
        end = f"_{number}"
        name, number = base[:limit - len(end)] + end, number + 1

    tool.__original_name__ = getattr(tool, "__original_name__", None) or original
    tool.__name__ = tool.__qualname__ = name
    if (getattr(tool, "_approval_risk_level", None) is None
            and getattr(tool, "_mcp_approval_mode", None) != "never"):
        tool._approval_risk_level = get_approval_registry().get_risk_level(original)
    return tool


def _rename_clashing_mcp_tools(tools: list) -> None:
    """Rename, in place, each MCP tool in *tools* whose name a tool that is not from MCP has.

    ``_build_mcp_tools`` does this for the tools it is given. This is for tools added after it ran.
    """
    taken = {_tool_name(tool) for tool in tools if not hasattr(tool, "_offered_by_server")}
    for index, tool in enumerate(tools):
        server = getattr(tool, "_offered_by_server", None)
        if server is None:
            continue
        if _tool_name(tool) in taken:
            tools[index] = tool = _rename_mcp_tool(tool, server, taken)
        taken.add(_tool_name(tool))


def _build_mcp_tools(
    mcp: Optional[str],
    mcp_env: Optional[str],
    mcp_servers: Optional[List[dict]],
    verbose: bool = False,
    existing_tools: Optional[list] = None,
) -> list:
    """Build aggregated MCP tools from a command string and/or structured list.

    Both the single ``--mcp`` command string (ad-hoc) and every enabled server
    from project config (local stdio *and* remote/URL) are wired, so the run
    path exposes all configured MCP servers to the agent — not just the first.

    A tool whose name is already used, by ``existing_tools`` or by an earlier
    server, is offered as ``<server>_<tool>``. Every other name stays as it is.

    Returns:
        A flat list of MCP tool callables (possibly empty).
    """
    tools: list = []
    try:
        from praisonai_code.cli.features.mcp import MCPHandler
    except ImportError:
        return tools

    handler = MCPHandler(verbose=verbose)
    taken = {_tool_name(tool) for tool in existing_tools or []}

    def _add(mcp_instance, server_name: str) -> None:
        for tool in list(mcp_instance or []):
            name = _tool_name(tool)
            if name in taken:
                tool = _rename_mcp_tool(tool, server_name, taken)
                typer.echo(  # stderr: stdout may be JSON or piped
                    f"MCP tool {name} of server {server_name} is offered as {tool.__name__}, "
                    "because the name is in use", err=True
                )
            try:
                tool._offered_by_server = server_name  # for _rename_clashing_mcp_tools
            except AttributeError:
                pass
            taken.add(_tool_name(tool))
            tools.append(tool)

    if mcp:
        _add(handler.create_mcp_tools(mcp, mcp_env), "mcp")

    for server in mcp_servers or []:
        _add(handler.create_mcp_from_server(server), str(server.get("name") or "mcp"))

    return tools


def _resolve_tools_arg(value: Optional[str], verbose: bool = False) -> list:
    """Resolve a ``--tools`` value into a list of tool callables.

    ``value`` may be a comma-separated list of tool *names* (resolved by name
    through :class:`ToolResolver`, so CLI == YAML == Python), a path to a
    ``tools.py`` file, or a mix of both. Items ending in ``.py`` or that exist
    on disk are loaded as files; everything else is resolved by name.

    Returns an empty list when ``value`` is falsy so callers can unconditionally
    extend an agent's tool list.
    """
    import os as _os

    if not value:
        return []

    from praisonai_code.tool_resolver import ToolResolver
    resolver = ToolResolver()
    resolved: list = []
    for item in (v.strip() for v in value.split(",")):
        if not item:
            continue
        if item.endswith(".py") or _os.path.exists(item):
            module_fns = resolver.load_functions_from_module(item)
            if module_fns:
                resolved.extend(module_fns.values())
            elif not _os.path.exists(item):
                # A .py name that isn't on disk: fall through to name resolution.
                # Strip the .py suffix so "internet_search.py" resolves as the
                # named tool "internet_search" instead of missing outright.
                name_only = item[:-3] if item.endswith(".py") else item
                tool = resolver.resolve(name_only, instantiate=True)
                if tool is not None:
                    resolved.append(tool)
                else:
                    from ..output import get_output_controller
                    get_output_controller().print_info(
                        f"Unknown tool '{item}'. Run 'praisonai tools list' to see available tools."
                    )
            else:
                # tools.py present on disk but produced no callables.
                from ..output import get_output_controller
                from praisonai_code.cli.features.custom_definitions import (
                    local_tools_enabled,
                )
                if not local_tools_enabled():
                    get_output_controller().print_info(
                        f"Skipped '{item}': set PRAISONAI_ALLOW_LOCAL_TOOLS=true to load local tools."
                    )
                else:
                    get_output_controller().print_info(
                        f"No callable tools found in '{item}'."
                    )
        else:
            tool = resolver.resolve(item, instantiate=True)
            if tool is not None:
                resolved.append(tool)
            else:
                from ..output import get_output_controller
                get_output_controller().print_info(
                    f"Unknown tool '{item}'. Run 'praisonai tools list' to see available tools."
                )
    return resolved


def _auto_discover_project_tools(existing: list, verbose: bool = False) -> list:
    """Return auto-discovered ``.praisonai/tools/*.py`` callables to append.

    Mirrors the agents/commands convention: project-local tools are loaded from
    ``.praisonai/tools/`` (user-global + project walk-up) with no ``--tools``
    flag. Loading executes user code and is gated by the shared
    ``PRAISONAI_ALLOW_LOCAL_TOOLS`` opt-in, so this returns an empty list when
    the opt-in is not set.

    When tool files are present but skipped because the opt-in is unset, a
    single concise hint is printed on the default path (not just ``--verbose``)
    so a ``praisonai init`` -> add-tool -> ``run`` flow explains the one step
    needed instead of silently loading nothing.

    Discovery is additive: explicit ``--tools`` items already in ``existing``
    take precedence and are not re-added (dedup by callable identity).
    """
    try:
        from praisonai_code.cli.features.custom_definitions import (
            count_project_tool_files,
            discover_project_tools,
            local_tools_enabled,
        )
    except Exception:
        return []

    # Files present but the opt-in is unset: tell the user exactly how to
    # enable them rather than silently skipping. Say nothing when there are no
    # local tool files. ``local_tools_enabled`` mirrors the loader's exact
    # acceptance semantics (``lower() == "true"``), so a truthy-but-not-``true``
    # value like ``false``/``0`` still surfaces the hint instead of being
    # treated as enabled and then silently skipped by the loader.
    if not local_tools_enabled():
        try:
            project_count, user_count = count_project_tool_files()
        except Exception:
            project_count, user_count = 0, 0
        total = project_count + user_count
        if total:
            plural = "s" if total != 1 else ""
            # Name the actual source(s) so a user with only ~/.praisonai/tools/
            # global files is not pointed at a project dir that may not exist.
            locations = []
            if project_count:
                locations.append(".praisonai/tools/")
            if user_count:
                locations.append("~/.praisonai/tools/")
            where = " and ".join(locations)
            get_output_controller().print_info(
                f"Found {total} local tool file{plural} in {where} "
                "but local tools are disabled. Enable with "
                "PRAISONAI_ALLOW_LOCAL_TOOLS=true or --allow-local-tools."
            )
        return []

    try:
        discovered = discover_project_tools()
    except Exception:
        return []

    if not discovered:
        return []

    seen = {id(t) for t in existing}
    merged: list = []
    for tool in discovered:
        if id(tool) in seen:
            continue
        seen.add(id(tool))
        merged.append(tool)

    if merged and verbose:
        get_output_controller().print_info(
            f"Loaded {len(merged)} project tool(s) from .praisonai/tools/"
        )
    return merged


_RULE_ACTIONS = ("allow", "deny", "ask")


@lru_cache(maxsize=None)  # a command reads its config several times
def _warn_unread_field(pattern: str, field: str, ignored: bool) -> None:
    logging.getLogger(__name__).warning(
        "%s the permission rule for %r in the config: '%s' is not supported there.",
        "Ignoring" if ignored else "Reading as plain text with wildcards", pattern, field)


@lru_cache(maxsize=None)
def _warn_policy_first(pattern: str) -> None:
    logging.getLogger(__name__).warning(
        "The permission option for %r is not used: the managed policy decides about these calls.", pattern)


def _permissions_from_config(config) -> Optional[dict]:
    """Convert a resolved ``permissions`` config section to a pattern->action dict.

    Reads the forms of ``praisonaiagents.permissions.config_rules``, as the
    ``--permissions`` file does. A rule here is only a pattern and an action.

    Raises:
        PermissionRulesError: for a section that cannot be read. It names the file.
    """
    permissions = getattr(config, "permissions", None)
    if permissions is None or permissions in ({}, []):
        return None

    from praisonaiagents.permissions.config_rules import PermissionRulesError, read_permission_rules

    try:
        if isinstance(permissions, dict) and isinstance(listed := permissions.get("rules"), list):
            # The lists of the config files are joined: a later file has the last word on a pattern.
            for entry in listed:
                read_permission_rules({"rules": [entry]})
            last = {r["pattern"]: r for r in listed if r.get("enabled", True)}
            permissions = {**permissions, "rules": list(last.values())}
        rules = read_permission_rules(permissions)
    except PermissionRulesError as e:
        raise _named_after_its_file(e, getattr(config, "sources", None) or []) from None

    result: dict = {}
    for pattern, rule in rules.items():
        if isinstance(rule, dict):
            if not rule.get("enabled", True):
                continue
            action = str(rule.get("action", "ask")).strip().lower()
            # An allow meant for one agent is not one for all.
            allows = action == "allow"
            narrowed = "is_regex" if rule.get("is_regex") else "agent_name" if allows and rule.get("agent_name") else None
            if narrowed:
                _warn_unread_field(pattern, narrowed, allows)
                if allows:
                    continue  # a deny or ask still stops what its text names
            rule = action
        result[pattern] = rule
    return result or None


def _named_after_its_file(error: ValueError, sources: List[str]) -> ValueError:
    """*error* with the config file and line it comes from, if one of the *sources* has it too."""
    import yaml

    from praisonaiagents.permissions.config_rules import PermissionRulesError, read_permission_rules

    for source in reversed(sources):
        path, text = source.partition(":")[2], ""
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
            read_permission_rules((yaml.safe_load(text) or {}).get("permissions"))
        except PermissionRulesError as e:
            return PermissionRulesError(f"{path}{_line_of(text, e.entry)}: {e}", e.entry)
        except Exception:  # noqa: BLE001 -- not a file, or another one is at fault
            continue
    return error


def _layer_flag_rules(config, flag_rules: Optional[dict]) -> Optional[dict]:
    """The config's permission rules under those of the command line.

    A flag comes before the config's rules and replaces the one for the same
    pattern. The rules of a managed policy come first, and a flag does not allow
    what the policy asks about. ``*_file`` still counts for the other tools.
    """
    config_rules, flags = _permissions_from_config(config) or {}, dict(flag_rules or {})
    if getattr(config, "permissions_enforced", False):
        for pattern in [p for p, a in flags.items() if p in config_rules or _policy_asks(config_rules, p, a)]:
            if flags.pop(pattern) != config_rules.get(pattern):
                _warn_policy_first(pattern)
        asks = _asks_before(config_rules, [p for p, a in flags.items() if _is_allow(a) and _is_name_ending(p)])
        return {**config_rules, **{p: "ask" for p in asks if p not in config_rules}, **flags} or None
    rules = {**flags, **{p: a for p, a in config_rules.items() if p not in flags}}
    if "*" in flags:
        rules["*"] = rules.pop("*")  # covers what no other rule does
    return rules or None


def _is_allow(action: Any) -> bool:
    return str(getattr(action, "get", lambda *_: action)("action", action)).strip().lower() == "allow"


def _is_name_ending(pattern: str) -> bool:
    """Whether *pattern* is a ``*`` and then only text, or more ``*``: ``*_file``."""
    return pattern.startswith("*") and pattern != "*" and not any(c in pattern for c in "?[:")


def _asks_before(policy: dict, patterns: List[str]) -> List[str]:
    """Patterns that keep the *policy* asking next to an allow for ``*_file``.

    That one also matches the arguments of a tool the policy asks about by name:
    ``bash:cat my_file``.
    """
    import fnmatch

    from praisonaiagents.approval.registry import DEFAULT_DANGEROUS_TOOLS

    try:
        from praisonaiagents.approval.utils import target_prefixes
    except ImportError:  # older core
        return []
    asked = [n.removeprefix("tool:") for n, action in policy.items() if action == "ask" and n != "*"]
    asks: dict = {}
    for name in [n for n in asked if ":" not in n] if patterns else []:
        asks.update({f"{name}:*": 0, f"tool:{name}:*": 0})
        for tool in sorted({*DEFAULT_DANGEROUS_TOOLS, "read_file", name}):
            if fnmatch.fnmatch(tool, name):
                # Other tools share ``read:`` and ``write:``: ask about no more than the flags
                # allow. ``bash:*`` leaves the ``bash:git *`` that the policy allows alone.
                asks.update({f"{kind}{end}": 0 for kind in target_prefixes(tool)
                             for end in (["*"] if kind == "bash:" else patterns)})
    return list(asks)


def _policy_asks(policy: dict, pattern: str, action: Any) -> bool:
    """Whether *pattern* allows calls that *policy* asks about, by the tool's name or its arguments."""
    import fnmatch
    import re

    from praisonaiagents.approval.registry import DEFAULT_DANGEROUS_TOOLS
    from praisonaiagents.approval.utils import READ_CONTENT_TOOLS

    if pattern == "*" or not _is_allow(action):
        return False
    try:
        from praisonaiagents.approval.utils import READ_LISTING_TOOLS, target_prefixes
    except ImportError:  # older core
        return False
    start = re.split(r"[*?\[]", pattern, maxsplit=1)[0]  # the text before the first wildcard

    def reaches(tool: str) -> bool:
        names, prefixes = (tool, f"tool:{tool}"), (f"{tool}:", f"tool:{tool}:", *target_prefixes(tool))
        if _is_name_ending(pattern):  # what it matches of the arguments: see _asks_before
            return any(fnmatch.fnmatch(n, pattern) for n in names)
        return any(start.startswith(p) for p in prefixes) or pattern in names or start != pattern and any(
            n.startswith(start) for n in names + prefixes)

    asked = [n.removeprefix("tool:") for n, act in policy.items() if act == "ask" and n != "*"]
    if isinstance(action, dict) and action.get("is_regex"):
        return bool(asked)  # what a regular expression matches is not compared with the policy
    tools = {*DEFAULT_DANGEROUS_TOOLS, *READ_CONTENT_TOOLS, *asked, pattern.removeprefix("tool:").split(":")[0]}
    if any(":" not in name and fnmatch.fnmatch(tool, name) and reaches(tool) for name in asked for tool in tools):
        return True
    head, _, rest = pattern.removeprefix("tool:").partition(":")

    def meets(tool: str, name: str) -> bool:
        """``execute_command:git *`` names the calls of a policy rule ``bash:git *`` in another way."""
        kind, _, argument = name.partition(":")
        if not argument or f"{kind}:" not in target_prefixes(tool) or not fnmatch.fnmatch(tool, head):
            return False
        if kind == "read" and not tool.endswith("read_file"):  # the first argument may not be the path
            return bool(rest) or head != tool
        a, b = (re.split(r"[*?\[]", text, maxsplit=1)[0] for text in (argument, rest))
        return bool(rest) and (a.startswith(b) or b.startswith(a))

    return any(meets(tool, name) for name in asked for tool in tools | READ_LISTING_TOOLS)


def _apply_config_defaults(
    mcp: Optional[str],
    mcp_env: Optional[str],
    permissions_config: Optional[dict],
) -> tuple:
    """Layer resolved project config under explicit CLI flags.

    MCP servers and permission policy declared in ``.praisonai/config.yaml`` are
    surfaced here so any ``praisonai run`` in the directory inherits them. CLI
    flags always take precedence (they are passed in already-resolved and only
    config-derived values fill the gaps).

    All enabled MCP servers from config — multiple local stdio servers *and*
    remote/URL servers — are collected into a structured list so the run path
    can wire every one of them, not just the first stdio server.

    Returns:
        Tuple of (mcp, mcp_env, permissions_config, mcp_servers) with config
        defaults applied. ``mcp_servers`` is a (possibly empty) list of
        structured server config dicts.
    """
    mcp_servers: List[dict] = []
    try:
        config = resolve_config()
    except (ValueError, OSError):
        return mcp, mcp_env, permissions_config, mcp_servers

    permissions_config, mcp_servers = _resolve_run_defaults(config, permissions_config)
    return mcp, mcp_env, permissions_config, mcp_servers


def _resolve_run_defaults(config, permissions_config):
    """Use the same configuration snapshot for preview and execution."""
    # MCP: collect all enabled servers (local + remote) from config. The
    # explicit single-string ``--mcp`` flag, when given, is wired separately
    # via ``args.mcp`` and merged alongside these by the run handler.
    mcp_servers = _collect_mcp_servers_from_config(config)

    # Permissions: merge config rules underneath CLI-provided rules.
    return _layer_flag_rules(config, permissions_config), mcp_servers


def _resolve_config_instructions() -> List[str]:
    """Return config-declared ``instructions`` sources (layered, concat-merged).

    The resolver already concatenates list-valued keys across the config
    hierarchy (global → user → project), so an org-wide instruction set under
    a project-specific one is preserved rather than overridden. The key lives
    under ``extra`` because it is a wrapper-only top-level key. Non-list or
    absent values yield an empty list (fully backward-compatible).
    """
    try:
        config = resolve_config()
    except (ValueError, OSError):
        return []
    value = (getattr(config, "extra", None) or {}).get("instructions")
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value if isinstance(v, (str,)) and v.strip()]
    return []


def _merge_instructions(cli_instructions: Optional[List[str]]) -> List[str]:
    """Merge config-declared instruction sources with repeatable CLI ones.

    Config sources come first (org/project layering) and CLI ``--instructions``
    entries are appended on top, matching the documented precedence (flag
    merges on top of config). Returns an empty list when neither is present.
    """
    merged = _resolve_config_instructions()
    if cli_instructions:
        merged = merged + [s for s in cli_instructions if isinstance(s, str) and s.strip()]
    return merged


def _checkpoints_auto_enabled() -> bool:
    """Whether automatic run-checkpointing is enabled via project config.

    Reads the ``checkpoints.auto`` key from the resolved project config
    (stored under ``extra``). Defaults to ``True`` so interactive terminal
    runs get an automatic safety net; opt out with ``--no-checkpoint`` or
    ``checkpoints: {auto: false}``.
    """
    try:
        config = resolve_config()
    except (ValueError, OSError):
        return True

    checkpoints = (getattr(config, "extra", None) or {}).get("checkpoints")
    if isinstance(checkpoints, dict) and "auto" in checkpoints:
        return bool(checkpoints["auto"])
    return True


def _checkpoints_storage_dir() -> Optional[str]:
    """Return a configured ``checkpoints.storage_dir`` (or ``None``).

    Keeps ``praisonai run`` auto-checkpoints and restores reading from the same
    store the rest of the CLI (``code --checkpoints``, ``praisonai checkpoint``)
    uses when ``checkpoints.storage_dir`` is configured.
    """
    try:
        config = resolve_config()
    except (ValueError, OSError):
        return None
    checkpoints = (getattr(config, "extra", None) or {}).get("checkpoints")
    if isinstance(checkpoints, dict):
        return checkpoints.get("storage_dir")
    return None


def _auto_checkpoint(label: str, *, no_checkpoint: bool, workspace_dir: Optional[str] = None) -> None:
    """Create an automatic checkpoint of the workspace before a run.

    ``workspace_dir`` defaults to the current directory but should be the
    directory of the project being run (e.g. the directory containing a target
    YAML file) so the checkpoint protects the files the run will actually
    touch.

    Best-effort and quiet: any failure (e.g. protected path, no git, no
    changes) is swallowed so a checkpoint problem never blocks the run and the
    auto-checkpoint never leaks into machine-readable run output.
    """
    if no_checkpoint or not _checkpoints_auto_enabled():
        return

    import asyncio
    import os

    output = get_output_controller()
    try:
        from praisonai_code.cli.features.checkpoints import CheckpointsHandler

        handler = CheckpointsHandler(
            workspace_dir=workspace_dir or os.getcwd(),
            storage_dir=_checkpoints_storage_dir(),
        )
        asyncio.run(handler.save(label, allow_empty=False, quiet=True))
    except Exception as e:  # pragma: no cover - defensive, never block the run
        if getattr(output, "is_verbose", False):
            typer.echo(f"Auto-checkpoint skipped: {e}", err=True)


def _durable_journal_path() -> str:
    """Scope replay to the original checkout and working directory."""
    import hashlib
    import os
    from pathlib import Path

    from praisonaiagents.paths import get_runs_dir

    from ..utils.project import get_project_id

    cwd = os.path.normcase(str(Path.cwd().resolve()))
    workspace = hashlib.sha256(os.fsencode(cwd)).hexdigest()[:24]
    return str(get_runs_dir() / "projects" / get_project_id() / workspace / "journal.db")


def _resolve_resume_run(ref: str) -> tuple:
    """Return ``(run_id, task)`` of an interrupted durable run ('last' or an id)."""
    from praisonaiagents.runtime.journal import RunJournal

    journal = RunJournal(_durable_journal_path())
    try:
        candidates = journal.interrupted_runs()  # oldest first
        run_id = candidates[-1] if candidates and ref in ("last", "latest") else ref
        meta = journal.run_meta(run_id) if run_id in candidates else None
    finally:
        journal.close()
    if meta is None or not meta.task:
        get_output_controller().print_error(
            f"No interrupted durable run found for '{ref}' from this working directory. "
            "Only runs started with --durable can be resumed."
        )
        raise typer.Exit(1)
    return run_id, meta.task


def _restore_checkpoint(ref: str, workspace_dir: Optional[str] = None) -> None:
    """Restore the workspace to a checkpoint reference ('last' or an id)."""
    import asyncio
    import os

    from praisonai_code.cli.commands.checkpoint import _resolve_checkpoint_id
    from praisonai_code.cli.features.checkpoints import CheckpointsHandler

    handler = CheckpointsHandler(
        workspace_dir=workspace_dir or os.getcwd(),
        storage_dir=_checkpoints_storage_dir(),
    )

    async def _run() -> bool:
        target = await _resolve_checkpoint_id(handler, ref)
        if target is None:
            handler._print_error(f"No checkpoint found for: {ref}")
            return False
        return await handler.restore(target)

    if not asyncio.run(_run()):
        raise typer.Exit(1)


def _revert_checkpoint(
    ref: str, *, session: Optional[str] = None, workspace_dir: Optional[str] = None
) -> None:
    """Revert files + conversation together to a prior turn, then exit.

    Distinct from the file-only ``--restore``: this shows the diff first and,
    when a ``--session`` is provided, also rewinds that session's conversation
    to the same boundary so chat history and workspace stay in lockstep — the
    same coherent-undo contract the interactive REPL/TUI ``/undo`` uses. Without
    a session it degrades to a previewed file-only revert (nothing to keep in
    sync).
    """
    import asyncio
    import os

    from praisonai_code.cli.features.checkpoints import CheckpointsHandler

    output = get_output_controller()
    workspace_dir = workspace_dir or os.getcwd()
    handler = CheckpointsHandler(
        workspace_dir=workspace_dir,
        storage_dir=_checkpoints_storage_dir(),
    )

    # Resolve how many turns back to go: 'last'/'' -> 1, else an integer.
    token = (ref or "last").strip().lower()
    n = 1
    if token and token not in ("last", "latest"):
        try:
            n = int(token)
        except ValueError:
            output.print_error("Usage: --revert [last|N]")
            raise typer.Exit(1)
        if n < 1:
            output.print_error("--revert N must be >= 1")
            raise typer.Exit(1)

    async def _run() -> bool:
        service = await handler._get_service()
        checkpoints = await service.list_checkpoints(limit=100)
        if not checkpoints or len(checkpoints) < n:
            handler._print_error(
                f"No checkpoint {n} turn(s) back to revert to"
            )
            return False
        # checkpoints[0] is the most recent; index n-1 is the target boundary.
        target = checkpoints[n - 1]
        # Show the diff that will be undone before touching anything.
        try:
            await service.diff(target.id, None)
        except Exception:
            pass
        return await handler.restore(target.id)

    if not asyncio.run(_run()):
        raise typer.Exit(1)

    # Rewind the conversation to keep it in lockstep with the reverted files.
    # Best-effort and only when a session was named; a failure here must not
    # undo the already-restored workspace.
    if session:
        # File checkpoints are workspace-wide (they carry no session tag), so
        # when several sessions share a workspace the Nth-back file checkpoint
        # may belong to a different session than the one whose conversation we
        # rewind. Surface that explicitly rather than implying a guaranteed
        # per-session pairing; the interactive REPL/TUI ``/undo`` — which keeps
        # its own captured per-turn boundaries — remains the fully coherent path.
        output.print_info(
            "Note: file checkpoints are workspace-wide; in a workspace shared by "
            "multiple sessions the reverted files may not correspond exactly to "
            f"session '{session}'. Use the interactive /undo for per-session coherence."
        )
        try:
            from praisonaiagents.session.hierarchy import HierarchicalSessionStore

            from ..utils.project import get_project_sessions_dir

            store = HierarchicalSessionStore(str(get_project_sessions_dir()))
            data = store.get_extended_session(session)
            messages = list(getattr(data, "messages", []) or [])
            # Rewind the conversation to the boundary *before* the last ``n``
            # user turns. Counting real user messages (rather than assuming two
            # messages per turn) keeps history coherent when a turn also
            # persisted tool/system/assistant messages — subtracting a fixed
            # ``2 * n`` would otherwise leave orphaned tool replies or drop an
            # unrelated earlier turn.
            user_indices = [
                i for i, m in enumerate(messages)
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            if len(user_indices) >= n:
                # The first user message of the last ``n`` turns marks where the
                # undone turns begin; keep everything strictly before it.
                boundary = user_indices[len(user_indices) - n]
                keep = boundary  # number of messages to retain
                if keep >= 1:
                    # revert_to_message keeps messages[:index + 1]; target keep-1.
                    store.revert_to_message(session, keep - 1)
                    output.print_info(
                        f"Reverted session '{session}' conversation to keep "
                        f"{keep} message(s)."
                    )
                elif messages:
                    # Rewinding to empty would strand a ghost first message via
                    # revert_to_message (index 0 keeps one), so clear explicitly
                    # when the store supports it; otherwise leave history intact.
                    clear = getattr(store, "clear_messages", None)
                    if callable(clear):
                        clear(session)
                        output.print_info(
                            f"Reverted files and cleared session '{session}' "
                            "conversation."
                        )
                    else:
                        output.print_info(
                            f"Reverted files; session '{session}' conversation "
                            "left intact (too short to rewind coherently)."
                        )
            elif messages:
                output.print_info(
                    f"Reverted files; session '{session}' conversation has "
                    f"fewer than {n} turn(s) to rewind — left intact."
                )
        except Exception as e:  # pragma: no cover - defensive
            if getattr(output, "is_verbose", False):
                output.print_info(f"Conversation rewind skipped: {e}")


def _try_attach_runtime(
    prompt: str,
    *,
    model: Optional[str],
    output_mode: Optional[str],
    session_id: Optional[str],
    event_id: Optional[str] = None,
    json_stdout: bool = False,
) -> bool:
    """Forward a prompt to a warm runtime when one is running.

    Returns True when the request was handled by the warm runtime (so the caller
    should skip in-process execution), or False to fall back to the normal
    in-process path. Any runtime error is treated as a transparent fall-back,
    except ``InterruptedError``: a limit or a cancel ended the turn, and its
    tools may have run.

    Text modes and the ``--output json`` envelope (``json_stdout``) attach, as do
    session-continuity runs (``session_id``). The outcome contract matches the
    in-process path: the runtime reports the agent's stop reason, so blocked and
    truncated runs keep their status and exit code 2. ``actions``/``stream``/
    ``stream-json`` need per-step in-process event bridging and stay in-process.
    """
    if output_mode in _IN_PROCESS_OUTPUT_MODES and not (
        output_mode == "json" and json_stdout
    ):
        return False

    try:
        from praisonai_code.runtime import get_runtime_descriptor, RuntimeClient, RuntimeUnavailable
    except ImportError:
        return False

    # Require a version-compatible runtime: a stale (major-mismatched) server is
    # not attached to, so the cold in-process path runs instead of silently
    # talking to an incompatible runtime.
    descriptor = get_runtime_descriptor(require_compatible=True)
    if descriptor is None:
        return False

    output = get_output_controller()
    try:
        client = RuntimeClient(descriptor)
        # Check before dispatch: retrying after a legacy daemon has run the
        # prompt could repeat tool actions or append a second session turn.
        if json_stdout and not client.supports_stop_reason():
            return False
        result = client.run(
            prompt, model=model, session_id=session_id, event_id=event_id
        )
    except RuntimeUnavailable:
        # Runtime went away mid-flight; fall back to in-process execution.
        return False

    # The warm runtime handled the request; apply the same outcome contract as
    # the in-process path so an empty result exits non-zero. For the json
    # envelope also mirror its blocked > failed > truncated > ok ordering so
    # scripts see an identical status/exit code whether or not a runtime served
    # the run. Text attach keeps its existing empty-result-only contract.
    stop_reason = getattr(result, "stop_reason", None) if json_stdout else None
    block_reason = stop_reason if stop_reason in _BLOCK_REASON_MESSAGES else None
    if block_reason:
        _emit_json_outcome(json_stdout, block_reason, result)
        _report_run_blocked(output, result, block_reason, suppress_human=True)
    if not _run_succeeded(result):
        _emit_json_outcome(json_stdout, "failed", result)
        _report_run_failure(output, suppress_human=json_stdout)
    if stop_reason == "max_steps":
        _emit_json_outcome(json_stdout, "truncated", result)
        _report_run_truncated(output, result, suppress_human=json_stdout)
    output.emit_result(
        message="Prompt completed",
        data={"result": str(result) if result else None},
    )
    if json_stdout:
        _emit_json_outcome(json_stdout, "ok", result)
    elif result and not output.is_json_mode:
        print(result)
    return True


_DAEMON_AUTOSTART_ENV = "PRAISONAI_DAEMON_AUTOSTART"


def _maybe_autostart_runtime(output_mode: Optional[str], *, json_stdout: bool = False) -> bool:
    """Spawn a detached loopback warm runtime so *later* runs attach warm.

    Opt-in via ``PRAISONAI_DAEMON_AUTOSTART=1``: the runtime keeps the
    environment it was started with (API keys, base URL) until it idles out,
    so this is never the default. The current run does not wait for it and
    stays in-process, so first-run latency is unchanged. The child binds
    ``127.0.0.1``, is token-gated, and exits after the default idle timeout.
    Returns True when a runtime was spawned.
    """
    import os

    if os.environ.get(_DAEMON_AUTOSTART_ENV, "").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    if output_mode in _IN_PROCESS_OUTPUT_MODES and not (
        output_mode == "json" and json_stdout
    ):
        return False  # these runs never attach (see _try_attach_runtime)
    try:
        from praisonai_code.runtime import get_runtime_descriptor
        from praisonai_code.runtime.descriptor import get_runtime_lock_path
        from praisonaiagents.session.store import FileLock
    except ImportError:
        return False

    import subprocess
    import sys
    import time

    # Serialize stale-marker recovery too. The guard covers the launch, while
    # the marker covers the child's readiness window after the guard is released.
    marker = get_runtime_lock_path().with_name("autostart.lock")
    try:
        with FileLock(str(marker.with_suffix(".guard")), timeout=0):
            if get_runtime_descriptor() is not None:
                return False
            if marker.exists() and time.time() - marker.stat().st_mtime <= 30:
                return False
            marker.touch(mode=0o600)
            try:
                subprocess.Popen(
                    [sys.executable, "-m", "praisonai_code.runtime",
                     "--host", "127.0.0.1", "--port", "0", "--origin", "auto"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError:
                marker.unlink(missing_ok=True)
                return False
    except OSError:
        return False
    return True


# Options of ``run`` that the legacy parser spells the same but reads as something
# else: it accepts three ``--output`` values only, ``-f`` is ``--file`` and ``-s``
# is ``--save``.
_LEGACY_ARGV_COLLISIONS = ("--output", "-f", "-s")


@contextmanager
def _legacy_argv():
    """Hide ``run``'s colliding options while ``PraisonAI.run()`` re-reads argv.

    Their values already reach the legacy path through ``praison.args`` and the
    constructor, so nothing is lost by hiding them.
    """
    import sys

    original = sys.argv
    kept, tokens = [], iter(original)
    for token in tokens:
        if token == "--":
            kept += [token, *tokens]
        elif token in _LEGACY_ARGV_COLLISIONS:
            next(tokens, None)
        elif not (
            token.startswith("--output=")
            or (token[:2] in ("-f", "-s") and len(token) > 2)
        ):
            kept.append(token)
    sys.argv = kept
    try:
        yield
    finally:
        sys.argv = original


@contextmanager
def _worktree_isolation(enabled: bool, name: str, *, keep: bool = False):
    """Run the enclosed block inside an isolated git worktree/branch.

    Provisions a fresh worktree via the core ``GitWorktreeAdapter`` and chdirs
    into it for the duration of the run so the agent edits an isolated branch
    instead of the working tree. On exit it reports the branch name and a
    summary of changes (tracked *and* untracked), then tears the worktree down.
    Degrades to a transparent no-op when isolation is disabled or the directory
    is not a git repository (the adapter reports ``available=False``), so callers
    can wrap unconditionally.

    Per-run isolation: a short random token is appended to ``name`` so two
    concurrent or repeated runs of the same target never resolve to the same
    worktree/branch and mix each other's uncommitted changes.

    Data-safety on teardown: the agent's output may be entirely *untracked* new
    files, which ``git diff`` does not see. So before removing the worktree we
    snapshot any change (tracked or untracked, via ``git status --porcelain``)
    onto the branch with an automatic commit and *retain that branch* — only the
    worktree checkout directory is pruned. A run that produced no changes is
    torn down completely (worktree + branch). ``--keep`` additionally retains the
    worktree checkout itself for in-place review.
    """
    if not enabled:
        yield None
        return

    import os
    import subprocess
    import uuid

    from praisonaiagents.workspace import GitWorktreeAdapter

    output = get_output_controller()
    adapter = GitWorktreeAdapter()
    if not adapter.available:
        output.print_warning(
            "Not a git repository; running without worktree isolation."
        )
        yield None
        return

    def _git(*args, cwd):
        try:
            return subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True
            )
        except (FileNotFoundError, OSError):
            return None

    def _branch_of(worktree_path: str) -> str:
        result = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=worktree_path)
        if result is not None and result.returncode == 0:
            return result.stdout.strip() or "?"
        return "?"

    def _has_changes(worktree_path: str) -> bool:
        # ``--porcelain`` reports staged, unstaged *and* untracked entries, so a
        # run that only creates brand-new files (invisible to ``git diff``) is
        # still recognised as having produced output.
        result = _git("status", "--porcelain", cwd=worktree_path)
        if result is None or result.returncode != 0:
            return False
        return bool((result.stdout or "").strip())

    def _summary(worktree_path: str) -> str:
        result = _git("status", "--short", cwd=worktree_path)
        if result is None or result.returncode != 0:
            return ""
        return (result.stdout or "").strip()

    # Make the run's worktree/branch unique per invocation so identical targets
    # (same prompt/YAML) run concurrently without sharing state.
    unique_name = f"{name}-{uuid.uuid4().hex[:8]}"

    original_cwd = os.getcwd()
    path = adapter.create(unique_name)
    branch = _branch_of(path)
    if not output.is_json_mode:
        output.print_info(f"Isolated run on branch '{branch}' ({path})")
    os.chdir(path)
    try:
        yield path
    finally:
        os.chdir(original_cwd)

        summary = _summary(path)
        changed = _has_changes(path)
        if not output.is_json_mode:
            if summary:
                output.print_info(f"Changes on '{branch}':\n{summary}")
            else:
                output.print_info(f"No changes on '{branch}'.")

        if keep:
            if not output.is_json_mode:
                output.print_info(
                    f"Worktree kept at {path} (branch '{branch}'). "
                    "Review/merge then remove with: git worktree remove."
                )
        elif changed:
            # Never destroy the agent's output. Persist every change (tracked +
            # untracked) as a commit on the isolated branch and retain the
            # branch; only the worktree checkout directory is pruned.
            _git("add", "-A", cwd=path)
            committed = _git(
                "commit", "--no-verify", "-m", f"praisonai run: {name}", cwd=path
            )
            if committed is None or committed.returncode != 0:
                # Couldn't persist the work (e.g. no git identity configured):
                # keep the worktree checkout in place so output is never lost.
                if not output.is_json_mode:
                    output.print_warning(
                        f"Could not commit isolated changes; worktree kept at "
                        f"{path} (branch '{branch}') for manual review."
                    )
            else:
                # Remove the checkout while retaining the committed branch.
                _git("worktree", "remove", "--force", path, cwd=original_cwd)
                if not output.is_json_mode:
                    output.print_info(
                        f"Committed changes to branch '{branch}'. "
                        f"Review/merge with: git merge {branch}"
                    )
        else:
            # No output produced: safe to remove worktree and branch entirely.
            adapter.remove(unique_name)


@app.callback(invoke_without_command=True, context_settings={"allow_interspersed_args": True})
@scopes_no_plugins
def run_main(
    ctx: typer.Context,
    target: Optional[str] = typer.Argument(None, help="Agent file or prompt"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    framework: Optional[str] = typer.Option(None, "--framework", "-f", help=_FRAMEWORK_HELP),
    interactive: bool = typer.Option(False, "--interactive", "-i", help="Interactive mode"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    stream: bool = typer.Option(False, "--stream/--no-stream", help="Stream output (default: off for production use)"),
    trace: bool = typer.Option(False, "--trace", help="Enable tracing"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    tools: Optional[str] = typer.Option(None, "--tools", "-t", help="Comma-separated tool names (e.g. web_search,github) or a tools.py file path"),
    toolset: Optional[str] = typer.Option(None, "--toolset", help="Named toolset groups (comma-separated, e.g., web,files)"),
    allow_local_tools: bool = typer.Option(False, "--allow-local-tools", help="Load project-local .praisonai/tools/*.py (equivalent to PRAISONAI_ALLOW_LOCAL_TOOLS=true)"),
    mcp: Optional[str] = typer.Option(None, "--mcp", help="Command of one more MCP server for this prompt (e.g. \"npx -y @playwright/mcp\")"),
    mcp_env: Optional[str] = typer.Option(None, "--mcp-env", help="Environment variables for the --mcp server (KEY=value,KEY2=value2)"),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Maximum output tokens (defaults to the known model limit; 16000 when unknown)"),
    profile: bool = typer.Option(False, "--profile", help="Enable CLI profiling (timing breakdown)"),
    profile_deep: bool = typer.Option(False, "--profile-deep", help="Enable deep profiling (cProfile stats, higher overhead)"),
    output_mode: Optional[str] = typer.Option(None, "--output", "-o", help="Output mode: silent (default), actions, verbose, json, stream, stream-json (also: jsonl)"),
    approval: Optional[str] = typer.Option(None, "--approval", help="Approval backend: console, stream (NDJSON approval.request on stdout, approval.reply on stdin), plan, accept-edits, bypass, auto, agent, none, slack, telegram, discord, webhook, http, secure, presentation"),
    approve_all_tools: bool = typer.Option(False, "--approve-all-tools", help="Require approval for ALL tool calls, not just dangerous tools"),
    approval_timeout: Optional[str] = typer.Option(None, "--approval-timeout", help="Seconds to wait for approval. Use 'none' for indefinite wait"),
    no_rules: bool = typer.Option(False, "--no-rules", help="Disable auto-injection of project instruction files"),
    workspace_instructions: bool = typer.Option(False, "--workspace-instructions", help="Opt-in: add workspace facts (date, working directory, platform) to the system prompt. Env fallback: PRAISON_WORKSPACE_INSTRUCTIONS"),
    git_status: bool = typer.Option(False, "--git-status", help="Opt-in: include Git branch/dirty state in workspace instructions; implies --workspace-instructions. Env fallback: PRAISON_GIT_STATUS"),
    pure: bool = typer.Option(False, "--pure", "--no-plugins", help="Skip discovery/loading of external plugins for this run only (equivalent to PRAISONAI_NO_PLUGINS=1); persisted enable/disable state is unchanged"),
    instructions: Optional[List[str]] = typer.Option(None, "--instructions", help="Extra instruction/context source (file path, glob, or http(s):// URL) to load alongside AGENTS.md/CLAUDE.md. Repeatable; merges on top of config-declared 'instructions'."),
    # Permission flags for CI-safe declarative policies
    allow: Optional[List[str]] = typer.Option(None, "--allow", help="Permission pattern to allow (e.g., 'read:*', 'bash:git *'). Can be repeated."),
    deny: Optional[List[str]] = typer.Option(None, "--deny", help="Permission pattern to deny (e.g., 'bash:rm *'). Can be repeated."),
    permissions: Optional[str] = typer.Option(None, "--permissions", help="Permission file path (YAML or JSON) with allow/deny rules"),
    permission_default: Optional[str] = typer.Option(None, "--permission-default", help="Default action for unmatched patterns: allow, deny, ask (default: ask)"),
    plan: bool = typer.Option(False, "--plan", help="Read-only planning mode: the agent may explore/read/search but every mutating tool is denied (maps to --approval plan)"),
    # Session continuity options
    continue_session: bool = typer.Option(False, "--continue", "-c", help="Continue the most recent session for this project"),
    session: Optional[str] = typer.Option(None, "--session", "-s", help="Resume a specific session ID"),
    create_session: bool = typer.Option(False, "--create-session", help="Create the specified --session ID if it does not exist"),
    pick: bool = typer.Option(False, "--pick", "--interactive-session", help="Interactively pick a recent session to resume before running (TTY only; ignored with --session/--continue or --json)"),
    fork: bool = typer.Option(False, "--fork", help="Work on a copy of the session named by --session or found by --continue"),
    no_save: bool = typer.Option(False, "--no-save", help="Don't auto-save session after execution"),
    # Custom definitions
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Use a named custom agent"),
    subagents: Optional[str] = typer.Option(None, "--subagents", help="Comma-separated named agents (.praisonai/agents/*.md) the running agent may delegate to. Omit to expose agents marked 'mode: subagent'."),
    command: Optional[str] = typer.Option(None, "--command", help="Execute a named custom command"),
    # Reasoning effort
    thinking: Optional[str] = typer.Option(None, "--thinking", help="Reasoning effort (off, minimal, low, medium, high)"),
    # Checkpoint / rewind
    no_checkpoint: bool = typer.Option(False, "--no-checkpoint", help="Disable automatic file checkpoint before the run"),
    restore: Optional[str] = typer.Option(None, "--restore", help="Restore the workspace files only to a checkpoint id (or 'last') and exit"),
    revert: Optional[str] = typer.Option(None, "--revert", help="Revert files + conversation together to a prior turn ('last' or N), showing the diff first, and exit", flag_value="last", is_flag=False),
    # Durable run journal / crash-safe resume of an interrupted turn.
    durable: bool = typer.Option(False, "--durable", help="Journal each tool step so an interrupted run can be resumed with --resume"),
    resume: Optional[str] = typer.Option(None, "--resume", help="Resume an interrupted --durable run from this working directory ('last' or a run id) from its last completed step. Re-pass the same --tools/--mcp flags."),
    # Warm-runtime live session: tag this run so other terminals can `attach`.
    attach: Optional[str] = typer.Option(None, "--attach", help="Run on the warm runtime under this session id so other terminals can observe it via `praisonai attach <id>`"),
    # Per-run git-worktree isolation: run on a fresh branch/worktree.
    worktree: bool = typer.Option(False, "--worktree", help="Run on an isolated git worktree/branch (branch-per-task); no-op when not a git repo"),
    keep: bool = typer.Option(False, "--keep", help="With --worktree, keep the worktree/branch after the run for review instead of tearing it down"),
    append_system_prompt: Optional[str] = typer.Option(None, "--append-system-prompt", help="Append text (or @file) to the system prompt for this invocation only. Env fallback: PRAISONAI_APPEND_SYSTEM_PROMPT"),
    # Multimodal attachment for one-shot runs
    image: Optional[List[str]] = typer.Option(None, "--image", help="Attach an image (local path or http(s):// URL) to a one-shot run so the agent can see it. Repeatable."),
    # No short form: -f is --framework here.
    file: Optional[List[str]] = typer.Option(None, "--file", help="Attach a UTF-8 text file to the prompt; without a prompt the file is the prompt. Repeatable."),
    dry_run: bool = typer.Option(False, "--dry-run", "--explain", help="Preview configuration for a new direct prompt without calling the LLM"),
):
    """
    Run agents from a file or prompt.
    
    Examples:
        praisonai run agents.yaml
        praisonai run "What is the weather?"
        praisonai run "What is the weather?" --continue
        praisonai run "Add tests" --session abc123
        praisonai run agents.yaml --interactive
        praisonai run "What is 2+2?" --profile
        praisonai run "Describe this screenshot" --image bug.png
        praisonai run "Compare these" --image a.png --image b.png
        praisonai run "Summarise" --file notes.txt
        praisonai run --durable "Migrate the module"
        praisonai run --resume last
        praisonai run --explain --tools github "Fix the failing test"
    """
    output = get_output_controller()
    if dry_run:
        # Session lookups can migrate files. Exit before those, checkpoint
        # operations, journal locks, plugin discovery or prompt processing.
        if (
            not target or _is_yaml_file(target) or agent or command or interactive
            or profile or profile_deep or image or file or attach or worktree or keep
            or restore is not None or revert is not None or durable or resume is not None
            or continue_session or session is not None or create_session
            or pick or fork or framework
            or subagents or approve_all_tools or output_mode not in (None, "text", "json")
        ):
            raise typer.BadParameter("--dry-run supports a new direct prompt only")
        if plan and _plan_permission_conflicts(approval, allow, deny, permission_default):
            raise typer.BadParameter("--plan conflicts with explicit permission flags")
        from praisonai_code.cli.legacy.env_security import load_env_after_rules
        load_env_after_rules()  # the .env can name the model
        _print_effective_config(
            output, output_mode, target, model=model, tools=tools, toolset=toolset,
            approval="plan" if plan else approval, allow=allow, deny=deny,
            permissions=permissions, permission_default=permission_default, mcp=mcp,
        )
        return

    _ = get_current_context()  # Initialize context

    # `--approval stream` reserves stdin for approval replies.
    stream_approval = str(approval).strip().lower() == "stream"
    if output_mode == "jsonl":  # the old parser's name for the same format
        output_mode = "stream-json"
    if stream_approval:
        if output_mode not in (None, "stream-json") or output.mode not in (
            OutputMode.TEXT, OutputMode.STREAM_JSON
        ):
            typer.echo("Error: --approval stream requires stream-json output.", err=True)
            raise typer.Exit(1)
        output_mode = "stream-json"
    # A profiled prompt prints its answer as text. Keep that on stdout.
    profiled_prompt = (profile or profile_deep) and not (agent or command or _is_yaml_file(target))
    if not profiled_prompt and (output.mode == OutputMode.STREAM_JSON or (
        output_mode == "stream-json" and output.mode == OutputMode.TEXT
    )):
        # LiteLLM can print before the run starts, so the redirect starts here.
        # Named agents use the controller mode to frame events.
        ctx.with_resource(_events_only_on_stdout(output, use_stream_mode=bool(agent)))

    # Config and flag permission rules hold on every branch below.
    from praisonai_code.cli.features._approval_bridge import apply_user_permissions, check_user_permissions
    flag_rules = _parse_permissions(
        allow, deny, permissions, permission_default,
    )
    apply_user_permissions(flag_rules, ctx)
    check_user_permissions()
    # The key of a project's .env counts for the checks below.
    from praisonai_code.cli.legacy.env_security import load_env_after_rules
    load_env_after_rules()

    # Per-tool usage tally for `praisonai usage --by tool` (Issue #6158).
    try:
        from ..state.project_sessions import install_tool_stats_hook, reset_tool_stats

        reset_tool_stats()
        install_tool_stats_hook()
    except Exception:
        pass

    # --pure / --no-plugins: suppression is scoped by the @scopes_no_plugins
    # decorator, which sets PRAISONAI_NO_PLUGINS (read by the core PluginManager)
    # for the duration of this call and always restores the prior value on
    # return, so it never leaks into a later in-process run_main() call.
    # Persisted enable/disable state is untouched.

    # --allow-local-tools is a discoverable equivalent to the env-var opt-in.
    # It is a per-invocation grant: the actual gate is applied (and restored)
    # only around tool discovery below, so a later in-process run_main() call
    # without the flag never inherits the authorization to exec local Python.

    # --file belongs to a direct prompt. Refuse the rest, and a file that cannot
    # be used, before a rewind changes the workspace, stdin is read or a journal
    # is opened.
    if file:
        if (
            agent or command or resume is not None or restore is not None
            or revert is not None or _is_yaml_file(target)
        ):
            output.print_error(
                "--file is only supported for direct prompt runs (not with "
                "--agent, --command, --resume, --restore, --revert, or a YAML file)"
            )
            raise typer.Exit(1)
        # Without --file an unknown mode answers in the default form. The old
        # parser, which served prompts with a file before, refused it.
        modes = {*_IN_PROCESS_OUTPUT_MODES, *_TEXT_OUTPUT_MODES, "text"}
        if output_mode not in modes:
            raise typer.BadParameter(
                f"{output_mode!r} is not one of {', '.join(sorted(modes - {None}))}",
                param_hint="--output",
            )
        file_contents = _read_prompt_files(file, output)

    # Rewind: restore the workspace to a prior checkpoint and exit. Handled
    # before any execution (and before stdin ingestion) so `praisonai run
    # --restore last` is a pure undo that never drains a pipe it won't use.
    if restore:
        _restore_checkpoint(restore)
        return

    # Coherent rewind: roll files *and* conversation back to a prior turn and
    # exit. Distinct from the file-only ``--restore`` above — this reuses the
    # SessionCheckpointManager so chat history and workspace stay in lockstep.
    if revert is not None:
        _revert_checkpoint(revert, session=session)
        return

    # --durable / --resume reuse the core RunJournal + DurableRunContext. They are
    # wired only on the in-process direct-prompt path, so reject every other
    # surface instead of silently dropping the request.
    resume_run_id = None
    if durable or resume is not None:
        if resume is not None and (not resume or resume.startswith("-")):
            raise typer.BadParameter("Specify 'last' or a run ID.", param_hint="--resume")
        if (
            agent or command or profile or profile_deep or image
            or attach or worktree or _is_yaml_file(target)
        ):
            output.print_error(
                "--durable/--resume are only supported for direct prompt runs "
                "(not with --agent, --command, --profile, --image, --attach, --worktree or a YAML file)"
            )
            raise typer.Exit(1)
        if continue_session or session or pick or fork:
            output.print_error("--durable/--resume cannot be combined with session continuation.")
            raise typer.Exit(1)
        if resume is not None and target:
            output.print_error("--resume uses the recorded prompt. Remove the prompt argument.")
            raise typer.Exit(1)

        # Keep journal selection and execution under one project lock. A run
        # still marked running may belong to an active CLI or to a crashed one.
        from praisonaiagents.session.store import FileLock

        lock = FileLock(_durable_journal_path() + ".active", timeout=0)
        try:
            acquired = lock.acquire()
        except OSError as exc:
            output.print_error(f"Cannot open the durable run journal: {exc}")
            raise typer.Exit(1) from exc
        if not acquired:
            output.print_error("Another durable run is active or its journal is unavailable.")
            raise typer.Exit(1)
        ctx.call_on_close(lock.release)
        if resume is not None:
            resume_run_id, target = _resolve_resume_run(resume)
            durable = True

    # Resolve --append-system-prompt (literal text or @file) and export it so
    # every downstream agent-construction path appends it to the system prompt.
    from ..utils.append_prompt import apply_append_system_prompt
    resolved_append_prompt = apply_append_system_prompt(append_system_prompt)

    from praisonai_code.integration.workspace_facts import scope_workspace_prompt

    def workspace_prompt():
        return scope_workspace_prompt(ctx, resolved_append_prompt, workspace_instructions, git_status)

    # With isolation the effective directory is known only inside the worktree.
    if not worktree:
        merged_append_prompt = workspace_prompt()
        # The warm runtime cannot receive the block, so --attach would run
        # in-process and publish no events.
        if attach and merged_append_prompt != resolved_append_prompt:
            get_output_controller().print_error(
                "--attach cannot be combined with --workspace-instructions or --git-status "
                "(or PRAISON_WORKSPACE_INSTRUCTIONS / PRAISON_GIT_STATUS)"
            )
            raise typer.Exit(1)
        resolved_append_prompt = merged_append_prompt

    # Merge config-declared instruction sources (layered global→project) with
    # repeatable ``--instructions`` flags so both the prompt and profiled run
    # paths load the same extra guidance alongside AGENTS.md/CLAUDE.md.
    merged_instructions = _merge_instructions(instructions)

    # Ingest piped stdin so `run` composes in Unix pipelines and CI, e.g.
    #   cat error.log | praisonai run "Diagnose the root cause"
    # The prompt argument comes first, then the piped body. Non-blocking/EOF-safe
    # so an interactive TTY is never stalled; isatty()-based mode detection below
    # is preserved. Skipped for file/agent/command flows where merging a piped
    # body into a YAML path or named definition would be meaningless.
    if (
        not (agent or command) and not _is_yaml_file(target)
        and not stream_approval and resume_run_id is None
    ):
        from ..utils.stdin import resolve_cli_input
        target = resolve_cli_input(target)

    # Attached files go in front of the prompt, as in `chat`. The start event and
    # the worktree name keep the prompt itself: a whole file is no branch name.
    run_label = target
    attached_text = None
    if file:
        if not target and all(map(_is_yaml_file, file)):
            output.print_error(
                f"--file {file[0]}: a YAML file alone is no prompt. To run it: "
                f"praisonai run {file[0]}. To ask about it, add a prompt."
            )
            raise typer.Exit(1)
        from praisonai_code.cli.interactive.attachments import prepend_attachments
        attached_text = prepend_attachments(None, file, file_contents)
        run_label = target or file[0]
        target = prepend_attachments(target, file, file_contents)

    # Validate --thinking and resolve it to the core thinking_budget up front so
    # an unknown value fails closed before any execution (consistent with the
    # `code` command and MODE_RULES validation on custom agents).
    from praisonai_code.cli.features.thinking import thinking_to_budget
    try:
        thinking_budget = thinking_to_budget(thinking)
    except ValueError as exc:
        output.print_error(str(exc))
        raise typer.Exit(1)

    # --plan is a discoverable alias for the existing read-only planning mode
    # (--approval plan → PermissionMode.PLAN). It maps onto the same permission
    # plumbing rather than a bespoke deny-set, so the agent may explore/read but
    # every mutating tool is denied. Guard against contradictory permission
    # flags so an unenforceable combination fails closed rather than silently
    # dropping one intent.
    if plan:
        _conflicts = _plan_permission_conflicts(
            approval, allow, deny, permission_default
        )
        if _conflicts:
            output.print_error(
                "--plan cannot be combined with "
                + ", ".join(_conflicts)
                + " (it already selects the read-only planning mode)"
            )
            raise typer.Exit(1)
        if target and _is_yaml_file(target) and not (agent or command):
            raise typer.BadParameter(
                "--plan works with a prompt or --agent, not with a YAML file"
            )
        approval = "plan"

    if mcp_env and not mcp:
        raise typer.BadParameter("--mcp-env sets the environment of the --mcp server; give --mcp too")
    if mcp and (profile or profile_deep):
        raise typer.BadParameter("--mcp cannot be combined with --profile or --profile-deep")
    if mcp and (agent or (not command and (not target or _is_yaml_file(target)))):
        raise typer.BadParameter(
            "--mcp works with a direct prompt only. Declare the server in the file, "
            "or save it with 'praisonai mcp add'."
        )

    _require_wrapper_for_default_run(
        target, agent=agent, command=command, output_mode=output_mode, image=image
    )

    # Validate session options before any model/credential resolution so an
    # invalid combination fails closed and session-model restoration below sees
    # a well-formed request.
    # --pick resolves a session id via the shared interactive picker, then flows
    # into the normal resume path (as if --session <id> had been passed). It is
    # a no-op when a session is already specified via --session/--continue, and
    # degrades silently in --json/non-TTY so scripts and CI are unaffected.
    if pick and not session and not continue_session and not create_session:
        import sys as _sys

        # With stream-json, sys.stdout is stderr by now and says nothing about a pipe.
        if not output.is_json_mode and output_mode != "stream-json" and _sys.stdin.isatty() and _sys.stdout.isatty():
            from .session import _pick_session

            picked = _pick_session(output)
            if picked:
                session = picked
            else:
                # The user explicitly asked to pick a session but cancelled (or
                # none exist). Abort here rather than silently proceeding as a
                # fresh run — starting an unintended new session would defeat
                # the selection gate the user requested. _pick_session already
                # printed the reason ("No sessions found" / "Cancelled").
                raise typer.Exit(1)

    is_yaml_target = bool(target and _is_yaml_file(target))
    declared_session = None
    if is_yaml_target and not (agent or command):
        from ..state.yaml_run_session import apply_yaml_session_defaults

        explicit_session = session is not None or continue_session
        try:
            session, create_session = apply_yaml_session_defaults(
                target,
                cli_session=session,
                cli_create_session=create_session,
                cli_continue=continue_session,
                cli_fork=fork,
                cli_no_save=no_save,
                cli_framework=framework,
            )
            if not explicit_session:
                declared_session = session
        except ValueError as exc:
            if _yaml_json_stdout(output_mode, output):
                typer.echo(str(exc), err=True)
                _emit_json_outcome(True, "failed", None)
            else:
                output.print_error(str(exc))
            raise typer.Exit(1) from exc

    if create_session and (not session or fork or no_save):
        output.print_error("--create-session requires --session and cannot be used with --fork or --no-save")
        raise typer.Exit(1)

    if fork and not (session or continue_session):
        output.print_error("--fork requires --continue or --session to specify which session to fork from")
        raise typer.Exit(1)

    if continue_session and session:
        output.print_error("Cannot use both --continue and --session together")
        raise typer.Exit(1)

    if fork and continue_session:
        # The run paths fork a named session, so name the last one here. With
        # nothing to fork, this is a plain --continue.
        from ..state.project_sessions import find_last_session

        session = find_last_session()
        fork = session is not None
        continue_session = not fork

    def report_model_info(message):
        if is_yaml_target and _yaml_json_stdout(output_mode, output):
            typer.echo(message, err=True)
        else:
            output.print_info(message)

    # Resolve the effective model BEFORE the credential/local-endpoint gate so a
    # resumed session (or config) model is honoured rather than being shadowed
    # by the keyless local-first fallback (Issue #3685). Precedence:
    #   explicit --model  >  config model  >  recorded session model  >  default
    if model is None:
        try:
            config = resolve_config()
            if config.agent.model:
                model = config.agent.model
                if verbose:
                    report_model_info(f"Using model from config: {model}")
        except (ValueError, OSError) as e:
            # Continue if config resolution fails, but log in verbose mode
            if verbose:
                report_model_info(f"Skipping config-based model fallback: {e}")

    # Restore the resumed session's model when none was explicitly chosen
    # (Issue #3685). Without this, resume re-resolves the *current* default, so
    # a change to the user's default between runs silently switches the model
    # mid-conversation. An explicit --model (or config model above) still wins
    # and updates the session's recorded model for subsequent turns. Placing it
    # before the credential gate ensures a reachable local endpoint no longer
    # silently shadows the recorded model on resume.
    if model is None and (continue_session or session):
        try:
            from ..state.project_sessions import find_last_session, find_session_model

            resumed_id = session or find_last_session()
            if resumed_id:
                recorded = find_session_model(resumed_id)
                if recorded:
                    model = recorded
                    report_model_info(f"Restored session model: {model}")
        except Exception:
            # Model restore is best-effort; fall back to default resolution.
            pass

    # Restore the graded reasoning effort a resumed session was running when the
    # user did not pass an explicit --thinking (Issue #4452), mirroring the model
    # restore above (#3685). The recorded graded level is re-resolved to the core
    # thinking_budget so it flows through the same path already threaded below.
    if thinking is None and thinking_budget is None and (continue_session or session):
        try:
            from ..state.project_sessions import (
                find_last_session,
                find_session_reasoning_effort,
            )

            resumed_id = session or find_last_session()
            if resumed_id:
                recorded_effort = find_session_reasoning_effort(resumed_id)
                if recorded_effort:
                    restored = thinking_to_budget(recorded_effort)
                    if restored is not None:
                        thinking_budget = restored
                        report_model_info(
                            f"Restored session reasoning effort: {recorded_effort}"
                        )
        except Exception:
            # Effort restore is best-effort; fall back to the default.
            pass

    # Early credential check before any processing. Uses the shared first-run
    # gate (issue #4024) so `run`, `code`, `chat`, and the bare invocation route
    # a keyless newcomer to `setup` (or a detected keyless local endpoint)
    # identically instead of dead-ending on a raw provider error. Headless
    # (non-TTY / --output json) fails fast with the actionable hint; interactive
    # offers the wizard and re-checks.
    # YAML agents may select a different model (or an explicit per-agent
    # max_tokens), so leave their raw option untouched and let the YAML
    # generator resolve each agent against its own ceiling. Prompt/custom-agent
    # paths use the resolved top-level model here.
    # Loading a named custom definition performs a complete discovery pass
    # (including opt-in local tool modules). Keep the preview result so the
    # execution path does not discover and execute the same definitions twice.
    preloaded_agent_config = None
    custom_agent_model = None
    custom_agent_base_url = None
    max_tokens_explicit = max_tokens is not None
    if target or agent or command:  # Any execution surface may need model/budget resolution
        import sys
        from praisonai_code.llm.credentials import ensure_configured_or_onboard

        # A custom agent may declare its model in frontmatter. Resolve that
        # model before deriving the default output budget; otherwise an omitted
        # ``--model`` is budgeted at the generic 16k fallback and then attached
        # to the frontmatter model, which can have a different ceiling.
        if agent and model is None:
            try:
                from praisonai_code.cli.features.custom_definitions import (
                    load_agent_from_name,
                )

                _preview_config = load_agent_from_name(agent)
                preloaded_agent_config = _preview_config
                _preview_llm = (_preview_config or {}).get("llm")
                if isinstance(_preview_llm, dict):
                    custom_agent_model = _preview_llm.get("model")
                    # Gate an Ollama agent on the server it will really call.
                    _base = _preview_llm.get("base_url")
                    if isinstance(_base, str) and _base.strip():
                        custom_agent_base_url = _base.strip()
                else:
                    custom_agent_model = _preview_llm
                if isinstance(custom_agent_model, str):
                    custom_agent_model = custom_agent_model.strip() or None
            except Exception:
                # The normal custom-agent load below reports missing/invalid
                # definitions; preview is only for model-aware budgeting.
                pass

        _headless = (
            not sys.stdin.isatty() or output.is_json_mode
            or (is_yaml_target and _yaml_json_stdout(output_mode, output))
        )
        # A frontmatter model is used for credential checks and budget
        # resolution, but must not be passed as a synthetic ``--model``
        # override: doing so replaces a mapping-valued LLM spec and discards
        # endpoint, credentials, sampling, and retry options.
        credential_model = model or custom_agent_model
        resolved_model = ensure_configured_or_onboard(
            model=credential_model,
            interactive=not _headless,
            base_url=None if model else custom_agent_base_url,
        )
        if not (agent and model is None and custom_agent_model):
            model = resolved_model
        if model is None and not (agent or command or is_yaml_target):
            # The same function answers --dry-run. A name without a provider is
            # the SDK's own default: leave it to the agent, so its route stays.
            from ..configuration.model_resolver import explain_default_model

            default_model, _source = explain_default_model(use_recent=False)
            if "/" in default_model:
                model = default_model
        # A YAML file is a workflow target only when no named custom agent or
        # command is selected. In the latter cases the file is merely the
        # prompt/argument source and the named definition still needs its own
        # model-aware budget resolution.
        if not is_yaml_target or agent or command:
            budget_model = custom_agent_model or model
            max_tokens = _resolve_max_tokens(
                budget_model, max_tokens, output=output
            )

    # Worktree isolation runs the agent in a chdir'd worktree in-process; the
    # warm runtime is a separate process whose cwd we can't redirect, so reject
    # the combination up front rather than silently ignoring isolation.
    if worktree and attach:
        output.print_error("--worktree cannot be combined with --attach")
        raise typer.Exit(1)
    if keep and not worktree:
        output.print_error("--keep requires --worktree")
        raise typer.Exit(1)
    # Scope isolation to the primary `run "<task>"` / `run agents.yaml` surfaces.
    # Custom agent/command and profiling flows have their own execution paths;
    # keep the feature focused rather than threading a worktree through each.
    if worktree and (agent or command or profile or profile_deep):
        output.print_error(
            "--worktree is only supported for direct prompt and YAML file runs"
        )
        raise typer.Exit(1)

    # --attach tags a warm-runtime run so other terminals can observe it, but
    # only the direct-prompt path forwards to the warm runtime. Reject it up
    # front on profile/custom-agent/custom-command flows so users never
    # pass --attach and silently get a session that produces no events.
    if attach and (agent or command or profile or profile_deep):
        output.print_error("--attach is only supported for direct prompt runs")
        raise typer.Exit(1)

    # --image is a per-invocation multimodal attachment for direct prompt runs.
    # Only the direct-prompt (and interpolated --command) path threads it to the
    # vision-capable handle_direct_prompt/ImageHandler; the custom-agent, YAML
    # file, and profiling flows have separate execution paths that do not carry
    # it. Reject those combinations up front so an --image is never silently
    # dropped and the user gets a result without the attachment they asked for.
    if image and (agent or profile or profile_deep or _is_yaml_file(target or "")):
        output.print_error(
            "--image is only supported for direct prompt runs "
            "(not with --agent, --profile, or a YAML file)"
        )
        raise typer.Exit(1)

    # --output actions builds a bare Agent (which can't carry the attachment) and
    # the vision path can't honour the structured actions output contract, so the
    # two are mutually exclusive. Reject up front rather than returning a plain
    # vision response when the user asked for actions-form output.
    if image and output_mode == "actions":
        output.print_error("--image cannot be combined with --output actions")
        raise typer.Exit(1)

    # ImageHandler treats a comma as the multi-image separator, so a single
    # path/URL that itself contains a comma would be split into fragments and
    # fail validation (or attach the wrong files). Reject it with a clear error
    # instead of silently corrupting the attachment; users pass multiple images
    # with repeated --image flags.
    if image:
        for _img in image:
            if "," in _img:
                output.print_error(
                    f"Invalid --image value {_img!r}: paths/URLs must not contain a "
                    "comma. Pass multiple images with repeated --image flags."
                )
                raise typer.Exit(1)

    # Handle custom agent or command
    if agent:
        from praisonai_code.cli.features.custom_definitions import load_agent_from_name
        agent_config = (
            preloaded_agent_config
            if preloaded_agent_config is not None
            else load_agent_from_name(agent)
        )
        if not agent_config:
            output.print_error(f"Agent '{agent}' not found")
            raise typer.Exit(1)
        
        if output.mode == OutputMode.STREAM_JSON:
            _emit_run_start(output, run_label or agent, model or custom_agent_model, framework)

        # Run with custom agent. Invocation-level permission flags override
        # its definition.
        _run_custom_agent(
            agent_config,
            target or "",  # Use target as the prompt if provided
            model=model,
            verbose=verbose,
            stream=stream,
            trace=trace,
            memory=memory,
            tools=tools,
            toolset=toolset,
            max_tokens=max_tokens,
            max_tokens_explicit=max_tokens_explicit,
            output_mode=output_mode,
            approval=approval,
            approve_all_tools=approve_all_tools,
            approval_timeout=approval_timeout,
            invocation_permissions=flag_rules,
            config_permissions=_apply_config_defaults(None, None, flag_rules)[2],
            continue_session=continue_session,
            session=session,
            create_session=create_session,
            fork=fork,
            no_save=no_save,
            thinking_budget=thinking_budget,
            subagents=subagents,
            no_rules=no_rules,
            instructions=merged_instructions,
        )
        return
    
    if command:
        from praisonai_code.cli.features.custom_definitions import (
            ShellSubstitutionError,
            interpolate_command_template,
        )
        try:
            prompt = interpolate_command_template(command, target or "")
        except ShellSubstitutionError as exc:
            output.print_error(str(exc))
            raise typer.Exit(1)
        if not prompt:
            output.print_error(f"Command '{command}' not found")
            raise typer.Exit(1)
        
        # Run the interpolated command as a prompt
        mcp_command, mcp_env, permissions_config, mcp_servers = _apply_config_defaults(
            mcp, mcp_env, flag_rules
        )
        _run_prompt(
            prompt,
            model=model,
            verbose=verbose,
            stream=stream,
            trace=trace,
            memory=memory,
            tools=tools,
            toolset=toolset,
            max_tokens=max_tokens,
            max_tokens_explicit=max_tokens_explicit,
            output_mode=output_mode,
            approval=approval,
            approve_all_tools=approve_all_tools,
            approval_timeout=approval_timeout,
            no_rules=no_rules,
            permissions_config=permissions_config,
            mcp=mcp_command,
            mcp_env=mcp_env,
            mcp_servers=mcp_servers,
            continue_session=continue_session,
            session=session,
            create_session=create_session,
            fork=fork,
            no_save=no_save,
            thinking_budget=thinking_budget,
            allow_local_tools=allow_local_tools,
            instructions=merged_instructions,
            append_system_prompt=resolved_append_prompt,
            image=image,
        )
        return
    
    if not target:
        output.print_panel(
            "Run agents from a file or prompt.\n\n"
            "Usage:\n"
            "  praisonai run agents.yaml\n"
            "  praisonai run \"What is the weather?\"\n"
            "  praisonai run \"What is the weather?\" --continue\n"
            "  praisonai run \"Add tests\" --session abc123\n"
            "  praisonai run agents.yaml --interactive\n"
            "  praisonai run --agent researcher \"Find info on X\"\n"
            "  praisonai run --command summarize \"Long text here\"\n\n"
            "Options:\n"
            "  --model, -m       LLM model to use\n"
            f"  --framework, -f   {_FRAMEWORK_HELP}\n"
            "  --interactive, -i Interactive mode\n"
            "  --verbose, -v     Verbose output\n"
            "  --trace           Enable tracing\n"
            "  --memory          Enable memory\n"
            "  --continue, -c    Continue the most recent session\n"
            "  --session, -s     Resume a specific session ID\n"
            "  --create-session Create the specified session if absent\n"
            "  --fork            Fork the --continue or --session session\n"
            "  --no-save         Don't auto-save session\n"
            "  --agent, -a       Use a named custom agent\n"
            "  --command         Execute a named custom command\n"
            "  --file            Attach a text file to the prompt",
            title="Run Command"
        )
        return
    
    # `--output stream-json` names the NDJSON wire format, but ``emit_start``
    # only *frames* ``start``/``run.start`` on stdout when the controller is
    # already in STREAM_JSON mode (otherwise the events are merely recorded).
    # ``_run_prompt`` performs that mode switch, but only *after* this point —
    # so a direct-prompt run selected purely via the per-command selector would
    # emit its lead-in event to a TEXT controller and the NDJSON stream would
    # lose its documented first event and target metadata. Frame the start event
    # here by switching the mode across just the ``emit_start`` call, then
    # restore immediately so ``_run_prompt`` owns the mode for the run itself
    # (and its own restore). The guard mirrors ``_run_prompt``'s — only the
    # neutral TEXT controller is upgraded, so an explicit global
    # quiet/verbose/screen-reader/json keeps winning. A YAML target does the same
    # switch in ``_run_yaml_with_output``.
    _frame_start_as_ndjson = (
        output_mode == "stream-json"
        and not (agent or command)
        and output.mode == OutputMode.TEXT
    )
    if _frame_start_as_ndjson:
        output.mode = OutputMode.STREAM_JSON
    try:
        _emit_run_start(output, run_label, model, framework)
    finally:
        if _frame_start_as_ndjson:
            output.mode = OutputMode.TEXT
    
    # Check if target is a file or prompt (case-insensitive extension, shared
    # with the stdin-ingestion gate above so both decisions stay consistent).
    is_file = is_yaml_target
    rules_off = bool(is_file and (no_rules or _auto_rules_off_in_config()))
    # A session named by the file (not by --session/--continue) is reused by each
    # run, so the team restore must leave the tasks that are due again to run.
    reuse_declared = bool(declared_session) and not fork and not no_save

    # Only the direct-prompt path forwards to the warm runtime, so reject
    # --attach on file execution rather than letting it run with no observable
    # session (the attach client would wait forever for events).
    if attach and is_file:
        output.print_error("--attach is only supported for direct prompt runs")
        raise typer.Exit(1)

    # Auto-checkpoint before file-based runs so a bad turn can be rewound with
    # `praisonai run --restore last`. Scoped to YAML-file runs (which mutate
    # project files) and snapshotted against the file's own directory so the
    # checkpoint protects the right workspace. Plain-prompt runs don't touch
    # project files, so they skip checkpointing (avoiding spurious "no changes"
    # noise). Best-effort and gated by config (`checkpoints.auto`, default on)
    # and `--no-checkpoint`.
    if is_file:
        import os
        from ..state.identifiers import get_current_context as _get_ctx
        _run_id = getattr(_get_ctx(), "run_id", None)
        _auto_checkpoint(
            f"run:{_run_id}" if _run_id else "auto checkpoint before run",
            no_checkpoint=no_checkpoint,
            workspace_dir=os.path.dirname(os.path.abspath(target)) or None,
        )
    
    # Handle profiling
    if profile or profile_deep:
        if is_file:
            # Profiling for YAML file execution
            def run_profiled_yaml(file_path, **kwargs):
                _, _, file_permissions, _ = _apply_config_defaults(None, None, flag_rules)
                with _rules_off_for_the_run(rules_off):
                    return _run_from_file_profiled(file_path, permissions_config=file_permissions, **kwargs)

            _run_yaml_with_output(
                run_profiled_yaml,
                target,
                model=model,
                framework=framework,
                verbose=verbose,
                profile_deep=profile_deep,
                continue_session=continue_session,
                session=session,
                create_session=create_session,
                declared_session=reuse_declared,
                fork=fork,
                no_save=no_save,
                approval=approval,
                approve_all_tools=approve_all_tools,
                approval_timeout=approval_timeout,
                output_mode=output_mode,
                max_tokens=max_tokens,
            )
        else:
            # Profiling for direct prompt
            _run_prompt_profiled(
                target,
                model=model,
                verbose=verbose,
                profile_deep=profile_deep,
                continue_session=continue_session,
                session=session,
                create_session=create_session,
                fork=fork,
                no_save=no_save,
                no_rules=no_rules,
                instructions=merged_instructions,
                approval=approval,
                approve_all_tools=approve_all_tools,
                approval_timeout=approval_timeout,
                max_tokens=max_tokens,
                max_tokens_explicit=max_tokens_explicit,
            )
        return
    
    # Resolve a YAML file target to an absolute path *before* isolation chdirs
    # away. The config is loaded from the original checkout so an untracked or
    # git-ignored ``./agents.yaml`` (absent from the fresh worktree) still loads;
    # the agent then produces its output inside the isolated worktree.
    run_target = target
    if worktree and is_file:
        import os as _os_ff
        run_target = _os_ff.path.abspath(target)

    if is_file:
        def run_yaml(file_path, **kwargs):
            with _worktree_isolation(worktree, target, keep=keep):
                if worktree:
                    workspace_prompt()
                _, _, file_permissions, _ = _apply_config_defaults(None, None, flag_rules)
                with _rules_off_for_the_run(rules_off):
                    return _run_from_file(file_path, permissions_config=file_permissions, **kwargs)

        _run_yaml_with_output(
            run_yaml,
            run_target,
            model=model,
            framework=framework,
            interactive=interactive,
            verbose=verbose,
            stream=stream,
            trace=trace,
            memory=memory,
            tools=tools,
            max_tokens=max_tokens,
            output_mode=output_mode,
            continue_session=continue_session,
            session=session,
            create_session=create_session,
            declared_session=reuse_declared,
            fork=fork,
            no_save=no_save,
            approval=approval,
            approve_all_tools=approve_all_tools,
            approval_timeout=approval_timeout,
        )
        return

    with _worktree_isolation(worktree, run_label, keep=keep):
        if worktree:
            resolved_append_prompt = workspace_prompt()
        # Run as prompt
        mcp_command, mcp_env, permissions_config, mcp_servers = _apply_config_defaults(
            mcp, mcp_env, flag_rules
        )
        _run_prompt(
            target,
            model=model,
            verbose=verbose,
            stream=stream,
            trace=trace,
            memory=memory,
            tools=tools,
            toolset=toolset,
            max_tokens=max_tokens,
            max_tokens_explicit=max_tokens_explicit,
            output_mode=output_mode,
            approval=approval,
            approve_all_tools=approve_all_tools,
            approval_timeout=approval_timeout,
            no_rules=no_rules,
            permissions_config=permissions_config,
            mcp=mcp_command,
            mcp_env=mcp_env,
            mcp_servers=mcp_servers,
            continue_session=continue_session,
            session=session,
            create_session=create_session,
            fork=fork,
            no_save=no_save,
            attach_session=attach,
            thinking_budget=thinking_budget,
            allow_local_tools=allow_local_tools,
            isolated=worktree,
            instructions=merged_instructions,
            append_system_prompt=resolved_append_prompt,
            image=image,
            durable=durable,
            resume_run_id=resume_run_id,
            attached_text=attached_text,
        )


def _print_effective_config(output, output_mode: Optional[str], target, **options) -> None:
    """Print the ``--dry-run``/``--explain`` report (JSON or human-readable)."""
    from ..configuration.effective import resolve_effective_config

    try:
        report = resolve_effective_config(target, **options)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if output_mode == "json" or output.is_json_mode:
        import json

        typer.echo(json.dumps(report, indent=2, default=str))
        return

    target_info = report["target"]
    model_info = report["model"]
    perms = report["permissions"]
    sess = report["session"]
    output.print("[bold]Effective configuration (dry run, no LLM call):[/bold]")
    output.print(f"  target: {target_info['kind']}")
    output.print(f"  model: {model_info['value']}  [dim]({model_info['source']})[/dim]")
    tool_list = ", ".join(f"{t['name']} [{t['kind']}]" for t in report["tools"])
    output.print(f"  tools: {tool_list or '(none requested)'}")
    output.print(f"  permission mode: {perms['mode']}")
    for pattern, action in perms["rules"].items():
        output.print(f"    {pattern}: {action}")
    output.print(f"  mcp servers: {', '.join(report['mcp_servers']) or '(none)'}")
    output.print(f"  session: {sess['mode']}{' ' + sess['id'] if sess['id'] else ''}")
    output.print("  config sources (low → high precedence):")
    for source in report["config_sources"] or ["(defaults only)"]:
        output.print(f"    {source}")
    output.print("  paths:")
    for name, path in report["paths"].items():
        output.print(f"    {name}: {path}")


def _yaml_json_stdout(output_mode, output):
    return output_mode == "json" and output.mode not in (
        OutputMode.QUIET, OutputMode.STREAM_JSON,
    )


def _emit_run_start(output, target, model, framework):
    from ..output.event_bridge import SCHEMA_VERSION

    label = f"{target[:50]}..." if len(target) > 50 else target
    output.emit_start(
        message=f"Starting run: {label}",
        data={
            "schema_version": SCHEMA_VERSION,
            "target": target,
            "model": model,
            "framework": framework,
        },
    )


@contextmanager
def _events_only_on_stdout(output, *, use_stream_mode=False):
    """Keep stdout for NDJSON events; whatever else is printed goes to stderr."""
    import sys
    from contextlib import redirect_stdout

    previous_stream = getattr(output, "event_stream", None)
    previous_mode = output.mode
    if use_stream_mode:
        output.mode = OutputMode.STREAM_JSON
    # Entered twice for a YAML file: the second time sys.stdout is stderr already.
    output.event_stream = previous_stream or sys.stdout
    try:
        with redirect_stdout(sys.stderr):
            yield
    finally:
        output.event_stream = previous_stream
        if use_stream_mode:
            output.mode = previous_mode


def _run_yaml_with_output(runner, file_path: str, *, output_mode: Optional[str], **kwargs):
    """Reserve stdout for JSON while the legacy YAML runner prints to stderr."""
    import sys
    from contextlib import redirect_stdout

    output = get_output_controller()
    previous_mode = getattr(output, "mode", None)
    if previous_mode == OutputMode.STREAM_JSON or (
        output_mode == "stream-json" and previous_mode == OutputMode.TEXT
    ):
        output.mode = OutputMode.STREAM_JSON
        try:
            with _events_only_on_stdout(output):
                return runner(file_path, output_mode=output_mode, **kwargs)
        finally:
            output.mode = previous_mode

    if not _yaml_json_stdout(output_mode, output):
        return runner(file_path, output_mode=output_mode, **kwargs)

    try:
        with redirect_stdout(sys.stderr):
            result = runner(file_path, output_mode=output_mode, **kwargs)
    except (typer.Exit, SystemExit):
        _emit_json_outcome(True, "failed", None)
        raise
    except Exception as error:
        typer.echo(str(error), err=True)
        _emit_json_outcome(True, "failed", None)
        raise typer.Exit(1) from error
    _emit_json_outcome(True, "ok", result)


def _run_from_file(
    file_path: str,
    model: Optional[str] = None,
    framework: Optional[str] = None,
    interactive: bool = False,
    verbose: bool = False,
    stream: bool = True,
    trace: bool = False,
    memory: bool = False,
    tools: Optional[str] = None,
    max_tokens: Optional[int] = None,
    output_mode: Optional[str] = None,
    continue_session: bool = False,
    session: Optional[str] = None,
    fork: bool = False,
    no_save: bool = False,
    approval: Optional[str] = None,
    approve_all_tools: bool = False,
    approval_timeout: Optional[str] = None,
    permissions_config: Optional[dict] = None,
    *,
    create_session: bool = False,
    declared_session: bool = False,
):
    """Run agents from a YAML file."""
    output = get_output_controller()
    
    # Note: Credential check already done in run_main() entry point
    
    # Capture the re-entrancy sentinel's prior value *before* the guarded block
    # so the ``finally`` restore below can never hit an UnboundLocalError when an
    # early statement (e.g. the ``PraisonAI`` import) raises before assignment.
    import os as _os_guard
    _prev_in_run = _os_guard.environ.get(_IN_MODERN_RUN_ENV)

    try:
        # Use existing PraisonAI class
        from praisonai_code.cli.main import PraisonAI

        # Re-entrancy guard: the legacy ``PraisonAI.main()`` re-parses ``sys.argv``
        # and, when it sees ``run <file>.yaml``, dispatches back into *this* modern
        # Typer ``run`` app. Since we reach here from that same app, an unguarded
        # delegation loops forever ("maximum recursion depth exceeded"). Setting
        # this sentinel tells the legacy ``run`` branch we are already inside a
        # modern run so it executes the YAML directly instead of bouncing back.
        _os_guard.environ[_IN_MODERN_RUN_ENV] = "1"

        praison = PraisonAI(
            agent_file=file_path,
            framework=framework,
        )
        
        # Set model if provided
        if model:
            praison.config_list[0]['model'] = model
        
        # Handle session continuity for YAML files
        session_id = None
        auto_save_name = None
        
        if continue_session or session or fork:
            from ..state.project_sessions import find_last_session, session_exists_anywhere
            
            if continue_session:
                # Find last session for this project
                session_id = find_last_session()
                if session_id:
                    output.print_info(f"Continuing session: {session_id}")
                else:
                    output.print_warning("No previous sessions found. Starting new session.")
                    
            elif session:
                # Use specific session
                if session_exists_anywhere(session):
                    session_id = session
                    output.print_info(f"Resuming session: {session_id}")
                elif fork or not create_session:
                    output.print_error(f"Session not found: {session}")
                    raise typer.Exit(1)
                else:
                    session_id = session
                    output.print_info(f"Starting new session: {session_id}")

                # Handle forking
                if fork:
                    from praisonaiagents.session.hierarchy import HierarchicalSessionStore
                    from ..utils.project import get_project_sessions_dir
                    
                    # Create hierarchical store for forking
                    hierarchical_store = HierarchicalSessionStore(str(get_project_sessions_dir()))
                    forked_session_id = hierarchical_store.fork_session(session_id)
                    session_id = forked_session_id
                    output.print_info(f"Forked session {session} -> {forked_session_id}")
        
        # Enable auto-save if not disabled
        if not no_save:
            import uuid
            auto_save_name = session_id or "session-" + str(uuid.uuid4())[:8]

        # Derive an approval backend so YAML runs are permission-gated like the
        # single-agent `run` path. An explicit --approval wins; otherwise a
        # console backend is selected when --allow/--deny/--permissions rules are
        # present so deny/ask patterns are enforced instead of silently bypassed.
        effective_approval = approval
        if effective_approval is None and permissions_config:
            effective_approval = "console"

        # Create args-like object for session + permission configuration. The
        # legacy YAML path (PraisonAI.run -> _extract_cli_config) already reads
        # approval / approve_all_tools / approval_timeout and session ids from
        # ``args``, so threading them here gives YAML the same permission gating
        # and continuity as `run "<prompt>"` — no new engine wiring needed.
        if (
            session_id
            or auto_save_name
            or effective_approval
            or approve_all_tools
            or output_mode
            or max_tokens is not None
        ):
            class Args:
                pass
            
            args = Args()
            args.auto_save = auto_save_name
            args.resume_session = session_id
            args.declared_session = declared_session
            args.cli_project_sessions = bool(session_id or auto_save_name)
            args.output = output_mode
            args.max_tokens = max_tokens
            args._max_tokens_explicit = max_tokens is not None
            if effective_approval:
                args.approval = effective_approval
                args.approval_implied = approval is None
            if permissions_config:
                args.permissions_config = permissions_config
            if approve_all_tools:
                args.approve_all_tools = approve_all_tools
            if approval_timeout is not None:
                args.approval_timeout = approval_timeout

            praison.args = args
        
        # Run
        with _legacy_argv():
            result = praison.run()
        
        if no_save:
            _record_session_usage(
                session_id or auto_save_name,
                model,
                output,
                agent_saves_totals=False,
                persist=False,
            )
        else:
            _record_session_usage(
                session_id or auto_save_name, model, output, agent_saves_totals=False
            )
        if not _run_succeeded(result):
            _report_run_failure(output)
        output.emit_result(
            message="Run completed",
            data={"result": str(result) if result else None}
        )
        
        if result:
            if not output.is_json_mode:
                output.print_success("Run completed")
        return result
    
    except typer.Exit:
        # A deliberate non-zero exit (e.g. a classified run failure) must
        # propagate unchanged; the broad handler below is only for unexpected
        # errors and would otherwise re-report the same failure.
        raise
    except Exception as e:
        output.emit_error(message=str(e))
        output.print_error(str(e))
        raise typer.Exit(1)
    finally:
        # Restore the re-entrancy sentinel so suppression never leaks into a
        # later in-process invocation (embedded/notebook/test reuse).
        import os as _os_guard
        if _prev_in_run is None:
            _os_guard.environ.pop(_IN_MODERN_RUN_ENV, None)
        else:
            _os_guard.environ[_IN_MODERN_RUN_ENV] = _prev_in_run


def _run_prompt(
    prompt: str,
    model: Optional[str] = None,
    verbose: bool = False,
    stream: bool = True,
    trace: bool = False,
    memory: bool = False,
    tools: Optional[str] = None,
    toolset: Optional[str] = None,
    max_tokens: int = 16000,
    output_mode: Optional[str] = None,
    approval: Optional[str] = None,
    approve_all_tools: bool = False,
    approval_timeout: Optional[str] = None,
    no_rules: bool = False,
    permissions_config: Optional[dict] = None,
    mcp: Optional[str] = None,
    mcp_env: Optional[str] = None,
    mcp_servers: Optional[List[dict]] = None,
    continue_session: bool = False,
    session: Optional[str] = None,
    fork: bool = False,
    no_save: bool = False,
    attach_session: Optional[str] = None,
    thinking_budget: Optional[int] = None,
    allow_local_tools: bool = False,
    isolated: bool = False,
    instructions: Optional[List[str]] = None,
    append_system_prompt: Optional[str] = None,
    image: Optional[List[str]] = None,
    durable: bool = False,
    resume_run_id: Optional[str] = None,
    *,
    create_session: bool = False,
    attached_text: Optional[str] = None,
    max_tokens_explicit: Optional[bool] = None,
):
    """Run a direct prompt. ``attached_text`` is the part of it that came from ``--file``."""
    output = get_output_controller()

    # `--output stream-json` names the NDJSON wire format, so make the neutral
    # controller mode match: the event bridge only writes stdout in STREAM_JSON
    # mode, and without this the mode is reachable solely through the global
    # `--output-format stream-json`, leaving a user who typed the per-command
    # selector with a plain-text answer. Only the neutral TEXT mode is replaced
    # — app.py already resolves quiet/verbose/screen-reader above output_format,
    # so an explicit global preference keeps winning here too. The prior mode is
    # restored below, because the controller is process-wide and an embedded
    # caller making a second run must not inherit NDJSON framing.
    _prev_mode = None
    if output_mode == "stream-json" and output.mode == OutputMode.TEXT:
        _prev_mode = output.mode
        output.mode = OutputMode.STREAM_JSON

    # `--output json` is a scripting surface, so the machine-readable envelope is
    # decided before anything else runs: the session footer and the terminal
    # hosts further down both print human notices to stdout, and a notice in
    # front of the envelope makes stdout invalid as a single JSON document.
    # The condition is the same one the envelope uses, expressed without the
    # event bridge so it is available at the top of the function — an attached
    # bridge means the controller is in STREAM_JSON mode, where it frames its own
    # result event instead. `actions` is excluded because its core status module
    # renders the answer itself, and QUIET is excluded because it is an explicit
    # request for no stdout at all: the per-command selector replaces human TEXT
    # output with machine output, it does not override "be silent". A plain run
    # under `--output-format json` is likewise left alone — the controller's
    # JSON-mode finalisation is a pre-existing gap shared by every command, not
    # something a routing fix should redefine.
    _json_stdout = (
        output_mode in _STRUCTURED_AGENT_PRESETS
        and output_mode != "actions"
        and (
            output_mode == "json"
            or getattr(output, "mode", None) == OutputMode.JSON
        )
        and getattr(output, "mode", None) not in (
            OutputMode.STREAM_JSON,
            OutputMode.QUIET,
        )
    )

    # Note: Credential check already done in run_main() entry point

    # Scope the --allow-local-tools grant to this run so the opt-in never leaks
    # into a later in-process invocation (embedded/notebook/test reuse). The
    # loader reads PRAISONAI_ALLOW_LOCAL_TOOLS at tool-exec time, so set it for
    # the duration of the run and always restore the prior value below.
    import os as _os
    _prev_allow_local_tools = _os.environ.get(_ALLOW_LOCAL_TOOLS_ENV)
    if allow_local_tools:
        _os.environ[_ALLOW_LOCAL_TOOLS_ENV] = "true"

    _manifest_session = None

    try:
        # Plain prompts may finish without consulting the legacy model config.
        from praisonai_code.cli.main import PraisonAI

        praison = PraisonAI(_lazy_config_list=True)
        
        if model:
            praison.config_list[0]['model'] = model
        
        # Handle session continuity
        session_id = None
        auto_save_name = None
        
        if continue_session or session or fork:
            from ..state.project_sessions import find_last_session, session_exists_anywhere
            
            if continue_session:
                # Find last session for this project
                session_id = find_last_session()
                if not _json_stdout:
                    if session_id:
                        output.print_info(f"Continuing session: {session_id}")
                    else:
                        output.print_warning("No previous sessions found. Starting new session.")
                    
            elif session:
                # Use specific session
                if session_exists_anywhere(session):
                    session_id = session
                    if not _json_stdout:
                        output.print_info(f"Resuming session: {session_id}")
                elif fork or not create_session:
                    output.print_error(f"Session not found: {session}")
                    raise typer.Exit(1)
                else:
                    session_id = session
                    if not _json_stdout:
                        output.print_info(f"Starting new session: {session_id}")
                
                # Handle forking
                if fork:
                    from praisonaiagents.session.hierarchy import HierarchicalSessionStore
                    from ..utils.project import get_project_sessions_dir
                    
                    # Create hierarchical store for forking
                    hierarchical_store = HierarchicalSessionStore(str(get_project_sessions_dir()))
                    forked_session_id = hierarchical_store.fork_session(session_id)
                    session_id = forked_session_id
                    if not _json_stdout:
                        output.print_info(f"Forked session {session} -> {forked_session_id}")

        # Enable auto-save if not disabled (for all runs, not just session continuity)
        if not no_save:
            import uuid
            auto_save_name = session_id or "session-" + str(uuid.uuid4())[:8]

        # Write-ahead "run in flight" marker on the session manifest, released
        # in ``finally`` below; a run that dies before then is reported as
        # interrupted on the next --continue/--session (Issue #6248).
        _manifest_session = _begin_manifest_run(
            session_id or auto_save_name, prompt, output, quiet=_json_stdout
        )

        # Detect-and-attach: if a warm runtime is running, forward the plain
        # prompt to it (skipping per-invocation cold-start) and fall back to
        # in-process execution otherwise. Text modes and the `--output json`
        # envelope attach; streaming structured modes and
        # per-invocation tool/approval/memory overrides stay in-process so their
        # behaviour is preserved exactly.
        # Session continuity now attaches to a warm, per-session agent in the
        # runtime: a `--continue`/`--session` run rehydrates history once into a
        # warm agent held per session id and reuses it across turns, so the
        # iterative coding loop no longer pays cold-start every turn. The runtime
        # persists per-turn deltas through the same project session store, so a
        # crash/eviction resumes deterministically.
        # A fresh fork (`--fork`) is created in-process because the fork id is
        # minted here; subsequent turns against that id then attach warm.
        # An explicit --thinking budget is a per-invocation override (like tools/
        # approval/memory), so it stays in-process: the warm runtime reuses a
        # cached agent and does not carry a per-call thinking budget, so attaching
        # would silently drop the requested setting.
        # Isolated (--worktree) runs must stay in-process: the warm runtime is a
        # separate process whose cwd we can't redirect into the worktree, so
        # attaching would run the task outside the isolated branch.
        # A per-invocation --append-system-prompt must also stay in-process: the
        # warm runtime is a separate process that never received the CLI's
        # PRAISONAI_APPEND_SYSTEM_PROMPT export, and it reuses a cached agent
        # whose system prompt is already assembled — so attaching would silently
        # drop the requested suffix. The in-process path applies it correctly.
        # The warm runtime saves each turn of a session, so --no-save with a
        # session runs here.
        stateful_attach = bool(session_id) and not fork and not no_save
        has_explicit_max_tokens = (
            max_tokens not in (None, DEFAULT_MAX_TOKENS)
            if max_tokens_explicit is None
            else max_tokens_explicit
        )
        runtime_eligible = (
            ((no_save and not session_id) or stateful_attach)
            and thinking_budget is None
            # The warm runtime API has no per-request output-budget field, so an
            # explicit --max-tokens override stays in-process. A model's own
            # resolved default ceiling is not an override and remains eligible.
            and not has_explicit_max_tokens
            and not isolated
            and not append_system_prompt
            and not _rules_disabled(no_rules)
            and not image
            # The run journal is opened by the in-process Agent; the warm
            # runtime would silently run the turn without it.
            and not durable
            and not any([
                mcp, mcp_servers, tools, toolset, approval, approve_all_tools,
                memory, permissions_config, fork, instructions, allow_local_tools,
            ])
        )
        # Keep the two identities separate:
        #  - session_id is the persistence/conversation identity that drives the
        #    warm stateful path (history rehydrate + per-turn persist). A
        #    --no-save run has session_id=None, so it stays on the isolated,
        #    non-persisted anonymous path.
        #  - --attach <id> is only an event-stream label so other terminals
        #    (`praisonai attach <id>`) observe live events; it must NEVER select
        #    or persist a conversation. Passed as event_id, falling back to the
        #    session id so a plain --session run is still observable under its id.
        runtime_event_id = attach_session or session_id
        if runtime_eligible and _try_attach_runtime(
            prompt,
            model=model,
            output_mode=output_mode,
            session_id=session_id,
            event_id=runtime_event_id,
            # `--output json` attaches too: the runtime reports the stop reason,
            # so the `{result, status}` envelope and exit code are unchanged.
            json_stdout=_json_stdout,
        ):
            return
        if runtime_eligible:
            # Opt-in (PRAISONAI_DAEMON_AUTOSTART): leave a warm runtime ready
            # for the next eligible run; this run continues in-process.
            _maybe_autostart_runtime(output_mode, json_stdout=_json_stdout)

        # An --image attachment is handled by the vision path in
        # handle_direct_prompt (ImageHandler); the in-process path builds a
        # bare Agent and would silently drop it, so fall through when set.
        # Every structured mode (actions/json/stream/stream-json) and, on a
        # standalone install, the human-readable text modes
        # (`_text_run_renders_in_process`, issue #5644) run in-process: a
        # standalone install gets a working run instead of the wrapper install
        # gate, and a wrapper-installed environment keeps its delegation.
        #
        # `--verbose` is a separate flag from `--output`, and the wrapper text
        # path folds it into the Agent preset when no explicit mode was
        # selected (praisonai.cli.legacy.direct_prompt). Mirror that here or the
        # same command renders differently depending on whether the wrapper
        # happens to be installed.
        agent_text_mode = (
            "verbose" if verbose and output_mode is None else output_mode
        )
        if (
            output_mode in _IN_PROCESS_OUTPUT_MODES
            or durable
            or _text_run_renders_in_process(output_mode, image=image)
        ) and not image:
            from praisonaiagents import Agent
            from ..state.project_sessions import apply_cli_session_continuity

            agent_config = {
                "name": "RunAgent",
                "role": "Assistant",
                "goal": "Complete the task",
                # Structured actions events; text modes map to their
                # human-readable preset.
                "output": (
                    _structured_agent_preset(output_mode)
                    if output_mode in _STRUCTURED_AGENT_PRESETS
                    else _agent_text_preset(agent_text_mode)
                ),
            }
            if model:
                agent_config["llm"] = model
            # Wire the shared agent surface (llm/tools/--toolset/MCP, session
            # memory, approval, --instructions) via _wire_run_agent_config.
            # This single branch serves both the structured --output modes and
            # the standalone text run (wrapper absent), so a standalone
            # praisonai-code install reaches the same parity instead of
            # silently dropping these inputs.
            _wire_run_agent_config(
                agent_config,
                model=model,
                max_tokens=max_tokens,
                max_tokens_explicit=has_explicit_max_tokens,
                tools=tools,
                toolset=toolset,
                mcp=mcp,
                mcp_env=mcp_env,
                mcp_servers=mcp_servers,
                memory=memory,
                approval=approval,
                approve_all_tools=approve_all_tools,
                approval_timeout=approval_timeout,
                permissions_config=permissions_config,
                # An agent with a session in its memory config saves to it.
                session_id=None if no_save else session_id,
                auto_save_name=auto_save_name,
                no_rules=no_rules,
                instructions=instructions,
                verbose=verbose,
            )
            if durable:
                from praisonaiagents.config.feature_configs import ExecutionConfig

                agent_config["execution"] = ExecutionConfig(
                    durable=True,
                    journal_path=_durable_journal_path(),
                    resume_run_id=resume_run_id,
                )
            agent = Agent(**agent_config)
            # Reasoning effort applied via the property setter (not a
            # constructor kwarg) so defaults are unchanged when omitted.
            if thinking_budget is not None:
                agent.thinking_budget = thinking_budget
            if session_id or auto_save_name:
                apply_cli_session_continuity(
                    agent, session_id or auto_save_name,
                    auto_save=auto_save_name, persist=not no_save,
                )

            # Bridge per-step agent events into the structured output stream
            # so `--output stream-json` surfaces tool/text events, not just
            # start/result. No-op in non-JSON modes.
            from ..output.event_bridge import attach_bridge, detach_bridge
            bridge = attach_bridge(agent, output)
            if bridge is not None:
                bridge.emit_agent_message(agent_config.get("name"))
            try:
                with _suppress_agent_display_errors_cm(_json_stdout):
                    result = _start_agent(agent, prompt)
            finally:
                detach_bridge(agent, bridge)

            succeeded = _run_succeeded(result)
            # A provider content-filter/refusal/length cutoff is a distinct
            # terminal reason recorded by the core; surface it (even for an empty
            # result) so a blocked run isn't collapsed into a generic ``failed``.
            block_reason = _run_block_reason(agent)
            # A non-empty finalisation summary from a step-limit-truncated run
            # is not a genuine completion: classify it *before* emitting the
            # terminal stream event so a `--output stream-json` consumer never
            # receives a contradictory ``run.result {ok: true}`` ahead of the
            # ``status: "truncated"`` outcome (exit 2) reported below.
            truncated = succeeded and _run_was_truncated(agent)
            if bridge is not None:
                bridge.emit_run_result(
                    result, ok=succeeded and not truncated and not block_reason
                )
            _record_session_usage(
                session_id or auto_save_name,
                model,
                output,
                suppress_info=_json_stdout,
                agent_saves_totals=not no_save,
                persist=not no_save,
            )

            # `--output json` is a scripting surface, so *every* terminal outcome
            # gets one single-line `{result, status}` envelope on stdout, not
            # just a clean completion: the reporters below exit before the
            # success-only path, so a failure would otherwise carry no
            # machine-readable status at all. The exception handler below shares
            # the same definition so an unexpected raise is covered too.
            def _emit(status: str, value: Any) -> None:
                _emit_json_outcome(_json_stdout, status, value)

            # `--output stream` renders only on the clean-completion path below,
            # which the exit-2 reporters jump over. Print the partial answer here
            # so a blocked/truncated stream run still surfaces its wrap-up text
            # (the json envelope is covered by ``_emit``; stream-json keeps its
            # NDJSON framing, so neither prints raw text).
            def _emit_partial(value: Any) -> None:
                if (
                    output_mode == "stream"
                    and value
                    and not output.is_json_mode
                    and not output.is_quiet
                ):
                    print(value)

            # A provider block/refusal/truncation wins over a generic empty-result
            # failure so the specific, actionable reason is not masked.
            # The reporters below raise typer.Exit, so surface the mode-specific
            # stdout payload *first* — otherwise a `--output json | script`
            # consumer gets empty stdout and a `--output stream` user loses the
            # partial answer on an exit-2 run (blocked/truncated). Skipped for a
            # hard failure (no usable result to print; keep stdout clean).
            if block_reason:
                _emit(block_reason, result)
                _emit_partial(result)
                _report_run_blocked(
                    output, result, block_reason, suppress_human=_json_stdout
                )
            if not succeeded:
                _emit("failed", result)
                _report_run_failure(output, suppress_human=_json_stdout)
            # Report the truncated run distinctly (exit 2 + status "truncated")
            # so CI/users don't mistake wrapped-up partial work for a completed
            # task.
            if truncated:
                _emit("truncated", result)
                _emit_partial(result)
                _report_run_truncated(
                    output, result, suppress_human=_json_stdout
                )
            output.emit_result(
                message="Prompt completed",
                data={"result": str(result) if result else None}
            )

            # Silent-style modes don't render the final answer themselves, so
            # print it here (the wrapper text path does the same). Actions mode
            # already shows its output, and so does the event bridge when it is
            # active, so skip the bare print there and let the framing stand.
            if _json_stdout:
                _emit("ok", result)
            elif _prints_final_text(agent_text_mode) and result and not output.is_json_mode:
                print(result)
            return
        
        # Use handle_direct_prompt for other modes

        # Create args-like object for handle_direct_prompt
        class Args:
            pass
        
        args = Args()
        args.llm = model
        # Without this the wrapper falls back to its step-by-step editor display.
        answer_only = output_mode in ("plain", "silent")
        args.output_format = "silent" if answer_only else None
        args.verbose = verbose and not answer_only
        args.memory = memory
        args.tools = tools
        args.toolset = toolset
        args.max_tokens = max_tokens
        args._max_tokens_explicit = has_explicit_max_tokens
        args.web_search = False
        args.web_fetch = False
        args.prompt_caching = False
        args.planning = False
        args.planning_tools = None
        args.planning_reasoning = False
        args.auto_approve_plan = False
        args.final_agent = None
        args.user_id = None
        # Enable session features based on flags
        args.auto_save = auto_save_name
        args.history = None
        args.resume_session = session_id
        args.cli_project_sessions = bool(session_id or auto_save_name)
        args.no_rules = _rules_disabled(no_rules)
        args.include_rules = None  # follow ``[rules]`` in the config file
        args.workflow = None
        args.workflow_var = None
        args.claude_memory = False
        args.guardrail = None
        args.metrics = False
        args.image = ",".join(image) if image else None
        args.attached_text = attached_text
        args.image_generate = False
        args.telemetry = False
        args.mcp = mcp
        args.mcp_env = mcp_env
        args.mcp_servers = mcp_servers or None
        args.fast_context = None
        args.handoff = None
        args.auto_memory = False
        args.todo = False
        args.router = False
        args.router_provider = None
        args.query_rewrite = False
        args.rewrite_tools = None
        args.expand_prompt = False
        args.expand_tools = None
        args.no_tools = False
        args.approval = approval
        args.thinking_budget = thinking_budget
        # Carry the remaining standalone-render inputs so the in-process renderer
        # reaches parity with the wrapper/actions paths (explicit --instructions
        # and the full approval surface would otherwise be dropped).
        args.instructions = instructions
        args.approve_all_tools = approve_all_tools
        args.approval_timeout = approval_timeout
        args.permissions_config = permissions_config

        praison.args = args

        # This fallback is only reached when the wrapper is installed (a
        # standalone text run is served in-process by the branch above, and a
        # standalone ``--image`` run is gated earlier by
        # ``_require_wrapper_for_default_run``), so delegate to the wrapper's
        # richer ``handle_direct_prompt`` (full feature surface incl. vision) —
        # existing users see no change.
        result = praison.handle_direct_prompt(prompt)

        _record_session_usage(
            session_id or auto_save_name,
            model,
            output,
            suppress_info=_json_stdout or getattr(output, "is_quiet", False),
            agent_saves_totals=not no_save,
            persist=not no_save,
        )
        succeeded = _run_succeeded(result)
        if not succeeded:
            # ``handle_direct_prompt`` already prints a JSON envelope on failure
            # when ``display_mode == 'json'``; don't add a second human/Rich layer.
            try:
                _wrapper_display = praison._resolve_display_mode()
            except Exception:
                _wrapper_display = None
            if _wrapper_display == "json":
                raise typer.Exit(1)
            _suppress_failure_human = _json_stdout or getattr(
                output, "is_quiet", False
            ) or _wrapper_display in ("quiet", "silent", "jsonl")
            _report_run_failure(output, suppress_human=_suppress_failure_human)
        output.emit_result(
            message="Prompt completed",
            data={"result": str(result) if result else None}
        )

        # ``handle_direct_prompt`` owns stdout for normal agent display modes. It
        # prints nothing for ``--output plain``/``silent``, and vision returns early
        # without printing, so print the answer here for those.
        if succeeded and (answer_only or image):
            try:
                _wrapper_display = praison._resolve_display_mode()
            except Exception:
                _wrapper_display = None
            if (
                (answer_only or _wrapper_display not in ("silent", "json", "jsonl"))
                and not _json_stdout
                and not getattr(output, "is_json_mode", False)
            ):
                _answer = _wrapper_result_text(result)
                if _answer:
                    print(_answer)

        # Text paths: ``handle_direct_prompt`` already printed (no duplicate echo).
    
    except typer.Exit:
        raise
    except Exception as e:
        from ..output.event_bridge import StreamEventBridge
        StreamEventBridge(output).emit_run_error(str(e))
        output.emit_error(message=str(e))
        # An unexpected raise is a terminal outcome too, so it gets the same
        # envelope: the script reading stdout must not lose `status` because the
        # failure happened during setup or inside the agent rather than being
        # reported by the run itself.
        _emit_json_outcome(_json_stdout, "failed", None)
        if _json_stdout:
            # Same reason as _report_run_failure: a Rich error panel would land
            # on stdout next to the envelope.
            typer.echo(str(e), err=True)
        else:
            output.print_error(str(e))
        raise typer.Exit(1)
    finally:
        _end_manifest_run(_manifest_session)
        # Restore the prior opt-in state so the grant is strictly per-invocation.
        if _prev_allow_local_tools is None:
            _os.environ.pop(_ALLOW_LOCAL_TOOLS_ENV, None)
        else:
            _os.environ[_ALLOW_LOCAL_TOOLS_ENV] = _prev_allow_local_tools
        # Restore the run-scoped output mode for the same reason: the controller
        # is process-wide, so the NDJSON framing must not outlive this run.
        if _prev_mode is not None:
            output.mode = _prev_mode


def _begin_manifest_run(session_key, prompt, output, *, quiet: bool = False):
    """Commit the session manifest's in-flight marker for this run.

    If the previous run on this session never released its marker it was
    interrupted; say so, so the user can re-issue it. Returns the session key
    a ``(manifest, session_key, run_id)`` handle to release later, or ``None``
    when there is no session or the manifest is unavailable (manifest problems
    never block a run).
    """
    if not session_key:
        return None
    try:
        import uuid
        from praisonaiagents.session.manifest import FileSessionManifest
        from ..utils.project import get_project_sessions_dir

        # Scope manifests like the project session store, so equal session
        # names in different projects never share a run marker.
        manifest = FileSessionManifest(str(get_project_sessions_dir() / "manifests"))
        stale = manifest.interrupted(session_key)
        if stale is not None and not quiet:
            # The prompt itself is not stored (only a digest), so it is not echoed.
            output.print_warning(
                f"The previous run in this session was interrupted "
                f"(attempt {stale.attempt}); re-issue it to retry."
            )
        run_id = uuid.uuid4().hex[:12]
        manifest.begin_run(session_key, run_id, run_input=prompt)
        return manifest, session_key, run_id
    except Exception:
        return None


def _end_manifest_run(handle) -> None:
    """Release this run's own in-flight marker unless it was interrupted (Ctrl+C)."""
    if not handle:
        return
    import sys

    exc = sys.exc_info()[1]
    if isinstance(exc, KeyboardInterrupt):
        return
    manifest, session_key, run_id = handle
    try:
        manifest.end_run(
            session_key, "completed" if exc is None else "ended", run_id=run_id
        )
    except Exception:
        pass


def _record_session_usage(
    session_id,
    model,
    output,
    *,
    suppress_info: bool = False,
    agent_saves_totals: bool = True,
    persist: bool = True,
) -> None:
    """Accumulate this run's token/cost usage into the active session and show
    a compact running total footer (Issue #2421).

    Best-effort: never let usage accounting break a completed run. Stays quiet
    in JSON mode so machine-readable output is unaffected. ``suppress_info``
    extends that to ``run --output json``, where the per-command selector is the
    scripting contract but the controller is a human-facing one, so its
    ``is_json_mode`` alone would not catch the footer. ``agent_saves_totals``
    and ``persist`` are described on ``accumulate_session_usage``; when
    ``persist`` is False (``--no-save``), the on-disk session store is left
    untouched and auto-titling is skipped while the in-memory usage footer can
    still be displayed.
    """
    if not session_id:
        return
    try:
        from ..state.project_sessions import (
            accumulate_session_usage,
            format_usage_footer,
            maybe_auto_title_session,
        )

        usage = accumulate_session_usage(
            session_id,
            model=model,
            agent_saves_totals=agent_saves_totals and persist,
            persist=persist,
        )
    except Exception:
        return

    # Auto-title the session from its first exchange when unnamed so
    # `session list`/resume show meaningful names (Issue #5141). Best-effort.
    if persist:
        try:
            maybe_auto_title_session(session_id, background=True)
        except Exception:
            pass

    if not usage or not usage.get("total_tokens"):
        return
    if suppress_info or (output is not None and getattr(output, "is_json_mode", False)):
        return
    try:
        footer = format_usage_footer(usage)
        if output is not None:
            output.print_info(footer)
        else:
            typer.echo(footer)
    except Exception:
        pass


def _run_from_file_profiled(
    file_path: str,
    model: Optional[str] = None,
    framework: Optional[str] = None,
    verbose: bool = False,
    profile_deep: bool = False,
    continue_session: bool = False,
    session: Optional[str] = None,
    fork: bool = False,
    no_save: bool = False,
    approval: Optional[str] = None,
    approve_all_tools: bool = False,
    approval_timeout: Optional[str] = None,
    output_mode: Optional[str] = None,
    max_tokens: Optional[int] = None,
    permissions_config: Optional[dict] = None,
    *,
    create_session: bool = False,
    declared_session: bool = False,
):
    """Run agents from a YAML file with profiling enabled."""
    from praisonai_code.cli.features.cli_profiler import (
        CLIProfileConfig,
        CLIProfiler,
    )
    
    config = CLIProfileConfig(enabled=True, deep=profile_deep)
    profiler = CLIProfiler(config)
    
    if profile_deep:
        typer.echo("⚠️  Deep profiling enabled - this adds significant overhead", err=True)
    
    profiler.start()
    
    # Import phase
    profiler.mark_import_start()
    try:
        from praisonai_code.cli.main import PraisonAI
    except ImportError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    profiler.mark_import_end()
    
    # Agent initialization phase
    profiler.mark_init_start()
    praison = PraisonAI(
        agent_file=file_path,
        framework=framework,
    )
    if model:
        praison.config_list[0]['model'] = model
    
    # Apply session continuity if requested
    session_id = None
    auto_save_name = None
    
    if continue_session or session or fork:
        from ..state.project_sessions import find_last_session, session_exists_anywhere
        
        if continue_session:
            session_id = find_last_session()
            if not session_id:
                typer.echo("Warning: No previous sessions found. Starting new session.", err=True)
        elif session:
            if session_exists_anywhere(session):
                session_id = session
                
                if fork:
                    from praisonaiagents.session.hierarchy import HierarchicalSessionStore
                    from ..utils.project import get_project_sessions_dir
                    
                    hierarchical_store = HierarchicalSessionStore(str(get_project_sessions_dir()))
                    forked_session_id = hierarchical_store.fork_session(session_id)
                    session_id = forked_session_id
            elif fork or not create_session:
                typer.echo(f"Error: Session not found: {session}", err=True)
                raise typer.Exit(1)
            else:
                session_id = session
    
    if not no_save:
        import uuid
        auto_save_name = session_id or "session-" + str(uuid.uuid4())[:8]

    # Thread the approval backend (e.g. --plan -> PermissionMode.PLAN) through
    # the same ``args`` the legacy YAML path reads, so a profiled YAML run is
    # permission-gated identically to the non-profiled path instead of silently
    # dropping the deny policy.
    effective_approval = approval
    if effective_approval is None and permissions_config:
        effective_approval = "console"
    if session_id or auto_save_name or effective_approval or approve_all_tools or output_mode or max_tokens is not None:
        class Args:
            pass
        
        args = Args()
        args.auto_save = auto_save_name
        args.resume_session = session_id
        args.declared_session = declared_session
        args.cli_project_sessions = bool(session_id or auto_save_name)
        args.output = output_mode
        args.max_tokens = max_tokens
        args._max_tokens_explicit = max_tokens is not None
        if effective_approval:
            args.approval = effective_approval
            args.approval_implied = approval is None
        if permissions_config:
            args.permissions_config = permissions_config
        if approve_all_tools:
            args.approve_all_tools = approve_all_tools
        if approval_timeout is not None:
            args.approval_timeout = approval_timeout
        
        praison.args = args
    
    profiler.mark_init_end()
    
    # Execution phase
    # Re-entrancy guard: like the non-profiled ``_run_from_file`` path, the
    # legacy ``PraisonAI.run()`` re-parses ``sys.argv`` and, for a YAML target,
    # would otherwise dispatch back into this modern Typer ``run`` app and
    # recurse forever. Set the sentinel so the legacy ``run`` branch executes
    # the YAML directly, and always restore the prior value afterwards so the
    # suppression never leaks into a later in-process invocation.
    import os as _os_guard
    _prev_in_run = _os_guard.environ.get(_IN_MODERN_RUN_ENV)
    _os_guard.environ[_IN_MODERN_RUN_ENV] = "1"
    try:
        profiler.mark_exec_start()
        try:
            with _legacy_argv():
                result = praison.run()
        finally:
            profiler.mark_exec_end()
    finally:
        if _prev_in_run is None:
            _os_guard.environ.pop(_IN_MODERN_RUN_ENV, None)
        else:
            _os_guard.environ[_IN_MODERN_RUN_ENV] = _prev_in_run
    
    _record_session_usage(
        session_id or auto_save_name,
        model,
        None,
        agent_saves_totals=False,
        persist=not no_save,
    )
    
    profiler.stop()
    
    # Print result
    if result:
        print(result)
    
    # Print profiling report
    profiler.print_report()

    # Honour the same failure contract as the non-profiled YAML path: an empty
    # agent result is a run failure and must exit non-zero (reported after the
    # profiling output so the profile is still shown).
    if not _run_succeeded(result):
        _report_run_failure(get_output_controller())
    return result


def _wire_subagent_delegation(
    agent_config: Dict[str, Any],
    subagents: Optional[str],
    plan: bool = False,
) -> None:
    """Attach Agent-compatible tools for named delegation and result collection.

    Resolves delegatable ``.praisonai/agents/*.md`` definitions into a
    core ``create_subagent_tool`` resolver and appends the tools to
    ``agent_config['tools']``. No-op when there are no delegatable agents so
    the default run is unchanged.

    ``subagents`` is the raw ``--subagents`` string (comma-separated names);
    when None, agents marked ``mode: subagent`` are exposed instead.
    With ``plan`` they run in plan mode, like the agent that delegates.
    """
    allow_list = None
    if subagents:
        allow_list = [name.strip() for name in subagents.split(",") if name.strip()]

    try:
        from praisonai_code.cli.features.custom_definitions import (
            build_subagent_resolver,
        )

        resolver, descriptions = build_subagent_resolver(allow_list, plan=plan)
    except Exception:
        return

    if resolver is None:
        return

    existing_tools = list(agent_config.get("tools") or [])
    existing_names = {
        tool if isinstance(tool, str) else getattr(tool, "name", None) or getattr(tool, "__name__", None)
        for tool in existing_tools
    }
    # The pair shares job IDs. Keep a user-defined tool with either name.
    if existing_names.intersection({"spawn_subagent", "subagent_result"}):
        return

    from inspect import signature

    from praisonaiagents.tools.decorator import FunctionTool
    from praisonaiagents.tools.subagent_tool import create_subagent_tool

    # Older supported SDKs cannot route a call to a named definition.
    if "agent_resolver" not in signature(create_subagent_tool).parameters:
        return

    tool = create_subagent_tool(
        agent_resolver=resolver,
        allowed_agents=list(descriptions.keys()),
        resolvable_agents=descriptions,
    )
    result_tool = tool["result_tool"]
    job_ids: set[str] = set()

    def spawn_subagent(
        task: str,
        agent_name: str,
        context: Optional[str] = None,
        background: bool = False,
    ) -> Dict[str, Any]:
        if not agent_name:
            return {"success": False, "error": "Choose a named subagent"}
        result = tool["function"](
            task=task, agent_name=agent_name, context=context, background=background,
        )
        if result.get("job_id"):
            job_ids.add(result["job_id"])
        return result

    def subagent_result(job_id: str, wait: bool = False) -> Dict[str, Any]:
        if job_id not in job_ids:
            return {"success": False, "job_id": job_id, "error": "Job not found"}
        return result_tool["function"](job_id=job_id, wait=wait)

    # Agent uses the first docstring paragraph in its provider schema.
    description_lines = [line for line in tool["description"].splitlines() if line.strip()]
    description_lines.append("Set background=true to receive a job ID for subagent_result.")
    spawn_subagent.__doc__ = "\n".join(description_lines)
    subagent_result.__doc__ = result_tool["description"]
    agent_config["tools"] = existing_tools + [FunctionTool(spawn_subagent), FunctionTool(subagent_result)]


def _rules_disabled(no_rules: bool) -> bool:
    import os

    return no_rules or os.environ.get("PRAISON_NO_RULES", "").strip().lower() in (
        "1", "true", "yes",
    )


@contextmanager
def _rules_off_for_the_run(off: bool):
    """Set ``PRAISON_NO_RULES`` while a file runs.

    Its agents are built from the file, so this is the way to reach all of them.
    The variable is put back, for a caller that goes on in the same process.
    """
    if not off:
        yield
        return
    import os

    previous = os.environ.get("PRAISON_NO_RULES")
    os.environ["PRAISON_NO_RULES"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PRAISON_NO_RULES", None)
        else:
            os.environ["PRAISON_NO_RULES"] = previous


def _auto_rules_off_in_config() -> bool:
    """True when the config file has ``[rules] auto = false``."""
    try:
        from ..configuration.loader import load_config

        return not load_config().rules.auto
    except Exception:
        return False


def _wire_subtree_context_hook(
    agent_config: Dict[str, Any],
    *,
    no_rules: bool = False,
    instructions: Optional[List[str]] = None,
) -> None:
    """Attach the just-in-time subtree instruction hook to ``agent_config``.

    The interactive REPL already lazily attaches a subdirectory's
    ``AGENTS.md``/``CLAUDE.md`` the first time the agent reads/edits a file
    under it (see ``praisonai/cli/interactive/core.py``). The scriptable
    ``praisonai run`` path constructed ``Agent(**agent_config)`` without it, so
    a monorepo run like ``refactor packages/foo/bar.py`` never saw
    ``packages/foo/AGENTS.md`` even though ``praisonai chat`` in the same repo
    did. This registers the *existing* ``AFTER_TOOL`` subtree hook on a fresh,
    session-scoped registry so the non-interactive/CI/SDK-via-CLI surface
    matches interactive behaviour.

    ``instructions`` are config/flag-declared instruction sources (files,
    globs, ``~`` paths, or ``http(s)://`` URLs) that extend the convention-only
    ``AGENTS.md``/``CLAUDE.md`` auto-load. They are resolved and concatenated
    up front into the agent's ``backstory`` (so the guidance is present in the
    system context before any tool call) and passed to the subtree hook as
    ``already_loaded`` so nested files are not duplicated.

    With ``--no-rules`` / ``PRAISON_NO_RULES`` it attaches nothing and turns
    off core's own project rules (``rules=False``). ``[rules] auto = false``
    does the same but keeps the ``instructions`` sources. The subtree-context
    helper is now resident in ``praisonai_code`` so it works on a standalone
    ``pip install praisonai-code`` without the optional ``praisonai_bot`` /
    ``praisonai`` packages. Honours the existing ``PRAISON_CONTEXT_BUDGET``
    character budget shared with the interactive path.
    """
    import os

    if _rules_disabled(no_rules):
        # Core applies AGENTS.md/CLAUDE.md on its own unless told not to.
        agent_config["rules"] = False
        return
    auto_rules_off = _auto_rules_off_in_config()
    if auto_rules_off:
        agent_config["rules"] = False

    try:
        import importlib

        # The subtree-context helper is now resident in ``praisonai_code`` so
        # the standalone terminal product keeps first-class subtree instruction
        # loading and ``--instructions`` resolution without the optional
        # ``praisonai_bot`` support package or the ``praisonai`` wrapper (C7
        # standalone contract). For backward compatibility we still prefer an
        # installed ``praisonai_bot``/``praisonai`` copy when present (so a host
        # that customised it keeps its behaviour), falling back to the resident
        # implementation otherwise.
        context_files = None
        for _mod in ("praisonai_bot.integration.context_files",
                     "praisonai.integration.context_files",
                     "praisonai_code.integration.context_files"):
            try:
                context_files = importlib.import_module(_mod)
                break
            except ImportError:
                continue
        if context_files is None:
            return
        build_subtree_context_hook = context_files.build_subtree_context_hook
        file_tool_matcher = context_files.file_tool_matcher
        from praisonaiagents.hooks import HookEvent, HookRegistry
    except (ImportError, AttributeError):
        return

    # Resolve config/flag-declared instruction sources and inject them up front
    # so they sit in the system context alongside the AGENTS.md/CLAUDE.md load.
    already_loaded = ""
    if instructions:
        try:
            already_loaded = context_files.resolve_instruction_sources(instructions)
        except Exception:
            already_loaded = ""
        if already_loaded:
            existing = agent_config.get("backstory") or ""
            block = f"# Project Instructions\n{already_loaded}"
            agent_config["backstory"] = (
                f"{existing}\n\n{block}" if existing else block
            )
    if auto_rules_off:
        return  # only the sources named above apply

    try:
        budget = int(os.environ.get("PRAISON_CONTEXT_BUDGET", "0") or "0")
    except ValueError:
        budget = 0

    try:
        hook = build_subtree_context_hook(already_loaded, max_chars=budget)
        registry = HookRegistry()
        registry.register_function(
            event=HookEvent.AFTER_TOOL,
            func=hook,
            matcher=file_tool_matcher(),
            name="subtree_instruction_injection",
        )
        # This per-agent registry replaces the global one, so register the
        # per-tool usage tally here too (Issue #6158).
        from ..state.project_sessions import install_tool_stats_hook

        install_tool_stats_hook(registry)
        agent_config["hooks"] = registry
    except Exception:
        return


def _run_custom_agent(
    agent_config: Dict[str, Any],
    prompt: str,
    model: Optional[str] = None,
    verbose: bool = False,
    stream: bool = True,
    trace: bool = False,
    memory: bool = False,
    tools: Optional[str] = None,
    toolset: Optional[str] = None,
    max_tokens: int = 16000,
    output_mode: Optional[str] = None,
    approval: Optional[str] = None,
    approve_all_tools: bool = False,
    approval_timeout: Optional[str] = None,
    invocation_permissions: Optional[dict] = None,
    continue_session: bool = False,
    session: Optional[str] = None,
    fork: bool = False,
    no_save: bool = False,
    thinking_budget: Optional[int] = None,
    subagents: Optional[str] = None,
    no_rules: bool = False,
    instructions: Optional[List[str]] = None,
    *,
    create_session: bool = False,
    config_permissions: Optional[dict] = None,
    max_tokens_explicit: bool = False,
):
    """Run a custom agent definition."""
    import sys

    output = get_output_controller()
    
    try:
        from praisonaiagents import Agent
        
        # Override only the model field when the definition supplies a full
        # LLM mapping. Replacing the mapping wholesale would discard endpoint,
        # credentials, sampling, retry, and provider-specific options.
        if model:
            if isinstance(agent_config.get("llm"), dict):
                agent_config["llm"] = {
                    **agent_config["llm"],
                    "model": model,
                }
            else:
                agent_config["llm"] = model
        agent_config["llm"] = _llm_spec_with_max_tokens(
            agent_config.get("llm"),
            model,
            max_tokens,
            explicit=max_tokens_explicit,
        )

        # Compose the agent's toolset: frontmatter ``tools:`` (name strings)
        # + explicit --tools/--toolset + auto-discovered project-local
        # .praisonai/tools/*.py callables. Discovery mirrors the default and
        # actions run paths so `--agent` runs honour the same zero-registration
        # convention (gated by PRAISONAI_ALLOW_LOCAL_TOOLS in the safe loader).
        existing_tools = agent_config.get("tools") or []
        if not isinstance(existing_tools, list):
            existing_tools = [existing_tools]
        extra_tools = _resolve_tools_arg(tools, verbose=verbose)
        if toolset:
            from praisonai_code.tool_resolver import resolve_toolsets as _resolve_toolsets
            toolset_names = [t.strip() for t in toolset.split(",") if t.strip()]
            if toolset_names:
                extra_tools.extend(_resolve_toolsets(toolset_names))
        extra_tools.extend(_auto_discover_project_tools(extra_tools, verbose=verbose))
        if extra_tools:
            seen = {id(t) for t in existing_tools}
            merged_extra: list = []
            for t in extra_tools:
                if id(t) in seen:
                    continue
                seen.add(id(t))
                merged_extra.append(t)
            existing_tools = list(existing_tools) + merged_extra
        if existing_tools:
            agent_config["tools"] = existing_tools

        # Offer discovered named agents as delegation targets. The primary
        # agent can then call spawn_subagent(agent_name="researcher", ...) to
        # hand a sub-task to a user-defined .praisonai/agents/*.md agent, which
        # runs under its own model/tools/permissions. An explicit --subagents
        # allow-list wins; otherwise agents marked `mode: subagent` are used.
        _wire_subagent_delegation(
            agent_config, subagents, plan=str(approval).strip().lower() == "plan")
        
        # Map verbosity onto the consolidated ``output=`` preset. A legacy
        # top-level ``verbose=`` kwarg is rejected by the Agent constructor,
        # so ``run --agent <name> --verbose`` would otherwise crash. Only set
        # a preset when the definition did not already supply an explicit
        # ``output``, so a custom agent's own output config still wins.
        if verbose and "output" not in agent_config:
            agent_config["output"] = "verbose"
        
        # Resolve per-agent permissions (from definition) under ``config_permissions``, the
        # config's rules with the flags. For the same pattern: flags > config > definition.
        agent_permissions = agent_config.pop("permissions", None) or {}
        merged_permissions = {**agent_permissions, **(config_permissions or invocation_permissions or {})}
        # Calls that the config's rules leave open are asked about as in a run without rules.
        config_only = approval is None and not (agent_permissions or invocation_permissions)
        
        if merged_permissions:
            from praisonai_code.cli.features._approval_bridge import resolve_approval_config
            # Preserve promptable `ask` rules: only fall back to non-interactive
            # when there is no interactive approval path. An explicit --approval
            # flag or any `ask` rule keeps the backend interactive so the user
            # can be prompted (e.g. the `review` preset's "ask before shell").
            has_ask_rules = any(
                str(action).strip().lower() == "ask"
                for action in merged_permissions.values()
            )
            # Default to a console backend so deny/ask rules are enforced even
            # when no explicit --approval flag is passed.
            agent_config["approval"] = resolve_approval_config(
                approval or "console",
                all_tools=approve_all_tools,
                timeout=approval_timeout or ("none" if config_only else None),
                non_interactive=approval is None and not has_ask_rules and not config_only,
                permissions_config=merged_permissions,
                ready_answers_only=approval is None,
                implied_by_rules=config_only,
            )
            if config_only and sys.stdin and sys.stdin.isatty():
                agent_config["approval"].backend.default_prompt = True
        elif approval:
            from praisonai_code.cli.features._approval_bridge import resolve_approval_config
            agent_config["approval"] = resolve_approval_config(
                approval,
                all_tools=approve_all_tools,
                timeout=approval_timeout,
            )
        
        # Handle session continuity
        session_id = None
        auto_save_name = None
        
        if continue_session or session or fork:
            from ..state.project_sessions import find_last_session, session_exists_anywhere
            
            if continue_session:
                session_id = find_last_session()
                if session_id:
                    output.print_info(f"Continuing session: {session_id}")
                else:
                    output.print_warning("No previous sessions found. Starting new session.")
                    
            elif session:
                if session_exists_anywhere(session):
                    session_id = session
                    output.print_info(f"Resuming session: {session_id}")
                elif fork or not create_session:
                    output.print_error(f"Session not found: {session}")
                    raise typer.Exit(1)
                else:
                    session_id = session
                    output.print_info(f"Starting new session: {session_id}")

                if fork:
                    from praisonaiagents.session.hierarchy import HierarchicalSessionStore
                    from ..utils.project import get_project_sessions_dir
                    
                    hierarchical_store = HierarchicalSessionStore(str(get_project_sessions_dir()))
                    forked_session_id = hierarchical_store.fork_session(session_id)
                    session_id = forked_session_id
                    output.print_info(f"Forked session {session} -> {forked_session_id}")
        
        if not no_save:
            import uuid
            auto_save_name = session_id or "session-" + str(uuid.uuid4())[:8]
        
        if auto_save_name and not session_id:
            agent_config["auto_save"] = auto_save_name

        _wire_subtree_context_hook(
            agent_config, no_rules=no_rules, instructions=instructions
        )
        agent = Agent(**agent_config)
        # Hold with ``--approval none`` too, which resolves to no approval value.
        try:
            from praisonaiagents.permissions.manager import attach_file_permissions
        except ImportError:  # older core: ``approval`` above carries the rules
            pass
        else:
            # The user's own rules hold for the process; of the two, the stricter counts.
            attach_file_permissions(agent, {"permissions": agent_permissions}, {})
        if session_id:
            from ..state.project_sessions import apply_cli_session_continuity

            apply_cli_session_continuity(
                agent, session_id, auto_save=auto_save_name, persist=not no_save
            )
        # Reasoning effort applied via the property setter (not a constructor
        # kwarg) so defaults are unchanged when --thinking is omitted.
        if thinking_budget is not None:
            agent.thinking_budget = thinking_budget

        # Bridge per-step agent events into the structured output stream.
        from ..output.event_bridge import attach_bridge, detach_bridge
        bridge = attach_bridge(agent, output)
        if bridge is not None:
            bridge.emit_agent_message(agent_config.get("name"))
        try:
            result = _start_agent(agent, prompt)
        finally:
            detach_bridge(agent, bridge)

        succeeded = _run_succeeded(result)
        # A provider content-filter/refusal/length cutoff is a distinct terminal
        # reason recorded by the core; surface it (even when the result is empty)
        # so a blocked run isn't collapsed into a generic ``failed``.
        block_reason = _run_block_reason(agent)
        # Classify a step-limit-truncated run *before* the terminal stream
        # event so a `--output stream-json` consumer never receives a
        # contradictory ``run.result {ok: true}`` ahead of the ``truncated``
        # outcome (exit 2) reported below.
        truncated = succeeded and _run_was_truncated(agent)
        if bridge is not None:
            bridge.emit_run_result(
                result, ok=succeeded and not truncated and not block_reason
            )
        # With --no-save the agent keeps nothing in the session; compute in-memory
        # usage for the footer without mutating the on-disk session store.
        _record_session_usage(
            session_id or auto_save_name,
            model,
            output,
            agent_saves_totals=not no_save,
            persist=not no_save,
        )
        # A provider block/refusal/truncation wins over a generic empty-result
        # failure so the specific, actionable reason is not masked.
        if block_reason:
            _report_run_blocked(output, result, block_reason)
        if not succeeded:
            _report_run_failure(output)
        if result and not output.is_json_mode:
            print(result)
        # Surface the truncated run distinctly (exit 2 + status "truncated")
        # after the summary is shown, so the wrap-up text is still visible but
        # its incomplete status is not masked as success.
        if truncated:
            _report_run_truncated(output, result)
        output.emit_result(
            message="Agent completed",
            data={"result": str(result) if result else None}
        )
    
    except typer.Exit:
        raise
    except Exception as e:
        from ..output.event_bridge import StreamEventBridge
        StreamEventBridge(output).emit_run_error(str(e))
        output.emit_error(message=str(e))
        output.print_error(str(e))
        raise typer.Exit(1)


def _run_prompt_profiled(
    prompt: str,
    model: Optional[str] = None,
    verbose: bool = False,
    profile_deep: bool = False,
    continue_session: bool = False,
    session: Optional[str] = None,
    fork: bool = False,
    no_save: bool = False,
    no_rules: bool = False,
    instructions: Optional[List[str]] = None,
    approval: Optional[str] = None,
    approve_all_tools: bool = False,
    approval_timeout: Optional[str] = None,
    max_tokens: Optional[int] = None,
    *,
    create_session: bool = False,
    max_tokens_explicit: bool = False,
):
    """Run a direct prompt with profiling enabled."""
    from praisonai_code.cli.features.cli_profiler import (
        CLIProfileConfig,
        CLIProfiler,
    )
    
    config = CLIProfileConfig(enabled=True, deep=profile_deep)
    profiler = CLIProfiler(config)
    
    if profile_deep:
        typer.echo("⚠️  Deep profiling enabled - this adds significant overhead", err=True)
    
    profiler.start()
    
    # Import phase
    profiler.mark_import_start()
    try:
        from praisonaiagents import Agent
    except ImportError:
        typer.echo("Error: praisonaiagents not installed", err=True)
        raise typer.Exit(1)
    profiler.mark_import_end()
    
    # Agent initialization phase
    profiler.mark_init_start()
    agent_config = {
        "name": "RunAgent",
        "role": "Assistant",
        "goal": "Complete the task",
        # Verbosity is consolidated into ``output=`` on the Agent constructor;
        # a legacy top-level ``verbose=`` kwarg is rejected.
        "output": "verbose" if verbose else "minimal",
    }
    if model:
        agent_config["llm"] = model
    agent_config["llm"] = _llm_spec_with_max_tokens(
        agent_config.get("llm"),
        model,
        max_tokens,
        explicit=max_tokens_explicit,
    )

    # Thread the approval backend (e.g. --plan -> PermissionMode.PLAN) into the
    # profiled agent so a read-only planning run stays read-only under
    # --profile instead of silently dropping the deny policy.
    from praisonaiagents.permissions import manager as _permissions
    from praisonai_code.cli.features._approval_bridge import resolve_run_approval
    # Older cores hold no process-wide rules.
    user_rules = getattr(_permissions, "get_user_permissions", dict)()
    approval_value = resolve_run_approval(
        approval, all_tools=approve_all_tools, timeout=approval_timeout,
        permissions_config=user_rules,
    )
    if approval_value is not None:
        agent_config["approval"] = approval_value

    # Apply session continuity if requested
    session_id = None
    auto_save_name = None
    
    if continue_session or session or fork:
        from ..state.project_sessions import find_last_session, session_exists_anywhere
        
        if continue_session:
            session_id = find_last_session()
            if not session_id:
                typer.echo("Warning: No previous sessions found. Starting new session.", err=True)
        elif session:
            if session_exists_anywhere(session):
                session_id = session
                
                if fork:
                    from praisonaiagents.session.hierarchy import HierarchicalSessionStore
                    from ..utils.project import get_project_sessions_dir
                    
                    hierarchical_store = HierarchicalSessionStore(str(get_project_sessions_dir()))
                    forked_session_id = hierarchical_store.fork_session(session_id)
                    session_id = forked_session_id
            elif fork or not create_session:
                typer.echo(f"Error: Session not found: {session}", err=True)
                raise typer.Exit(1)
            else:
                session_id = session
    
    if not no_save:
        import uuid
        auto_save_name = session_id or "session-" + str(uuid.uuid4())[:8]
    if session_id or auto_save_name:
        from ..state.project_sessions import build_cli_memory_config, apply_cli_session_continuity
        
        memory_cfg = None if no_save else build_cli_memory_config(session_id, auto_save_name)
        if memory_cfg is not None:
            agent_config["memory"] = memory_cfg
    
    _wire_subtree_context_hook(
        agent_config, no_rules=no_rules, instructions=instructions
    )
    agent = Agent(**agent_config)
    if session_id or auto_save_name:
        apply_cli_session_continuity(
            agent, session_id or auto_save_name,
            auto_save=auto_save_name, persist=not no_save,
        )
    
    profiler.mark_init_end()
    
    # Execution phase
    profiler.mark_exec_start()
    try:
        response = _start_agent(agent, prompt)
    except InterruptedError as cut:
        response = None  # the profile is still shown; the run fails below
        typer.echo(str(cut), err=True)
    profiler.mark_exec_end()
    
    _record_session_usage(
        session_id or auto_save_name,
        model,
        None,
        agent_saves_totals=not no_save,
        persist=not no_save,
    )
    
    profiler.stop()
    
    # Print response
    if response:
        print(response)
    
    # Print profiling report
    profiler.print_report()

    # A provider block/refusal/truncation is a distinct terminal reason (exit 2)
    # that wins over a generic empty-result failure, so the specific reason is
    # not masked. Reported after the profile so the timing breakdown is shown.
    _block_reason = _run_block_reason(agent)
    if _block_reason:
        _report_run_blocked(get_output_controller(), response, _block_reason)
    # Honour the same failure contract as the non-profiled paths: an empty
    # agent result is a run failure and must exit non-zero (the report is
    # emitted after the profiling output so the profile is still shown).
    if not _run_succeeded(response):
        _report_run_failure(get_output_controller())
    # A step-limit-truncated run is reported distinctly (exit 2 + status
    # "truncated"), after the profile so the timing breakdown is still shown.
    if _run_was_truncated(agent):
        _report_run_truncated(get_output_controller(), response)
