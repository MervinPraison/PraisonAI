"""
Utility functions for approval handling.

Provides reusable async-to-sync bridging logic to prevent code duplication
across the approval system.
"""

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple, TypeVar

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)

T = TypeVar('T')

# Explicit approval tokens. ``bool("false")`` is True, so approval gates must
# not use truthiness on reviewer/classifier/webhook values.
_TRUE_TOKENS = {"true", "yes", "1", "on", "approve", "approved"}


def explicit_approval(value: Any) -> bool:
    """Return True only when ``value`` is an explicit approval.

    Booleans are honoured as-is. Strings are matched case-insensitively against
    a small allow-list. Every other value, including the string ``"false"``,
    denies. Callbacks with a Boolean-only contract can require ``value is True``.
    """
    if value is True:
        return True
    if value is False or value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_TOKENS
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 1
    return False


def match_name(name: Any) -> str:
    """The name as compared with a tool's parameters, which also ignores capitals."""
    return bare_argument_name(name).lower()


def kept_arguments(arguments: Dict[str, Any], edits: Iterable[str], removed: Iterable[str]) -> Dict[str, Any]:
    """The *arguments* that an approver's answer leaves as they are.

    A change replaces every spelling of its name (``path`` and ``path=``), and also other
    capitals when the call has no argument of that exact name. A removal covers all of them.
    """
    changed = {bare_argument_name(name) for name in edits}
    other_capitals = changed - {bare_argument_name(name) for name in arguments}
    gone = {match_name(name) for name in (*other_capitals, *removed)}
    return {k: v for k, v in arguments.items() if bare_argument_name(k) not in changed and match_name(k) not in gone}


def removed_names(decision: Any) -> Set[str]:
    """The names in ``removed_args``, as :func:`match_name` compares them."""
    names = getattr(decision, "removed_args", None) or ()
    return {match_name(name) for name in ([names] if isinstance(names, str) else names)}


def visible(value: Any) -> str:
    """*value* as text for a prompt: control codes as escapes, further lines indented."""
    text = "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in str(value))
    return text.replace("\n", "\n    ")


def visible_name(value: Any) -> str:
    """*value* on one line, so that a name cannot pass for another line of a prompt."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in str(value))


def argument_lines(arguments: Optional[Dict[str, Any]], limit: Optional[int] = None) -> Tuple[str, bool]:
    """The arguments of a call, one below the other, and whether something was cut off.

    A value longer than *limit* characters says how many are missing.
    """
    lines, cut = [], False
    for key, value in (arguments or {}).items():
        text = visible(value)
        if limit and len(text) > limit:
            text, cut = f"{text[:limit]}... ({len(text) - limit:,} more characters)", True
        lines.append(f"  {visible_name(key)}: {text}")
    return "\n".join(lines), cut


def approved_arguments(decision: Any, arguments: Dict[str, Any], tool_name: Optional[str] = None) -> Dict[str, Any]:
    """The arguments that an approved call runs with; ``arguments`` itself when nothing was edited.

    Arguments the approver left out stay; with *tool_name*, a warning names them. Changed
    values come last, so that they are the ones that run.
    """
    edits, removed = getattr(decision, "modified_args", None) or {}, removed_names(decision)
    if not edits and not removed:
        return arguments
    if tool_name:
        warn_left_out(decision, arguments, tool_name)
    return {**kept_arguments(arguments or {}, edits, removed), **edits}


def warn_left_out(decision: Any, arguments: Dict[str, Any], tool_name: str) -> None:
    """Name the arguments that an edit left as they are, and the removed ones that the call does not have."""
    edits, removed = getattr(decision, "modified_args", None), removed_names(decision)
    left_out = edits and list(kept_arguments(arguments or {}, edits, removed))
    if left_out:
        logger.warning(
            "The approver of %s left out %s in modified_args: the model's values are used. "
            "To remove an argument, name it in ApprovalDecision.removed_args.", tool_name, left_out)
    unknown = removed - {match_name(name) for name in arguments or ()}
    if unknown:
        logger.warning("The approver of %s removed %s, which the call does not have.", tool_name, sorted(unknown))


def get_active_approval_turn(backend: object) -> Optional[int]:
    """Return an opaque, process-local key for the current turn's configured backend."""
    from ..agent.tool_execution import _active_turn_cancel

    turn = _active_turn_cancel.get()
    if turn is not None and backend is not None and getattr(turn[0], "_approval_backend", None) is backend:
        return id(turn)
    return None


def hash_tool_args(arguments: Optional[Dict[str, Any]]) -> str:
    """Return the canonical 16-char identity hash of a tool call's arguments.

    Produces a 16-character SHA-256 digest over the canonical JSON encoding
    (``sort_keys=True, default=str``) of the arguments. This is the single
    source of truth for the tool-call identity key shared by approval
    de-duplication (``ApprovalRegistry``) and doom-loop detection, so the two
    safety subsystems cannot silently diverge.

    Falls back to ``"unhashable"`` if the arguments cannot be serialised. That word
    does not identify a call; approvals use :func:`approval_key`.
    """
    try:
        payload = json.dumps(arguments or {}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]
    except (TypeError, ValueError):
        return "unhashable"


def approval_key(arguments: Optional[Dict[str, Any]]) -> str:
    """The key under which an answer for these arguments is kept and found again.

    Arguments that cannot be compared get a new key every time, so an answer
    about one such call never covers another.
    """
    key = hash_tool_args(arguments)
    if key != "unhashable":
        return key
    from uuid import uuid4
    return f"unhashable-{uuid4().hex}"


# Tool names that map to a shell-command permission target (``bash:<command>``)
# so the reusable command-prefix machinery in ``PermissionManager`` applies.
_SHELL_TOOLS = frozenset({
    "execute_command",
    "acp_execute_command",
})

# File-mutating tool names -> the permission-target prefix used for their path,
# so an "always" grant reads naturally (e.g. ``edit:src/app.py``).
# NOTE: ``apply_patch`` is deliberately absent. It takes ``patch`` (multi-file
# patch text), not a single path, so there is no stable path to pin a scoped
# grant to — it falls through to ``tool:apply_patch:<args-hash>`` rather than a misleading
# ``edit:<...>`` target that could silently cover unrelated files on reuse. Rules that
# deny or ask about one of its files count through :func:`patch_targets`.
_FILE_TOOL_PREFIXES: Dict[str, str] = {
    "edit_file": "edit",
    "acp_edit_file": "edit",
    "multiedit": "edit",
    "code_apply_diff": "edit",
    "code_search_replace": "edit",
    "write_file": "write",
    "code_write_file": "write",
    "acp_create_file": "write",
    "delete_file": "delete",
    "acp_delete_file": "delete",
    "move_file": "move",
    "copy_file": "copy",
}

# Tools that only write or edit files or create folders: what "accept edits" accepts.
FILE_EDIT_TOOLS = frozenset({
    *(name for name, prefix in _FILE_TOOL_PREFIXES.items() if prefix in ("edit", "write")),
    "edit", "write", "apply_patch", "multi_edit", "ast_grep_rewrite",
    "create_file", "save_file", "append_file", "append_to_file", "mkdir", "create_directory",
})

# Tools that only read but need an approval: a backend in plan mode asks about them.
READ_APPROVAL_TOOLS = frozenset({"crawl", "scrape_page", "read_skill_file"})

# Argument keys commonly holding the shell command / file path, in priority order.
_COMMAND_KEYS = ("command", "cmd", "code", "query")
# ``src`` covers ``move_file``/``copy_file`` (which take ``src``/``dst``) so a
# scoped grant is pinned to the concrete source path rather than falling back to
# a tool-wide ``tool:move_file`` allow-rule.
_PATH_KEYS = ("file_path", "path", "filename", "file", "target", "filepath", "src")


# Tools that return file contents, and tools that describe, list or copy files.
# Both answer to ``read:`` rules (a copy or move for its source); only the first
# are subject to the secret-file default. ``lsp_*`` tools count as the second kind.
READ_CONTENT_TOOLS = frozenset({
    "read_file", "code_read_file", "read_multiple_files", "read_skill_file",
    "grep", "grep_search", "grep_count", "search_files",
    "ast_grep_search", "ast_grep_scan",
})
READ_LISTING_TOOLS = frozenset({
    "list_files", "code_list_files", "list_directory", "list_skill_scripts",
    "glob", "glob_search", "glob_files", "get_file_info", "copy_file", "move_file",
})

def reaches_contents(tool_name: str) -> bool:
    """Whether a read tool shows the contents of its files, or puts them where another tool can.

    The secret-file default applies to these, and to the ``lsp_*`` tools.
    """
    return tool_name in READ_CONTENT_TOOLS or tool_name in ("copy_file", "move_file") \
        or str(tool_name).startswith("lsp_")


_READ_PATH_KEYS = _PATH_KEYS + (
    "directory", "dir", "dir_path", "search_path", "skill_path", "paths", "files",
)
# Arguments that select files by name inside the searched directory. ``pattern``
# is a file name only for the listing tools; elsewhere it is the searched text.
_READ_NAME_KEYS = ("glob", "include", "include_patterns", "file_pattern")
# Arguments that move the directory a tool resolves its paths against.
_READ_ROOT_KEYS = ("workspace_root", "workspace")


def bare_argument_name(name: Any) -> str:
    """An argument name without the spaces and ``=`` a model may add: ``command=`` is ``command``."""
    name = str(name)
    while name != (name := name.strip().rstrip("=")):
        pass  # so that cleaning a name twice gives the same name
    return name


def fold_argument_names(arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """*arguments* under their bare names in lower case, to look one up as dispatch does."""
    return {bare_argument_name(k).lower(): v for k, v in (arguments or {}).items()}


def read_tool_paths(
    tool_name: str, arguments: Optional[Dict[str, Any]] = None, root: Optional[str] = None
) -> Optional[List[str]]:
    """Return every path a read-type tool call names, or ``None`` for other tools.

    Argument names are compared the way dispatch does (trailing ``=`` and case
    are ignored). A call without a path reads the current directory. A workspace
    argument, or the tool's own workspace *root*, adds each path as seen from there.
    """
    if tool_name not in READ_CONTENT_TOOLS and tool_name not in READ_LISTING_TOOLS \
            and not str(tool_name).startswith("lsp_"):
        return None
    args = fold_argument_names(arguments)

    def _flatten(value: Any, keys=_READ_PATH_KEYS) -> List[str]:
        if isinstance(value, str) and value.lstrip().startswith("["):
            try:  # a list the model sent as JSON text
                return [value] + _flatten(json.loads(value), keys)
            except ValueError:
                pass
        if isinstance(value, dict):
            return [p for key in keys for p in _flatten(value.get(key), keys)]
        if isinstance(value, (list, tuple)):
            return [p for item in value for p in _flatten(item, keys)]
        return [os.fspath(value)] if isinstance(value, (str, os.PathLike)) and str(value) else []

    skill = args.pop("skill_path", None) if "file_path" in args else None
    paths = _flatten(args) or ["."]
    if isinstance(skill, str):
        paths = [os.path.join(skill, p) for p in paths]
    # ``grep(path=".", glob="*.env")``, ``glob(pattern="config/prod.env")``
    names = _flatten(args, _READ_NAME_KEYS + (() if tool_name in READ_CONTENT_TOOLS else ("pattern",)))
    paths += [os.path.join(p, name) for p in paths for name in names if not name.startswith("!")]
    if tool_name == "ast_grep_scan":
        paths += _flatten(args.get("rule_file"))
    for base in _flatten(args, _READ_ROOT_KEYS)[:1] or ([root] if root else []):
        paths += [os.path.join(base, p) for p in paths]
    return paths


def _texts(arguments: Optional[Dict[str, Any]], keys: Tuple[str, ...]) -> List[str]:
    """The different texts passed under *keys*, in that order. Capitals and a trailing ``=`` do not count."""
    given = [(bare_argument_name(k).lower(), v.strip())
             for k, v in (arguments or {}).items() if isinstance(v, str) and v.strip()]
    return list(dict.fromkeys(v for key in keys for k, v in given if k == key))


def named_targets(tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> List[str]:
    """A target for every command or path a shell or file tool call names; usually one."""
    if tool_name in _SHELL_TOOLS:
        return [f"bash:{text}" for text in _texts(arguments, _COMMAND_KEYS)]
    prefix = _FILE_TOOL_PREFIXES.get(tool_name)
    paths = _texts(arguments, _PATH_KEYS) if prefix else []
    if tool_name == "multiedit":  # its path starts from the folder that the call names, if it does
        paths = [os.path.join(*_texts(arguments, ("workspace_root",))[:1], path) for path in paths]
    return [f"{prefix}:{path}" for path in paths]


def build_permission_target(
    tool_name: str, arguments: Optional[Dict[str, Any]] = None
) -> str:
    """Build a :class:`PermissionManager`-compatible target for a tool call.

    Maps a tool name + arguments to a target string the permission store can
    match against (and generalise via ``suggest_scope_pattern``):

    * shell tools -> ``bash:<command>``
    * file tools  -> ``<edit|write|delete|…>:<path>``
    * ``read_file`` -> ``read:<path>`` when it names one literal path

    The command identity is preserved verbatim so command-specific rules
    (e.g. ``deny: bash:rm *``) still match. The out-of-workspace boundary is
    enforced downstream by :class:`~praisonaiagents.permissions.PermissionManager`
    (its ``external_dir:`` gate), which decomposes the ``bash:<command>`` target
    and gates any escaping path — so a broad ``bash:*`` / "allow shell" /
    session grant cannot silently authorise out-of-workspace access while a
    command-specific ``deny`` still fires.

    Any other call -> ``tool:<tool_name>:<args-hash>``, so a reusable
    "session"/"always" grant covers only calls with the same arguments:
    approving ``send_email(to=a)`` never approves ``send_email(to=b)``. A call
    with no arguments keeps the bare ``tool:<tool_name>`` target.

    Args:
        tool_name: Name of the tool requesting approval.
        arguments: The arguments the tool will be called with.

    Returns:
        A target string such as ``"bash:git status -s"`` or ``"edit:src/app.py"``.
    """
    args = arguments or {}

    named = named_targets(tool_name, args)
    if len(named) == 1:  # a call that names more than one is judged as that exact call
        return named[0]

    if tool_name == "read_file" and args:
        paths = read_tool_paths(tool_name, args)
        # A path with glob characters would act as a pattern in a saved grant.
        if len(paths) == 1 and paths[0] in args.values() and not set("*?[") & set(paths[0]):
            return f"read:{paths[0]}"

    return build_call_target(tool_name, args)


def target_prefixes(tool_name: str) -> tuple:
    """Prefixes of the argument targets that rules use for *tool_name* (``("bash:",)``)."""
    if tool_name in _SHELL_TOOLS:
        return ("bash:",)
    if tool_name in _FILE_TOOL_PREFIXES:
        return (f"{_FILE_TOOL_PREFIXES[tool_name]}:",)
    if read_tool_paths(tool_name) is None:
        return ()
    return ("read:", "read_file:") if tool_name.endswith("read_file") else ("read:",)


def build_call_target(tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
    """Target for one exact call: ``tool:<name>:<args-hash>`` (bare without arguments)."""
    return f"tool:{tool_name}:{approval_key(arguments)}" if arguments else f"tool:{tool_name}"


def _written_by_copy(arguments: Optional[Dict[str, Any]], root: Any) -> List[str]:
    """``write:<path>`` for the file that a copy or move creates: in a folder, it keeps its name."""
    paths = _texts(arguments, ("dst",))
    bases = [str(root or ""), os.environ.get("PRAISONAI_WORKSPACE", ""), ""]
    folders = [os.path.join(base, os.path.expanduser(dst)) for dst in paths for base in bases]
    if any(folder.endswith(("/", os.sep)) or os.path.isdir(folder) for folder in folders):
        # A link in the source is followed first, so the copy has the name of the file behind it.
        names = {os.path.basename(path): None for src in _texts(arguments, _PATH_KEYS) for path in
                 (src, *(os.path.realpath(os.path.join(base, os.path.expanduser(src))) for base in bases))}
        paths += [os.path.join(dst, name) for dst in list(paths) for name in names]
    return [f"write:{path}" for path in paths]


def patch_targets(tool_name: str, arguments: Optional[Dict[str, Any]] = None, root: Any = None) -> List[str]:
    """Targets of the files an ``apply_patch`` call names: ``edit:a.py``, ``write:new.py``.

    Empty for a text that is not a patch, which the tool refuses. A copy or move has the file
    that it writes; *root* is the workspace its paths start from. Another tool has them only when a call names several commands or paths:
    :func:`build_permission_target` gives none of those.
    """
    if tool_name != "apply_patch":
        named = named_targets(tool_name, arguments)
        written = _written_by_copy(arguments, root) if tool_name in ("copy_file", "move_file") else []
        return (named if len(named) > 1 else []) + written
    from ..tools.edit_tools import EditTools

    targets: Dict[str, None] = {}
    for name, patch in (arguments or {}).items():
        if not isinstance(patch, str) or bare_argument_name(name).lower() != "patch":
            continue
        try:
            ops = EditTools._parse_patch(patch)
        except ValueError:
            continue
        for op in ops:
            if op["op"] == "move":
                targets[f"move:{op['src']}"] = targets[f"write:{op['dst']}"] = None
                if op["hunks"]:
                    targets[f"edit:{op['src']}"] = None
            else:
                kind = {"add": "write", "update": "edit"}.get(op["op"], op["op"])
                targets[f"{kind}:{op['path']}"] = None
    return list(targets)


def build_diff_preview(
    tool_name: str, arguments: Optional[Dict[str, Any]] = None
) -> Optional[str]:
    """Build a readable unified diff for a file-mutating tool call.

    Lets an approval prompt show the *actual* pending change (path plus
    ``+``/``-`` hunks) instead of a truncated argument dump. Uses only the
    stdlib :mod:`difflib`; no new dependencies. Returns ``None`` for tools that
    are not file mutations (or when the diff cannot be computed) so callers can
    fall back to the existing argument summary.

    Supported tools:

    * ``edit_file`` — targeted ``old_string`` -> ``new_string`` replacement at
      ``filepath``/``path``. Honours ``replace_all`` (default ``False`` =
      first occurrence only) so the preview matches what ``edit_file`` applies.
    * ``acp_edit_file`` — whole-file replace: ``new_content`` at ``filepath``
      diffed against the current on-disk file.
    * ``write_file`` / ``acp_create_file`` — new ``content`` against the
      current on-disk file (empty when the file does not yet exist).
    * ``apply_patch`` — the ``patch`` text is already a unified diff, returned
      verbatim.
    """
    import difflib
    import os

    args = arguments or {}

    paths = _texts(args, _PATH_KEYS)
    if len(paths) > 1:
        return None  # the summary shows each of them

    def _path() -> str:
        return paths[0] if paths else tool_name

    def _read_existing(path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return fh.read()
        except (OSError, UnicodeDecodeError):
            return ""

    def _unified(old: str, new: str, path: str) -> Optional[str]:
        diff = "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile=f"{path} (before)",
                tofile=f"{path} (after)",
                n=3,
            )
        )
        return diff or None

    try:
        if tool_name == "edit_file":
            old_string = args.get("old_string")
            new_string = args.get("new_string")
            if not isinstance(old_string, str) or not isinstance(new_string, str):
                return None
            path = _path()
            existing = _read_existing(path)
            if existing and old_string and old_string in existing:
                # Mirror ``edit_file`` semantics: ``replace_all`` defaults to
                # False (first occurrence only), so the preview must not show
                # every occurrence changing when only the first will be edited.
                if args.get("replace_all"):
                    new_content = existing.replace(old_string, new_string)
                else:
                    new_content = existing.replace(old_string, new_string, 1)
                return _unified(existing, new_content, path)
            return _unified(old_string, new_string, path)

        if tool_name == "acp_edit_file":
            # ACP edits are whole-file replacements: ``new_content`` at
            # ``filepath`` (no old_string/new_string contract).
            new_content = args.get("new_content")
            if not isinstance(new_content, str):
                return None
            path = _path()
            existing = _read_existing(path) if os.path.exists(path) else ""
            return _unified(existing, new_content, path)

        if tool_name in ("write_file", "acp_create_file"):
            content = args.get("content")
            if not isinstance(content, str):
                return None
            path = _path()
            existing = _read_existing(path) if os.path.exists(path) else ""
            return _unified(existing, content, path)

        if tool_name == "apply_patch":
            patch = args.get("patch")
            if isinstance(patch, str) and patch.strip():
                return patch
            return None
    except Exception:  # noqa: BLE001 — preview is advisory; never break approval
        return None

    return None


_RISK_LEVELS = ("low", "medium", "high", "critical")
# Methods that run whichever action they are given. Any other method is one action.
_RUN_METHODS = frozenset({"run", "_run", "arun", "_arun", "safe_run", "__call__"})


def _called_actions(chain: List[Any], given: List[Any]) -> List[Any]:
    """The actions a call runs: the *given* ones, a default, or a method passed as the tool."""
    import functools
    import inspect

    any_name = True
    for level in chain:
        entry = level
        if isinstance(level, functools.partial):
            if level.args:  # ``partial(mail.run, "send")``
                bound = inspect.signature(level.func).bind_partial(*level.args).arguments
                if "action" in bound:
                    return [bound["action"]]
            # Its own signature: metadata that ``wraps`` copied describes another callable.
            entry = functools.partial(level.func, *level.args, **level.keywords)
        elif not inspect.isroutine(level):
            target = None if inspect.isclass(level) else getattr(level, "_signature_target", None)
            # A class is run by the method that the agent picks for it, ``_run`` first.
            first, second = ("_run", "run") if inspect.isclass(level) else ("run", "_run")
            entry = target() if target else getattr(level, first, None) or getattr(level, second, level)
        try:
            params = inspect.signature(entry).parameters
        except (TypeError, ValueError):
            continue
        if "action" in params:
            return given or [params["action"].default]
        name = getattr(entry, "__name__", None)
        if inspect.ismethod(entry) and name not in _RUN_METHODS:
            return [name]
        any_name = any_name and any(p.kind is p.VAR_KEYWORD for p in params.values())
    # Without a parameter that takes it, an ``action`` sent along never arrives.
    return given if given and any_name else [None]


def _stands_for(tool: Any) -> List[Any]:
    """What a bound method, ``functools.partial``, decorated function or ``@tool`` wrapper calls."""
    import functools
    import inspect
    import types

    if isinstance(tool, functools.partial):  # ``partial(Mail.send, mail)`` is ``mail.send``
        owner = tool.args[0] if tool.args else tool.keywords.get("self")
        unbound = owner is not None and any(
            member is tool.func for kind in type(owner).__mro__ for member in vars(kind).values()
        )
        target = types.MethodType(tool.func, owner) if unbound else tool.func
        wrapped = getattr(tool, "__wrapped__", None)  # ``functools.wraps`` on a partial
        if wrapped is None:
            return [target]
        # A bound owner is what runs; copied wrapper metadata can name another instance.
        return [target, wrapped] if unbound else [wrapped, target]
    names = ("__wrapped__", "func", "_func", "__self__")
    if inspect.ismethod(tool):  # decorated, its ``__wrapped__`` is a plain function that knows no tool
        names = ("__self__", *names[:3])
    return [t for t in (getattr(tool, name, None) for name in names) if t is not None]


def action_approval_risk(tool: Any, arguments: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """The risk level at which this call of *tool* asks for approval, or ``None`` if it does not ask.

    Reads ``approval_actions``, described at :class:`~praisonaiagents.tools.base.BaseTool`,
    from the tool or from the tool that a bound method, ``functools.partial``,
    ``functools.wraps`` function or ``@tool`` wrapper stands for.
    """
    chains: List[List[Any]] = [[tool]]
    for _ in range(32):  # more than any real tool has
        if not chains:
            return None
        chain = chains.pop()
        levels = getattr(chain[-1], "approval_actions", None)
        if isinstance(levels, str):  # one name
            levels = (levels,)
        if isinstance(levels, (Mapping, list, tuple, set, frozenset)):
            break
        chains += [[*chain, inner] for inner in reversed(_stands_for(chain[-1]))]
    else:
        return None

    def fold(action: Any) -> Any:
        return action.strip().lower().replace("-", "_") if isinstance(action, str) else None

    if not isinstance(levels, Mapping):  # names without a level
        levels = dict.fromkeys(levels, "high")
    levels = {fold(name): level for name, level in levels.items()}
    given = [v for k, v in (arguments or {}).items() if bare_argument_name(k).lower() == "action"]
    risks = [levels.get(fold(action), "high") for action in _called_actions(chain, given)]
    risks = [r if r in _RISK_LEVELS else "high" for r in risks if r is not None]
    return max(risks, key=_RISK_LEVELS.index, default=None)


def run_coroutine_safely(
    coro: Awaitable[T], 
    timeout: Optional[float] = None
) -> T:
    """
    Run a coroutine safely, handling both sync and async contexts.
    
    This function detects if an event loop is already running and uses a
    ThreadPoolExecutor as a fallback to avoid RuntimeError. It respects
    timeout semantics consistently across both code paths.
    
    Args:
        coro: The coroutine to execute
        timeout: Timeout in seconds. None means indefinite wait.
        
    Returns:
        The result of the coroutine
        
    Raises:
        TimeoutError: If the operation times out
        Any exception raised by the coroutine
    """
    # Delegate to the single shared bridge, which copies contextvars across the
    # worker thread, surfaces the coroutine's errors unchanged, and enforces the
    # timeout consistently. ``timeout <= 0`` here means "no timeout".
    from ..utils.async_bridge import run_coroutine_from_any_context

    effective_timeout = timeout if (timeout is not None and timeout > 0) else None
    return run_coroutine_from_any_context(coro, timeout=effective_timeout)