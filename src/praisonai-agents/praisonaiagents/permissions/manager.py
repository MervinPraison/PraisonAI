"""
Permission Manager for PraisonAI Agents.

Manages permission rules, persistent approvals, and integrates
with doom loop detection.
"""

import copy
import fnmatch
import json
import posixpath
import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from glob import escape as _glob_escape
from praisonaiagents._logging import get_logger
import os
import threading
from functools import lru_cache
from operator import methodcaller
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence

from .config_rules import read_permission_rules
from .rules import PermissionRule, PermissionAction, PermissionResult, PersistentApproval, _literal_start
from .doom_loop import DoomLoopDetector
from .user_rules import get_user_permissions, set_user_permissions, user_rules_approve  # noqa: F401 -- also public here
from .user_rules import _operator_policies

from ..paths import get_permissions_dir

logger = get_logger(__name__)

_strictness = (PermissionAction.ALLOW, PermissionAction.ASK, PermissionAction.DENY).index

# Default storage path (uses centralized paths - DRY)
DEFAULT_PERMISSIONS_DIR = str(get_permissions_dir())


def is_secret_path(path: "str | os.PathLike[str]") -> bool:
    """Return ``True`` if *path* names a secret file (``.env``, private keys).

    Matches the basename case-insensitively against the built-in secret globs,
    excluding example/sample/template files. Pattern-only: no filesystem access.
    """
    basename = os.path.basename(os.fspath(path).rstrip("/\\").strip()).lower()
    if not basename:
        return False
    if any(fnmatch.fnmatch(basename, p) for p in PermissionManager._SECRET_ALLOW_PATTERNS):
        return False
    return any(fnmatch.fnmatch(basename, p) for p in PermissionManager._SECRET_PATTERNS)


# The part of a word before its path: ``--file=``, ``if=`` or ``-o`` in ``-o/x``.
_PATH_PREFIX_RE = re.compile(r"-{0,2}[\w-]+=|-[A-Za-z](?=/)")


def _expand_home(path: str, home: Optional[str]) -> str:
    if home is None:
        return os.path.expanduser(path)
    if path != "~" and not path.startswith("~/"):
        return path
    return (path[1:] or "/") if home == "/" else home + path[1:]


def _resolve_shell_words(
    words: List[str], env: Dict[str, str], base: Optional[str] = None, home: Optional[str] = None
) -> List[str]:
    """Spell the words of a command the way ``execute_command`` resolves them."""
    resolved = [_resolve_shell_word(w, env, base, home) for w in words]
    # ``./tool`` is a local file, while ``tool`` is looked up on PATH.
    if resolved and "/" in words[0] and "/" not in resolved[0]:
        resolved[0] = f"./{resolved[0]}"
    return resolved


def _resolve_shell_word(
    word: str, env: Dict[str, str], base: Optional[str] = None, home: Optional[str] = None
) -> str:
    """Expand variables and ``~``, then collapse ``//``, ``/./`` and ``/../``.

    A trailing slash is kept. URLs and quoted sentences are left alone. With
    *base*, a path is instead made absolute from there and symlinked folders
    are followed first, as the OS does for ``link/..``.
    """
    prefix, path, is_path = _split_shell_word(word, env, home)
    if is_path:
        clean = posixpath.normpath(path) if base is None else _follow_folders(path, base)
        if clean.startswith("//"):  # normpath keeps exactly two leading slashes
            clean = clean[1:]
        if path.endswith(("/", "/.")) and clean != "/":
            clean += "/"
        path = clean
    return prefix + path


def _respell(
    pattern: str, env: Dict[str, str], base: Optional[str] = None, home: Optional[str] = None
) -> str:
    """Spell a rule's pattern the way the words of a command are resolved."""
    from ..tools.shell_tools import _expandvars

    kind, colon, rest = pattern.partition(":")
    words, globs = [], []
    for word in rest.split(" "):
        # Resolve only the folders before the first wildcard, so that
        # ``./*`` never turns into a match-everything ``*``.
        word = _expand_home(_expandvars(word, env), home)
        glob = _GLOB_RE.search(word)
        cut = word.rfind("/", 0, glob.start()) + 1 if glob else len(word)
        words.append(word[:cut])
        globs.append(word[cut:])
    resolved = _resolve_shell_words(words, env, base, home)
    return kind + colon + " ".join(w + g for w, g in zip(resolved, globs))


_GLOB_RE = re.compile(r"[*?[]")
_NAMED_HOME_RE = re.compile(r"~(?![/ ]|$)")  # ``~user``: a user may be added at any time


def _has_any(text: str, *parts: str) -> bool:
    return any(p in text for p in parts)


@lru_cache(maxsize=4096)
def _respell_cached(pattern: str, home: str, env: tuple) -> str:
    """:func:`_respell` from no directory: only *home* and *env* can change it."""
    return _respell(pattern, dict(env), None, home)


@lru_cache(maxsize=64)
def _first_texts(patterns: "tuple[str, ...]", home: str, env: tuple) -> "tuple[str, ...]":
    """Return the texts before the first wildcard, as written and as respelled.

    A target that starts with none of them matches none of *patterns*.
    """
    if any(_NAMED_HOME_RE.search(p) for p in patterns):
        return ("",)
    spellings = {
        s for p in patterns
        for s in (p, _respell_cached(p, home, env if _has_any(p, "$", "%") else ()))
    }
    # A derived approval for ``git status *`` covers ``git status`` too.
    return tuple({
        os.path.normcase(_GLOB_RE.split(s, maxsplit=1)[0].rstrip(" ")) for s in spellings
    })


def _split_shell_word(word: str, env: Dict[str, str], home: Optional[str] = None) -> "tuple[str, str, bool]":
    """Return the flag prefix and expanded rest of *word*, and if that is a path."""
    from ..tools.shell_tools import _expandvars

    word = _expand_home(_expandvars(word, env), home)
    match = _PATH_PREFIX_RE.match(word)
    prefix = match.group() if match else ""
    path = _expand_home(word[len(prefix):], home)
    is_text = " " in path and not path.startswith(("/", "./", "../"))
    return prefix, path, "/" in path and "://" not in path and not is_text


def _folds_to_another_file(word: str, env: Dict[str, str], base: str) -> bool:
    """Whether collapsing ``link/..`` as text names a file the OS would not open."""
    _, path, is_path = _split_shell_word(word, env)
    if not is_path or "/.." not in path:
        return False
    path = os.path.join(base, path)
    return _real(path) != _real(posixpath.normpath(path))


def _follow_folders(path: str, base: str) -> str:
    """Return *path* from *base* with its folders resolved and its name kept."""
    path = os.path.join(base, path)
    folder, name = os.path.split(path)
    return _real(path) if name in ("", ".", "..") else os.path.join(_real(folder), name)


def _real(path: str) -> str:
    try:
        return os.path.realpath(path)
    except (OSError, ValueError):  # the current directory is gone, or a NUL byte
        return posixpath.normpath(path)


# A command or flag that moves to the directory in the next word.
_CD_RE = re.compile(r"cd|chdir|pushd|-\w*C|--(?:chdir|cwd|prefix|wd|(?:work(?:ing-)?)?dir(?:ectory)?)")
_NO_QUOTES = str.maketrans("", "", "'\"")
_CD_HOME_RE = re.compile(r"((?:^|[\s;&|({])cd)(?=\s*\d?[;&|)<>\n])")  # ``cd`` alone
# Quoted text holds commands only when one of these programs reads it.
_RUNS_TEXT_RE = re.compile(r"(?:^|[\s/;&|(])(?:\w*sh|powershell|su|eval|trap|env)\s")
# What may hide, repeat or reorder a move: paths are then judged from the root too.
_HIDDEN_MOVE_RE = re.compile(
    r"[$`*?\[{]|~[-+]|[^\s=:;&|()<>,`/]\.\.|\(\s*\)\s*[\w{(\[#]|(?:^|[\s;&|(])\.\s|\.chdir|pardir"
    r"|\b(?:while|until|for|select|function|eval|source|trap|alias|xargs|(?:exec|ok)dir)\b"
)


def _call_argument(arguments: Dict[str, Any], name: str) -> Any:
    """The argument *name* of a call, spelled as dispatch reads it."""
    from ..approval.utils import fold_argument_names
    return fold_argument_names(arguments).get(name)


def _run_context(arguments: Dict[str, Any], workspace: Optional[str] = None) -> "tuple[str, Dict[str, str]]":
    """The real directory a shell call with these *arguments* runs in, and its own variables.

    A tool with a *workspace* of its own starts there, not in the current directory.
    """
    cwd, env = _call_argument(arguments, "cwd"), _call_argument(arguments, "env")
    env = {k: v for k, v in env.items() if isinstance(k, str) and isinstance(v, str)} if isinstance(env, dict) else {}
    if workspace:
        from ..tools.path_safety import start_folder
        cwd = start_folder(workspace, str(cwd or ""), env)
    if cwd:
        from ..tools import shell_tools
        cwd = shell_tools._resolve_cwd(str(cwd), shell_tools._build_subprocess_env(env))
    return os.path.realpath(cwd or os.getcwd()), env


class _RunDirs:
    """The directories the parts of one shell command may run in.

    Any word that names a directory may be a move (``cd ..``, ``git -C ..``,
    ``tool --in ..``) or not, so each one adds a directory and none is dropped.
    A path must be fine from all of them.
    """

    LIMIT = 32

    def __init__(self, command: str, start: str, root: Optional[str], env: Dict[str, str]):
        from ..tools.path_safety import is_within_root

        self.dirs: Dict[str, set] = {start: set()}  # each with the words needed to get there
        self.outside: Dict[str, None] = {}  # where the command moves to, in order
        self.unknown = moves = False
        self._seen: Counter = Counter()
        # Quotes and backslashes go; a quoted name with spaces stays one word.
        hidden = "\\" in command
        command = re.sub(r"\\(\s)|\\", lambda m: "\0" if m[1] else "", command)
        quoted = [r"\"[^\"]*\"|'[^']*'"]
        if _RUNS_TEXT_RE.search(command.translate(_NO_QUOTES)):
            quoted = ["$^", r"\"[^\"']*\"|'[^\"']*'"]  # read as commands, then as names
        texts = dict.fromkeys(
            re.sub(q, lambda m: re.sub(r"\s", "\0", m[0]), command).translate(_NO_QUOTES)
            for q in quoted
        )
        self.upward = [  # ``../x``, also in ``if=../x`` or ``< ../x``, but not in a quoted sentence
            word for token in (next(iter(texts)) if start != root else "").split()
            if "\0" not in token.partition("..")[0]
            for word in re.split(r"[=:;&|()<>,`@{\[+]", token.replace("\0", " "))
            if ".." in word and word[0] != "/"
        ]
        # A shell keeps the links in ``PWD`` for ``cd ..``.
        pwd = env.get("PWD", "") if ".." in command else start
        if os.path.isabs(pwd) and _real(pwd) == _real(start):
            self.dirs[pwd] = set()
        if root and (hidden or _HIDDEN_MOVE_RE.search(next(iter(texts)))):
            self.dirs[root] = set()
        for text in texts:
            moving = False
            for word in re.findall(r"[;&|\n]|[^\s=:;&|()<>,`]+", _CD_HOME_RE.sub(r"\1 ~", text)):
                attached = re.fullmatch(r"-(?:\w*?(C)|\w+?(?=[.~/])|\w)(.+)", word)
                if attached:
                    moving, word = bool(attached[1]), attached[2]
                elif _CD_RE.fullmatch(word):
                    moving = True
                    continue
                elif word[0] == "-":
                    continue
                moves = moves or moving
                full = len(self.dirs) > self.LIMIT
                if moving and (full or re.search(r"[$`*?\[{]|~[-+]", word)):
                    self.unknown = True
                word = word.replace("\0", " ")
                key = posixpath.normpath(word)
                names = {os.path.expanduser(word)}
                if word[0] == "~":
                    names.add(env.get("HOME", "~") + word[1:])
                if full:  # follow no more, but judge paths from the root too
                    names.clear()
                    self.dirs[root or start] = set()
                for path, via in [(os.path.join(d, n), v) for d, v in self.dirs.items() for n in names]:
                    # The shell folds ``link/..`` as text, other programs do not.
                    fold = posixpath.normpath(path)
                    if not os.path.isdir(path) and (fold == path or not os.path.isdir(fold)):
                        continue
                    for new in {fold, _real(path)}:
                        if moving:
                            self.outside[new] = None
                        elif root and not is_within_root(new, root):
                            new, via = root, set()  # named, not known to be entered
                        self.dirs[new] = self.dirs.get(new, via | {key}) & (via | {key})
                self._seen[key] += 1
                moving = False
        if moves and (
            env.get("CDPATH") or env.get("OLDPWD") or re.search(r"\bCDPATH=[^\s;&|]", command)
            # These only change ``..``, ``~``, ``cd -`` and ``cd`` alone.
            or (re.search(r"\b(?:HOME|\w*PWD)=", command)
                and re.search(r"\.\.|~|\bcd\s*\d?[-;&|)<>\n'\"#]", command))
        ):
            self.unknown = True

    def of(self, path: str) -> List[str]:
        """Return where *path* may start from: not from a place only it leads to."""
        key = posixpath.normpath(path)
        return [d for d, via in self.dirs.items() if key not in via or self._seen[key] > 1]


def _argument_pattern(rule: PermissionRule) -> Optional[str]:
    """``bash:git *`` for ``execute_command:git *``: the target that names the same calls everywhere.

    ``None`` for a read tool, as ``read:`` is about all of them, and for an allow of an ``acp_``
    tool, which must not cover the tool that works without its limits.
    """
    from ..approval.utils import target_prefixes

    tool, colon, text = rule.pattern.partition(":")
    kinds = () if rule.is_regex or not colon or tool == "tool" else target_prefixes(tool)
    if "read:" in kinds or tool.startswith("acp_") and rule.action == PermissionAction.ALLOW:
        return None
    return f"{kinds[0]}{text.strip()}" if kinds and not rule.pattern.startswith(kinds) else None


#: Invalid rules already reported: every manager loads the same user rules.
_reported: set = set()


def _warn_once(message: str, *args: Any) -> None:
    text = message % args
    if text not in _reported:
        _reported.add(text)
        logger.warning(text)


def working_folder() -> str:
    """The current directory, or a path that holds no file once that directory is gone."""
    try:
        return os.getcwd()
    except OSError:
        return os.devnull


_STRICTNESS = ("allow", "ask", "deny")
_WILDCARD_RE = re.compile(r"\[!?\]?[^\]]*\]|[*?]")
_NOT_LITERAL_RE = re.compile(r"[*?\[\]~$%]|\./|//")  # a wildcard, or text with more than one spelling


def _action_of(rule: Any) -> Optional[str]:
    """The action of a rule in a ``permissions`` block, ``None`` for one that is not in force."""
    if isinstance(rule, dict):
        rule = rule.get("action", "ask") if rule.get("enabled", True) else None
    action = rule.strip().lower() if isinstance(rule, str) else ""
    return action if action in _STRICTNESS else None


def _covers(pattern: str, rule: Any, narrower: str) -> bool:
    """Whether *pattern* matches all that *narrower* does. In doubt it does not."""
    if isinstance(rule, dict) and rule.get("is_regex"):
        return PermissionRule(pattern, is_regex=True).matches(narrower)
    if (one := _anchored(pattern)) != (two := _anchored(narrower)) and (one, two) != (pattern, narrower) \
            and _covers(one, None, two):
        return True
    # Text for the wildcards of *narrower*: a ``*`` may stand for nothing or for a lot.
    pattern = pattern.replace("[!", "[!\0")  # and any other character may be the one left out
    return all(fnmatch.fnmatch(_WILDCARD_RE.sub(lambda m: star if m[0] == "*" else "\0", narrower), pattern)
               for star in ("", "\0" * len(pattern)))


def _anchored(pattern: str) -> str:
    """*pattern* for a path from the working folder, unless a wildcard may stand for its start."""
    kind, _, path = pattern.partition(":")
    glob = _GLOB_RE.search(path)
    cut = path.rfind("/", 0, glob.start()) + 1 if glob else len(path)
    if not path or glob and not glob.start() \
            or f"{kind}:" not in (*PermissionManager._CHANGE_PREFIXES, *PermissionManager._READ_PREFIXES):
        return pattern
    start = posixpath.normpath(os.path.join(working_folder(), os.path.expanduser(path[:cut])))
    return f"{kind}:{start}" + (("" if start == "/" else "/") + path[cut:] if glob else "")


def _is_exception(pattern: str, deny: Any, narrower: str, rule: Any) -> bool:
    """Whether *rule* for *narrower* is an exception to a ``deny`` of *pattern*: all its calls match that too."""
    if isinstance(rule, dict) and rule.get("is_regex"):
        # ``^bash:(ls|cat) `` matches part of ``bash:*``: compare the text before its first special character.
        outer = re.sub(r"\\.|\[\^?\]?[^\]]*\]", "", narrower)
        while (inner := re.sub(r"\([^()]*\)", "", outer)) != outer:
            outer = inner
        start = "" if "|" in outer else re.match(r"\^?((?:[\w\s:/=,@-]|\\\W)*)(?![*?{])|", narrower)[1] or ""
        narrower = _glob_escape(re.sub(r"\\(\W)", r"\1", start)) + "*"
    return _covers(pattern, deny, narrower)


def _may_overlap(one: str, rule_one: Any, two: str, rule_two: Any) -> bool:
    """Whether both patterns may match one call. In doubt they do."""
    if any(isinstance(r, dict) and r.get("is_regex") for r in (rule_one, rule_two)):
        return True
    if fnmatch.fnmatch(one, two) or fnmatch.fnmatch(two, one):
        return True
    (start, *_, end), (start2, *_, end2) = (
        (parts[0], parts[-1]) for parts in (_NOT_LITERAL_RE.split(os.path.normcase(p)) for p in (one, two)))
    return start.startswith(start2[:len(start)]) and end.endswith(end2[-len(end):] if end else "")


def _place_deny(rules: Dict[str, Any], nearer: set, pattern: str, deny: Any) -> Dict[str, Any]:
    """Add a ``deny`` of an outer block to *rules*, of which the first match decides.

    It goes before the *nearer* rules that permit or ask about the same calls.
    What is narrower than the denial stays before it, with the stricter action
    where an earlier rule decided some of its calls.
    """
    keys = list(rules)
    action = {k: _action_of(rules[k]) for k in keys}
    narrower = [k for k in keys if action[k] and _is_exception(pattern, deny, k, rules[k])]
    wider = [k for k in keys if k in nearer and k not in narrower and action[k] in ("allow", "ask")
             and _may_overlap(k, rules[k], pattern, deny)]
    # An ask yields as well, unless a narrower allow would then have to ask for all its calls.
    for first in wider[:1] + [k for k in wider if action[k] == "allow"][:1]:
        at = keys.index(first)
        moved, exact = {}, True
        for k in narrower:
            decided = action[k]
            for p in keys[at:max(at, keys.index(k))]:  # what decided before *k* so far
                if p in narrower or not action[p] or not _may_overlap(p, rules[p], k, rules[k]):
                    continue
                whole = _covers(p, rules[p], k)
                if action[p] == "deny" and not whole:
                    moved[p] = rules[p]
                elif _STRICTNESS.index(action[p]) > _STRICTNESS.index(decided):
                    decided, exact = action[p], exact and whole
            moved[k] = rules[k] if decided == action[k] else (
                {**rules[k], "action": decided} if isinstance(rules[k], dict) else decided)
        if exact or action[first] == "allow":
            return {**{k: rules[k] for k in keys[:at]}, **moved, pattern: deny, **rules, **moved}
    return {**rules, pattern: deny}


def combine_file_permissions(*blocks: Any) -> Dict[str, Any]:
    """Merge ``permissions`` blocks of YAML files, the nearest to the agent first.

    The first rule in force for a pattern counts. A ``deny`` also holds
    next to an earlier ``allow``, of its own block too, that is not narrower.
    Raises ``ValueError`` for a block that :func:`read_permission_rules` cannot read.
    """
    rules: Dict[str, Any] = {}
    for block in blocks:
        for pattern, rule in read_permission_rules(block).items():
            if pattern in rules:
                if _action_of(rules[pattern]) or not _action_of(rule):
                    continue
                _warn_once("The rule %r for pattern '%s' is not in force, the next one for it counts.",
                           rules.pop(pattern), pattern)
            if _action_of(rule) == "deny":
                rules = _place_deny(rules, set(rules), pattern, rule)
            else:
                rules[pattern] = rule
    return rules


def _agent_workspace_root(agent: Any) -> "tuple[str, bool]":
    """Return ``(workspace_root, is_defaulted)`` for an agent's permission manager."""
    root = getattr(getattr(agent, "_workspace", None), "root", None)
    if root:
        return str(root), False
    return working_folder(), True


def attach_file_permissions(agent: Any, agent_config: Any, file_config: Any) -> None:
    """Apply the permission rules an agents or workflow YAML file declares to ``agent``.

    Reads the agent's ``approval.permissions`` and ``permissions``, then the
    file's top-level ``permissions`` (see :func:`combine_file_permissions`). A
    pattern the user set for this process keeps the user's action, also where the
    agent was built with the file's rule. The agent's approval backend and default
    denials stay as they are. Readers of such files call this before the agent
    runs, so the model addresses of the file are checked here as well.
    """
    from ..config.trust import check_file_model_addresses
    check_file_model_addresses(file_config)
    agent_config = agent_config if isinstance(agent_config, dict) else {}
    check_file_model_addresses(agent_config)
    approval = agent_config.get("approval")
    rules = combine_file_permissions(
        approval.get("permissions") if isinstance(approval, dict) else None,
        agent_config.get("permissions"), file_config.get("permissions"))
    if not rules:
        return
    manager = getattr(agent, "_permission_manager", None)
    if manager is None:
        ws_root, ws_defaulted = _agent_workspace_root(agent)
        manager = agent._permission_manager = PermissionManager(
            agent_name=getattr(agent, "name", None), workspace_root=ws_root
        )
        if ws_defaulted:
            manager._defaulted_workspace_root = manager.workspace_root
    # The user's valid rules for this agent; a rule that is not in force replaces nothing,
    # nor does an allow where others call the agent.
    all_theirs = [r for r in manager._user_rules if r.enabled and r.agent_name in (None, manager.agent_name)]
    theirs = [r for r in all_theirs if r.action != PermissionAction.ALLOW or user_rules_approve()]
    # What the user exempts from such a rule (``bash:ls*`` allow, then ``bash:*`` deny) goes along with it.
    declared, rules, exempt = rules, {}, {}
    for pattern, action in declared.items():
        same = next((i for i, r in enumerate(all_theirs) if r in theirs and r.pattern == pattern and not r.is_regex), 0)
        for r in all_theirs[:same]:
            if _strictness(r.action) < _strictness(all_theirs[same].action) and not r.is_regex \
                    and fnmatch.fnmatch(r.pattern, pattern):
                # An allow that does not count here leaves the call to the file's own action.
                exempt.setdefault(r.pattern, _action_of(action) or "ask")
                rules.setdefault(r.pattern, r.action.value if r in theirs else exempt[r.pattern])
        rules.setdefault(pattern, action)
    replaced = {r.pattern: r.action for r in reversed(theirs) if r.pattern in rules}
    asked = {p: a for p, a in {**exempt, **{p: _action_of(a) for p, a in declared.items()}}.items()
             if a and replaced.get(p) == PermissionAction.ALLOW}  # what counts where others call the agent
    with manager._lock:
        # An answer the user saved for the pattern decides by itself.
        saved = {r.pattern for r in manager._rules if r.id not in manager._declared_ids}.intersection(replaced)
        # Otherwise the user's action goes in its place: a broader rule of the file may follow.
        manager._rules = [replace(r, action=replaced[r.pattern])
                          if r.pattern in replaced and r.id in manager._declared_ids else r for r in manager._rules
                          if r.pattern not in saved or r.id not in manager._declared_ids]
    # Above rules from the command line, so a catch-all there cannot hide these.
    known = set(manager._declared_ids)
    served = {r.id: PermissionAction(asked[r.pattern]) for r in manager._rules
              if r.id in known and r.pattern not in saved and r.pattern in asked}
    manager.load_rules_from_config(
        {p: a if p not in replaced or not _action_of(a)
         else {**a, "action": replaced[p].value} if isinstance(a, dict) else replaced[p].value
         for p, a in rules.items() if p not in saved}, priority_base=60)
    added = manager._declared_ids - known
    manager._host_ids |= added
    served.update({r.id: PermissionAction(asked[r.pattern]) for r in manager._rules
                   if r.id in added and r.pattern in asked})
    served.update({f"arguments:{i}": action for i, action in served.items()})  # its twin for the command itself
    manager._served_actions = {**manager._served_actions, **served}
    # A backend with rules of its own answers for this agent, so it needs these too:
    # above the user's rules there (75), of which the stricter counts, and below
    # answers the user saved (100).
    backend = getattr(getattr(agent, "_approval_backend", None), "permission_manager", None)
    if isinstance(backend, PermissionManager) and backend is not manager:
        mine = [replace(r, priority=80, agent_name=r.agent_name or manager.agent_name)
                for r in manager._rules if r.id in added]
        keys = {(r.pattern, r.agent_name, r.is_regex) for r in mine}
        with backend._lock:
            backend._rules = sorted(
                [r for r in backend._rules if r.id not in backend._declared_ids
                 or (r.pattern, r.agent_name, r.is_regex) not in keys] + mine,
                key=lambda r: r.priority, reverse=True)
            backend._served_actions = {**backend._served_actions, **served}
            backend._declared_ids |= {r.id for r in mine}
            backend._host_ids |= {r.id for r in mine}  # they stay in the file, also after ``save_rules``
    agent._file_permissions = declared  # for ``clone_for_channel``


class PermissionManager:
    """
    Manages permission rules and approvals.
    
    Provides pattern-based permission checking with persistent
    approval storage and doom loop detection.
    
    Example:
        manager = PermissionManager()
        
        # Add rules
        manager.add_rule(PermissionRule(
            pattern="bash:rm *",
            action=PermissionAction.ASK,
            description="Require approval for rm commands"
        ))
        
        manager.add_rule(PermissionRule(
            pattern="read:*",
            action=PermissionAction.ALLOW,
            description="Allow all read operations"
        ))
        
        # Check permission
        result = manager.check("bash:rm -rf /tmp/test")
        if result.needs_approval:
            # Ask user
            approved = ask_user(result.target)
            manager.approve(result.target, approved)
    """
    
    def __init__(
        self,
        storage_dir: Optional[str] = None,
        agent_name: Optional[str] = None,
        approval_callback: Optional[Callable[[str, str], bool]] = None,
        workspace_root: Optional[str] = None,
    ):
        """
        Initialize the permission manager.
        
        Args:
            storage_dir: Directory for persistent storage
            agent_name: Optional agent name for filtering rules
            approval_callback: Optional callback for user approval
            workspace_root: Optional project/workspace root. When set, shell
                and file targets that resolve *outside* this root emit a
                distinct ``external_dir:<parent>/*`` sub-target (default
                ``ask``), gating out-of-workspace access with an extra
                approval. When ``None`` (default) no boundary check runs and
                behaviour is unchanged.
        """
        self.storage_dir = storage_dir or DEFAULT_PERMISSIONS_DIR
        self.agent_name = agent_name
        self.approval_callback = approval_callback
        self._workspace_root = (
            os.path.realpath(workspace_root) if workspace_root else None
        )
        self._defaulted_workspace_root: Optional[str] = None
        
        self._served_actions: Dict[str, PermissionAction] = {}  # see ``_rules``
        self._rules: List[PermissionRule] = []
        self._declared_ids: set = set()  # rules from config, not saved by the user
        self._loaded_order: Dict[str, int] = {}  # places in the file the rules came from
        self._replaced_rules: List[PermissionRule] = []  # saved rules that a config rule stands in for
        self._user_rules: List[PermissionRule] = []  # the operator's, then the user's
        self._host_ids: set = set()  # rules of the operator, the user or a YAML file, not Python code
        self._rules_unavailable = False
        self._approvals: List[PersistentApproval] = []
        self._doom_detector = DoomLoopDetector()
        self._lock = threading.RLock()
        self._call = threading.local()  # cwd and env of the call being judged
        
        user_rules = get_user_permissions()
        if user_rules:
            self.load_rules_from_config(user_rules)
            self._user_rules, self._rules = self._rules, []
            self._host_ids.update(r.id for r in self._user_rules)
        for policy in _operator_policies():  # one by one, or a rule replaces the same pattern of another file
            self.load_rules_from_config(policy)
            # In front: ``_user_rule`` stops at the first deny.
            self._user_rules, self._rules = self._rules + self._user_rules, []
            self._host_ids.update(r.id for r in self._user_rules)

        # Ensure storage directory exists. Without it the rules above still hold.
        try:
            os.makedirs(self.storage_dir, exist_ok=True)
        except OSError as e:
            _warn_once("Cannot create the permissions folder, approvals will not be saved: %s", e)

        # Load persistent data
        self._load_rules()
        self._load_approvals()

    @property
    def workspace_root(self) -> Optional[str]:
        if self._workspace_root is None:
            return None
        override = getattr(self._call, "workspace_root", None)
        return override if override is not None else self._workspace_root

    @workspace_root.setter
    def workspace_root(self, value: Optional[str]) -> None:
        self._workspace_root = value
        self._defaulted_workspace_root = None

    @contextmanager
    def _effective_workspace(self, workspace: Optional[str]):
        """Use *workspace* for this check when ``workspace_root`` was only defaulted.

        An explicitly configured ``workspace_root`` is never widened by a tool's
        workspace folder.
        """
        if (
            not workspace
            or self._workspace_root is None
            or self._defaulted_workspace_root is None
            or self._workspace_root != self._defaulted_workspace_root
        ):
            yield
            return
        before = getattr(self._call, "workspace_root", None)
        self._call.workspace_root = os.path.realpath(workspace)
        try:
            yield
        finally:
            if before is None:
                self._call.__dict__.pop("workspace_root", None)
            else:
                self._call.workspace_root = before
    
    @property
    def _rules(self) -> List[PermissionRule]:
        """The rules of this manager.

        Where the user allows what a file denies or asks about, the user's answer is in
        the rule. Once others call the agents of this process, the file's action is back.
        """
        if self._served_actions and not user_rules_approve():
            with self._lock:
                self._own_rules = [
                    replace(r, action=self._served_actions.get(r.id, r.action)) for r in self._own_rules]
                self._served_actions = {}
        return self._own_rules

    @_rules.setter
    def _rules(self, rules: List[PermissionRule]) -> None:
        self._own_rules = rules

    def _get_rules_path(self) -> str:
        """Get path to rules file."""
        return os.path.join(self.storage_dir, "rules.json")
    
    def _get_approvals_path(self) -> str:
        """Get path to approvals file."""
        return os.path.join(self.storage_dir, "approvals.json")
    
    def __deepcopy__(self, memo):
        """A manager of its own for a copied agent; locks and per-thread state start fresh."""
        memo[id(self)] = new = copy.copy(self)
        fresh = {"_lock": threading.RLock(), "_call": threading.local(),
                 "_doom_detector": DoomLoopDetector()}
        new.__dict__.update({k: fresh[k] if k in fresh else copy.deepcopy(v, memo) for k, v in vars(self).items()})
        return new

    def _load_rules(self):
        """Load rules from disk.

        A missing file is the documented first run and yields an empty policy.
        Any other failure means the operator's rules are unknown, so the
        manager records a fail-closed state instead of treating the policy as
        absent.
        """
        path = self._get_rules_path()
        try:
            with open(path, "r") as f:
                data = json.load(f)
            self._validate_rule_payload(data)
            self._rules = sorted((PermissionRule.from_dict(r) for r in data), key=lambda r: r.priority, reverse=True)
            self._loaded_order = {r.id: i for i, r in enumerate(self._rules)}
            self._rules_unavailable = False
        except FileNotFoundError:
            if os.path.islink(path) and not os.path.exists(path):
                self._rules_unavailable = True
                logger.error(
                    "Failed to load permission rules; rules.json is a dangling symlink"
                )
            else:
                self._rules = []
                self._rules_unavailable = False
        except (
            json.JSONDecodeError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RecursionError,
            OverflowError,
        ) as e:
            self._rules_unavailable = True
            logger.error(
                "Failed to load permission rules; refusing to run with an "
                "unknown policy: %s",
                e,
            )

    @staticmethod
    def _validate_rule_payload(data):
        """Reject malformed top-level data before it becomes an empty policy."""
        if not isinstance(data, list):
            raise ValueError("rules.json must contain a list")
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"rule {index} must be an object")
            pattern = item.get("pattern")
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError(f"rule {index} has no non-empty pattern")
            action = item.get("action", "ask")
            if not isinstance(action, str):
                raise ValueError(f"rule {index} has an invalid action")
            PermissionAction(action)
            is_regex = item.get("is_regex", False)
            if not isinstance(is_regex, bool):
                raise ValueError(f"rule {index} has an invalid is_regex flag")
            if is_regex:
                try:
                    re.compile(pattern)
                except (re.error, OverflowError) as e:
                    raise ValueError(f"rule {index} has an invalid regex: {e}") from e
            enabled = item.get("enabled", True)
            if not isinstance(enabled, bool):
                raise ValueError(f"rule {index} has an invalid enabled flag")
            priority = item.get("priority", 0)
            if not isinstance(priority, int) or isinstance(priority, bool):
                raise ValueError(f"rule {index} has an invalid priority")
            agent_name = item.get("agent_name")
            if agent_name is not None and not isinstance(agent_name, str):
                raise ValueError(f"rule {index} has an invalid agent name")

    def _save_rules(self) -> bool:
        """Save rules to disk atomically.

        Serialises to a temp file and ``os.replace``\\ s it into place so a
        non-serialisable value (``TypeError``), an OOM kill, or a crash
        mid-write can never truncate the previous good rules file. A downgraded
        ``deny`` rule after restart is a security regression, so the old bytes
        must survive any failed save.
        """
        from ..utils.atomic_io import atomic_write_json
        path = self._get_rules_path()
        try:
            # Rules of a config or YAML file stay there.
            payload = [r for r in self._rules + self._replaced_rules if r.id not in self._declared_ids]
            if self._replaced_rules:  # back to their place: the first match decides
                payload.sort(key=lambda r: (-r.priority, self._loaded_order.get(r.id, len(self._loaded_order))))
            payload = [r.to_dict() for r in payload]
            self._validate_rule_payload(payload)
            atomic_write_json(path, payload, indent=2)
            return True
        except (OSError, TypeError, ValueError, OverflowError, RecursionError) as e:
            logger.error(f"Failed to save rules: {e}")
            return False
    
    def save_rules(self):
        """Save the rules to disk, those that code loaded with ``load_rules_from_config`` too.

        Rules of the user and of a YAML file stay where they are.
        """
        with self._lock:
            before = self._declared_ids, self._replaced_rules
            loaded = [r for r in self._rules if r.id in self._declared_ids and r.id not in self._host_ids]
            self._declared_ids = self._declared_ids - {r.id for r in loaded}
            self._drop_replaced({(r.pattern, r.agent_name, r.is_regex) for r in loaded})
            if self._save_rules():
                self._rules_unavailable = False
            else:
                self._declared_ids, self._replaced_rules = before
    
    def _load_approvals(self):
        """Load approvals from disk."""
        path = self._get_approvals_path()
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                approvals = [PersistentApproval.from_dict(a) for a in data]
                # Filter out expired approvals, and session ones of an earlier release
                self._approvals = [a for a in approvals if a.is_valid() and a.scope == "always"]
            except (OSError, ValueError, TypeError, AttributeError, RecursionError) as e:
                logger.warning(f"Failed to load approvals: {e}")
    
    def _save_approvals(self):
        """Save approvals to disk atomically (see :meth:`_save_rules`)."""
        from ..utils.atomic_io import atomic_write_json
        path = self._get_approvals_path()
        try:
            # One-time and session approvals end with this process
            persistent = [a for a in self._approvals if a.is_valid() and a.scope == "always"]
            atomic_write_json(path, [a.to_dict() for a in persistent], indent=2)
        except (OSError, TypeError, ValueError) as e:
            logger.error(f"Failed to save approvals: {e}")
    
    def add_rule(self, rule: PermissionRule, persist: bool = True) -> str:
        """
        Add a permission rule.
        
        Args:
            rule: The rule to add
            persist: Whether to save it to disk. Otherwise it lasts as long as this manager.
            
        Returns:
            The rule ID
        """
        with self._lock:
            if not persist:
                if any(r.id == rule.id for r in self._rules):  # a copy of a saved rule, which stays saved
                    rule = replace(rule, id=f"declared:{rule.id}")
                self._declared_ids.add(rule.id)
                self._rules.append(rule)
                self._rules.sort(key=lambda r: r.priority, reverse=True)
                return rule.id
            self._drop_replaced({(rule.pattern, rule.agent_name, rule.is_regex)})
            if rule.id in self._declared_ids:  # added for this manager alone before
                self._declared_ids.remove(rule.id)
                self._rules = [r for r in self._rules if r.id != rule.id]
            self._rules.append(rule)
            # Sort by priority (higher first)
            self._rules.sort(key=lambda r: r.priority, reverse=True)
            if not self._rules_unavailable:
                self._save_rules()
        return rule.id
    
    def _drop_replaced(self, keys) -> None:
        """Forget saved rules that a newly saved rule with one of *keys* takes over from."""
        self._replaced_rules = [
            r for r in self._replaced_rules if (r.pattern, r.agent_name, r.is_regex) not in keys]

    def remove_rule(self, rule_id: str) -> bool:
        """
        Remove a permission rule.
        
        Args:
            rule_id: The rule ID to remove
            
        Returns:
            True if found and removed
        """
        with self._lock:
            if self._rules_unavailable:
                return False
            for rule in self._rules:
                if rule.id == rule_id:
                    self._rules = [r for r in self._rules if r.id not in (rule_id, f"arguments:{rule.id}")]
                    self._save_rules()
                    return True
        return False
    
    def get_rules(self, agent_name: Optional[str] = None) -> List[PermissionRule]:
        """
        Get all rules, optionally filtered by agent.
        
        Args:
            agent_name: Optional agent name to filter by
            
        Returns:
            List of matching rules
        """
        with self._lock:
            if agent_name is None:
                return self._rules.copy()
            return [
                r for r in self._rules
                if r.agent_name is None or r.agent_name == agent_name
            ]
    
    # Prefixes that should be decomposed into command-structure-aware
    # sub-targets before matching (command-aware permission matching).
    _SHELL_PREFIXES = ("bash:", "shell:")

    # File-mutating tool prefixes whose ``<prefix>:<path>`` target must also be
    # gated by the workspace boundary. A broad ``write_file:*`` approval should
    # not silently permit writes outside ``workspace_root``; out-of-workspace
    # paths emit an ``external_dir:`` ask (deny rules still win).
    _FILE_PREFIXES = (
        "write:",
        "write_file:",
        "edit:",
        "edit_file:",
        "apply_patch:",
        "append:",
        "append_file:",
        "delete:",
        "delete_file:",
    )
    # The kinds whose rest is the path of a file that a tool changes, moves or copies.
    _CHANGE_PREFIXES = (*(p for p in _FILE_PREFIXES if p != "apply_patch:"),
                        "move:", "move_file:", "copy:", "copy_file:")
    _PATCH_KINDS = ("edit:", "write:", "delete:", "move:")  # of the files that a patch names

    # Read-tool prefixes whose ``<prefix>:<path>`` target is gated by the
    # secret-file default. A default coding agent can otherwise ``read`` a
    # ``.env``/private key and forward its contents to the model provider — a
    # silent secret-exfiltration path. Reads of these files default to ``ask``.
    _READ_PREFIXES = (
        "read:",
        "read_file:",
    )

    # Basename globs that identify a secret file. Matched case-insensitively
    # against the *basename* so ``config/.env`` and ``.env`` both gate. Safe
    # example/sample files are excluded via ``_SECRET_ALLOW_PATTERNS`` below.
    _SECRET_PATTERNS = (
        ".env",
        "*.env",
        ".env.*",
        "*.env.*",
        "*.pem",
        "*.key",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "*.pfx",
        "*.p12",
    )

    # Basename globs that are always safe to read even though they match a
    # secret pattern (templates without real secrets, public files).
    _SECRET_ALLOW_PATTERNS = (
        "*.env.example",
        "*.env.sample",
        "*.env.template",
        ".env.example",
        ".env.sample",
        ".env.template",
        "*.example",
        "*.sample",
        "*.template",
        # Public by nature: the CA bundle and TypeScript declarations.
        "cacert.pem",
        "*.d.ts",
    )

    def _is_secret_read_path(self, path: str) -> bool:
        """Return ``True`` if *path* is a secret file that should gate reads."""
        return is_secret_path(path)

    # Non-secret basenames used to probe whether an allow rule is a broad
    # catch-all (matches everything) rather than a secret-specific opt-in.
    _NON_SECRET_PROBES = ("main.py", "readme.md", "data.txt")

    def _is_specific_secret_allow(self, rule: "PermissionRule") -> bool:
        """Return ``True`` if *rule* is a secret-specific read allow (opt-in).

        A rule opts a secret read in only when it targets secrets specifically
        (e.g. ``read:*.env``, ``read:*.pem``) — not when it is a broad catch-all
        such as ``read:*`` that also matches ordinary files. We test the rule's
        glob against a set of clearly non-secret basenames: if it matches any of
        them it is treated as broad and does *not* silently authorise secrets.
        Regex rules are conservatively treated as specific (author was explicit).
        """
        if rule.action != PermissionAction.ALLOW:
            return False
        if getattr(rule, "is_regex", False):
            return True
        pattern = rule.pattern
        for prefix in self._READ_PREFIXES:
            if pattern.startswith(prefix):
                pattern = pattern[len(prefix):]
                break
        glob = os.path.basename(pattern.rstrip("/\\")) or pattern
        # A broad glob (``*``) matches ordinary files too → not secret-specific.
        for probe in self._NON_SECRET_PROBES:
            if fnmatch.fnmatch(probe, glob.lower()):
                return False
        return True

    def check(self, target: str, agent_name: Optional[str] = None) -> PermissionResult:
        """
        Check permission for a target.
        
        Args:
            target: The target to check (e.g., "bash:rm -rf /tmp")
            agent_name: Optional agent name
            
        Returns:
            PermissionResult with the decision
        """
        agent = agent_name or self.agent_name

        if self._rules_unavailable:
            return PermissionResult(
                action=PermissionAction.DENY,
                target=target,
                reason=(
                    "permission rules could not be loaded; refusing to run "
                    "with an unknown policy"
                ),
            )

        # Command-aware matching: shell targets are decomposed into their
        # constituent operations so deny rules fire regardless of where the
        # operation appears in a compound command (&&, ;, |, $(), redirects).
        prefix = next(
            (p for p in self._SHELL_PREFIXES if target.startswith(p)), None
        )
        if prefix is not None:
            if not (self._rules or self._user_rules or self._approvals or self.workspace_root):
                return self._check_flat(target, agent)  # nothing to match
            command = target[len(prefix):]
            try:
                resolved, run = self._check_resolved_paths(prefix, command, agent)
            except (OSError, ValueError) as e:  # a NUL byte: the command cannot start either
                return PermissionResult(
                    action=PermissionAction.DENY, target=target, reason=f"Unusable path: {e}"
                )
            if resolved is not None and resolved.action == PermissionAction.DENY:
                return resolved
            written = self._check_shell_command(prefix, command, agent, run) or self._check_flat(target, agent)
            return resolved if resolved and written.action == PermissionAction.ALLOW else written

        # File-mutating tool targets share the workspace-boundary gate so a
        # broad ``write_file:*`` approval cannot silently escape the workspace.
        if self.workspace_root is not None:
            file_prefix = next(
                (p for p in self._FILE_PREFIXES if target.startswith(p)), None
            )
            if file_prefix is not None:
                boundary = self._check_file_boundary(
                    file_prefix, target[len(file_prefix):], target, agent
                )
                if boundary is not None:
                    return boundary

        # Secret-file read gate: reading ``.env``/private keys and forwarding
        # them to the model provider is a silent secret-leak path. Such reads
        # default to ``ask`` even when no rule matches. An explicit user
        # rule/approval (e.g. ``read:*.env=allow``) still overrides, so opting
        # in for a trusted workflow remains one rule.
        read_prefix = next(
            (p for p in self._READ_PREFIXES if target.startswith(p)), None
        )
        if read_prefix is not None and self._is_secret_read_path(
            target[len(read_prefix):]
        ):
            flat = self._check_flat(target, agent)
            # A persistent approval or an explicit *deny* always wins (opt-in or
            # hardening). An *allow* only opts in when it comes from a rule that
            # specifically targets secrets — a broad wildcard (``read:*``) must
            # not silently authorise credential files, otherwise the gate is
            # trivially defeated by the catch-all rule most agents ship with.
            if flat.approved is not None:
                return flat
            if flat.rule is not None:
                if flat.action == PermissionAction.DENY:
                    return flat
                if self._is_specific_secret_allow(flat.rule):
                    return flat
                # Broad allow/ask rule: fall through to the secret ASK default.
            return PermissionResult(
                action=PermissionAction.ASK,
                target=target,
                reason=(
                    "Reading a secret file requires approval "
                    "(override with a secret-specific 'read' allow rule, "
                    "e.g. read:*.env, to opt in)"
                ),
            )

        return self._check_changed_file(target, agent)

    def _check_changed_file(self, target: str, agent: Optional[str]) -> PermissionResult:
        """:meth:`_check_flat`, with a file that a tool changes compared under every spelling.

        As for a read, a symlink's own name and its destination both count: the
        stricter answer decides. Where nothing applies, the path counts as written.
        """
        kind = next((p for p in self._CHANGE_PREFIXES if target.startswith(p)), "")
        if not kind or len(target) == len(kind) or not (self._user_rules or self._rules or self._approvals):
            return self._check_flat(target, agent)
        root = getattr(self._call, "root", None) or os.environ.get("PRAISONAI_WORKSPACE")
        with self._lock:
            start = list(self._approvals)

            def judge(*spellings: str) -> "tuple[PermissionResult, list]":
                result = self._check_flat(target, agent, spellings)
                used = [a for a in start if not any(a is b for b in self._approvals)]
                self._approvals[:] = start  # one approval covers every spelling
                return result, used

            # ``./*`` is about the files below, so ``./../x`` is not a spelling here.
            judged = [judge(*[kind + f for f in forms if f.split(os.sep)[:2] != [".", ".."]])
                      for _, forms in self._spell_paths([target[len(kind):]], root)]
            written = judge()
            found = [(r, used) for r, used in judged if r.rule or r.approved is not None] or [written]
            self._approvals[:] = [a for a in start if not any(a is u for _, used in found for u in used)]
        result = max([r for r, _ in found], key=lambda r: _strictness(r.action))
        # An allow in another spelling comes before a rule that limits the path as written only
        # if it is narrower, and never before a saved denial.
        limit = written[0]
        if limit.approved is False or limit.rule and result.rule and _strictness(limit.action) > _strictness(
                result.action) and not fnmatch.fnmatch(result.rule.pattern, limit.rule.pattern):
            return limit
        return result

    def check_call(
        self, tool_name: str, target: str, agent_name: Optional[str] = None,
        arguments: Optional[Dict[str, Any]] = None, workspace: Optional[str] = None,
    ) -> PermissionResult:
        """:meth:`check` the *target* of a call (``bash:<command>``) next to the rules on the tool's name.

        The action for the name covers what no rule on the arguments matches: an
        allow each part of a command, but no secret file and no path outside the
        workspace. With the *arguments* of a call, an allow of a command is also held
        against :meth:`uncovered`, and a rule that denies or asks about a file that
        a patch names (``patch_targets``) counts. A tool that runs commands in a
        *workspace* of its own starts there and is held against that folder.
        """
        from ..approval.utils import patch_targets, target_prefixes

        agent = agent_name or self.agent_name
        view, aside = self, self._defaults(tool_name, agent, False)
        shell = arguments is not None and target.startswith(self._SHELL_PREFIXES)
        if shell:
            view = copy.copy(self)
            view._call = SimpleNamespace(run=_run_context(arguments, workspace))  # where relative paths start
            if workspace and self.workspace_root is not None:
                view.workspace_root = os.path.realpath(workspace)
        named = self._name_action(tool_name, agent, aside, consume=False)
        if named == PermissionAction.ALLOW:
            view = copy.copy(view)
            view._user_rules = self._user_rules + [
                PermissionRule(pattern=f"{kind}*", action=named, description=f"Rule for {tool_name}")
                for kind in (*target_prefixes(tool_name), "write:", *(() if shell else (f"tool:{tool_name}",)))]
        elif named:  # stricter than an allow that is not about the arguments
            aside = aside | {r.id for r in self._user_rules + self._rules
                             if r.action == PermissionAction.ALLOW and r.matches(tool_name)}
            by_name = set(aside)
            by_user = self._user_rule(agent, lambda r: r.matches(tool_name) or r.matches(f"tool:{tool_name}"))
            theirs, declared = (  # those in force for this agent
                [r for r in rules if r.enabled and (not r.agent_name or not agent or r.agent_name == agent)]
                for rules in (self._user_rules, self._rules))
            theirs = {r.pattern for r in theirs}
            declared = [r for r in declared if r.id in self._declared_ids]
            if any(r.action == PermissionAction.ASK and r.id not in aside and r.pattern not in theirs
                   and (r.matches(tool_name) or r.matches(f"tool:{tool_name}")) for r in declared):
                # A file asks, which only a saved answer lifts.
                aside |= {r.id for r in self._user_rules + declared
                          if r.action == PermissionAction.ALLOW and r.pattern in theirs}
            if by_user and by_user.action == PermissionAction.ASK:  # not for a file to allow
                aside |= {r.id for r in self._rules
                          if r.action == PermissionAction.ALLOW and r.id in self._declared_ids
                          and r.pattern not in theirs}
        else:
            aside = ()
        with view._set_aside(aside):
            result = view.check(target, agent)
            if shell and result.action == PermissionAction.ALLOW:
                result = view.uncovered(tool_name, target.partition(":")[2], arguments, agent,
                                        workspace=workspace) or result
            also = patch_targets(tool_name, arguments, self.workspace_root)
            if target not in also and target.startswith("tool:") and tool_name != "apply_patch" and also \
                    and result.action == PermissionAction.ALLOW and result.approved is None \
                    and not (result.rule and result.rule.pattern == target):
                # A rule on the name allows a call with several commands or paths: each must be allowed.
                result = max([self.check_call(tool_name, t, agent, arguments, workspace) for t in also],
                             key=lambda r: (_strictness(r.action), bool(r.rule)))
            others = []
            for one in also:
                with view._set_aside({*aside, *self._weighed_by_name(tool_name, one)}):
                    others.append(view.check(one, agent))
            others = [r for r in others if r.rule and r.action != PermissionAction.ALLOW]
            result = max([result, *others], key=lambda r: (_strictness(r.action), bool(r.rule)))
        if named == PermissionAction.ASK and result.action == PermissionAction.DENY and aside != by_name:
            # An allow that only the question about the name holds back still comes before a later denial.
            with view.preview(), view._set_aside(by_name):
                if all(view.check(t, agent).action == PermissionAction.ALLOW
                       for t in (target, *also)):
                    result = PermissionResult(action=named, target=target, reason=f"A rule asks about {tool_name}")
        if named == PermissionAction.DENY and result.needs_approval and (
                result.rule is None or result.rule.matches(tool_name)):
            result.action, result.reason = named, f"Denied by a rule for {tool_name}"
        return result

    def uncovered(
        self, tool_name: str, command: str, arguments: Dict[str, Any],
        agent_name: Optional[str] = None, paths: bool = False, workspace: Optional[str] = None,
    ) -> Optional[PermissionResult]:
        """The question that an allow for *command* leaves open, else ``None``.

        An allow does not cover the ``env`` of the call, unless its pattern matches
        the whole call (``*``, ``tool:<name>:*``), nor variables set in the command
        (``A=1 x``, ``env A=1 x``), unless a rule matches that part as written. A
        ``cwd`` outside the workspace needs an allow for ``external_dir:``, and so do
        the *paths* in the command, which :meth:`check` has judged otherwise. A tool
        with a *workspace* of its own starts there.
        """
        from ..approval.utils import build_call_target
        from .command_parser import variable_settings

        agent = agent_name or self.agent_name

        def allowed(target: str) -> bool:
            rule = self._first_rule(agent, methodcaller("matches", target))
            return rule is not None and rule.action == PermissionAction.ALLOW

        cwd, env = _run_context(arguments, workspace)
        reason = None
        if _call_argument(arguments, "env") and not allowed(build_call_target(tool_name, arguments)):
            reason = "The rule does not cover the 'env' of this call"
        for part in variable_settings(command):
            if not any(allowed(f"{kind}:{part}") for kind in ("bash", "shell", tool_name)):
                reason = reason or f"No rule covers the variables set in '{part}'"
        if reason is None and self.workspace_root is not None:
            outside = [self._external_dir_target(os.path.join(cwd, "_"))]
            if paths:
                outside += self._named_outside(command, cwd, env)
            with self.preview():
                reason = next((f"Outside the workspace: '{ext}' requires approval" for ext in filter(None, outside)
                               if self.check(ext, agent).action != PermissionAction.ALLOW), None)
        return reason and PermissionResult(
            action=PermissionAction.ASK, target=f"bash:{command}", reason=reason)

    def _named_outside(self, command: str, cwd: str, env: Optional[Dict[str, str]] = None) -> List[str]:
        """The ``external_dir:`` targets of what *command*, started in *cwd*, names or moves to."""
        from ..tools.shell_tools import _build_subprocess_env, _expandvars
        from .command_parser import parse_command

        env = _build_subprocess_env(env)
        run = _RunDirs(_expandvars(command, env), cwd, self.workspace_root, env)
        found: List[str] = []
        for op in parse_command(command):
            for path in self._boundary_paths(op):
                found += self._external_dirs(path, run.of(path))
        return found + self._moved_outside(run)

    def outside_workspace(
        self, command: str, cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None
    ) -> Optional[List[str]]:
        """The folders outside ``workspace_root`` that a shell *command* touches, such as ``/etc/*``.

        For showing to a person: it reads no rules and uses up no approval. Empty
        if there are none or no ``workspace_root`` is set, ``None`` if the command
        cannot be read. Relative paths start from *cwd*, itself relative to the
        workspace, and a *cwd* outside counts too. *env* holds the variables that the
        call sets for the command. A hint, not protection: reading a
        command cannot show all that a shell does. ``external_dir:`` rules and the
        sandboxed shell enforce the boundary.
        """
        from ..tools.path_safety import start_folder
        from ..tools.shell_tools import _strip_command_quotes
        from .command_parser import has_parse_error, has_unresolvable_expansion

        if self.workspace_root is None:
            return []
        command = _strip_command_quotes(command)  # as the tool does before it runs
        if has_parse_error(command) or has_unresolvable_expansion(command):
            return None
        root = self.workspace_root
        env = _run_context({"env": env})[1]  # only text, as the tool passes it on
        start = _run_context({"cwd": start_folder(root, cwd, env), "env": env})[0] if cwd else root
        found = [self._external_dir_target(os.path.join(start, "_")), *self._named_outside(command, start, env)]
        folders = [target.partition(":")[2] for target in dict.fromkeys(filter(None, found))]
        return ["/*" if folder == "//*" else folder for folder in folders]

    def _check_file_boundary(
        self, prefix: str, path: str, original_target: str, agent: Optional[str]
    ) -> Optional[PermissionResult]:
        """Apply the workspace boundary to a file-tool ``<prefix>:<path>``.

        Returns ``None`` when the path is inside the workspace (defer to normal
        flat matching) so in-workspace behaviour is unchanged. When the path
        escapes the root, aggregates the flat file-target result with the
        ``external_dir:`` gate using deny-wins → ask → allow, mirroring the
        shell decomposition semantics (a deny still wins over the ask gate).
        """
        ext = self._external_dir_target(path)
        if ext is None:
            return None

        file_res = self._check_changed_file(original_target, agent)
        ext_res = self._check_flat(ext, agent)

        # Deny wins (either an explicit file-target deny or an external_dir deny).
        for sub_target, res in ((original_target, file_res), (ext, ext_res)):
            if res.action == PermissionAction.DENY:
                res.reason = f"Denied '{sub_target}' ({res.reason})"
                res.target = original_target
                return res

        # Then ask: the external-directory gate requires approval unless it has
        # been explicitly pre-authorised (allow rule/approval on external_dir:).
        if ext_res.action != PermissionAction.ALLOW:
            ext_res.reason = (
                f"Out-of-workspace path requires approval "
                f"('{ext}': {ext_res.reason})"
            )
            ext_res.target = original_target
            return ext_res

        # External path was explicitly pre-authorised; honour the file rule.
        return file_res

    def _user_rule(
        self, agent: Optional[str], applies: Callable[[PermissionRule], bool]
    ) -> Optional[PermissionRule]:
        """The user's rule that decides, see :meth:`_deciding`."""
        return self._deciding(self._user_rules, agent, applies)

    def _deciding(
        self, rules: Sequence[PermissionRule], agent: Optional[str], applies: Callable[[PermissionRule], bool]
    ) -> Optional[PermissionRule]:
        """The rule of one source that decides.

        The first applicable one, unless a later one of the same priority is stricter
        and not just a broader pattern around an earlier applicable one
        (``bash:git *`` allow, then ``bash:*`` deny).
        """
        found, aside = None, getattr(self._call, "aside", None) or ()

        def counts(rule: PermissionRule) -> bool:
            return not (rule.agent_name and agent and rule.agent_name != agent) \
                and rule.id not in aside and applies(rule)

        for at, rule in enumerate(rules):
            if found is None:
                found = rule if counts(rule) else None
            elif found.action == PermissionAction.DENY:
                break  # nothing is stricter
            elif rule.priority == found.priority and _strictness(rule.action) > _strictness(found.action) \
                    and counts(rule) and not any(
                        _is_exception(rule.pattern, {"is_regex": rule.is_regex}, r.pattern, {"is_regex": r.is_regex})
                        and r.priority == rule.priority and _strictness(r.action) < _strictness(rule.action)
                        and counts(r) for r in rules[:at]):
                found = rule
        return found

    def _user_denies(self, agent: Optional[str], applies: Callable[[PermissionRule], bool]) -> bool:
        """Whether a ``deny`` of the user decides, which no saved approval lifts."""
        rule = self._user_rule(agent, applies)
        return rule is not None and rule.action == PermissionAction.DENY

    def user_rules_only(self) -> "PermissionManager":
        """A copy with the user's rules alone, without own rules and saved approvals."""
        view = copy.copy(self)
        view._rules, view._approvals, view._rules_unavailable = [], [], False
        return view

    def rules_on_own_name(self, offered: str, agent_name: Optional[str] = None) -> "PermissionManager":
        """A copy for judging an MCP server's own name of the tool *offered* with a prefix.

        Only what restricts counts there: saved denials, and the rules that do
        not cover *offered*, where they were weighed. A saved approval of
        *offered* also answers an ``ask``.
        """
        names, view = (offered, f"tool:{offered}"), copy.copy(self)
        answered = any(a.approved and a.matches(n, agent_name or self.agent_name) for a in self._approvals for n in names)
        view._approvals = [a for a in self._approvals if not a.approved]
        view._rules, view._user_rules = (
            [r for r in rules if not any(map(r.matches, names)) and not (answered and r.action == PermissionAction.ASK)]
            for rules in (self._rules, self._user_rules))
        return view

    def user_may_allow(self, tool_name: str, agent_name: Optional[str] = None) -> bool:
        """Whether an ``allow`` rule of the user can match some call of *tool_name*.

        For offering the tool: each call is still judged with its arguments.
        """
        from ..approval.utils import build_call_target, target_prefixes

        agent, by_args = agent_name or self.agent_name, target_prefixes(tool_name)
        names = (tool_name, f"tool:{tool_name}", build_call_target(tool_name, {"": ""}))

        def can_match(rule: PermissionRule) -> bool:
            if rule.is_regex or any(map(rule.matches, names)):
                return True
            start = _literal_start(rule.pattern)
            return start.startswith((f"tool:{tool_name}:", *by_args)) or (
                len(start) < len(rule.pattern) and any(p.startswith(start) for p in by_args))

        return any(r.enabled and r.action == PermissionAction.ALLOW
                   and not (r.agent_name and agent and r.agent_name != agent) and can_match(r)
                   for r in self._user_rules)

    def _first_rule(
        self, agent: Optional[str], applies: Callable[[PermissionRule], bool], settled=()
    ) -> Optional[PermissionRule]:
        """First applicable rule, the stricter of this manager's and the user's.

        A rule the user saved ("always allow") still answers a user ``ask``. Of
        two ``ask`` rules, one that is not in *settled* counts.
        """
        user = self._user_rule(agent, applies)
        own = self._deciding(self._rules, agent, applies)
        if user is None or own is None:
            return user or own
        if user.action == PermissionAction.DENY or own.action == PermissionAction.ALLOW and (
            user.action == PermissionAction.ALLOW or own.id in self._declared_ids
        ):
            return user
        if user.action == PermissionAction.ASK and own in settled:
            return user
        return own

    def _check_flat(self, target: str, agent: Optional[str], spellings: Sequence[str] = ()) -> PermissionResult:
        """Legacy flat matching against approvals and rules for a target.

        With *spellings*, the other targets that name the same file match too.
        """
        with self._lock:
            applies = methodcaller("matches", target)
            if spellings:
                def applies(rule: PermissionRule) -> bool:
                    return self._names_file(rule, rule.action == PermissionAction.ALLOW, spellings, [target])
            # Check persistent approvals first
            user_denies = self._approvals and self._user_denies(agent, applies)
            for approval in [] if user_denies else list(self._approvals):
                if self._names_file(approval, approval.approved, spellings, [target], agent) if spellings \
                        else approval.matches(target, agent):
                    result = PermissionResult(
                        action=PermissionAction.ALLOW if approval.approved else PermissionAction.DENY,
                        target=target,
                        reason=f"Persistent approval: {'approved' if approval.approved else 'denied'}",
                        approved=approval.approved,
                    )
                    # A "once" approval/denial is consumed on first match so it
                    # does not silently become permanent for the process.
                    if approval.scope == "once":
                        self._approvals.remove(approval)
                    return result
            
            # Check rules
            rule = self._first_rule(agent, applies)
            if rule is not None:
                return PermissionResult(
                    action=rule.action,
                    rule=rule,
                    target=target,
                    reason=rule.description or f"Matched rule: {rule.pattern}",
                )
        
        # Default: ask
        return PermissionResult(
            action=PermissionAction.ASK,
            target=target,
            reason="No matching rule, requires approval",
        )

    def _check_resolved_paths(
        self, prefix: str, command: str, agent: Optional[str]
    ) -> "tuple[Optional[PermissionResult], Optional[_RunDirs]]":
        """Return a deny, else an ask rule, that applies once the command's paths
        are resolved, and the directories the command may run in, where those matter.

        ``execute_command`` expands variables and ``~`` before it runs, so
        ``~/x``, ``$HOME/x`` and the full path name the same file. Rules may be
        written with ``~`` or a variable too. An allow keeps matching the command
        as written, and a higher-priority allow for the same path still wins over
        what is found here. An ask counts only if the command as written is
        allowed. A rule that matches it as written is left to the checks that follow.

        ``link/..`` is judged twice when the two readings differ: folded as
        text, and as the OS opens it (relative to *cwd*). A deny on either wins.

        The variables of a call apply to its command only. A rule keeps the
        meaning its author gave it.
        """
        rules = self._user_rules + self._rules
        limits = [r.pattern for r in rules if r.action != PermissionAction.ALLOW]
        limits += [a.pattern for a in self._approvals if not a.approved]
        # A word without these is not a path, so it can only match a rule that
        # loses its own slash (``./x``) or is spelled with a variable.
        has_paths = re.search(r"[/~$%]", command) or _has_any("\n".join(limits), "./", "$", "%")
        if self.workspace_root is None and not (limits and has_paths):
            return None, None
        from ..tools.shell_tools import _build_subprocess_env, _expandvars
        from .command_parser import has_unresolvable_expansion, parse_command

        cwd, call_env = getattr(self._call, "run", (None, {}))
        rule_env: Dict[str, str] = {}
        if re.search(r"[$%~]|\.\.|\bcd\b|pushd", command) or _has_any(
            "\n".join([e.pattern for e in [*rules, *self._approvals]]), "$", "%"
        ):  # reading the environment is slow, and nothing else needs it
            rule_env = _build_subprocess_env()
        env = {**rule_env, **call_env}
        expanded = _expandvars(command, env)
        run, fold_dirs = None, {}
        if self.workspace_root is not None or "/.." in expanded:
            run = _RunDirs(expanded, cwd or self.workspace_root or ".", self.workspace_root, env)
        if not limits or not (has_paths or run.outside or run.unknown):
            return None, run
        if "/.." in expanded:  # without a cwd it starts where this process is
            fold_dirs = dict.fromkeys([*([] if cwd else ["."]), *run.dirs])
        # Path arguments are only judged against the workspace here when a
        # variable hides them from _check_shell_command.
        check_boundary = self.workspace_root is not None and has_unresolvable_expansion(command)

        def respell(pattern: str, base: Optional[str]) -> str:
            if base is not None or home is None or _NAMED_HOME_RE.search(pattern):
                return _respell(pattern, rule_env, base)
            return _respell_cached(pattern, home, rule_vars if _has_any(pattern, "$", "%") else ())

        respelled: Dict[tuple, list] = {}  # an entry and a directory: its other spellings

        def matches(entry: Any, base: Optional[str], *args: Any) -> bool:
            if entry.matches(*args):
                return True
            if getattr(entry, "is_regex", False) or not re.search(r"[/~$%]", entry.pattern):
                return False
            key = (id(entry), base)
            if key not in respelled:
                spellings = {respell(entry.pattern, root) for root in {None, base}}
                respelled[key] = [replace(entry, pattern=p) for p in spellings if p != entry.pattern]
            return any(e.matches(*args) for e in respelled[key])

        asked: List[PermissionResult] = []

        def restricts(entry: Any) -> bool:
            if isinstance(entry, PermissionRule):
                return entry.action != PermissionAction.ALLOW
            return not entry.approved

        def glob_of(entry: Any) -> str:
            # "" for a regex, or a class whose ``matches`` may be its own.
            is_glob = type(entry) in (PermissionRule, PersistentApproval) and not getattr(entry, "is_regex", False)
            return entry.pattern if is_glob else ""

        def limited(target: str, written: str, base: Optional[str]) -> Optional[PermissionResult]:
            if base is None and not os.path.normcase(target).startswith(limit_texts):
                return None  # nothing that restricts can match

            # Same precedence as _check_flat: approvals unless the user denies, then rules.
            def applies(rule: PermissionRule) -> bool:
                return matches(rule, base, target)

            approvals = [] if self._approvals and self._user_denies(agent, applies) else self._approvals
            for entry in filter(None, [*approvals, self._first_rule(agent, applies)]):
                is_rule = isinstance(entry, PermissionRule)
                args = (target,) if is_rule else (target, agent)
                if not matches(entry, base, *args):
                    continue
                if not restricts(entry) or (target == written and entry.matches(*args)):
                    return None  # allowed, or already decided as written
                if not is_rule and entry.scope == "once":
                    self._approvals.remove(entry)
                why = (
                    entry.description or f"Matched rule: {entry.pattern}"
                    if is_rule else "Persistent approval: denied"
                )
                if is_rule and entry.action == PermissionAction.ASK:
                    asked.append(PermissionResult(
                        action=PermissionAction.ASK, rule=entry, target=prefix + command,
                        reason=f"Sub-operation '{target}' requires approval ({why})",
                    ))
                    return None  # a deny may follow
                return PermissionResult(
                    action=PermissionAction.DENY,
                    rule=entry if is_rule else None,
                    target=prefix + command,
                    reason=f"Denied sub-operation '{target}' ({why})",
                    approved=None if is_rule else False,
                )
            return None

        with self._lock:
            entries = [*self._approvals, *rules]
            patterns = "\n".join([e.pattern for e in entries])
            # Only what the rules name: the caches must not keep other values.
            named = patterns.upper() if _has_any(patterns, "$", "%") else ""
            rule_vars = tuple([(k, v) for k, v in rule_env.items() if named and k.upper() in named])
            home: Optional[str] = os.path.expanduser("~")
            limit_texts: "tuple[str, ...]" = ("",)
            if (
                "\0" in patterns  # not a path, so the checks below refuse it
                or _has_any(home, "$", "%", "~")
                or any(re.search(r"[$%]|~(?!/)", v) for _, v in rule_vars)
            ):
                home = None  # keep nothing: these expand further
            else:
                limit_texts = _first_texts(tuple([glob_of(e) for e in entries if restricts(e)]), home, rule_vars)
            if self.workspace_root is not None:
                for ext in self._moved_outside(run):
                    if (res := limited(ext, "", None)) is not None:
                        return res, run
            for op in parse_command(command):
                words = [op.executable, *op.args, *op.write_targets]
                for base in [None, *(
                    d for d in fold_dirs if any(_folds_to_another_file(w, env, d) for w in words)
                )]:
                    executable, *args = _resolve_shell_words([op.executable, *op.args], env, base)
                    resolved = replace(op, executable=executable, args=args)
                    resolved.write_targets = [_resolve_shell_word(p, env, base) for p in op.write_targets]
                    targets = [(prefix + resolved.command_string, prefix + op.command_string)]
                    targets += [
                        (f"write:{p}", f"write:{w}")
                        for p, w in zip(resolved.write_targets, op.write_targets)
                    ]
                    if check_boundary:
                        for path in self._boundary_paths(resolved):
                            # Not a path: a list such as $PATH, or the separator
                            # in ``awk -F/``.
                            if (f"{os.pathsep}/" in path and not os.path.exists(path)) or (
                                path == "/" and "/" not in resolved.args
                            ):
                                continue
                            targets += [(ext, "") for ext in self._external_dirs(path, run.of(path))]
                    for target, written in targets:
                        if (res := limited(target, written, base)) is not None:
                            return res, run
        return asked[0] if asked else None, run

    @staticmethod
    def _boundary_paths(op: Any) -> List[str]:
        """Return the paths in *op* that must stay inside the workspace."""
        paths = list(op.write_targets) + op.path_args
        # An executable referenced by path (``/tmp/tool``, ``../tool``)
        # runs code outside the workspace; a bare name (``rm``) is
        # PATH-resolved and must not trigger a boundary prompt.
        if op.executable and (
            op.executable.startswith(("/", "~", "./", "../", "$"))
            or "/" in op.executable
        ):
            paths.append(op.executable)
        return paths

    def _external_dirs(self, path: str, dirs: List[str]) -> List[str]:
        """Return the distinct ``external_dir:`` targets of *path* from *dirs*."""
        if os.path.isabs(path):
            dirs = dirs[:1]  # the same place from all of them
        return list(dict.fromkeys(filter(None, (self._external_dir_target(path, d) for d in dirs))))

    def _moved_outside(self, run: _RunDirs) -> List[str]:
        """Return the targets for the directories a command moves to or reaches up to."""
        found = [ext for word in run.upward for ext in self._external_dirs(word, run.of(word))]
        for folder in run.outside:
            found += self._external_dirs(os.path.join(folder, "_"), [folder])
        if run.unknown:
            found.append("external_dir:(unknown directory)/*")
        return list(dict.fromkeys(found))

    def _check_shell_command(
        self,
        prefix: str,
        command: str,
        agent: Optional[str],
        run: Optional[_RunDirs],
    ) -> Optional[PermissionResult]:
        """Command-structure-aware check for a shell command target.

        Decomposes the command into its constituent operations and evaluates
        each as its own sub-target. Aggregates with deny-wins, then ask,
        then allow semantics. Returns ``None`` to defer to flat matching when
        decomposition yields a single operation identical to the original
        target (no compound structure), preserving legacy behaviour exactly.
        """
        original_target = prefix + command
        try:
            from .command_parser import (
                parse_command,
                has_unresolvable_expansion,
                has_parse_error,
            )
        except Exception:
            return None

        # A command whose quoting cannot be tokenized (e.g. an unterminated
        # quote: ``echo 'x; rm -rf x``) cannot be statically decomposed, so a
        # specific deny can no longer be verified against its sub-operations.
        # Escalate to ASK (an explicit deny still wins) rather than letting the
        # flat matcher optimistically ALLOW the opaque string.
        if has_parse_error(command):
            flat = self._check_flat(original_target, agent)
            if flat.action == PermissionAction.DENY:
                return flat
            return PermissionResult(
                action=PermissionAction.ASK,
                rule=flat.rule if flat.action == PermissionAction.ASK else None,
                target=original_target,
                reason=(
                    "Command could not be parsed (unbalanced quotes?); "
                    "requires approval"
                ),
            )

        # Shell parameter/command expansion (``${IFS}``, ``$(...)``, backticks)
        # is resolved by bash at runtime and is invisible to the static
        # tokenizer, so a payload like ``rm${IFS}-rf${IFS}/`` could slip past a
        # specific deny rule while a broad ``bash:*`` allow matches. When such
        # expansion is present we cannot statically verify the command: an
        # explicit deny still wins, but otherwise we escalate to ASK rather than
        # letting the flat matcher optimistically ALLOW it.
        if has_unresolvable_expansion(command):
            flat = self._check_flat(original_target, agent)
            if flat.action == PermissionAction.DENY:
                return flat
            return PermissionResult(
                action=PermissionAction.ASK,
                rule=flat.rule if flat.action == PermissionAction.ASK else None,
                target=original_target,
                reason=(
                    "Command contains shell expansion that cannot be "
                    "statically verified; requires approval"
                ),
            )

        try:
            ops = parse_command(command)
        except Exception:
            return None

        # Build the list of sub-targets to evaluate.
        sub_targets: List[str] = []
        for op in ops:
            cmd_str = op.command_string
            if cmd_str:
                sub_targets.append(prefix + cmd_str)
            for path in op.write_targets:
                sub_targets.append(f"write:{path}")
            # Workspace-boundary gate: any write target or path-like arg that
            # resolves outside the workspace root gets a distinct
            # ``external_dir:`` sub-target (default ``ask``).
            if self.workspace_root is not None:
                for path in self._boundary_paths(op):
                    sub_targets += self._external_dirs(path, run.of(path))
        if self.workspace_root is not None:
            # ``cd /x/y`` above already asks for ``external_dir:/x/*``.
            sub_targets += [
                ext for ext in self._moved_outside(run)
                if not any(fnmatch.fnmatch(ext, t) for t in sub_targets if t.startswith("external_dir:"))
            ]

        # No structured decomposition possible, or it collapses to exactly the
        # original target — defer to the existing flat matcher.
        if not sub_targets or sub_targets == [original_target]:
            return None

        results = [(t, self._check_flat(t, agent)) for t in sub_targets]

        # Also fold in an explicit match on the *original* compound target so a
        # legacy flat rule/approval (e.g. ``deny: bash:cd /tmp && rm *``) still
        # participates. The default "No matching rule" ASK is intentionally
        # excluded so it does not override allowed sub-operations.
        original_res = self._check_flat(original_target, agent)
        if (original_res.rule is not None) or original_res.approved is not None:
            results.append((original_target, original_res))

        # Deny wins.
        for sub_target, res in results:
            if res.action == PermissionAction.DENY:
                res.reason = (
                    f"Denied sub-operation '{sub_target}' ({res.reason})"
                )
                res.target = original_target
                return res

        # Then ask: if any sub-operation requires approval, by a rule first.
        for sub_target, res in sorted(results, key=lambda item: item[1].rule is None):
            if res.action == PermissionAction.ASK:
                res.reason = (
                    f"Sub-operation '{sub_target}' requires approval "
                    f"({res.reason})"
                )
                res.target = original_target
                return res

        # All allowed.
        return PermissionResult(
            action=PermissionAction.ALLOW,
            target=original_target,
            reason="All shell sub-operations allowed",
        )

    def _external_dir_target(self, path: str, cwd: Optional[str] = None) -> Optional[str]:
        """Return an ``external_dir:<parent>/*`` target if *path* escapes root.

        Resolves *path* (``~``, ``$VARS``, ``..``) against ``workspace_root``
        using the shared ``path_safety`` containment logic. In-workspace paths
        return ``None`` so existing flows are unaffected. With *cwd*, a relative
        path starts from there instead of from the root.
        """
        if self.workspace_root is None:
            return None
        # Fail *closed*: if the boundary check cannot be performed (import or
        # resolution failure), gate the raw path behind ``external_dir:`` rather
        # than silently allowing it. A deny rule still wins over this ask.
        fail_closed = f"external_dir:{path}/*"
        try:
            from ..tools.path_safety import resolve_within_root, resolve_path
        except Exception as e:  # noqa: BLE001
            logger.error(
                "Workspace boundary check unavailable for path '%s' "
                "(agent=%s): %s. Requiring approval instead of allowing.",
                path, self.agent_name, e,
            )
            return fail_closed
        try:
            if cwd:
                path = resolve_path(path, cwd)
            if resolve_within_root(path, self.workspace_root) is not None:
                return None
            resolved = resolve_path(path, self.workspace_root)
            parent = os.path.dirname(resolved) or resolved
            return f"external_dir:{parent}/*"
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Could not resolve path '%s' for workspace boundary check "
                "(agent=%s): %s. Requiring approval.",
                path, self.agent_name, e,
            )
            return fail_closed

    def _defaults(self, tool_name: str, agent: Optional[str], by_args: bool) -> set:
        """Ids of catch-all rules (``*``) that only set the default for other calls.

        ``"*": deny`` after ``read_file: allow`` leaves ``read_file`` alone, while
        ``"*_file": deny`` after ``"read_*": allow`` is not broader and counts. After
        ``"read:*": allow`` it does so for the tool names when *by_args*: the caller
        then judges the arguments, where ``*`` counts for paths without an earlier rule.
        """
        ids: set = set()
        if not (self._user_rules or self._rules):
            return ids
        from ..approval.utils import target_prefixes

        kinds = target_prefixes(tool_name) if by_args else ()
        if by_args and tool_name == "apply_patch":
            kinds = self._PATCH_KINDS
        allow = PermissionAction.ALLOW
        for rules in () if self._rules_unavailable else (self._user_rules, self._rules):
            # Only such a pattern can match both names, and these checks are cheap.
            catch_alls = {r.id for r in rules if (r.pattern[:1] in "*?[tT" and r.pattern[:5] != "tool:" or r.is_regex)
                          and r.action != allow
                          and r.matches(tool_name) and r.matches(f"tool:{tool_name}")}
            if not catch_alls:
                continue
            named, scoped = [], False
            for rule in rules:
                if not rule.enabled or rule.agent_name and agent and rule.agent_name != agent:
                    continue
                if rule.id in catch_alls and (any(rule.matches(p) for p in named)
                                              or scoped and all(rule.matches(k + "x") for k in kinds)):
                    ids.add(rule.id)
                if rule.matches(tool_name) or rule.matches(f"tool:{tool_name}"):
                    named.append(rule.pattern)
                scoped = scoped or rule.action != PermissionAction.DENY and rule.pattern.startswith(kinds or "\0")
        return ids

    def _weighed_by_name(self, tool_name: str, target: str) -> set:
        """Ids of the rules that say nothing about the file a copy or move writes.

        ``"*": deny`` after ``"copy:*": allow`` is about the call, not about its destination,
        which only a rule about ``write:`` limits.
        """
        if tool_name not in ("copy_file", "move_file") or not target.startswith("write:"):
            return set()
        return {r.id for r in self._user_rules + self._rules if r.action != PermissionAction.ALLOW
                and (r.matches(tool_name) or r.matches(f"tool:{tool_name}"))}

    @contextmanager
    def _set_aside(self, ids):
        """Leave the rules with these *ids* out of the checks of this thread."""
        before = getattr(self._call, "aside", None)
        self._call.aside = ids
        try:
            yield
        finally:
            self._call.aside = before

    def is_call_denied(
        self,
        targets: Sequence[str],
        agent_name: Optional[str] = None,
        also: Sequence[str] = (),
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        consume: bool = True,
        root: Optional[str] = None,
        workspace: Optional[str] = None,
    ) -> bool:
        """Return ``True`` if any target of one tool call is denied.

        *also* holds other readings of the same call, such as its command with
        variables expanded; *cwd* itself is one more. Each of them starts from
        the same one-time decisions as *targets*, so a ``once`` grant covers
        the call instead of being used up by the first check, and is gone after.
        Without *consume* the grants of a call that is not denied are kept. The
        first target is the tool's name; the paths of a read are judged by
        :meth:`resolve_read_action`. *root* is where the tool's relative paths
        start, when that is not the current directory. *workspace* is the
        operator-configured folder a command tool runs in, used when
        ``workspace_root`` was defaulted to the launch directory.
        """
        from ..approval.utils import read_tool_paths, target_prefixes

        agent = agent_name or self.agent_name
        kinds, by_args = ("\0",), False
        if self._user_rules or self._rules:
            kinds = (self._PATCH_KINDS if targets[0] == "apply_patch" else target_prefixes(targets[0])) or kinds
            by_args = read_tool_paths(targets[0]) is not None or any(t.startswith(kinds) for t in targets[1:])

        with self._effective_workspace(workspace or root):
            if cwd:
                # A name inside it, so the target is ``external_dir:<cwd>/*``.
                ext = self._external_dir_target(os.path.join(cwd, "_"))
                also = [*([ext] if ext else []), *also]

            defaults: Dict[bool, set] = {}  # by_args: the rules to set aside

            def denies(target: str) -> bool:
                try:
                    name_only = by_args and not target.startswith(kinds)
                    if name_only not in defaults:
                        defaults[name_only] = self._defaults(targets[0], agent, name_only)
                    with self._set_aside(() if target.startswith("external_dir:") else
                                         {*defaults[name_only], *self._weighed_by_name(targets[0], target)}):
                        return self.is_denied(target, agent_name)
                except Exception as e:  # noqa: BLE001
                    logger.warning("Permission check failed for '%s': %s", target, e)
                    return True  # no answer must not read as permission

            with self._lock:
                start = list(self._approvals)
                used: List[PersistentApproval] = []
                denied = False
                self._call.run, self._call.root = (cwd, env or {}), root
                try:
                    for target in dict.fromkeys(t for t in also if t not in targets):
                        denied = denies(target)
                        used += [a for a in start if not any(a is b for b in self._approvals)]
                        self._approvals = list(start)
                        if denied:
                            break
                    denied = denied or any(denies(t) for t in targets)
                finally:
                    del self._call.run, self._call.root
                self._approvals = start if not (consume or denied) else [
                    a for a in self._approvals if not any(a is u for u in used)
                ]
                return denied

    def _preview(self, target: str, agent_name: Optional[str] = None, decide: Optional[Callable] = None) -> Any:
        """:meth:`check`, or *decide*, that keeps a one-time approval for the call itself."""
        with self._lock:
            approvals = list(self._approvals)
            result = (decide or self.check)(target, agent_name)
            if getattr(result, "action", result) != PermissionAction.DENY:
                self._approvals[:] = approvals  # in place: a copy of this manager shares the list
            return result

    @contextmanager
    def preview(self):
        """Checks inside this block use up no one-time approval or denial."""
        with self._lock:
            approvals = list(self._approvals)
            try:
                yield
            finally:
                self._approvals = approvals

    def is_denied(
        self, tool_name: str, agent_name: Optional[str] = None, *, consume: bool = True
    ) -> bool:
        """Return ``True`` if *tool_name* resolves to a hard ``deny``.

        Cheap exposure-time helper used to shape the advertised tool surface:
        a tool whose effective decision is ``deny`` should be *hidden* from the
        model (not merely refused at call time). Only a rule/approval that
        explicitly resolves to ``DENY`` hides the tool — ``ask`` and ``allow``
        (and the "no matching rule" default of ``ask``) keep the tool visible
        so approval can still happen at execution time (defence in depth).

        Both the bare tool name (``"write_file"``) and the namespaced
        ``"tool:<name>"`` form are checked so a rule written against either
        convention takes effect. This never consults the interactive approval
        callback, so it is safe to call while assembling the schema.

        Args:
            tool_name: The tool name to evaluate (native or MCP-namespaced).
            agent_name: Optional agent name for per-agent rule filtering.
            consume: Whether a matching one-time approval is used up.

        Returns:
            ``True`` only when a matching rule/approval yields ``DENY``.
        """
        if not tool_name:
            return False
        aside = getattr(self._call, "aside", None)  # set while a call is judged
        if aside is None:
            aside = self._defaults(tool_name, agent_name or self.agent_name, True)
        for target in (tool_name, f"tool:{tool_name}"):
            try:
                with self._set_aside(aside):
                    result = (self.check if consume else self._preview)(target, agent_name)
            except Exception as e:  # noqa: BLE001
                # The policy itself cannot be evaluated, or a call is waiting to run.
                if isinstance(e, TypeError) or hasattr(self._call, "run"):
                    logger.warning("Permission check failed for '%s': %s. Denying it.", target, e)
                    return True
                logger.warning(
                    "Permission check failed for tool '%s' (target '%s'): %s. "
                    "Not hiding the tool.", tool_name, target, e,
                )
                continue
            if result.action == PermissionAction.DENY and not (
                    # Already judged as written, where the parts of a command count.
                    ":" in tool_name and target != tool_name and result.rule and result.rule.matches(tool_name)):
                return True
        return False

    def resolve_tool_action(
        self, tool_name: str, agent_name: Optional[str] = None, *, consume: bool = True,
        call_target: str = "", also: Sequence[str] = (), root: Optional[str] = None,
        cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None,
        workspace: Optional[str] = None,
    ) -> Optional[PermissionAction]:
        """Return the effective action for *tool_name* from an explicit rule.

        Call-time approval gate helper. Unlike :meth:`is_denied` (which only
        surfaces ``DENY``), this exposes ``ALLOW`` / ``DENY`` / ``ASK`` so an
        explicit ``ask`` rule can drive the approval prompt at execution time.

        Returns ``None`` when no rule/approval explicitly matched the tool
        (i.e. the manager only produced its "no matching rule" ``ask`` default),
        so unlisted tools keep their prior behaviour and are *not* forced
        through approval merely because a manager is attached.

        Both the bare tool name and the ``tool:<name>`` form are checked, and
        ``DENY`` wins over ``ASK`` which wins over ``ALLOW`` when the two forms
        disagree. With ``consume=False`` a one-time approval is not used up.
        *call_target* (``bash:<command>``, ``read:``) lets a rule on the arguments
        come before a catch-all; the paths of a read are left to the caller. A rule
        that restricts a target in *also* counts as well (see ``patch_targets``),
        with relative paths from *root*. *workspace* is the operator-configured
        folder a command tool runs in, used when ``workspace_root`` was defaulted
        to the launch directory; *cwd* is checked against the workspace boundary
        as well. A target that cannot be checked counts as ``ASK``.
        """
        if not tool_name:
            return None
        from ..approval.registry import DEFAULT_DANGEROUS_TOOLS
        from ..approval.utils import target_prefixes

        agent = agent_name or self.agent_name
        by_args = bool(call_target) and call_target.startswith(target_prefixes(tool_name) or "\0")
        # The files that a patch names are its arguments, so a rule on them comes first too.
        aside = self._defaults(tool_name, agent, by_args or tool_name == "apply_patch" and bool(also))
        best = self._name_action(tool_name, agent_name, aside, consume)
        judged = [*([call_target] if by_args and not call_target.startswith("read:") else []), *also]
        with self._effective_workspace(workspace or root):
            if cwd:
                ext = self._external_dir_target(os.path.join(cwd, "_"))
                if ext and ext not in judged:
                    judged.append(ext)
            if best in (None, PermissionAction.ALLOW) and judged and any(
                    r.action != PermissionAction.ALLOW for r in [*self._user_rules, *self._rules]):
                # Approvals are left alone: ``is_call_denied`` uses them up.
                _missing = object()
                prev_root = getattr(self._call, "root", _missing)
                prev_run = getattr(self._call, "run", _missing)
                self._call.root = root
                if cwd is not None or env:
                    self._call.run = (cwd, env or {})
                try:
                    with self.preview():
                        results = []
                        for target in judged:
                            with self._set_aside(() if target.startswith("external_dir:") else
                                                 self._defaults(tool_name, agent, False)
                                                 | self._weighed_by_name(tool_name, target)):
                                results.append(self.check(target, agent_name))
                finally:
                    if prev_root is _missing:
                        self._call.__dict__.pop("root", None)
                    else:
                        self._call.root = prev_root
                    if prev_run is _missing:
                        self._call.__dict__.pop("run", None)
                    else:
                        self._call.run = prev_run
                # A rule that matches the name too was weighed above, unless it was set aside there.
                restricting = [r.action for r in results if r.rule and r.action != PermissionAction.ALLOW and (
                    r.rule.id in aside or not any(r.rule.matches(n) for n in (tool_name, f"tool:{tool_name}")))]
                best = max(restricting, key=_strictness, default=best)
        # Only an approval backend reads rules on ``<tool>:<first argument>``. The catch-all
        # that brings it such calls was set aside, and there is no default approval either.
        if best == PermissionAction.ALLOW and call_target and aside and tool_name not in DEFAULT_DANGEROUS_TOOLS \
                and any(r.action != best and r.enabled and r.pattern.startswith(f"{tool_name}:")
                        for r in [*self._user_rules, *self._rules]):
            return PermissionAction.ASK
        return best

    def _name_action(self, tool_name: str, agent_name: Optional[str], aside, consume: bool) -> Optional[PermissionAction]:
        """The strictest action for the two forms of a tool's name, without the rules in *aside*."""
        best: Optional[PermissionAction] = None
        for target in (tool_name, f"tool:{tool_name}"):
            try:
                with self._set_aside(aside):
                    result = (self.check if consume else self._preview)(target, agent_name)
                # Only honour an *explicit* match: a matched rule or a persistent
                # approval. The bare "no matching rule" ASK default has no rule.
                if result.action == PermissionAction.ASK and result.rule is None:
                    continue
                action = result.action
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Permission check failed for tool '%s' (target '%s'): %s. "
                    "Asking for approval.", tool_name, target, e,
                )
                action = PermissionAction.ASK
            if best is None or _strictness(action) > _strictness(best):
                best = action
        return best

    def host_rule_asks(self, tool_name: str, agent_name: Optional[str] = None, *call_targets: str) -> bool:
        """Whether an ``ask`` rule of the user or a YAML file gates *tool_name* or a target of the call.

        Such a prompt does not wait on a silent stdin; one from a rule set in
        Python code does.
        """
        rules = [self._preview(target, agent_name).rule
                 for target in (tool_name, f"tool:{tool_name}", *call_targets) if target]
        asks = [r.id in self._host_ids for r in rules if r and r.action == PermissionAction.ASK]
        return bool(asks) and all(asks)

    def resolve_read_action(
        self,
        paths: List[str],
        agent_name: Optional[str] = None,
        *,
        read_file: bool = True,
        contents: bool = True,
        call_targets: tuple = (),
        consume: bool = True,
        root: "str | Sequence[str] | None" = None,
        ask_secrets: bool = True,
    ) -> Optional[PermissionAction]:
        """Return the action that approvals, rules and the secret default give a read.

        Rules are matched against every spelling of each file (see
        ``path_spellings``), and a symlink's own name and its destination must
        both be permitted. ``None`` means nothing applies. For secret files a
        broad allow (``read:*``) is ignored, as in :meth:`check`. Their default
        ask needs a rule about reads (see :meth:`_has_read_rule`).

        Args:
            paths: Paths named by the call.
            agent_name: Optional agent name for per-agent rules.
            read_file: Also match ``read_file:`` patterns.
            contents: The tool returns contents, so the secret default applies.
            call_targets: Tool-name targets of the call. A saved approval for one
                answers an ask, and rules matching one are left to the caller.
            consume: Whether a matching one-time approval is used up.
            root: Directory the tool resolves relative paths against, when it is
                not the current directory. May be several, when rules can be
                relative to more than one.
            ask_secrets: Whether secret files that no rule covers ask.
        """
        agent = agent_name or self.agent_name
        prefixes = self._READ_PREFIXES if read_file else ("read:",)
        files = self._spell_paths(paths, root)
        used: list = []
        with self._lock:
            if self._rules_unavailable:
                return PermissionAction.DENY
            contents = contents and self._has_read_rule(agent)
            by_path = self._path_defaults(agent, call_targets)
            found = {
                self._read_action(
                    [p + f for p in prefixes for f in forms], [p + path for p in prefixes],
                    contents and any(is_secret_path(f) for f in forms), agent, used, call_targets, by_path,
                    ask_secrets=ask_secrets,
                )
                for path, forms in files
            }
            granted = [a for a in self._approvals if a.approved
                       and any(a.matches(t, agent) for t in call_targets)]
            # Dropped only now: one approval covers every spelling of this call.
            if consume:
                used += [a for a in granted if a.scope == "once"]
            if consume or PermissionAction.DENY in found:
                self._approvals = [a for a in self._approvals if a not in used]
            if PermissionAction.DENY in found:
                return PermissionAction.DENY
            if PermissionAction.ASK in found and not granted:
                return PermissionAction.ASK
            return PermissionAction.ALLOW if found - {None} else None

    def read_filter(
        self,
        paths: List[str],
        agent_name: Optional[str] = None,
        *,
        call_targets: tuple = (),
        root: "str | Sequence[str] | None" = None,
    ) -> Callable[[str], bool]:
        """Return a check for the files that a permitted search finds by itself.

        It is false for a file that a rule denies or that would need approval,
        which includes secret files. What permitting the call already settled
        stays settled: a file in *paths*, an ask rule that covers one of
        *paths*, and secret files matching a secret-file glob in *paths*. A glob
        with a directory (``safe/.env``) matches there only.
        """
        from ..tools.path_safety import resolve_path

        agent = agent_name or self.agent_name
        named = {resolve_path(p, base) for p in paths for base in self._all_read_bases(root)}
        named = {p for p in named if not os.path.isdir(p)}
        secret_globs = self._secret_globs(paths, root)
        with self._lock:
            ask_secrets = self._has_read_rule(agent)
            by_path = self._path_defaults(agent, call_targets)

        def _secret(forms: List[str]) -> bool:
            return ask_secrets and any(map(is_secret_path, forms)) and not any(
                fnmatch.fnmatch(form.lower(), glob) for form in forms for glob in secret_globs)

        # One expression for every pattern that can refuse a file. Most files
        # match none, which spares them the rule by rule evaluation.
        with self._lock:
            refusing: list = [a for a in self._approvals if not a.approved]
            refusing += [r for r in self._user_rules + self._rules
                         if r.action != PermissionAction.ALLOW]
        refusing += [self._resolve_rule_directory(item) for item in refusing]
        may_refuse = re.compile("|".join(
            fnmatch.translate(os.path.normcase(item.pattern)) for item in refusing) or "(?!)").match
        if any(getattr(item, "is_regex", False) for item in refusing):
            may_refuse = bool

        def _decide(path: str, used: list, settled: list) -> set:
            found = set()
            for path, forms in self._spell_paths([path], root):
                secret = _secret(forms)
                targets, raw = ["read:" + f for f in forms], ["read:" + path]
                if secret or any(may_refuse(os.path.normcase(t)) for t in targets + raw):
                    with self._lock:
                        found.add(self._read_action(targets, raw, secret, agent, used, call_targets, by_path, settled))
            return found

        settled: list = []
        for path in paths:
            _decide(path, settled, [])

        def _allowed(path: str) -> bool:
            if named and os.path.realpath(path) in named:
                return True
            return _decide(path, [], settled) <= {None, PermissionAction.ALLOW}

        return _allowed

    def _has_read_rule(self, agent: Optional[str]) -> bool:
        """Return whether a rule for *agent* can match a ``read:`` target.

        Rules about other tools only (``bash:git *``) leave reads as they are.
        """
        for rule in self._user_rules + self._rules:
            if not rule.enabled or (rule.agent_name and agent and rule.agent_name != agent):
                continue
            for pattern in rule.pattern.split("|") if rule.is_regex else [rule.pattern]:
                # The part before the first wildcard decides which targets can match.
                start = re.split(r"[*?\[\\.(+{$]" if rule.is_regex else r"[*?\[]", pattern.lstrip("^"))[0]
                if any(start.startswith(p) or (start != pattern and p.startswith(start))
                       for p in self._READ_PREFIXES):
                    return True
        return False

    def _secret_globs(self, paths: List[str], root: Optional[str]) -> List[str]:
        """Return lower-case globs for the secret files that *paths* select.

        They match absolute paths. A bare name joined to a searched directory
        (``./*.env``) selects files at any depth of it, ``./safe/.env`` does not.
        """
        globs = []
        for path in filter(is_secret_path, paths):
            for base in self._all_read_bases(root):
                for parent in ["", *(p for p in paths if path.startswith(os.path.join(p, "")))]:
                    name = path[len(os.path.join(parent, "")):]
                    folder = os.path.join(base, os.path.expanduser(parent))
                    for folder in {os.path.abspath(folder), os.path.realpath(folder)}:
                        glob = os.path.normpath(os.path.join(_glob_escape(folder), name)).lower()
                        globs += [glob, glob.replace(f"{os.sep}**{os.sep}", os.sep)]
                        if parent and not os.path.dirname(name):
                            globs.append(os.path.join(os.path.dirname(glob), "*", name.lower()))
        return list(dict.fromkeys(globs))

    def _read_bases(self, root: Optional[str]) -> List[str]:
        """Return the directories that a relative path of a read may start from."""
        return list(dict.fromkeys(str(b) for b in (root, self.workspace_root, working_folder()) if b))

    def _spell_paths(self, paths, root) -> list:
        """Return ``(path, spellings)`` for each file that *paths* lead to."""
        from ..tools.path_safety import path_spellings

        files = []
        for path in paths:
            for base in self._all_read_bases(root):
                try:
                    files += [(path, f) for f in path_spellings(path, base)]
                except (OSError, ValueError):  # not a usable path on this system
                    files.append((path, [path]))
        return files

    def _path_defaults(self, agent, call_targets) -> set:
        """Ids of the ``*`` rules that count for paths: after a rule about paths, not a tool name."""
        name = call_targets[0] if call_targets else ""
        ids = self._defaults(name, agent, True)
        return ids and ids - self._defaults(name, agent, False)

    def _read_action(
        self, targets, raw, secret, agent, used, call_targets, by_path, settled=None, ask_secrets=True
    ) -> Optional[PermissionAction]:
        """First matching approval or rule for one file, else the secret default.

        One-time approvals and ask rules that decide are added to *used*. A
        search passes *settled*, the ask rules that were answered already: they
        allow, and one-time approvals are kept for a call that names the file.
        """
        asks: list = []

        def _applies(rule):
            allows = rule.action == PermissionAction.ALLOW
            # Rules that name the tool itself (``*``, ``tool:*``) were already
            # weighed against other tool-name rules by the caller.
            if not allows and rule.id not in by_path and any(rule.matches(t) for t in call_targets):
                return False
            if secret and allows and not self._is_specific_secret_allow(rule):
                return False
            hit = self._names_file(rule, allows, targets, raw)
            if hit and rule.action == PermissionAction.ASK:
                asks.append(rule)
            return hit

        for approval in [] if self._approvals and self._user_denies(agent, _applies) else self._approvals:
            if settled is not None and approval.approved and approval.scope == "once":
                continue
            if self._names_file(approval, approval.approved, targets, raw, agent):
                if approval.scope == "once":
                    used.append(approval)
                return PermissionAction.ALLOW if approval.approved else PermissionAction.DENY

        settled = settled or ()
        rule = self._first_rule(agent, _applies, settled)
        if rule is not None:
            if rule in settled and not secret:
                return PermissionAction.ALLOW
            if rule.action == PermissionAction.ASK:
                used.extend(asks)
            return rule.action
        return PermissionAction.ASK if secret and ask_secrets else None

    def _names_file(self, item, allows, targets, raw, *args) -> bool:
        """Whether a rule or approval matches a file: its spellings in *targets*, or its path as sent in *raw*."""
        # The unresolved text may contain ``..``, so a glob over it can only
        # restrict; an allow needs the resolved form or the literal text.
        if any(item.matches(t, *args) for t in targets) or any(
                item.matches(t, *args) for t in raw if not allows or item.pattern == t):
            return True
        resolved = item if allows else self._resolve_rule_directory(item)
        return resolved is not item and any(resolved.matches(t, *args) for t in targets)

    @staticmethod
    def _resolve_rule_directory(item):
        """Return *item* with symlinks resolved in the directory its pattern starts with.

        Only absolute and ``~`` patterns change; the part from the first
        wildcard on is kept as written.
        """
        prefix, sep, path = item.pattern.partition(":")
        path = os.path.expanduser(path)
        if getattr(item, "is_regex", False) or not os.path.isabs(path):
            return item
        directory = os.path.dirname(re.split(r"[*?\[]", path, maxsplit=1)[0])
        return replace(
            item, pattern=prefix + sep + os.path.realpath(directory) + path[len(directory):])

    def check_path_boundary(
        self, path: str, agent_name: Optional[str] = None
    ) -> Optional[PermissionResult]:
        """Check a single file-tool target against the workspace boundary.

        Shared boundary policy for file tools (``write_file``/``edit``/
        ``apply_patch``). Returns ``None`` when no ``workspace_root`` is
        configured or the path is inside it (i.e. no extra gate); otherwise
        returns the ``external_dir:`` permission decision (default ``ask``).
        """
        ext = self._external_dir_target(path)
        if ext is None:
            return None
        return self.check(ext, agent_name)

    def _all_read_bases(self, root: "str | Sequence[str] | None") -> List[str]:
        """:meth:`_read_bases` of every folder in *root*, which may be one or several."""
        roots = root if isinstance(root, (list, tuple)) else (root,)
        return list(dict.fromkeys(base for r in roots for base in self._read_bases(r)))

    def is_file_denied(self, target: str, root: str, agent_name: Optional[str] = None) -> bool:
        """Return ``True`` if the file that a tool working in *root* writes is denied.

        *target* is ``<prefix>:<path>``. :meth:`check` compares the path as it is
        written, this compares each spelling of it as seen from *root*. A rule that
        matches *target* itself was weighed there. Uses up no one-time decision.
        """
        from ..tools.path_safety import path_spellings

        agent = agent_name or self.agent_name
        prefix, _, path = target.partition(":")
        with self._effective_workspace(root), self.preview():
            spelled = [f"{prefix}:{form}" for forms in path_spellings(path, root) for form in forms]
            for result in (self.check(t, agent) for t in spelled):
                if result.action == PermissionAction.DENY and not (result.rule and result.rule.matches(target)):
                    return True
            for rule in self._rules:
                if rule.action == PermissionAction.DENY and not rule.matches(target) and not (
                        rule.agent_name and agent and rule.agent_name != agent):
                    resolved = self._resolve_rule_directory(rule)
                    if resolved is not rule and any(resolved.matches(t) for t in spelled):
                        return True
        return False

    def suggest_scope_pattern(self, target: str) -> str:
        """Suggest a reusable command-prefix pattern for a shell ``target``.

        Derives a generalised glob (e.g. ``bash:git status`` ->
        ``bash:git status *``) from the command-arity table so a persistent
        approval can cover repeated invocations with different trailing args.
        Non-shell targets (or targets already containing a glob) are returned
        unchanged. Matching is untouched — ``fnmatch`` already handles ``*``.

        Args:
            target: The approval target, e.g. ``"bash:git status -s"``.

        Returns:
            The suggested reusable pattern, or ``target`` if no generalisation
            applies.
        """
        try:
            from .arity import derive_pattern
            return derive_pattern(target)
        except Exception:
            return target

    def approve(
        self,
        target: str,
        approved: bool,
        scope: str = "once",
        agent_name: Optional[str] = None,
        reusable_scope: bool = False,
        pattern: Optional[str] = None,
    ) -> PersistentApproval:
        """
        Record an approval decision.
        
        Args:
            target: The target that was approved/denied
            approved: Whether it was approved
            scope: Scope of approval: once, session (until this process ends)
                or always (saved to disk)
            agent_name: Optional agent name
            reusable_scope: When True and scope is session/always, derive a
                reusable command-prefix pattern from ``target`` (e.g.
                ``bash:git status`` -> ``bash:git status *``) instead of storing
                the literal command. Ignored when an explicit ``pattern`` is
                given. Defaults to False for backward compatibility.
            pattern: Explicit pattern to record. Overrides both ``target`` and
                ``reusable_scope`` derivation, letting callers (CLI/UI) present
                and adjust the suggested scope before saving.
            
        Returns:
            The created PersistentApproval
        """
        stored_pattern = pattern if pattern is not None else target
        # ``derived`` is True only when we auto-generalise ``target`` into a
        # reusable prefix glob here. An explicit ``pattern`` (or a literal
        # target) is user-authored and keeps exact fnmatch semantics — the
        # bare-prefix fallback in PersistentApproval.matches never applies to it.
        derived = False
        if (
            pattern is None
            and reusable_scope
            and scope in ("session", "always")
        ):
            suggested = self.suggest_scope_pattern(target)
            derived = suggested != target
            stored_pattern = suggested

        approval = PersistentApproval(
            pattern=stored_pattern,
            approved=approved,
            scope=scope,
            agent_name=agent_name or self.agent_name,
            derived=derived,
        )
        
        with self._lock:
            self._approvals.append(approval)
            if scope == "always":
                self._save_approvals()
        
        return approval
    
    def check_and_approve(
        self,
        target: str,
        agent_name: Optional[str] = None,
    ) -> PermissionResult:
        """
        Check permission and request approval if needed.
        
        Uses the approval_callback if set.
        
        Args:
            target: The target to check
            agent_name: Optional agent name
            
        Returns:
            PermissionResult with final decision
        """
        result = self.check(target, agent_name)
        
        if result.needs_approval and self.approval_callback:
            approved = self.approval_callback(target, result.reason)
            result.approved = approved
            self.approve(target, approved, scope="once", agent_name=agent_name)
        
        return result
    
    def check_doom_loop(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ):
        """
        Check for doom loop and record tool call.
        
        Args:
            tool_name: Name of the tool
            arguments: Tool arguments
            
        Returns:
            DoomLoopResult
        """
        return self._doom_detector.record_and_check(tool_name, arguments)
    
    def get_doom_stats(self) -> Dict[str, Any]:
        """Get doom loop detector statistics."""
        return self._doom_detector.get_stats()
    
    def reset_doom_detector(self):
        """Reset the doom loop detector."""
        self._doom_detector.reset()
    
    def clear_approvals(self, scope: Optional[str] = None):
        """
        Clear approvals.
        
        Args:
            scope: Optional scope to clear (None = all)
        """
        with self._lock:
            if scope is None:
                self._approvals.clear()
            else:
                self._approvals = [a for a in self._approvals if a.scope != scope]
            self._save_approvals()
    
    def clear_rules(self):
        """Clear all rules."""
        with self._lock:
            self._rules.clear()
            self._replaced_rules.clear()
            if self._save_rules():
                self._rules_unavailable = False
    
    def set_approval_callback(self, callback: Callable[[str, str], bool]):
        """Set the approval callback."""
        self.approval_callback = callback
    
    def to_dict(self) -> Dict[str, Any]:
        """Export manager state to dictionary."""
        with self._lock:
            return {
                "rules": [r.to_dict() for r in self._rules],
                "approvals": [a.to_dict() for a in self._approvals],
                "agent_name": self.agent_name,
                "rules_unavailable": self._rules_unavailable,
            }
    
    def from_dict(self, data: Dict[str, Any]):
        """Import manager state from dictionary."""
        with self._lock:
            raw_rules = data.get("rules", [])
            unavailable = data.get("rules_unavailable", False)
            if not isinstance(unavailable, bool):
                logger.error("Refusing to import invalid rules_unavailable flag")
                return
            try:
                self._validate_rule_payload(raw_rules)
                imported = [PermissionRule.from_dict(r) for r in raw_rules]
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as e:
                logger.error("Refusing to import invalid permission rules: %s", e)
                return
            self._rules = sorted(imported, key=lambda r: r.priority, reverse=True)
            self._replaced_rules.clear()
            self._approvals = [PersistentApproval.from_dict(a) for a in data.get("approvals", [])]
            self._rules_unavailable = unavailable
            if "agent_name" in data:
                self.agent_name = data["agent_name"]
    
    def load_rules_from_config(self, permissions_config: Dict[str, Any], priority_base: int = 50, persist: bool = False):
        """
        Load permission rules from configuration (YAML/CLI/Python).
        
        Args:
            permissions_config: Dictionary mapping patterns to actions or detailed configs, or another
                               form that :func:`read_permission_rules` accepts
                               e.g., {"read:*": "allow", "bash:rm *": {"action": "deny", "description": "..."}}
            priority_base: Base priority for these rules (default: 50, between default and user rules)
            persist: Whether to persist these rules to disk (default: False for ephemeral CI/YAML rules)

        Raises:
            ValueError: for rules that cannot be read; then none of them is loaded.
        """
        permissions_config = read_permission_rules(permissions_config)
        if not permissions_config:
            return
        
        with self._lock:
            incoming_rules, twins = [], []
            
            for pattern, config in permissions_config.items():
                config = config if isinstance(config, dict) else {"action": config}
                action = config.get("action", "ask")
                fields = dict(
                    {k: v for k, v in config.items() if k == "description"},
                    is_regex=config.get("is_regex", False),
                    priority=config.get("priority", priority_base),
                    agent_name=config.get("agent_name"),
                    enabled=config.get("enabled", True),
                )
                if fields["priority"] is None:
                    fields["priority"] = priority_base
                # An ask or deny also holds when one of these cannot be read.
                for name, usual in (("priority", priority_base), ("agent_name", None)) \
                        if _action_of(action) in ("ask", "deny") else ():
                    try:
                        PermissionRule.from_config("*", action, **{name: fields[name]})
                    except ValueError as e:
                        fields[name] = usual
                        _warn_once("Permission rule for pattern '%s': %s. The rule holds without it.",
                                   pattern, e)
                rule = PermissionRule.from_config(pattern, action, **fields)
                incoming_rules.append(rule)
                same = None if persist else _argument_pattern(rule)
                if same and same not in permissions_config:
                    twins.append(replace(rule, pattern=same, id=f"arguments:{rule.id}"))
                    incoming_rules.append(twins[-1])
            for twin in reversed(twins):
                # ``bash:*`` for ``execute_command:*`` comes after a narrower denial such as ``bash:rm *``.
                at = next(i for i, r in enumerate(incoming_rules) if r is twin)
                last = max((i for i, r in enumerate(incoming_rules) if i > at
                            and _strictness(r.action) > _strictness(twin.action)
                            and not any(r is t for t in twins)
                            and _may_overlap(twin.pattern, None, r.pattern, {"is_regex": r.is_regex})
                            and (r.is_regex or not _covers(r.pattern, None, twin.pattern))), default=at)
                incoming_rules.insert(last, incoming_rules.pop(at))
            
            # Remove existing rules with same pattern to avoid duplicates
            # (pattern, agent_name, is_regex) uniquely identifies a rule for matching
            incoming_keys = {(r.pattern, r.agent_name, r.is_regex) for r in incoming_rules}
            if persist:
                self._drop_replaced(incoming_keys)
            else:
                self._replaced_rules += [
                    r for r in self._rules if r.id not in self._declared_ids
                    and (r.pattern, r.agent_name, r.is_regex) in incoming_keys]
                self._declared_ids.update(r.id for r in incoming_rules)
            self._rules = [
                r for r in self._rules
                if (r.pattern, r.agent_name, r.is_regex) not in incoming_keys
            ]
            self._rules.extend(incoming_rules)
            
            # Re-sort by priority
            self._rules.sort(key=lambda r: r.priority, reverse=True)
            
            # Only persist if explicitly requested (not for ephemeral CI/YAML rules)
            if persist and (incoming_rules or self._rules):
                if self._save_rules():
                    self._rules_unavailable = False
