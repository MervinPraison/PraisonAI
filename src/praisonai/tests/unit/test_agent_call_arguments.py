"""No source file passes ``Agent`` an argument that ``Agent`` refuses.

``Agent`` raises TypeError for a name that it does not know, so such a call never
works. The scan sees the keywords of a call, and the keys of a dictionary that the same
function builds and passes as ``**name``.
"""
import ast
import inspect
import re
from pathlib import Path

from praisonaiagents import Agent

SRC = Path(__file__).resolve().parents[3]
ACCEPTED = set(inspect.signature(Agent.__init__).parameters) | set(Agent._LEGACY_AGENT_PARAMS)
KNOWN = {
    # Calls Agent only if the installed version accepts the name.
    ("praisonai_code/cli/commands/retrieval.py", "verbose"),
    # Repaired together with ``praisonai tui``.
    ("praisonai_code/cli/features/queue/worker.py", "verbose"),
    ("praisonai_code/cli/features/queue/worker.py", "session_id"),
}


def _calls(scope, names):
    return [node for node in ast.walk(scope)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in names]


def _dict_keys(function, name):
    """The keys that ``function`` puts into the dictionary ``name``."""
    for node in ast.walk(function):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Subscript) and getattr(target.value, "id", None) == name:
                yield target.slice
            elif getattr(target, "id", None) == name and isinstance(node.value, ast.Dict):
                yield from node.value.keys


def refused_arguments(source):
    if not re.search(r"from praisonaiagents[\w.]* import (\([^)]*|.*)\bAgent\b", source):
        return set()
    tree = ast.parse(source)
    names = {alias.asname or alias.name
             for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
             and (node.module or "").split(".")[0] == "praisonaiagents"
             for alias in node.names if alias.name == "Agent"}
    if not _calls(tree, names):
        return set()
    passed = {keyword.arg for call in _calls(tree, names) for keyword in call.keywords}
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for call in _calls(function, names):
                for keyword in call.keywords:
                    if keyword.arg is None and isinstance(keyword.value, ast.Name):
                        passed |= {key.value for key in _dict_keys(function, keyword.value.id)
                                   if isinstance(key, ast.Constant)}
    return passed - ACCEPTED - {None}


def test_the_scan_finds_a_refused_argument():
    start = "from praisonaiagents import Agent as A\ndef f():\n"
    assert refused_arguments(start + "    A(name='a', verbose=1)") == {"verbose"}
    assert refused_arguments(start + "    c = {'db': 1}\n    c['web_search'] = 1\n    A(**c)") == {
        "db", "web_search"}
    crewai = "from crewai import Agent\nfrom praisonaiagents import Task\nAgent(verbose=1)"
    assert refused_arguments(crewai) == set()


def test_no_call_passes_an_argument_that_agent_refuses():
    found = {(path.relative_to(package.parent).as_posix(), name)
             for package in SRC.glob("*/praisonai*") if (package / "__init__.py").exists()
             for path in package.rglob("*.py")
             for name in refused_arguments(path.read_text(encoding="utf-8"))}
    assert sorted(found - KNOWN) == []
