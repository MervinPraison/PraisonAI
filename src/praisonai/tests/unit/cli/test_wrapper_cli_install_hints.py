"""Install hints printed by the wrapper CLI must name the extra they mean.

``console.print`` always parses markup, so an unescaped ``praisonai[api]`` loses its extra name on
the way to the terminal and the user copies a command that installs the wrong package. The rule
test below is the part meant to outlive this list: a bracket may disappear from printed copy only
when Rich recognises the name as a style *and* the same literal closes it (``[red]…[/red]`` or
``[red]…[/]``), which is what an intentional style run looks like and what ``[api]`` never looks
like. Both plain string constants and the literal pieces of an f-string handed straight to a print
call are inspected; an f-string's interpolated fields are replaced with a named hole, since a value
substituted at runtime can neither open nor close a markup tag.
"""

import ast
import os
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from rich.style import Style

SRC = Path(os.environ.get("PRAISON_SRC", Path(__file__).resolve().parents[4]))

MODULES = [
    "praisonai/praisonai/cli/commands/app.py",
    "praisonai/praisonai/cli/commands/dashboard.py",
    "praisonai/praisonai/cli/commands/flow.py",
    "praisonai/praisonai/cli/commands/knowledge.py",
    "praisonai/praisonai/cli/commands/langfuse.py",
    "praisonai/praisonai/cli/commands/rag.py",
    "praisonai-code/praisonai_code/cli/app.py",
    "praisonai-code/praisonai_code/cli/commands/retrieval.py",
    "praisonai-code/praisonai_code/cli/commands/up.py",
]

HINTS = [
    ("praisonai/praisonai/cli/commands/app.py", "pip install praisonai[api]"),
    ("praisonai/praisonai/cli/commands/dashboard.py", "pip install 'praisonai[api]'"),
    ("praisonai/praisonai/cli/commands/dashboard.py", 'pip install "praisonai[ui]"'),
    ("praisonai/praisonai/cli/commands/flow.py", "pip install praisonai[flow]"),
    ("praisonai/praisonai/cli/commands/flow.py", "pip install 'praisonai[flow]'"),
    ("praisonai/praisonai/cli/commands/knowledge.py", "pip install 'praisonaiagents[knowledge]'"),
    ("praisonai/praisonai/cli/commands/langfuse.py", "pip install praisonai[langfuse]"),
    ("praisonai/praisonai/cli/commands/rag.py", "pip install 'praisonaiagents[knowledge]'"),
    ("praisonai/praisonai/cli/commands/rag.py", "pip install 'praisonai[rag-api]'"),
    ("praisonai-code/praisonai_code/cli/app.py", "pip install praisonai[api]"),
    ("praisonai-code/praisonai_code/cli/commands/retrieval.py", "pip install 'praisonaiagents[knowledge]'"),
    ("praisonai-code/praisonai_code/cli/commands/up.py", "pip install 'praisonai[flow]'"),
    ("praisonai-code/praisonai_code/cli/commands/up.py", "pip install 'praisonai[langfuse]'"),
]

BRACKET_FIRST = "abcdefghijklmnopqrstuvwxyz#/@"


def printed_strings(module):
    """(line, value) for every literal this module hands to ``print`` or ``console.print``.

    A ``print`` that some module-level ``from rich import print`` re-bound is in scope too, so the
    name is resolved through the file's own bindings instead of being assumed either way.
    """
    source = (SRC / module).read_text(encoding="utf-8")
    tree = ast.parse(source)
    rich_print = any(
        isinstance(node, ast.ImportFrom) and (node.module or "") == "rich"
        and any(alias.name == "print" for alias in node.names)
        for node in ast.walk(tree)
    )
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        sink = node.func
        direct = isinstance(sink, ast.Name) and sink.id == "print" and rich_print
        on_console = (isinstance(sink, ast.Attribute) and sink.attr == "print"
                      and isinstance(sink.value, ast.Name) and sink.value.id == "console")
        if not (direct or on_console):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                found.append((arg.lineno, arg.value))
            elif isinstance(arg, ast.JoinedStr):
                # Rebuild an f-string with its holes named, because markup is parsed over the
                # whole text: a `{hole}` cannot create or hide a bracket in the literal parts.
                parts = []
                for piece in arg.values:
                    if isinstance(piece, ast.Constant):
                        parts.append(piece.value)
                    else:
                        parts.append("{hole}")
                found.append((arg.lineno, "".join(parts)))
    return found


def render(value):
    out = StringIO()
    Console(file=out, width=400, no_color=True).print(value)
    return out.getvalue()


def is_styled_run(literal, name):
    """``[name]`` was written as markup: Rich knows the style and the literal closes it."""
    try:
        style = Style.parse(name)
    except Exception:
        return False
    if style is None or style == Style.null():
        return False
    return f"[/]" in literal or f"[/{name}]" in literal


def vanished_tokens(literal, rendered):
    """Bracketed words the author wrote that never reach the terminal."""
    plain = literal.replace("\\[", "[")
    gone = []
    for start, ch in enumerate(plain):
        if ch != "[" or start + 1 >= len(plain) or plain[start + 1] not in BRACKET_FIRST:
            continue
        end = plain.find("]", start)
        if end < 0:
            continue
        name = plain[start + 1:end]
        if "[" in name or not name:
            continue
        if name.startswith("/"):
            continue          # a closer is meant to vanish; an orphan one raises instead
        token = f"[{name}]"
        if token in rendered or is_styled_run(plain, name):
            continue
        gone.append(token)
    return gone


@pytest.mark.parametrize("module", MODULES, ids=[m.split("/")[-1] for m in MODULES])
def test_no_printed_copy_loses_a_bracket(module):
    offenders = []
    for lineno, value in printed_strings(module):
        for token in vanished_tokens(value, render(value)):
            offenders.append(f"{module}:{lineno} prints {token} but Rich deletes it")
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize(("module", "hint"), HINTS,
                         ids=[f"{m.split('/')[-1]}-{h[-16:]}" for m, h in HINTS])
def test_install_hint_names_the_extra_it_means(module, hint):
    """The command a user copies has to arrive with its extra still attached."""
    matches = [v for _, v in printed_strings(module) if hint.replace("[", "\\[") in v]
    assert matches, f"{module}: nothing prints {hint!r} any more"
    for value in matches:
        assert hint in render(value), f"{module}: {value!r} renders without the extra"
