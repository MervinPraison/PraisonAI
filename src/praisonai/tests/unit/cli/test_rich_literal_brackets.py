"""Brackets these CLIs mean literally must survive the Rich print they import.

``direct_prompt.py``, ``subcommand_handlers.py`` and the legacy ``praison_ai.py``
all do ``from rich import print`` at module level, so a ``print()`` inside them is
Rich's -- and Rich removes everything its markup parser reads as a tag, whether or
not the name is a real style (``[c]`` is conceal, ``[ui]`` is nothing at all). Two
user-visible contracts depend on those characters staying:

* the install hints (``pip install "praisonai[ui]"``), which people copy, and
* the option-menu keys (``[y] Use this message and commit``), which the builtin
  ``input()`` prompt on the next line still asks for -- ``input()`` is not Rich, so
  only the menu loses its keys.

Each test here failed on origin/main. Expected values are derived, not restated:
the extra names come from ``src/praisonai/pyproject.toml``, the menu keys from the
``input()`` prompts in the same module, the telemetry marker from the ``--metrics-json``
flag declaration, and the one intentional-markup rule (a ``[name]`` is styling only when
``[/name]`` appears in the same literal and Rich can parse the name) comes from Rich.
"""

import ast
import io
import re
from pathlib import Path

import pytest
from rich.console import Console
from rich.style import Style

PKG = Path(__file__).resolve().parents[3]          # <repo>/src/praisonai
SRC = Path(__file__).resolve().parents[4]          # <repo>/src

DIRECT_PROMPT = PKG / "praisonai" / "cli" / "legacy" / "direct_prompt.py"
SUBCOMMANDS = PKG / "praisonai" / "cli" / "legacy" / "subcommand_handlers.py"
LEGACY_CLI = SRC / "praisonai-code" / "praisonai_code" / "cli" / "legacy" / "praison_ai.py"
MODULES = [DIRECT_PROMPT, SUBCOMMANDS, LEGACY_CLI]

ARGS_BUILDER = PKG / "praisonai" / "cli" / "legacy" / "dispatch" / "argparse_builder.py"


def _render(value):
    """What a terminal (or a pipe -- markup parsing does not depend on isatty) gets."""
    buf = io.StringIO()
    Console(file=buf, width=400, no_color=True).print(value)
    return buf.getvalue()


def _literal_prints(path):
    """(lineno, text) for print() calls whose message is fully or partly literal."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "print" and node.args):
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            yield node.lineno, arg.value
        elif isinstance(arg, ast.JoinedStr):
            text = "".join(
                part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else " "
                for part in arg.values
            )
            yield node.lineno, text


def _declared_extras():
    """Extra names from ``[project.optional-dependencies]`` without needing 3.11's tomllib."""
    table = re.search(
        r"^\[project\.optional-dependencies\]$(.*?)(?=^\[|\Z)",
        (PKG / "pyproject.toml").read_text(encoding="utf-8"),
        re.M | re.S,
    )
    assert table, "no [project.optional-dependencies] in src/praisonai/pyproject.toml"
    return set(re.findall(r"^\s*([a-z0-9_-]+)\s*=\s*\[", table.group(1), re.M))


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_premise_the_module_still_binds_rich_print(path):
    """If the Rich shadow is ever removed, the tests below stop testing anything."""
    assert path.exists(), f"{path} moved -- update this test instead of deleting it"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bound = any(
        isinstance(node, ast.ImportFrom) and node.module == "rich"
        and any(a.name == "print" and a.asname is None for a in node.names)
        for node in tree.body
    )
    assert bound, f"{path.name} no longer binds builtin print to Rich -- revisit these assumptions"


def test_pip_install_hints_keep_their_extra():
    extras = _declared_extras()
    broken = []
    checked = 0
    for path in MODULES:
        for lineno, value in _literal_prints(path):
            if "pip install" not in value:
                continue
            wanted = [name for name in extras if f"[{name}]" in value]
            if not wanted:
                continue
            checked += 1
            shown = _render(value)
            broken += [
                f"{path.name}:{lineno} prints {value.strip()!r} but shows {shown.strip()!r}"
                for name in wanted if f"[{name}]" not in shown
            ]
    assert checked, "no install hint carrying a declared extra found anywhere -- this test went vacuous"
    assert not broken, (
        "Rich markup ate the pip extra, so the hint the user copies installs the "
        "base package without the feature:\n  " + "\n  ".join(broken)
    )


def _prompt_keys():
    src = SUBCOMMANDS.read_text(encoding="utf-8")
    keys = set()
    for match in re.finditer(r"input\(\s*[\"'][^\"']*Your choice \[([a-z/]+)\]", src):
        keys.update(match.group(1).split("/"))
    return keys


def test_option_menu_keys_survive_and_match_the_prompt():
    keys = _prompt_keys()
    assert keys, "no 'Your choice [x/y/z]' prompt left in the module -- nothing to match"
    broken = []
    checked = 0
    for lineno, value in _literal_prints(SUBCOMMANDS):
        match = re.match(r"^\s*\[([a-z])\] ", value.replace("\\[", "["))
        if not match:
            continue
        key = match.group(1)
        checked += 1
        assert key in keys, (
            f"{SUBCOMMANDS.name}:{lineno} offers [{key}] but no input() prompt in the "
            f"module asks for it (prompts: {sorted(keys)})"
        )
        shown = _render(value)
        if f"[{key}]" not in shown:
            broken.append(f"{SUBCOMMANDS.name}:{lineno} prints {value.strip()!r} but shows {shown.strip()!r}")
    assert checked, "no option-menu lines found -- this test went vacuous"
    assert not broken, (
        "the menu lost the letter the user has to type, while the prompt below it "
        "still asks for it:\n  " + "\n  ".join(broken)
    )


def test_metrics_json_marker_survives():
    declaration = ARGS_BUILDER.read_text(encoding="utf-8")
    match = re.search(r"add_argument\(\s*\"--([a-z0-9-]+)\"[^)]*structured cost", declaration)
    assert match, "the --metrics-json flag declaration moved -- re-derive the marker"
    marker = f"[{match.group(1)}]"
    hits = [(ln, v) for ln, v in _literal_prints(DIRECT_PROMPT)
            if marker in v.replace("\\[", "[")]
    assert hits, f"nothing prints the {marker} marker any more -- retire this test on purpose"
    for lineno, value in hits:
        shown = _render(value)
        assert marker in shown, (
            f"{DIRECT_PROMPT.name}:{lineno} prints {value.strip()!r} but shows "
            f"{shown.strip()!r}: stderr consumers grepping for {marker} see nothing"
        )


_OPEN_TAG = re.compile(r"\[([a-z#/@][^\[\]]*)\]")
_CLOSE_TAG = re.compile(r"\[/([a-z#/@][^\[\]]*)\]")

# The usage lines that only make sense with their brackets: an optional argument is
# spelled [like this], so these three names must be part of what the test below sees.
USAGE_PLACEHOLDERS = ("short|all", "name", "args...")


def _unstyled_tags(value):
    """Bracket tokens in a literal that the message cannot mean as styling.

    Rich reads any ``[a-z#/@]...`` as a tag, so the tokens allowed to disappear are only the
    ones opening a styled run: a name Rich can parse that the same literal closes with its
    own ``[/name]``, or -- when the literal uses Rich's ``[/]`` close-all shorthand -- any
    name Rich can parse. Everything else is text the reader needs.
    """
    closers = set(_CLOSE_TAG.findall(value))
    close_all = "[/]" in value
    for match in _OPEN_TAG.finditer(value):
        name = match.group(1)
        if name.startswith("/"):
            continue
        try:
            Style.parse(name)
        except Exception:
            parses = False
        else:
            parses = True
        if parses and (close_all or name in closers):
            continue
        yield name


def test_no_unstyled_bracket_token_is_dropped():
    """The invariant the escapes restore, over every literal in the three modules.

    Covers install hints, option-menu keys, the telemetry marker and the usage lines
    without naming a site, so removing any one escape fails here.
    """
    broken = []
    seen = set()
    for path in MODULES:
        for lineno, value in _literal_prints(path):
            shown = None
            for name in _unstyled_tags(value):
                seen.add(name)
                if shown is None:
                    shown = _render(value)
                if f"[{name}]" not in shown:
                    broken.append(
                        f"{path.name}:{lineno} prints {value.strip()!r} but shows "
                        f"{shown.strip()!r} -- [{name}] was never meant as markup"
                    )
    missing = [name for name in USAGE_PLACEHOLDERS if name not in seen]
    assert not missing, (
        f"usage placeholders {missing} are no longer printed by these modules -- the scan "
        f"went narrower than the change it guards, so update it on purpose"
    )
    assert not broken, (
        "Rich ate brackets a user needs:\n  " + "\n  ".join(broken)
    )


def test_control_probe_the_detector_actually_detects():
    """The escape is what makes the difference -- an unescaped hint must still fail."""
    assert "[ui]" in _render('pip install "praisonai\\[ui]"')
    assert "[ui]" not in _render('pip install "praisonai[ui]"')
    assert "[y]" not in _render("  [y] Use this message and commit")
    assert "[short|all]" not in _render("praisonai memory clear [short|all]")
    assert "[short|all]" in _render("praisonai memory clear \\[short|all]")
    # the styling carve-out itself, so a rule change cannot silently widen or narrow it
    assert list(_unstyled_tags("[bold]Saved[/bold] with praisonai[ui]")) == ["ui"]
    assert list(_unstyled_tags("[bold]Saved[/] named [name]")) == ["name"]
