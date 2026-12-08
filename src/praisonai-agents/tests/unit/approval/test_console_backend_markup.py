"""The console approval gate must show the reviewer what the tool will actually run.

``ConsoleBackend`` is the default human-in-the-loop gate (``registry.py`` falls back to
it, ``config/agent_init.py`` installs it for a TTY run) and it renders the call through
Rich markup. Two things went wrong when the text being rendered came from the tool:

* the menu printed ``once   this session   no`` and asked for a letter anyway --
  ``Prompt.ask(choices=["o", "s", "a", "n", "d"])`` is not markup, so only the keys
  vanished; and
* a value holding an unpaired closer (``[/]``) raised ``MarkupError`` inside the dialog,
  so the public entry point reported ``"Approval error: closing tag ..."`` instead of
  ever asking the human, and a path such as ``/srv/[app]/env`` displayed as ``/srv//env``
  -- the reviewer approved a different string than the one the tool would use.

The module already knows the rule: ``_render_diff_markup`` escapes every diff line "so raw
file content can never be interpreted as Rich markup". These tests assert the same
convention covers the rest of the untrusted text in that dialog.

Every test except the premise guard and the control probe failed on origin/main.
"""

import ast
import inspect
import io
import textwrap

import pytest
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from praisonaiagents.approval import backends
from praisonaiagents.approval.backends import ApprovalRequest, ConsoleBackend

# Text the reviewer has to read exactly as the tool received it. Deliberately mixes the
# three shapes Rich treats differently: an unknown style name ([app]), a valid one
# ([bold] -> styling), and a closer with no opener ([/] -> MarkupError).
SHELLY = "/srv/[app]/config.yml"
HOSTILE = "drop table [/] users"
STYLEISH = "[bold]rm -rf /"
MENU_WORDS = ("once", "this session", "always", "no", "deny & redirect")


class _FakePrompt:
    """Stands in for rich.prompt.Prompt, recording what the dialog asked for."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def ask(self, prompt, choices=None, default=None, **kwargs):
        self.calls.append({"prompt": prompt, "choices": choices, "default": default})
        if self.answers:
            return self.answers.pop(0)
        return default or ""


def _dialog(monkeypatch, request, answers=("n",), via_sync=False):
    """Run the real ``_prompt_user`` (or ``request_approval_sync``) with output captured."""
    buf = io.StringIO()
    fake = _FakePrompt(answers)
    monkeypatch.setattr(backends, "_get_rich_console",
                        lambda: (lambda **kw: Console(file=buf, width=200, no_color=True)))
    monkeypatch.setattr(backends, "_get_rich_panel", lambda: Panel)
    monkeypatch.setattr(backends, "_get_rich_prompt", lambda: fake)
    backend = ConsoleBackend()
    result = (backend.request_approval_sync(request) if via_sync
              else backend._prompt_user(request))
    return buf.getvalue(), fake, result


def _request(**overrides):
    fields = {
        "tool_name": "write_file",
        "arguments": {"path": SHELLY, "content": HOSTILE},
        "risk_level": "high",
        "agent_name": "coder",
    }
    fields.update(overrides)
    return ApprovalRequest(**fields)


def test_premise_the_dialog_still_renders_markup():
    """If the dialog stops using Rich markup, these tests stop meaning anything."""
    src = inspect.getsource(ConsoleBackend._prompt_user)
    assert "console.print(" in src, "_prompt_user no longer prints through a Rich console"
    assert "markup=False" not in src, "markup is off now, so the escaping is dead code -- retire these tests"


def test_menu_letters_match_the_letters_the_prompt_accepts(monkeypatch):
    """Each choice Prompt.ask will accept has to be visible in the menu above it.

    The expected letters are read back from the dialog's own ``choices`` argument, so this
    cannot drift when a choice is added, renamed or removed.
    """
    text, fake, _ = _dialog(monkeypatch, _request())
    menus = [c for c in fake.calls if c["choices"]]
    assert menus, "the approval dialog no longer passes choices= to Prompt.ask"
    letters = menus[0]["choices"]
    missing = [c for c in letters if f"[{c}]" not in text]
    assert not missing, (
        f"the menu hides the keys {missing} that Prompt.ask still demands -- Rich read "
        f"them as tags. Rendered: {text.rstrip().splitlines()[-1]!r}"
    )
    for word in MENU_WORDS:
        assert word in text, f"menu label {word!r} disappeared"


def test_reviewer_sees_the_arguments_the_tool_will_use(monkeypatch):
    text, _, _ = _dialog(
        monkeypatch,
        _request(tool_name="edit_file", agent_name="[dim]lead",
                 arguments={"path": SHELLY, "content": HOSTILE, STYLEISH: 3}),
    )
    for wanted in (SHELLY, HOSTILE, STYLEISH, "[dim]lead", "edit_file"):
        assert wanted in text, f"{wanted!r} was not shown to the reviewer as typed: {text!r}"


def test_public_entry_point_asks_instead_of_reporting_an_error(monkeypatch):
    """A reason of "Approval error: ..." is not a decision the human made."""
    _, _, decision = _dialog(monkeypatch, _request(arguments={"q": HOSTILE}), via_sync=True)
    assert decision.approver == "console", (
        f"nothing reached the reviewer: {decision.approved=!r}, {decision.reason=!r}"
    )
    assert decision.approved is False
    assert decision.reason == "User denied"


def test_control_probe_rich_does_eat_these_shapes():
    """The assertions above bite because Rich really does mangle the unescaped shapes."""
    def render(value):
        buf = io.StringIO()
        Console(file=buf, width=200, no_color=True).print(value)
        return buf.getvalue()

    assert "[o] once" in render("\\[o] once")
    assert "[o]" not in render("[o] once")
    assert "[app]" not in render(SHELLY)
    assert "[app]" in render(escape(SHELLY))
    with pytest.raises(Exception, match="closing tag"):
        render("content: [/] tail")
    assert render("content: " + escape(HOSTILE)).startswith("content: drop table [/] users")
    assert escape("write_file") == "write_file"          # nothing to escape stays put


# --- drift guard -------------------------------------------------------------------

# Holes allowed to stay bare in this dialog: built from literal values in the same
# function, so they cannot carry tool-supplied text.
_STATIC_HOLES = {"risk_color"}


def _markup_holes():
    """(label, hole source) for every interpolation the dialog renders as markup."""
    src = textwrap.dedent(inspect.getsource(ConsoleBackend._prompt_user))
    found = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            label = "tool_info" if "tool_info" in names else None
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "print":
            label = "console.print"
        else:
            label = None
        if label:
            for sub in ast.walk(node):
                if isinstance(sub, ast.FormattedValue):
                    found.append((label, ast.get_source_segment(src, sub) or ""))
    return found


def test_every_tool_supplied_hole_is_escaped():
    """Ratchet: text added to this dialog must be escaped to pass.

    Not a site list -- every interpolation into the panel body or the menu is checked, so a
    new displayed field that skips escaping fails here.
    """
    holes = _markup_holes()
    assert len(holes) >= 6, f"the scan only saw {holes} -- it stopped covering the dialog"
    bare = sorted({src.strip().strip("{}") for _, src in holes
                   if "escape" not in src and src.strip().strip("{}") not in _STATIC_HOLES})
    assert not bare, f"these interpolate tool-supplied text into markup unescaped: {bare}"
