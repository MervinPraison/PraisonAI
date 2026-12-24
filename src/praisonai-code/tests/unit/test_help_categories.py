"""Tests for grouped, categorised CLI ``--help`` panels (issue #2865).

``praisonai --help`` must present its commands in a small number of stable,
discoverable panels instead of one flat ~90-item list. Grouping is data-driven
(the :mod:`praisonai_code.cli.help_categories` map is the single source of
truth) and every advertised command must map to a category so nothing is ever
hidden.
"""

import click
from typer.main import get_command
from typer.testing import CliRunner

from praisonai_code.cli.app import app, _LAZY_COMMANDS, _SPECIAL_COMMANDS, _DEPLOY_RESIDENT_COMMANDS
from praisonai_code.cli.help_categories import (
    CATEGORIES,
    DEFAULT_CATEGORY,
    COMMAND_CATEGORIES,
    category_for,
)


def _root_context() -> click.Context:
    command = get_command(app)
    return click.Context(command, info_name="praisonai")


def _invoke_help():
    """Invoke ``--help`` with a utf-8, colour-free harness.

    Mirrors real-terminal behaviour so the grouped-panel assertions measure the
    CLI rather than the CliRunner capture buffer's locale encoding (cp1252 on
    Windows, which otherwise makes Rich raise and the command exit 1).
    """
    runner = CliRunner(env={"PYTHONIOENCODING": "utf-8", "NO_COLOR": "1", "FORCE_COLOR": None})
    return runner.invoke(app, ["--help"], color=False)


def test_every_registered_command_has_a_category():
    """No advertised command may fall through to an unknown category.

    Uncategorised commands still resolve to ``DEFAULT_CATEGORY`` at runtime, but
    we assert every registry command is *explicitly* mapped so new commands opt
    into a category deliberately at registration time.
    """
    registered = set(_LAZY_COMMANDS) | set(_SPECIAL_COMMANDS) | set(_DEPLOY_RESIDENT_COMMANDS)
    # Advertised inline/dynamic commands not present in the registries.
    registered.update({"app", "standardise", "standardize", "index", "query", "search"})

    missing = sorted(n for n in registered if n not in COMMAND_CATEGORIES)
    assert not missing, f"commands without a help category: {missing}"


def test_category_for_falls_back_to_default():
    assert category_for("run") in CATEGORIES
    assert category_for("a-command-that-does-not-exist") == DEFAULT_CATEGORY


def test_all_mapped_categories_are_canonical():
    for name, category in COMMAND_CATEGORIES.items():
        assert category in CATEGORIES, (
            f"command {name!r} mapped to unknown category {category!r}"
        )


def test_core_commands_are_signposted():
    """The everyday first-run path must be easy to find."""
    from praisonai_code.cli.help_categories import CATEGORY_GET_STARTED, CATEGORY_RUN_CHAT

    assert category_for("init") == CATEGORY_GET_STARTED
    assert category_for("setup") == CATEGORY_GET_STARTED
    assert category_for("run") == CATEGORY_RUN_CHAT
    assert category_for("chat") == CATEGORY_RUN_CHAT


def test_get_command_tags_help_panel():
    """Resolved commands carry their category as Typer's ``rich_help_panel``."""
    ctx = _root_context()
    root = ctx.command
    for name, expected in (("run", "Run & chat"), ("init", "Get started")):
        cmd = root.get_command(ctx, name)
        assert cmd is not None
        assert cmd.rich_help_panel == expected


def test_resolved_commands_keep_their_typeable_name():
    """Every resolvable command must render under the name a user can type.

    Regression for issue #4323: ``typer_get_command`` yields ``""`` for a
    ``typer.Typer(help=…)`` declared without ``name=`` and collapses a
    single-command app to that command's own name, so the ``--help`` panel
    printed blank or wrong names. ``get_command`` must pin ``command.name`` to
    the registry key.
    """
    ctx = _root_context()
    root = ctx.command
    for name in root.list_commands(ctx):
        cmd = root.get_command(ctx, name)
        if cmd is None:
            continue
        assert cmd.name == name, (
            f"command {name!r} resolved with mismatched name {cmd.name!r}"
        )


def test_help_output_is_grouped_not_flat():
    """Rendered help groups commands and works on legacy Windows terminals."""
    result = _invoke_help()
    assert result.exit_code == 0, result.exception
    # At least a couple of the category panel titles must appear.
    assert "Get started" in result.output
    assert "Run & chat" in result.output
    assert _cp1252_unsafe_chars(result.output) == []


# Rich renders panels/tables using Unicode box-drawing characters. These are NOT
# the cause of the #2699 crash: Rich detects legacy (cp1252) Windows consoles and
# automatically substitutes ASCII box characters at render time, so they never
# reach the encoder. The CliRunner captures the rich box output regardless of the
# host terminal, so we exclude the box-drawing block (U+2500-U+257F) when checking
# for characters that would genuinely break a cp1252 console.
_BOX_DRAWING_RANGE = range(0x2500, 0x2580)


def _cp1252_unsafe_chars(text: str) -> list:
    """Return codepoints that a cp1252 (legacy Windows) console cannot encode.

    Box-drawing characters that Rich downgrades automatically are ignored.
    """
    unsafe = []
    for c in text:
        if ord(c) in _BOX_DRAWING_RANGE:
            continue
        try:
            c.encode("cp1252")
        except UnicodeEncodeError:
            unsafe.append(hex(ord(c)))
    return sorted(set(unsafe))


def test_lazy_commands_help_strings_are_ascii():
    from praisonai_code.cli.app import _LAZY_COMMANDS

    for name, entry in _LAZY_COMMANDS.items():
        help_text = entry[2]
        assert all(ord(c) < 128 for c in help_text), (
            f"non-ASCII in help for command {name!r}: {help_text!r}"
        )


def test_help_table_does_not_build_subcommands(monkeypatch):
    """``--help`` builds a group without its subcommands' options (they are not shown)."""
    import typer.main
    from praisonai_code.cli.commands.session import app as session_app

    children = {info.callback for info in session_app.registered_commands}
    built = set()
    build = typer.main.get_command_from_info

    def spy(command_info, **kwargs):
        built.add(command_info.callback)
        return build(command_info, **kwargs)

    monkeypatch.setattr(typer.main, "get_command_from_info", spy)
    result = _invoke_help()
    assert result.exit_code == 0, result.exception
    assert not children & built

    # The module's own app is untouched: running the command still has them all.
    ctx = _root_context()
    session = ctx.command.get_command(ctx, "session")
    assert children and children <= built
    assert set(session.list_commands(ctx)) >= {"list", "resume"}


def test_help_table_shows_what_the_full_command_says():
    """Every row must be the same as if the command had been built in full."""
    from praisonai_code.cli import app as cli_app

    full, listing = _root_context(), _root_context()
    listing.meta[cli_app._LISTING_KEY] = True

    def _row(ctx, name):
        cmd = ctx.command.get_command(ctx, name)
        return cmd and (
            cmd.name, cmd.help, cmd.short_help, cmd.hidden, cmd.deprecated,
            cmd.rich_help_panel, cmd.get_short_help_str(),
        )

    for name in full.command.list_commands(full):
        assert _row(listing, name) == _row(full, name), name


def test_help_table_survives_a_typer_without_get_group():
    """The shortcut uses a Typer internal; without it the CLI must still work."""
    import os
    import subprocess
    import sys

    script = (
        "import typer.main as m\n"
        "build = m.get_group\n"
        "def get_command(app):\n"
        "    m.get_group = build\n"
        "    try:\n"
        "        return original(app)\n"
        "    finally:\n"
        "        del m.get_group\n"
        "original, m.get_command = m.get_command, get_command\n"
        "del m.get_group\n"
        "from typer.testing import CliRunner\n"
        "from praisonai_code.cli.app import app\n"
        "import typer.testing as t\n"
        "t._get_command = get_command\n"
        "r = CliRunner().invoke(app, ['--help'])\n"
        "assert r.exit_code == 0, r.exception\n"
        "assert 'session' in r.output and 'Error loading' not in r.output, r.output\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
    )
    assert result.returncode == 0, result.stderr
