"""Register commands whose arguments a feature handler parses itself."""

import re
from typing import Callable, Dict, List, Sequence, Tuple

import typer

# (name, arguments, help, {option: name of its value, or "" for a switch})
CommandSpec = Tuple[str, str, str, Dict[str, str]]

_NUMBER = re.compile(r"-\d*\.?\d+")


def forward_commands(app: typer.Typer, run: Callable[[List[str]], None], commands: Sequence[CommandSpec]) -> None:
    """Add ``commands`` to ``app``. Each one calls ``run([name, *arguments])``.

    The handlers ignore an option they do not know, and one without its value.
    So both are refused here, as Typer does for its own options. A value that
    starts with ``-`` and is no number needs the form ``--option=VALUE``.
    """

    def _add(name: str, arguments: str, text: str, options: Dict[str, str]) -> None:
        def _command(ctx: typer.Context) -> None:
            argv: List[str] = []
            args = list(ctx.args)
            while args:
                arg = args.pop(0)
                if not arg.startswith("-"):
                    argv.append(arg)
                    continue
                option, attached, value = arg.partition("=") if arg.startswith("--") else (arg, "", "")
                if option not in options:
                    ctx.fail(f"No such option: {option}")
                argv.append(option)
                if not options[option]:
                    if attached:
                        ctx.fail(f"Option '{option}' does not take a value.")
                    continue
                if not attached:
                    if not args or (args[0].startswith("-") and not _NUMBER.fullmatch(args[0])):
                        ctx.fail(f"Option '{option}' requires an argument.")
                    value = args.pop(0)
                argv.append(value)
            run([name, *argv])

        usage = [arguments, *(f"[{option} {value}]" if value else f"[{option}]" for option, value in options.items())]
        app.command(
            name,
            help=text,
            options_metavar=" ".join(part for part in usage if part),
            context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
        )(_command)

    for spec in commands:
        _add(*spec)
