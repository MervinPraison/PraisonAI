"""Register commands whose arguments a feature handler parses itself."""

from typing import Callable, Dict, List, Sequence, Tuple

import typer

# (name, arguments, help, {option: name of its value, or "" for a switch})
CommandSpec = Tuple[str, str, str, Dict[str, str]]


def forward_commands(app: typer.Typer, run: Callable[[List[str]], None], commands: Sequence[CommandSpec]) -> None:
    """Add ``commands`` to ``app``. Each one calls ``run([name, *arguments])``.

    The handlers ignore an option they do not know, and one without its value.
    So both are refused here, as Typer does for its own options.
    """

    def _add(name: str, arguments: str, text: str, options: Dict[str, str]) -> None:
        def _command(ctx: typer.Context) -> None:
            argv = [part for arg in ctx.args for part in (arg.split("=", 1) if arg.startswith("--") else [arg])]
            position = 0
            while position < len(argv):
                option = argv[position]
                if option.startswith("-"):
                    if option not in options:
                        ctx.fail(f"No such option: {option}")
                    if options[option]:
                        position += 1
                        if position == len(argv) or argv[position] in options:
                            ctx.fail(f"Option '{option}' requires an argument.")
                position += 1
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
