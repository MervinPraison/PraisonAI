"""Console entry: ``praisonai-train``."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> None:
    from praisonai_train.cli.app import app

    args = argv if argv is not None else sys.argv[1:]
    if args in (["--version"], ["-V"]):
        from praisonai_train._version import __version__

        print(f"praisonai-train {__version__}")
        return
    if not args:
        args = ["--help"]
    app(args=args, prog_name="praisonai-train")


if __name__ == "__main__":
    main()
