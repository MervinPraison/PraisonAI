"""Run the PraisonAI Train CLI as aitrain."""

import sys


def main() -> None:
    """Forward arguments to the shared PraisonAI Train CLI."""
    from praisonai_train.cli.app import app

    app(args=sys.argv[1:] or ["--help"], prog_name="aitrain")


if __name__ == "__main__":
    main()
