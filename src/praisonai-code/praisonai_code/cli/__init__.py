"""praisonai_code.cli: terminal agent CLI package.

Sub-packages are moved here incrementally (see parent migration issue). During
the migration, old import paths under ``praisonai.cli`` remain valid through
shims in the main package, and not-yet-moved siblings (``configuration``,
``utils``, ``session``, ``features``) are forwarded back to ``praisonai.cli``
via a temporary meta-path shim.
"""

import os

from ._forward_shim import install as _install_forward_shim

_install_forward_shim()

if (
    os.name == "nt"
    and os.environ.get("PRAISONAI_ALLOW_MXC", "").strip().lower() in ("1", "true", "yes")
):
    # Windows looks for programs in the current folder first. A sandboxed command
    # could leave a git.exe there, which would then run outside the sandbox.
    os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")
