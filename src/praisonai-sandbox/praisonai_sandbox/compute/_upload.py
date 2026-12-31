"""Send a file to an instance through shell commands, for providers without a file transfer."""

import base64
import shlex
import uuid
from typing import Iterator, Tuple

# Linux allows 128 KiB for one argument of a command. This many bytes are 64,000
# characters of base64, which leaves room for the rest of the command.
_PIECE = 48_000
# For a provider that takes a command inside a small request body.
SMALL_PIECE = 8_000


def shell_path(path: str) -> str:
    """Quote a path for a shell. A leading ``~/`` still means the home folder."""
    if path.startswith("-"):
        path = "./" + path  # not an option of cat or rm
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def upload_commands(
    data: bytes, remote_path: str, piece: int = _PIECE,
) -> Tuple[Iterator[str], str]:
    """Shell commands that write ``data`` to ``remote_path``, and one to clean up.

    Run the commands in order and stop at the first that fails, then run the
    clean-up. Several pieces are collected in a file in ``/tmp`` first, so a
    transfer that breaks off leaves the target as it was.
    """
    target = shell_path(remote_path)
    # Not beside the target: its folder may be read only, and its name at the length limit.
    part = f"/tmp/praisonai-upload-{uuid.uuid4().hex}.part"

    def commands() -> Iterator[str]:
        if len(data) <= piece:
            yield f"printf %s '{base64.b64encode(data).decode()}' | base64 -d > {target}"
            return
        for start in range(0, len(data), piece):
            text = base64.b64encode(data[start:start + piece]).decode()
            yield f"printf %s '{text}' | base64 -d >> {part}"
        yield f"cat {part} > {target} && rm -f {part}"

    return commands(), f"rm -f {part}"
