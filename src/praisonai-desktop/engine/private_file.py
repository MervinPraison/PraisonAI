"""Write a file that only the user may read, in one step for every reader.

Standard library only: the engine starts before ``praisonai`` and
``praisonaiagents`` are installed.
"""

import os
import pathlib
import time
import uuid


def write_private_file(path: pathlib.Path, raw: bytes, *, require_mode: bool = False) -> None:
    """Replace *path* with *raw* (mode 0600); readers see the old or the new file, never a part.

    With *require_mode* a file system that refuses the mode is an error.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp), flags, 0o600)
    try:
        try:
            fh = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            if hasattr(os, "fchmod"):
                try:
                    os.fchmod(fh.fileno(), 0o600)
                except OSError:
                    if require_mode:
                        raise
            fh.write(raw)
        for attempt in range(15):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                # Windows refuses while another program has the old file open.
                if os.name != "nt" or attempt >= 14:
                    raise
                time.sleep(min(0.025, 0.002 * (attempt + 1)))
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
