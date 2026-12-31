"""Where this package keeps its files: ``PRAISONAI_HOME``, else ``~/.praisonai``."""

import logging
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

logger = logging.getLogger(__name__)


def praisonai_home() -> Path:
    """The folder of all global state. It is read on every call and not created."""
    base = os.environ.get("PRAISONAI_HOME")
    return Path(base).expanduser() if base else Path.home() / ".praisonai"


def adopted(relative: str) -> Path:
    """Path of ``relative`` under :func:`praisonai_home`, taking over an older file once.

    Earlier versions kept some files in ``~/.praisonai`` even when
    ``PRAISONAI_HOME`` named another folder. If only that old file exists, it is
    copied and left in place. Use this for data that the user would miss, not
    for locks, queues or caches: two gateways that both took over one queue
    would each send its messages.
    """
    new, old = praisonai_home() / relative, Path.home() / ".praisonai" / relative
    if new.exists() or not old.is_file():
        return new
    try:
        new.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=new.parent)  # readable by the owner only
        os.close(handle)
        try:
            if new.suffix in (".db", ".sqlite"):  # includes rows still in the write-ahead log
                with closing(sqlite3.connect(old)) as source, closing(sqlite3.connect(name)) as copy:
                    source.backup(copy)
            else:
                shutil.copyfile(old, name)
            if not new.exists():  # another process may have been faster
                os.replace(name, new)
                logger.warning("Copied %s to %s, because PRAISONAI_HOME is set", old, new)
        finally:
            if os.path.exists(name):
                os.unlink(name)
    except Exception as e:
        logger.warning("Could not copy %s to %s: %s", old, new, e)
    return new
