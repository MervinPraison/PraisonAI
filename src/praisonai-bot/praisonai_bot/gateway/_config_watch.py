"""Track the actual YAML inputs of a gateway config across reload attempts."""

from __future__ import annotations

import os
import stat
from typing import Dict, Optional, Tuple

from ..bots._config_compose import load_composed_yaml

_FileStamp = Optional[Tuple[int, int, int, int, int, Optional[str]]]


def _stamp(path: str) -> _FileStamp:
    try:
        info = os.lstat(path)
    except OSError:
        return None
    # Resolving the name alone also detects a changed second link in an alias
    # chain. Only the composer resolves and validates paths for actual reads.
    target = os.path.realpath(path) if stat.S_ISLNK(info.st_mode) else None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, target


class ConfigWatch:
    def __init__(self, path: str):
        self.path = path
        self.files: Dict[str, _FileStamp] = {}
        self.refresh()

    def snapshot(self) -> Dict[str, _FileStamp]:
        return {path: _stamp(path) for path in self.files}

    def refresh(self) -> None:
        """Capture the candidate graph, retaining missing and last-known inputs."""
        import yaml

        discovered: Dict[str, _FileStamp] = {}

        def observe(path: str) -> None:
            path = os.path.normcase(path)
            if path not in discovered:
                discovered[path] = _stamp(path)

        try:
            load_composed_yaml(self.path, on_file=observe)
        except (OSError, ValueError, yaml.YAMLError):
            # A bad edit may obscure part of the graph. Keep watching the last
            # known inputs as well as any new files found before the error.
            discovered = {**self.snapshot(), **discovered}
        self.files = discovered
