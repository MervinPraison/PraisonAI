"""The release-brief cookbook's scoped, read-only local tool."""

import json as _json
from pathlib import Path as _Path


def _make_source_reader(project):
    """Return a read-only tool for the two source files and the playbook."""
    from praisonaiagents.tools.path_safety import resolve_inside

    root = _Path(project).resolve()
    files = {
        "inventory.json": _Path("sources/inventory.json"),
        "strategy.json": _Path("sources/strategy.json"),
        "release-brief": _Path("skills/release-brief/SKILL.md"),
    }

    def read_project_source(name: str) -> str:
        """Read the project's inventory, strategy or release-brief playbook.

        Args:
            name: "inventory.json", "strategy.json", or "release-brief" for the skill.
        """
        if name not in files:
            return _json.dumps({"source": name, "error": "Unknown release-brief source"})
        try:
            relative = files[name]
            directory = resolve_inside(root, str(relative.parent))
            text = _Path(resolve_inside(directory, relative.name)).read_text(encoding="utf-8")
        except (ValueError, OSError):
            return _json.dumps({"source": name, "error": "Release-brief source is unavailable"})
        try:
            data = _json.loads(text)
        except ValueError:
            data = text
        return _json.dumps({"source": name, "data": data})

    return read_project_source


read_project_source = _make_source_reader(_Path(__file__).resolve().parent)
