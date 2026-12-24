"""Code that uses litellm applies the project ``.env`` rule before litellm loads a file."""

import re
from pathlib import Path

import praisonai

_IMPORT = re.compile(r"^\s*(?:import litellm\b|from litellm\b)|__import__\(\"litellm\"\)", re.M)


def test_every_module_that_imports_litellm_applies_the_rule():
    root = Path(praisonai.__file__).parent
    texts = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in root.rglob("*.py")}
    users = {name for name, text in texts.items() if _IMPORT.search(text)}
    assert {"auto.py", "llm/registry.py"} <= users
    assert not [name for name in sorted(users) if "import praisonaiagents.embedding" not in texts[name]
                and not name.startswith("capabilities/")]
