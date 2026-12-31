"""An install hint such as ``pip install 'praisonai[api]'`` names an extra that exists.

pip only warns about an unknown extra and installs nothing for it. The user then
gets the same error again.
"""

import re
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

SRC = Path(__file__).resolve().parents[3]
HINT = re.compile(r"\b(praisonai(?:agents|-[a-z]+)?)\[([a-z][a-z0-9_, -]*)\]")


def _name(text):
    return text.strip().lower().replace("_", "-")


def test_install_hints_name_extras_that_exist():
    projects = [tomllib.loads(path.read_text(encoding="utf-8"))["project"]
                for path in SRC.glob("praisonai*/pyproject.toml")]
    extras = {_name(p["name"]): {_name(e) for e in p.get("optional-dependencies", {})} for p in projects}
    assert "gateway" in extras["praisonai"]  # the files were found

    unknown, checked = [], 0
    for path in sorted(SRC.glob("praisonai*/praisonai*/**/*.py")):
        text = path.read_text(encoding="utf-8")
        for hint in HINT.finditer(text):
            if hint[1] not in extras:
                continue
            checked += 1
            missing = {_name(extra) for extra in hint[2].split(",")} - extras[hint[1]]
            if missing:
                unknown.append(f"{path.relative_to(SRC)}:{text.count(chr(10), 0, hint.start()) + 1}: {hint[0]}")
    assert checked > 50
    assert unknown == []
