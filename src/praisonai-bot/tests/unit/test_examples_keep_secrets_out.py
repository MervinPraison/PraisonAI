"""People copy the examples as they are, so tokens there come from the environment."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
FOLDERS = [ROOT / "examples", ROOT / "docker"]
TOKEN_NAMES = {"token", "app_token", "bot_token", "verify_token", "signing_secret"}

# Formats that only a real key has.
REAL_KEY = re.compile(
    r"xox[abeprs]-\d{6,}"
    r"|\bsk-(?:proj-|ant-|svcacct-)?[A-Za-z0-9_-]{32,}"
    r"|\bAIza[\w-]{35}"
    r"|\bgh[opsu]_[A-Za-z0-9]{36}|\bgithub_pat_\w{40,}"
    r"|\b\d{8,10}:AA[\w-]{33}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|BEGIN [A-Z ]*PRIVATE KEY"
)
YAML_TOKEN = re.compile(rf"^\s*(?:-\s*)?({'|'.join(sorted(TOKEN_NAMES))}):[ \t]*([^\s#].*)$", re.M)

pytestmark = pytest.mark.skipif(
    not FOLDERS[0].is_dir(), reason="examples/ not present (installed package)")


def _files(*suffixes):
    for folder in FOLDERS:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and (not suffixes or path.suffix in suffixes):
                yield path.relative_to(ROOT), path.read_text(encoding="utf-8", errors="ignore")


def test_no_real_key_in_the_examples():
    # Report the place only: a failing log must not repeat the key.
    found = [f"{path}:{text.count(chr(10), 0, m.start()) + 1}"
             for path, text in _files() for m in REAL_KEY.finditer(text)]
    assert found == []


def test_yaml_examples_take_channel_tokens_from_the_environment():
    literal = [f"{path}: {m[1]}" for path, text in _files(".yaml", ".yml")
               for m in YAML_TOKEN.finditer(text) if not m[2].strip("\"'").startswith("${")]
    assert literal == []


def test_python_examples_take_channel_tokens_from_the_environment():
    literal = []
    for path, text in _files(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        literal += [
            f"{path}:{kw.value.lineno}: {kw.arg}"
            for node in ast.walk(tree) if isinstance(node, ast.Call) for kw in node.keywords
            if kw.arg in TOKEN_NAMES and isinstance(kw.value, ast.Constant) and kw.value.value
        ]
    assert literal == []


@pytest.mark.parametrize("key", [
    "xoxb-" + "1234567890-abc", "sk-proj-" + "a1B2" * 10, "ghp_" + "a1B2" * 9,
    "123456789:AA" + "a" * 33, "AKIA" + "A1B2" * 4,
])
def test_the_pattern_finds_keys(key):
    assert REAL_KEY.search(f'token: "{key}"')
