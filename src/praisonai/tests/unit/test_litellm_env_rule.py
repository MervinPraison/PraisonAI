"""Code that uses litellm applies the project ``.env`` rule before litellm loads a file."""

import ast
from pathlib import Path

import praisonai_browser
import pytest

import praisonai

_RULE = ("praisonaiagents.agent", "praisonaiagents.llm")  # importing either one installs the rule
_BLOCKS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.If, ast.ExceptHandler)  # an import inside counts only there


def _check(text, ruled=False):
    """Functions of ``text`` that import litellm before one of ``_RULE``, and whether the module itself has the rule."""
    early = set()

    def visit(node, ruled, place):
        before, names = ruled, []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Call) and node.args and ast.unparse(node.func).endswith(("__import__", "import_module")):
            names = [str(getattr(node.args[0], "value", ""))]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            place = node.name
        for name in names:
            if name.split(".")[0] == "litellm" and not ruled:
                early.add(place)
            ruled = ruled or ".".join(name.split(".")[:2]) in _RULE
        for child in ast.iter_child_nodes(node):
            ruled = visit(child, ruled, place)
        return before if isinstance(node, _BLOCKS) else ruled

    return early, visit(ast.parse(text), ruled, "module")


@pytest.mark.parametrize("body,early", [
    ("import praisonaiagents.agent\n    import litellm", set()),
    ("from praisonaiagents.llm import LLM\n    from litellm import completion", set()),
    ("import litellm\n    import praisonaiagents.agent", {"f"}),
    ("if x:\n        import praisonaiagents.agent\n    __import__('litellm')", {"f"}),
    ("pass  # import praisonaiagents.agent\ndef g():\n    import litellm", {"g"}),
    ("import praisonaiagents.agent\ndef g():\n    import litellm", {"g"}),
])
def test_the_check_looks_at_the_order_in_one_function(body, early):
    assert _check(f"def f():\n    {body}\n")[0] == early


@pytest.mark.parametrize("package", [praisonai, praisonai_browser], ids=lambda package: package.__name__)
def test_every_litellm_import_comes_after_the_rule(package):
    root = Path(package.__file__).parent
    texts = {path.relative_to(root): path.read_text(encoding="utf-8") for path in root.rglob("*.py")}
    # A module runs after its package's __init__.py, which has the rule in praisonai.capabilities.
    ruled = {path.parent for path, text in texts.items() if path.name == "__init__.py" and _check(text)[1]}
    assert not {(path.as_posix(), place) for path, text in texts.items()
                for place in _check(text, path.name != "__init__.py" and path.parent in ruled)[0]}
