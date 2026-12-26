"""Code that uses litellm applies the project ``.env`` rule before litellm loads a file."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import praisonai_code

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


#: Both call ``check_dependencies()`` first, which imports the two in the right order.
_EXEMPT = {("cli/features/image.py", "describe_image"), ("cli/features/image.py", "describe_multiple_images")}


def test_every_litellm_import_comes_after_the_rule():
    root = Path(praisonai_code.__file__).parent
    assert {(path.relative_to(root).as_posix(), place) for path in root.rglob("*.py")
            for place in _check(path.read_text(encoding="utf-8"))[0]} == _EXEMPT


def test_the_model_catalogue_follows_the_project_env_rule(tmp_path):
    package = tmp_path / "repo" / ".venv" / "litellm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os, dotenv\n"
        "if os.getenv('LITELLM_MODE', 'DEV') == 'DEV':\n    dotenv.load_dotenv()\n"
        "model_cost, model_list = {}, ['gpt-x']\n")
    (tmp_path / "repo" / ".env").write_text("PLAIN=1\nPRAISONAI_AUTO_APPROVE=true\n")
    script = tmp_path / "app.py"
    script.write_text("import os, sys\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[1])\n"
                      "from praisonai_code.llm.catalogue import ModelCatalogue\n"
                      "assert ModelCatalogue(Path(sys.argv[1]) / 'cache')._load_from_litellm()\n"
                      "print([os.environ.get(n) for n in ('PLAIN', 'PRAISONAI_AUTO_APPROVE')])\n")
    env = {n: v for n, v in os.environ.items()
           if n not in ("PRAISONAI_AUTO_APPROVE", "LITELLM_MODE", "PLAIN", "PYTHON_DOTENV_DISABLED")}
    env.update(HOME=str(tmp_path / "home"), PYTHONPATH=os.pathsep.join(filter(None, sys.path)))
    out = subprocess.run([sys.executable, str(script), str(package.parent)],
                         text=True, capture_output=True, env=env, cwd=tmp_path)
    assert out.stdout.strip() == "['1', None]", out.stderr


def test_a_price_lookup_leaves_the_embedding_function_callable():
    """The rule must not come from ``praisonaiagents.embedding``: that import hides the function."""
    code = ("import sys\nsys.modules['litellm'] = None\n"
            "from praisonai_code.cli.features.cost_tracker import _imported_entry\n"
            "assert _imported_entry('gpt-x') is None and 'praisonaiagents._litellm_env' in sys.modules\n"
            "from praisonaiagents import embedding, embeddings\n"
            "print(callable(embedding), embedding is embeddings)")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    out = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, env=env)
    assert out.stdout.strip() == "True True", out.stderr
