"""Code that uses litellm applies the project ``.env`` rule before litellm loads a file."""

import os
import re
import subprocess
import sys
from pathlib import Path

import praisonai_code

_IMPORT = re.compile(r"^\s*(?:import litellm\b|from litellm\b)|__import__\(\"litellm\"\)", re.M)


def test_every_module_that_imports_litellm_applies_the_rule():
    root = Path(praisonai_code.__file__).parent
    texts = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in root.rglob("*.py")}
    users = {name for name, text in texts.items() if _IMPORT.search(text)}
    assert {"llm/catalogue.py"} <= users
    assert not [name for name in sorted(users) if "import praisonaiagents.embedding" not in texts[name]
                and name != "cli/features/benchmark.py"]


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
    env = {n: v for n, v in os.environ.items() if n not in ("PRAISONAI_AUTO_APPROVE", "LITELLM_MODE", "PLAIN")}
    env.update(HOME=str(tmp_path / "home"), PYTHONPATH=os.pathsep.join(filter(None, sys.path)))
    out = subprocess.run([sys.executable, str(script), str(package.parent)],
                         text=True, capture_output=True, env=env, cwd=tmp_path)
    assert out.stdout.strip() == "['1', None]", out.stderr
