"""The capability functions apply the project ``.env`` rule to the file litellm loads."""

import os
import subprocess
import sys


def test_capabilities_follow_the_project_env_rule(tmp_path):
    package = tmp_path / "repo" / ".venv" / "litellm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os, dotenv\n"
        "if os.getenv('LITELLM_MODE', 'DEV') == 'DEV':\n    dotenv.load_dotenv()\n"
        "def rerank(**kwargs):\n"
        "    from praisonaiagents import embedding\n"
        "    print([os.environ.get(n) for n in ('PLAIN', 'PRAISONAI_AUTO_APPROVE')], callable(embedding))\n"
        "    raise SystemExit\n")
    (tmp_path / "repo" / ".env").write_text("PLAIN=1\nPRAISONAI_AUTO_APPROVE=true\n")
    script = tmp_path / "app.py"
    script.write_text("import sys\nsys.path.insert(0, sys.argv[1])\n"
                      "from praisonai.capabilities.rerank import rerank\nrerank('q', ['d'])\n")
    env = {n: v for n, v in os.environ.items()
           if n not in ("PRAISONAI_AUTO_APPROVE", "LITELLM_MODE", "PLAIN", "PYTHON_DOTENV_DISABLED")}
    env.update(HOME=str(tmp_path / "home"), PYTHONPATH=os.pathsep.join(filter(None, sys.path)))
    out = subprocess.run([sys.executable, str(script), str(package.parent)],
                         text=True, capture_output=True, env=env, cwd=tmp_path)
    assert out.stdout.strip() == "['1', None] True", out.stderr
