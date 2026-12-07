"""Regression tests for lazy SDK hierarchy registration in praisonai._errors (#7095)."""

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
_WRAPPER_SRC = str(_REPO_ROOT / "src" / "praisonai")
_SDK_SRC = str(_REPO_ROOT / "src" / "praisonai-agents")


def _run_isolated(code: str) -> None:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    paths = [_WRAPPER_SRC, _SDK_SRC]
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_importing_wrapper_errors_does_not_eagerly_import_sdk():
    _run_isolated(
        "import sys; "
        "import praisonai._errors; "
        "import praisonai.jobs.executor; "
        "import praisonai.templates.tool_override; "
        "assert 'praisonaiagents' not in sys.modules; "
        "assert 'praisonaiagents.errors' not in sys.modules"
    )


def test_wrapper_errors_join_sdk_hierarchy_when_sdk_loads_later():
    _run_isolated(
        "import sys; "
        "from praisonai._errors import _WrapperError; "
        "from praisonai.recipe.exceptions import RecipeError; "
        "err = RecipeError('bad recipe'); "
        "assert err.message == 'bad recipe'; "
        "assert err.agent_id == 'unknown'; "
        "assert err.run_id is None; "
        "assert err.context == {}; "
        "from praisonaiagents.errors import PraisonAIError; "
        "assert str(err) == 'bad recipe'; "
        "assert issubclass(_WrapperError, PraisonAIError); "
        "caught = False\n"
        "try:\n"
        "    raise err\n"
        "except PraisonAIError as exc:\n"
        "    caught = exc is err\n"
        "assert caught"
    )


def test_wrapper_errors_join_sdk_hierarchy_when_sdk_already_loaded():
    _run_isolated(
        "from praisonaiagents.errors import PraisonAIError; "
        "from praisonai._errors import _WrapperError; "
        "from praisonai.recipe.exceptions import RecipeError; "
        "err = RecipeError('bad recipe'); "
        "assert str(err) == 'bad recipe'; "
        "assert issubclass(_WrapperError, PraisonAIError); "
        "caught = False\n"
        "try:\n"
        "    raise err\n"
        "except PraisonAIError as exc:\n"
        "    caught = exc is err\n"
        "assert caught"
    )
