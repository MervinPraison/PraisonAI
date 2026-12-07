"""Regression tests for lazy SDK hierarchy registration in praisonai._errors (#7095)."""

import os
import subprocess
import sys


def _run_isolated(code: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = "src/praisonai:src/praisonai-agents"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_importing_wrapper_errors_does_not_eagerly_import_sdk():
    _run_isolated(
        "import sys; "
        "import praisonai._errors; "
        "import praisonai.recipe.exceptions; "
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
        "assert 'praisonaiagents.errors' not in sys.modules; "
        "from praisonaiagents.errors import PraisonAIError; "
        "err = RecipeError('bad recipe'); "
        "assert str(err) == 'bad recipe'; "
        "assert isinstance(err, PraisonAIError); "
        "assert issubclass(_WrapperError, PraisonAIError)"
    )


def test_wrapper_errors_join_sdk_hierarchy_when_sdk_already_loaded():
    _run_isolated(
        "from praisonaiagents.errors import PraisonAIError; "
        "from praisonai._errors import _WrapperError; "
        "from praisonai.recipe.exceptions import RecipeError; "
        "err = RecipeError('bad recipe'); "
        "assert str(err) == 'bad recipe'; "
        "assert isinstance(err, PraisonAIError); "
        "assert issubclass(_WrapperError, PraisonAIError)"
    )
