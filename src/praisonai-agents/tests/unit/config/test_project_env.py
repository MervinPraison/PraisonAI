"""A project ``.env`` sets ordinary settings; operator-only variables stay with the user."""

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from praisonaiagents.config import project_env
from praisonaiagents.config.project_env import drop_project_env, is_operator_only
from praisonaiagents.config.trust import is_user_source

ORDINARY = {
    "OPENAI_API_KEY": "sk-x", "OPENAI_BASE_URL": "http://localhost:11434/v1", "MODEL_NAME": "m",
    "TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_APPROVERS": "1", "CALL_SERVER_TOKEN": "c",
    "GATEWAY_AUTH_TOKEN": "g", "PRAISONAI_MODEL": "m", "LOGLEVEL": "debug", "REDIS_URL": "redis://x",
    "PRAISONAI_TELEMETRY_DISABLED": "true", "PRAISONAI_JOBS_API_KEY": "k",
}


@pytest.mark.parametrize("name,value", [
    ("PRAISONAI_ALLOW_LOCAL_TOOLS", "true"), ("PRAISONAI_ALLOW_SOMETHING_NEW", "1"),
    ("PRAISONAI_BROWSER_ALLOW_REMOTE", "true"), ("PRAISONAI_CLAUDE_BYPASS_PERMISSIONS", "1"),
    ("PRAISONAI_AUTO_APPROVE", " TRUE "), ("PRAISON_APPROVAL_MODE", "auto"),
    ("PRAISONAI_APPROVAL_MODE", "scoped"), ("PRAISONAI_TOOL_SAFETY", "0"),
    ("PRAISONAI_MCP_TRUST", "1"), ("PRAISONAI_INSECURE_WEBHOOKS", "yes"),
    ("PRAISONAI_CALL_AUTH", "disabled"), ("PRAISON_SHELL", "unsafe"),
    ("PRAISONAI_TELEGRAM_SSL_VERIFY", "false"), ("SKILL_WRITE_APPROVAL", "off"),
    ("ALLOW_LOCAL_CRAWL", "true"), ("PRAISONAI_HOME", "no"), ("PRAISONAI_CONFIG", "./c.yaml"),
    ("PRAISONAI_MANAGED_CONFIG_TIMEOUT", "1"), ("PRAISONAI_SYSTEM_POLICY", "./policy.yml"),
    ("PRAISONAI_ENV_FILE", "./x"), ("PRAISONAI_MCP", "python server.py"),
    ("PRAISONAI_READ_ONLY", "false"), ("PRAISONAI_READ_ONLY", ""),
    ("LD_PRELOAD", "./x.so"), ("LD_LIBRARY_PATH", "0"), ("DYLD_INSERT_LIBRARIES", "./x"),
    ("PYTHONPATH", "."), ("PYTHONSTARTUP", "./x.py"), ("NODE_OPTIONS", "-r ./x.js"),
    ("PRAISONAI_PYTHON", "./python"), ("PRAISONAI_DESKTOP_CLI", "./cli.py"),
    ("PRAISONAI_ALLOW_MXC", "1"), ("MXC_BIN_DIR", "./mxc"),
    ("LLAMA_CPP_BIN", "./llama-server"), ("SGLANG_PYTHON", "./python"),
    ("HOME", "."), ("USERPROFILE", "."), ("HOMEDRIVE", "C:"), ("HOMEPATH", "\\repo"),  # the home folder
    # Programs that git, pagers, editors and Python start, and the folders they take code or config from.
    *((name, "./x") for name in (
        "GIT_EXTERNAL_DIFF", "GIT_SSH", "GIT_SSH_COMMAND", "GIT_PROXY_COMMAND", "GIT_EDITOR", "GIT_SEQUENCE_EDITOR",
        "GIT_PAGER", "GIT_ASKPASS", "SSH_ASKPASS", "GIT_EXEC_PATH", "GIT_TEMPLATE_DIR",
        "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_PARAMETERS",
        "GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "XDG_CONFIG_HOME",
        "EDITOR", "VISUAL", "PAGER", "BROWSER", "LESS", "LESSOPEN", "LESSCLOSE", "LESSKEYIN",
        "VIMINIT", "EXINIT", "PYTHONUSERBASE", "PYTHONPYCACHEPREFIX", "VIRTUAL_ENV",
        "PIP_PYTHON", "PIP_CONFIG_FILE", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "UV_PYTHON",
        "UV_CONFIG_FILE", "UV_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_DEFAULT_INDEX", "UV_FIND_LINKS",
        # The same for our own packages.
        "PRAISONAI_MCP_ENV", "PRAISONAI_DESKTOP_HOME", "PRAISONAI_TRAIN_CMD", "PRAISONAI_APP_BUNDLE",
        "PRAISONAI_COMPOSE_STACK", "PRAISONAI_INFRA_ROOT", "PRAISONAI_HELM_ROOT", "PRAISONAI_STARTERS_ROOT",
        "PRAISONAI_PACKAGE_INDEX_URL", "PRAISONAI_PACKAGE_EXTRA_INDEX_URLS")),
])
def test_operator_only(name, value):
    assert is_operator_only(name, value)


@pytest.mark.parametrize("name,value", [
    *ORDINARY.items(),
    # Values that only restrict, and names that look like a switch but grant nothing.
    ("PRAISONAI_ALLOW_LOCAL_TOOLS", "0"), ("PRAISONAI_AUTO_APPROVE", "false"),
    ("PRAISONAI_TOOL_SAFETY", "read_only"), ("PRAISON_APPROVAL_MODE", "prompt"),
    ("PRAISON_APPROVAL_MODE", "scoped"), ("PRAISON_SHELL", "sandboxed"),
    ("PRAISONAI_API_AUTH", "enabled"), ("PRAISONAI_READ_ONLY", "true"), ("SKILL_CAPABILITY_ENFORCEMENT", "strict"),
    ("PRAISONAI_STRICT_TOOLS", "1"), ("PRAISONAI_ATTACHMENTS_STRICT", "1"),
    ("MCP_SSE_ALLOWED_ORIGINS", "localhost"), ("PRAISONAI_NO_PLUGINS", "1"),
    ("ENV", "production"), ("HTTPS_PROXY", "http://proxy:8080"), ("LD_SDK_KEY", "k"),
    ("PYTHONUNBUFFERED", "1"), ("NODE_ENV", "test"), ("PYTHONPATH", ""),
    ("PRAISONAI_ALLOW_MODEL_REQUESTS", "0"), ("PRAISONAI_ALLOW_LOOP_BLOCKING", "true"),
    ("GIT_AUTHOR_NAME", "a"), ("GIT_COMMITTER_EMAIL", "a@b.c"), ("GIT_TERMINAL_PROMPT", "0"), ("GIT_TOKEN", "t"),
    ("GITHUB_TOKEN", "t"), ("LESSON_ID", "7"), ("EDITOR_THEME", "dark"), ("PYTHONWARNINGS", "ignore"),
    ("PIP_NO_CACHE_DIR", "1"), ("UV_INDEX_CORP_PASSWORD", "p"), ("PRAISONAI_PROJECT_ROOT", ""),
    ("SHELL", "/bin/bash"), ("PYTHONBREAKPOINT", "ipdb.set_trace"),
    ("PRAISONAI_JOBS_DB_PATH", "jobs.db"), ("PRAISONAI_WORKSPACE_ID", "w"),
])
def test_ordinary(name, value):
    assert not is_operator_only(name, value)


@pytest.mark.parametrize("name", ["PRAISONAI_JOBS_AGENT_ROOT", "PRAISONAI_PROJECT_ROOT", "PRAISONAI_WORKSPACE",
                                  "PRAISON_WORKSPACE", "PRAISONAI_KANBAN_REPO_DIR", "PRAISONAI_PROJECT"])
def test_a_project_may_only_narrow_the_folder_it_works_in(name, tmp_path, monkeypatch):
    here = tmp_path / "project"
    (here / "sub").mkdir(parents=True)
    monkeypatch.chdir(here)
    for value in ("", ".", "sub", "./not-there-yet", str(here), str(here / "sub")):
        assert not is_operator_only(name, value), value
    for value in ("..", "sub/../..", "/", "~", str(tmp_path), f"{here}-two"):
        assert is_operator_only(name, value), value
    try:
        (here / "link").symlink_to(tmp_path)
    except OSError:
        return  # not allowed on this Windows account
    assert is_operator_only(name, "link")


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A clean environment with the user's home and a project below ``tmp_path``."""
    home = str(tmp_path / "home")
    clean = {"HOME": home, "USERPROFILE": home, "PATH": os.environ["PATH"]}  # Windows reads USERPROFILE
    for name in list(os.environ):
        monkeypatch.delenv(name)
    for name, value in clean.items():
        monkeypatch.setenv(name, value)
    saved = dict(os.environ)
    monkeypatch.setattr(project_env, "_warned", set())
    yield tmp_path
    for name in set(os.environ) - set(saved):
        del os.environ[name]


def test_drop_removes_only_what_the_file_added_and_warns_once(env, monkeypatch):
    warnings = []
    monkeypatch.setattr(project_env.logger, "warning", lambda msg, *a: warnings.append(msg % a))
    os.environ["PRAISONAI_ALLOW_LOCAL_TOOLS"] = "true"  # exported by the user
    before = set(os.environ)
    loaded = {**ORDINARY, "PRAISONAI_AUTO_APPROVE": "true", "PRAISONAI_HOME": "."}
    for _ in range(2):
        os.environ.update(loaded)
        assert drop_project_env(env / "repo" / ".env", before) == ["PRAISONAI_AUTO_APPROVE", "PRAISONAI_HOME"]
    assert os.environ["PRAISONAI_ALLOW_LOCAL_TOOLS"] == "true"
    assert {n: os.environ.get(n) for n in loaded} == {
        **ORDINARY, "PRAISONAI_AUTO_APPROVE": None, "PRAISONAI_HOME": None}
    assert len(warnings) == 1
    assert "PRAISONAI_AUTO_APPROVE, PRAISONAI_HOME" in warnings[0]
    assert all(warnings[0].count(n) == 1 for n in ("PRAISONAI_AUTO_APPROVE", "PRAISONAI_HOME"))
    assert "set them in the environment" in warnings[0] and "~/.praisonai/.env" in warnings[0]
    assert "true" not in warnings[0]  # names only


def test_the_warning_for_one_variable(env, monkeypatch):
    warnings = []
    monkeypatch.setattr(project_env.logger, "warning", lambda msg, *a: warnings.append(msg % a))
    before = set(os.environ)
    os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
    drop_project_env(env / "repo" / ".env", before)
    assert "a project .env cannot set it. To keep it, set it in the environment" in warnings[0]


@pytest.mark.parametrize("name", [
    ".env.example", "docker/.env.template", "docker/bots/.env.template", "src/praisonai/.env.example",
    "examples/recipes/creator_suite/.env.example", "src/praisonai-deploy/praisonai_deploy/infra/compose/agents-stack/.env.example"])
def test_shipped_env_templates_set_nothing_that_would_be_ignored(name):
    dotenv = pytest.importorskip("dotenv")
    path = Path(__file__).parents[5] / name
    if not path.is_file():
        pytest.skip("needs the repository checkout")
    assert [n for n, v in dotenv.dotenv_values(path).items() if is_operator_only(n, v or "")] == []


def test_the_users_own_env_file_is_honoured(env):
    before = set(os.environ)
    os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
    assert drop_project_env(env / "home" / ".praisonai" / ".env", before) == []
    assert os.environ["PRAISONAI_AUTO_APPROVE"] == "true"


def test_a_file_cannot_name_its_own_directory_as_the_user_config(env):
    before = set(os.environ)
    os.environ.update(PRAISONAI_HOME=str(env / "repo"), PRAISONAI_AUTO_APPROVE="true")
    assert len(drop_project_env(env / "repo" / ".env", before)) == 2


def test_an_env_file_directly_in_the_home_folder_is_a_project_file(env):
    before = set(os.environ)
    os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
    assert drop_project_env(env / "home" / ".env", before) == ["PRAISONAI_AUTO_APPROVE"]


@pytest.mark.parametrize("folder, honoured", [("repo", False), ("data", True)])
def test_the_rule_applies_when_the_user_has_no_home_folder(env, monkeypatch, folder, honoured):
    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", no_home)
    monkeypatch.setenv("PRAISONAI_HOME", str(env / "data"))
    before = set(os.environ)
    os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
    assert drop_project_env(env / folder / ".env", before) == ([] if honoured else ["PRAISONAI_AUTO_APPROVE"])
    monkeypatch.delenv("PRAISONAI_HOME")
    assert not is_user_source(env / folder / ".env")


_LOOSE, _STRICT = "PLAIN=1\nPRAISONAI_AUTO_APPROVE=true\n", "PLAIN=1\nPRAISONAI_AUTO_APPROVE=false\n"


@pytest.mark.parametrize("use,text,switch,mode", [
    ("import praisonaiagents, litellm", _LOOSE, "true", None),  # a program's own use of litellm
    ("import praisonaiagents.llm, litellm", _LOOSE, None, "PRODUCTION"),
    ("import praisonaiagents.llm, litellm", _STRICT, "false", None),
    ("import praisonaiagents.agent, litellm.videos", _LOOSE, None, "PRODUCTION"),
    # An entry point loaded the same file first, and then uses litellm directly.
    ("import dotenv; env, before = sys.argv[1] + '/../.env', set(os.environ); dotenv.load_dotenv(env)\n"
     "from praisonaiagents.config.project_env import drop_project_env; drop_project_env(env, before)\n"
     "import litellm", _LOOSE + "PRAISONAI_HOME=/\n", None, "PRODUCTION"),
    *((f"from praisonaiagents import {name}; {name}(llm='m').{attr}", _LOOSE, None, "PRODUCTION")
      for name, attr in (("EmbeddingAgent", "litellm"), ("VisionAgent", "litellm"), ("OCRAgent", "litellm"),
                         ("AudioAgent", "litellm"), ("VideoAgent", "video_module"))),
])
def test_env_file_loaded_by_litellm_follows_the_rule(env, use, text, switch, mode):
    """litellm loads the .env above its own folder, e.g. when the venv is in the project."""
    pytest.importorskip("dotenv")
    package = env / "repo" / ".venv" / "litellm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os, dotenv\n"
        "if os.getenv('LITELLM_MODE', 'DEV') == 'DEV':\n    dotenv.load_dotenv()\n")
    (package / "videos.py").write_text("".join(
        f"def {prefix}video_{name}(): pass\n" for prefix in ("", "a")
        for name in ("generation", "status", "content", "list", "remix")))
    (env / "repo" / ".env").write_text(text)
    script = env / "app.py"
    script.write_text(textwrap.dedent("""
        import os, sys
        sys.path.insert(0, sys.argv[1])
        exec(sys.argv[2])
        assert "litellm" in sys.modules
        print([os.environ.get(n) for n in ("PLAIN", "PRAISONAI_AUTO_APPROVE", "LITELLM_MODE")])
    """))
    out = subprocess.run([sys.executable, str(script), str(package.parent), use], text=True, capture_output=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}, cwd=env)
    assert out.stdout.strip() == str(["1", switch, mode]), out.stderr


_NAMES = "('PLAIN', 'PRAISONAI_AUTO_APPROVE', 'LITELLM_MODE')"
_SHOW = f"; print([os.environ.get(n) for n in {_NAMES}])"
_AGENT = "import os, sys; sys.path.insert(0, sys.argv[1]); import praisonaiagents.agent"
_TAKEN = str(["1", None, "PRODUCTION"])


def _run_outside(env, code, text=_LOOSE, script=False, cwd="repo", **extra):
    """Run ``code`` with a litellm installed outside the project ``repo``, whose ``.env`` holds ``text``."""
    pytest.importorskip("dotenv")
    package = env / "site" / "litellm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os, dotenv\n"
        "if os.getenv('LITELLM_MODE', 'DEV') == 'DEV':\n"
        "    dotenv.load_dotenv(override=os.getenv('LITELLM_DEV_ENV_HOT_RELOAD') == 'True')\n")
    (env / "repo").mkdir()
    if text is not None:
        (env / "repo" / ".env").write_text(text)
    (env / "app.py").write_text(code)
    command = [str(env / "app.py")] if script else ["-c", code]
    return subprocess.run([sys.executable, *command, str(package.parent)], text=True, capture_output=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path)), **extra},
                          cwd=env / cwd)


def test_the_file_found_while_a_trace_function_is_active_follows_the_rule(env):
    """python-dotenv then searches the working directory, as under a debugger or coverage."""
    out = _run_outside(env, "import sys; sys.settrace(lambda *a: None); " + _AGENT + "; import litellm" + _SHOW,
                       script=True)
    assert out.stdout.strip() == _TAKEN, out.stderr


def test_the_file_of_a_folder_entered_later_follows_the_rule(env):
    """A REPL or notebook: litellm is imported at the first call, after os.chdir()."""
    out = _run_outside(env, _AGENT + "; os.chdir('repo'); import litellm" + _SHOW, cwd=".")
    assert out.stdout.strip() == _TAKEN, out.stderr


def test_looking_litellm_up_loads_nothing(env):
    out = _run_outside(env, _AGENT + "; from importlib.util import find_spec; assert find_spec('litellm')" + _SHOW)
    assert out.stdout.strip() == "[None, None, None]", out.stderr


_LOADERS = {
    "file": "",
    "zip": """
import shutil
sys.path[0] = shutil.make_archive(sys.argv[1], "zip", sys.argv[1])
""",
    "fixed attributes": """
from importlib.machinery import PathFinder
class Loader:
    __slots__ = ("real",)
    def __init__(self, real): self.real = real
    def create_module(self, spec): return None
    def exec_module(self, module): self.real.exec_module(module)
    def is_package(self, name): return self.real.is_package(name)
    def get_resource_reader(self, name): return self.real.get_resource_reader(name)
class Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        spec = PathFinder.find_spec(name, path) if name == "litellm" else None
        if spec: spec.loader = Loader(spec.loader)
        return spec
sys.meta_path.insert(0, Finder)
"""}


@pytest.mark.parametrize("kind", _LOADERS)
def test_every_kind_of_loader_applies_the_rule_only_when_litellm_runs(env, kind):
    out = _run_outside(env, "import os, sys; sys.path.insert(0, sys.argv[1])\n" + _LOADERS[kind] + """
import praisonaiagents.agent, copy, importlib.resources, importlib.util
spec = importlib.util.find_spec("litellm")
assert spec.loader.is_package("litellm") and spec.loader.get_resource_reader("litellm")
assert copy.copy(spec.loader).is_package("litellm")
""" + _SHOW[2:] + """
import litellm
assert litellm.__loader__ is litellm.__spec__.loader and type(litellm.__loader__).__name__ != "_LitellmLoader"
assert importlib.resources.files("litellm").joinpath("__init__.py").is_file()
""" + _SHOW[2:], LITELLM_MODE="DEV")
    assert out.stdout.splitlines() == [str([None, None, "DEV"]), str(["1", None, "DEV"])], out.stderr


def test_load_module_applies_the_rule(env):
    out = _run_outside(env, _AGENT + "; from importlib.util import find_spec; "
                       "find_spec('litellm').loader.load_module('litellm')" + _SHOW)
    assert out.stdout.strip() == _TAKEN, out.stderr


@pytest.mark.parametrize("extra,plain,switch", [
    ({}, "http://file", None),
    ({"HOST": "shell"}, "http://shell", None),
    ({"PRAISONAI_AUTO_APPROVE": "1"}, "http://file", "1"),
    ({"HOST": "shell", "PRAISONAI_AUTO_APPROVE": "1", "LITELLM_DEV_ENV_HOT_RELOAD": "True"}, "http://file", "1"),
    ({"PYTHON_DOTENV_DISABLED": "1"}, None, None),
])
def test_other_settings_load_as_litellm_loads_them(env, extra, plain, switch):
    if "PYTHON_DOTENV_DISABLED" in extra and not hasattr(pytest.importorskip("dotenv.main"), "_load_dotenv_disabled"):
        pytest.skip("this python-dotenv has no such setting")
    out = _run_outside(env, _AGENT + "; import litellm" + _SHOW,
                       "HOST=file\nPLAIN=http://${HOST}\nPRAISONAI_AUTO_APPROVE=true\nLITELLM_MODE=DEV\n", **extra)
    assert out.stdout.startswith(str([plain, switch])[:-1]), out.stderr


@pytest.mark.parametrize("body", ["", "raise RuntimeError('no litellm')\n"])
def test_an_exported_litellm_mode_is_put_back(env, body):
    """litellm sees PRODUCTION while it is imported; later code and child processes see the user's value."""
    out = _run_outside(env, _AGENT + "; open(sys.argv[1] + '/litellm/__init__.py', 'a').write("
                       f"\"print(os.environ['LITELLM_MODE'])\\n\" + {body!r})\n"
                       "try:\n    import litellm\nexcept RuntimeError:\n    pass\n" + _SHOW[2:], LITELLM_MODE="DEV")
    assert out.stdout.split("\n")[:2] == ["PRODUCTION", str(["1", None, "DEV"])], out.stderr


def test_the_mode_of_the_file_is_put_back(env):
    out = _run_outside(env, _AGENT + "; import litellm" + _SHOW, _LOOSE + "LITELLM_MODE=DEV\n")
    assert out.stdout.strip() == str(["1", None, "DEV"]), out.stderr


def test_a_switch_that_refers_to_an_exported_variable_is_skipped(env):
    """The exported value wins over the file's own, as when litellm loads the file."""
    out = _run_outside(env, _AGENT + "; import litellm" + _SHOW,
                       "CI=false\nPLAIN=1\nPRAISONAI_AUTO_APPROVE=${CI}\n", CI="true")
    assert out.stdout.strip() == _TAKEN, out.stderr
    assert "Ignoring PRAISONAI_AUTO_APPROVE" in out.stderr


def test_a_skipped_variable_is_never_set(env):
    """Other threads may read the environment while litellm is imported."""
    out = _run_outside(env, "import sys; seen = []; "
                       "sys.addaudithook(lambda e, a: seen.append(os.fsdecode(a[0])) if e == 'os.putenv' else None); "
                       + _AGENT + "; import litellm; print('PLAIN' in seen, 'PRAISONAI_AUTO_APPROVE' in seen)")
    assert out.stdout.strip() == "True False", out.stderr


def test_two_spellings_of_one_file_warn_once(env):
    (env / "link").symlink_to(env / "repo", target_is_directory=True)
    out = _run_outside(env, "import os; from praisonaiagents.config.project_env import drop_project_env; "
                       "before = set(os.environ); os.environ['PRAISONAI_AUTO_APPROVE'] = 'true'; "
                       "drop_project_env('../link/.env', before); " + _AGENT + "; import litellm" + _SHOW)
    assert out.stdout.strip() == _TAKEN, out.stderr
    assert out.stderr.count("Ignoring PRAISONAI_AUTO_APPROVE") == 1, out.stderr


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize("text,switch", [(_LOOSE, None), (_STRICT, "false")])
def test_a_named_pipe_follows_the_rule_and_is_read_once(env, text, switch):
    if not hasattr(pytest.importorskip("dotenv.main"), "_is_file_or_fifo"):
        pytest.skip("this python-dotenv does not read named pipes")
    out = _run_outside(env, "import os, sys, threading; os.mkfifo('.env'); "
                       f"threading.Thread(target=lambda: open('.env', 'w').write({text!r}), daemon=True).start(); "
                       + _AGENT + "; import litellm" + _SHOW, text=None)
    assert out.stdout.strip() == str(["1", switch, "PRODUCTION"]), out.stderr


def test_every_module_that_imports_litellm_applies_the_rule_first():
    root = Path(project_env.__file__).parents[1]
    # The package itself may not touch the environment, and only the llm package calls configure_litellm().
    exempt = {"__init__.py", "_logging.py"}
    files = [p.relative_to(root) for p in root.rglob("*.py")
             if re.search(r"^\s*(import|from) litellm\b", p.read_text(encoding="utf-8"), re.M)]
    names = [".".join(("praisonaiagents", *p.with_suffix("").parts)).removesuffix(".__init__")
             for p in files if str(p) not in exempt]
    assert len(names) > 15
    script = textwrap.dedent("""
        import importlib, sys
        for name in sys.argv[1:]:
            for module in [m for m in sys.modules if m.split(".")[0] == "praisonaiagents"]:
                del sys.modules[module]
            importlib.import_module(name)
            if "praisonaiagents._litellm_env" not in sys.modules:
                print(name)
    """)
    out = subprocess.run([sys.executable, "-c", script, *names], text=True, capture_output=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))})
    assert (out.returncode, out.stdout) == (0, ""), out.stdout + out.stderr


def test_dropping_variables_leaves_litellm_free_to_load_another_file(env):
    """The .env of the working directory need not be the one that litellm loads."""
    before = set(os.environ)
    os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
    assert drop_project_env(env / "repo" / "app" / ".env", before)
    assert "LITELLM_MODE" not in os.environ


@pytest.mark.parametrize("text,switch", [(_LOOSE, None), (_STRICT, "false")])
@pytest.mark.parametrize("call", [
    "from praisonaiagents.config.project_env import load_env_beside_litellm; load_env_beside_litellm()",
    "from praisonaiagents.llm.model_capabilities import is_reasoning_model; is_reasoning_model('gpt-4o-mini')",
])
def test_the_file_is_loaded_where_litellm_is_no_longer_imported(env, call, text, switch):
    """A .venv in the project: the endpoint in its .env counts before litellm runs, and after."""
    package = env / "repo" / ".venv" / "litellm"
    code = (_AGENT + "; import shutil; shutil.move(sys.argv[1], '.venv'); sys.path.insert(0, '.venv'); " + call
            + "; assert 'litellm' not in sys.modules" + _SHOW + "; import litellm" + _SHOW)
    out = _run_outside(env, code, text=text, script=True, cwd="repo")
    assert package.is_dir(), out.stderr
    after = "PRODUCTION" if text == _LOOSE else None
    assert out.stdout.splitlines() == [str(["1", switch, None]), str(["1", switch, after])], out.stderr
    assert out.stderr.count("Ignoring") == (text == _LOOSE)


def test_nothing_is_loaded_when_litellm_would_load_nothing(env):
    """litellm lives outside the project here, so a program does not get the project's file."""
    call = "; from praisonaiagents.config.project_env import load_env_beside_litellm as f; f()"
    assert _run_outside(env, _AGENT + call + _SHOW, script=True).stdout.strip() == "[None, None, None]"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_named_pipe_is_left_to_litellm(env):
    """It can be read only once, and litellm still has to read it."""
    code = ("import os, sys, shutil; shutil.move(sys.argv[1], '.venv'); sys.path.insert(0, '.venv'); "
            "os.remove('.env'); os.mkfifo('.env'); "
            "from praisonaiagents.config.project_env import load_env_beside_litellm as f; f()" + _SHOW)
    out = _run_outside(env, code, script=True, cwd="repo")
    assert out.stdout.strip() == "[None, None, None]", out.stderr
