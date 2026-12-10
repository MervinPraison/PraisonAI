"""vLLM / SGLang serving with LoRA hot-swap: command building, adapter checks, HTTP calls.

Everything is offline: no engine is installed, no server is started, HTTP is stubbed.
"""
import json
import sys

import pytest
from typer.testing import CliRunner

from praisonai_train.train import _serve_engines as se


def _adapter(tmp_path, name="a", base="unsloth/Qwen3-0.6B", r=8):
    d = tmp_path / name
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base, "r": r}))
    return d


# ---- adapter reading ---------------------------------------------------- #
def test_read_adapter_info(tmp_path):
    d = _adapter(tmp_path, r=32)
    assert se.read_adapter_info(d) == ("unsloth/Qwen3-0.6B", 32)


def test_read_adapter_info_missing_config(tmp_path):
    with pytest.raises(ValueError, match="adapter_config.json"):
        se.read_adapter_info(tmp_path)


def test_parse_lora_specs():
    assert se.parse_lora_specs(["x=/p/x", "y=hf/org-y"]) == [("x", "/p/x"), ("y", "hf/org-y")]
    with pytest.raises(ValueError, match="name=path"):
        se.parse_lora_specs(["nopath"])
    with pytest.raises(ValueError, match="twice"):
        se.parse_lora_specs(["x=/a", "x=/b"])


def test_base_match_ignores_org_case_and_quant_suffix():
    assert se.base_models_match("Qwen/Qwen3-0.6B", "unsloth/Qwen3-0.6B")
    assert se.base_models_match("unsloth/qwen3-0.6b-bnb-4bit", "Qwen/Qwen3-0.6B")
    assert not se.base_models_match("Qwen/Qwen3-1.7B", "unsloth/Qwen3-0.6B")


def test_rank_rounds_up_to_allowed_value():
    assert se.round_rank("vllm", 48) == 64
    assert se.round_rank("vllm", 8) == 8
    assert se.round_rank("sglang", 48) == 48   # SGLang takes any rank


def test_prepare_refuses_base_mismatch(tmp_path):
    d = _adapter(tmp_path, base="Qwen/Qwen3-1.7B")
    with pytest.raises(ValueError, match="base model"):
        se.prepare("vllm", "Qwen/Qwen3-0.6B", [("a", str(d))])
    se.prepare("vllm", "Qwen/Qwen3-0.6B", [("a", str(d))], check_base=False)


# ---- commands ----------------------------------------------------------- #
def test_vllm_command(tmp_path):
    d = _adapter(tmp_path, r=8)
    plan = se.prepare("vllm", "Qwen/Qwen3-0.6B", [("a", str(d))], port=9001,
                      gpu_memory_utilization=0.4, allow_hot_swap=True)
    cmd = plan.argv
    assert cmd[1] == "serve" and cmd[2] == "Qwen/Qwen3-0.6B"
    assert "--enable-lora" in cmd
    assert cmd[cmd.index("--lora-modules") + 1] == f"a={d}"
    assert cmd[cmd.index("--max-lora-rank") + 1] == "8"
    assert cmd[cmd.index("--port") + 1] == "9001"
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.4"
    assert plan.env == {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}


def test_vllm_no_hot_swap_no_env():
    plan = se.prepare("vllm", "m", [])
    assert plan.env == {}
    assert "--enable-lora" not in plan.argv and "--lora-modules" not in plan.argv


def test_sglang_command(tmp_path, monkeypatch):
    d = _adapter(tmp_path, r=16)
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "s3cret")
    plan = se.prepare("sglang", "Qwen/Qwen3-0.6B", [("a", str(d))], port=9002,
                      gpu_memory_utilization=0.5, allow_hot_swap=True)
    cmd = plan.argv
    assert cmd[1:3] == ["-m", "sglang.launch_server"]
    assert cmd[cmd.index("--model-path") + 1] == "Qwen/Qwen3-0.6B"
    assert cmd[cmd.index("--lora-paths") + 1] == f"a={d}"
    assert cmd[cmd.index("--max-lora-rank") + 1] == "16"
    assert cmd[cmd.index("--mem-fraction-static") + 1] == "0.5"
    assert "--enable-lora" in cmd
    assert "s3cret" not in " ".join(cmd) and "s3cret" not in plan.display()


def test_sglang_hot_swap_needs_admin_key(monkeypatch):
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SGLANG_ADMIN_API_KEY"):
        se.prepare("sglang", "m", [], allow_hot_swap=True, max_lora_rank=16)


def test_hot_swap_without_adapters_needs_rank_for_sglang(monkeypatch):
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "k")
    with pytest.raises(ValueError, match="max-lora-rank"):
        se.prepare("sglang", "m", [], allow_hot_swap=True)


def test_explicit_rank_must_cover_adapters(tmp_path):
    d = _adapter(tmp_path, r=32)
    with pytest.raises(ValueError, match="rank 32"):
        se.prepare("vllm", "m", [("a", str(d))], max_lora_rank=16, check_base=False)
    assert se.prepare("vllm", "m", [("a", str(d))], max_lora_rank=64, check_base=False).argv.count("--max-lora-rank") == 1


def test_display_shows_env_prefix():
    plan = se.prepare("vllm", "m", [], allow_hot_swap=True, max_lora_rank=16)
    assert plan.display().startswith("VLLM_ALLOW_RUNTIME_LORA_UPDATING=True ")


# ---- lazy import / missing engine --------------------------------------- #
def test_module_import_pulls_no_engine():
    assert "vllm" not in sys.modules and "sglang" not in sys.modules


def test_missing_engine_error_names_pip_extra(monkeypatch):
    monkeypatch.setattr(se.shutil, "which", lambda _n: None)
    monkeypatch.setattr(se.importlib.util, "find_spec", lambda _n: None)
    with pytest.raises(RuntimeError, match=r"pip install .*vllm"):
        se.ensure_installed("vllm")
    with pytest.raises(RuntimeError, match=r"pip install .*sglang"):
        se.ensure_installed("sglang")


# ---- hot swap HTTP ------------------------------------------------------ #
class _Resp:
    def __init__(self, body=b"ok", status=200):
        self._b, self.status = body, status
    def read(self): return self._b
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _capture(monkeypatch, resp=None):
    seen = {}
    def fake(req, timeout=None):
        seen["url"], seen["body"] = req.full_url, json.loads(req.data or b"null")
        seen["auth"] = req.get_header("Authorization")
        return resp or _Resp()
    monkeypatch.setattr(se.urllib.request, "urlopen", fake)
    return seen


def test_vllm_load_unload_endpoints(monkeypatch):
    seen = _capture(monkeypatch)
    se.lora_load("http://h:8000/", "vllm", "x", "/p/x")
    assert seen["url"] == "http://h:8000/v1/load_lora_adapter"
    assert seen["body"] == {"lora_name": "x", "lora_path": "/p/x"}
    se.lora_unload("http://h:8000", "vllm", "x")
    assert seen["url"] == "http://h:8000/v1/unload_lora_adapter"
    assert seen["body"] == {"lora_name": "x"}


def test_sglang_endpoints_send_admin_key(monkeypatch):
    seen = _capture(monkeypatch)
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "k1")
    se.lora_load("http://h:30000", "sglang", "x", "/p/x")
    assert seen["url"] == "http://h:30000/load_lora_adapter"
    assert seen["auth"] == "Bearer k1"
    se.lora_unload("http://h:30000", "sglang", "x")
    assert seen["url"] == "http://h:30000/unload_lora_adapter"


def test_http_error_is_explained(monkeypatch):
    import urllib.error
    def boom(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
    monkeypatch.setattr(se.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="--allow-hot-swap"):
        se.lora_load("http://h:8000", "vllm", "x", "/p/x")


def test_connection_refused_is_explained(monkeypatch):
    import urllib.error
    def boom(req, timeout=None):
        raise urllib.error.URLError("refused")
    monkeypatch.setattr(se.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="http://h:1"):
        se.lora_load("http://h:1", "vllm", "x", "/p/x")


def test_list_models(monkeypatch):
    _capture(monkeypatch, _Resp(json.dumps({"data": [{"id": "base"}, {"id": "x"}]}).encode()))
    assert se.list_models("http://h:8000") == ["base", "x"]


# ---- CLI ---------------------------------------------------------------- #
def _app():
    from praisonai_train.cli.app import app
    return app


def test_cli_dry_run_prints_command_and_starts_nothing(tmp_path, monkeypatch):
    d = _adapter(tmp_path)
    monkeypatch.setattr(se, "ensure_installed", lambda e: pytest.fail("dry run must not need the engine"))
    monkeypatch.setattr(se.subprocess, "Popen", lambda *a, **k: pytest.fail("dry run started a process"))
    r = CliRunner().invoke(_app(), ["serve", "--engine", "vllm", "Qwen/Qwen3-0.6B",
                                    "--lora", f"a={d}", "--allow-hot-swap", "--dry-run"])
    assert r.exit_code == 0, r.output
    assert "vllm serve Qwen/Qwen3-0.6B" in r.output and "--lora-modules" in r.output
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True" in r.output


def test_cli_engine_missing_exits_with_hint(monkeypatch):
    monkeypatch.setattr(se.shutil, "which", lambda _n: None)
    monkeypatch.setattr(se.importlib.util, "find_spec", lambda _n: None)
    r = CliRunner().invoke(_app(), ["serve", "--engine", "sglang", "m"])
    assert r.exit_code == 1 and "pip install" in r.output


def test_cli_lora_load_unload(monkeypatch):
    calls = []
    monkeypatch.setattr(se, "lora_load", lambda *a, **k: calls.append(("load", a, k)) or "ok")
    monkeypatch.setattr(se, "lora_unload", lambda *a, **k: calls.append(("unload", a, k)) or "ok")
    r = CliRunner().invoke(_app(), ["serve", "lora", "load", "--url", "http://h:8000",
                                    "--name", "x", "--path", "/p/x"])
    assert r.exit_code == 0, r.output
    r = CliRunner().invoke(_app(), ["serve", "lora", "unload", "--url", "http://h:8000", "--name", "x"])
    assert r.exit_code == 0, r.output
    assert [c[0] for c in calls] == ["load", "unload"]
    assert calls[0][1][:4] == ("http://h:8000", "vllm", "x", "/p/x")


def test_cli_legacy_gguf_serve_still_routes(tmp_path):
    r = CliRunner().invoke(_app(), ["serve", "--gguf", str(tmp_path / "none.gguf")])
    assert r.exit_code == 1 and "GGUF not found" in r.output
    r = CliRunner().invoke(_app(), ["serve"])
    assert r.exit_code == 1 and "Nothing to serve" in r.output


def test_sglang_python_env_selects_interpreter(monkeypatch, tmp_path):
    py = tmp_path / "python"
    py.write_text("#!/bin/sh\nexit 0\n")
    py.chmod(0o755)
    monkeypatch.setenv("SGLANG_PYTHON", str(py))
    plan = se.prepare("sglang", "m", [])
    assert plan.argv[0] == str(py)
    monkeypatch.setattr(se.importlib.util, "find_spec", lambda _n: None)
    se.ensure_installed("sglang")          # the chosen interpreter can import it (exit 0)
    py.write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(RuntimeError, match="SGLANG_PYTHON"):
        se.ensure_installed("sglang")


def test_engines_bind_to_localhost_unless_asked():
    """vllm/sglang serve (and hot-swap endpoints) stay off the network by default."""
    from typer.testing import CliRunner
    from praisonai_train.cli.app import app
    for engine in ("vllm", "sglang"):
        res = CliRunner().invoke(app, ["serve", "--engine", engine, "Qwen/Qwen3-0.6B", "--dry-run"])
        assert res.exit_code == 0, res.output
        assert "--host 127.0.0.1" in res.output and "0.0.0.0" not in res.output
