"""GGUF / Ollama export: disk + memory preflight, the direct llama.cpp route,
a missing `ollama` binary, and the ChatML Modelfile for Qwen-style MoE models.

Measured on a B300 pod exporting Qwen4-35B-A3B: unsloth's route wrote a 16-bit
merge plus a full BF16 GGUF (~2.1x the model) and filled the volume; the merge
ran in host RAM beside a training job and the pod was OOM-killed.
"""

import json
import os
import re
import subprocess
import sys
import types
from collections import namedtuple
from pathlib import Path

import pytest

from praisonai_train.train import _export_preflight as pre
from praisonai_train.train import _llamacpp, _ollama
from praisonai_train.train.llm.trainer import TrainModel

GB = 1024 ** 3
Usage = namedtuple("Usage", "total used free")


# ------------------------------------------------------------------ helpers
class FakeModel:
    """Records the export calls a trainer makes on the unsloth model."""

    def __init__(self, nbytes=0):
        self.calls = []
        self.nbytes = nbytes

    def parameters(self):
        class P:
            def __init__(self, n):
                self.n = n

            def numel(self):
                return self.n
        return [P(self.nbytes // 2)] if self.nbytes else []

    def save_pretrained_merged(self, path, tok, save_method=None):
        self.calls.append(("merged", path, save_method))
        os.makedirs(path, exist_ok=True)
        Path(path, "config.json").write_text("{}")

    def save_pretrained_gguf(self, path, tok, quantization_method=None):
        self.calls.append(("unsloth_gguf", path, quantization_method))
        os.makedirs(path, exist_ok=True)
        Path(path, f"unsloth.{quantization_method.upper()}.gguf").write_text("gguf")


def _trainer(tmp_path, **cfg):
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"model_name": "acme/Qwen4-35B-A3B", "hf_model_name": str(tmp_path / "out"),
                 "quantization_method": "q4_k_m", **cfg}
    tm.model = FakeModel()
    tm.hf_tokenizer = None
    tm.processor = None
    return tm


@pytest.fixture
def quiet_host(monkeypatch):
    """Plenty of memory, no other GPU process, llama.cpp present."""
    monkeypatch.setattr(pre, "memory_info", lambda: pre.MemoryInfo("host", available=10_000 * GB))
    monkeypatch.setattr(pre, "gpu_processes", lambda: [])
    monkeypatch.setattr(_llamacpp, "direct_route_available", lambda: True)


# ------------------------------------------------------------------ 1. disk
def test_unsloth_route_counts_merge_bf16_and_quant():
    plan = pre.disk_plan(100 * GB, "q4_k_m", "unsloth")
    assert set(plan.steps) == {"16-bit merge", "BF16 GGUF (intermediate)", "q4_k_m GGUF"}
    assert 2.3 * 100 * GB < plan.total < 2.5 * 100 * GB


def test_direct_route_skips_the_bf16_gguf():
    plan = pre.disk_plan(100 * GB, "q4_k_m", "direct")
    assert "BF16 GGUF (intermediate)" not in plan.steps
    assert plan.total < pre.disk_plan(100 * GB, "q4_k_m", "unsloth").total - 50 * GB
    # q8_0 is written by the converter directly: merge + final only.
    assert len(pre.disk_plan(100 * GB, "q8_0", "direct").steps) == 2


def test_model_size_from_safetensors_index(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 70 * GB}, "weight_map": {}}))
    assert pre.model_bytes_16bit(None, [str(tmp_path)]) == 70 * GB
    # A bnb 4-bit checkpoint under-counts the merge, so it is not trusted.
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"bits": 4}}))
    assert pre.model_bytes_16bit(None, [str(tmp_path)]) is None
    assert pre.model_bytes_16bit(None, [str(tmp_path)], override_gb=2) == 2 * GB


def test_loaded_4bit_weights_count_at_full_size():
    qs = types.SimpleNamespace(shape=(1000, 1000))
    p = types.SimpleNamespace(quant_state=qs, numel=lambda: 500_000 // 2)
    m = types.SimpleNamespace(parameters=lambda: [p])
    assert pre.loaded_model_bytes(m) == 2_000_000


def test_export_refuses_when_neither_route_fits(tmp_path, monkeypatch, quiet_host):
    monkeypatch.setattr(pre, "free_bytes", lambda d: 50 * GB)
    tm = _trainer(tmp_path, model_size_gb=70)
    with pytest.raises(RuntimeError) as err:
        tm.save_model_gguf()
    msg = str(err.value)
    assert "Not enough disk" in msg and "50.0 GB free" in msg and "BF16 GGUF" in msg
    assert tm.model.calls == []  # nothing written


def test_default_switches_to_direct_when_unsloth_wont_fit(tmp_path, monkeypatch, quiet_host, capsys):
    # 70 GB model: unsloth needs ~167 GB, direct ~129 GB.
    monkeypatch.setattr(pre, "free_bytes", lambda d: 140 * GB)
    seen = {}

    def fake_direct(merged, out, quant, name=None, intermediate="q8_0", **kw):
        seen.update(merged=merged, quant=quant, intermediate=intermediate)
        path = Path(out) / f"{name}.{quant.upper()}.gguf"
        path.write_text("gguf")
        return path

    monkeypatch.setattr(_llamacpp, "export_gguf_direct", fake_direct)
    tm = _trainer(tmp_path, model_size_gb=70)
    path = tm.save_model_gguf()
    assert "direct llama.cpp route" in capsys.readouterr().out
    assert [c[0] for c in tm.model.calls] == ["merged"]  # no save_pretrained_gguf
    assert seen["quant"] == "q4_k_m" and seen["intermediate"] == "q8_0"
    assert Path(path).is_file()
    assert not Path(seen["merged"]).exists()  # merged folder cleaned up
    modelfile = Path(path).parent / "Modelfile"
    assert f"FROM ./{Path(path).name}" in modelfile.read_text()


def test_explicit_unsloth_route_that_wont_fit_names_the_direct_route(tmp_path, monkeypatch, quiet_host):
    monkeypatch.setattr(pre, "free_bytes", lambda d: 140 * GB)
    tm = _trainer(tmp_path, model_size_gb=70, gguf_route="unsloth")
    with pytest.raises(RuntimeError, match="gguf_route: direct"):
        tm.save_model_gguf()


@pytest.mark.parametrize("failure_stage", ["merge", "convert"])
def test_direct_export_preserves_previous_merge_on_failure(tmp_path, monkeypatch, failure_stage):
    trainer = _trainer(tmp_path)
    out = tmp_path / "out"
    old_weights = out / "merged_16bit" / "previous.safetensors"
    old_weights.parent.mkdir(parents=True)
    old_weights.write_text("previous export")
    scratch = []
    save = trainer.model.save_pretrained_merged

    def save_merged(path, tokenizer, save_method):
        scratch.append(Path(path))
        save(path, tokenizer, save_method=save_method)
        if failure_stage == "merge":
            raise RuntimeError("export failed")

    def fail_conversion(*args, **kwargs):
        raise RuntimeError("export failed")

    monkeypatch.setattr(trainer.model, "save_pretrained_merged", save_merged)
    monkeypatch.setattr(_llamacpp, "export_gguf_direct", fail_conversion)

    with pytest.raises(RuntimeError, match="export failed"):
        trainer._save_gguf_direct(out)

    assert old_weights.read_text() == "previous export"
    assert scratch and all(not path.exists() for path in scratch)


def test_direct_hub_export_uses_the_new_artifact(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "older-export.Q4_K_M.gguf").write_text("previous model")
    current = out / "current-export.Q4_K_M.gguf"
    monkeypatch.setattr(trainer, "_gguf_preflight", lambda repo: "direct")
    monkeypatch.setattr(trainer, "_save_gguf_direct", lambda repo: str(current))
    uploaded = []
    monkeypatch.setattr(trainer, "_upload_gguf", lambda repo, path: uploaded.append(Path(path)))

    trainer.push_model_gguf()

    assert uploaded == [current]


def test_hub_push_rejects_a_missing_saved_gguf(tmp_path, monkeypatch):
    import huggingface_hub

    trainer = _trainer(tmp_path)
    (tmp_path / "Modelfile").write_text("FROM ./missing.gguf")

    def unexpected_upload(*args, **kwargs):
        pytest.fail("a missing GGUF must fail before opening a Hub client")

    monkeypatch.setattr(huggingface_hub, "HfApi", unexpected_upload)
    with pytest.raises(RuntimeError, match="GGUF artifact.*missing.gguf"):
        trainer.push_model_gguf(saved_gguf=tmp_path / "missing.gguf")


def test_unsloth_route_kept_when_it_fits(tmp_path, monkeypatch, quiet_host):
    monkeypatch.setattr(pre, "free_bytes", lambda d: 1000 * GB)
    tm = _trainer(tmp_path, model_size_gb=70)
    tm.save_model_gguf()
    assert tm.model.calls[0][0] == "unsloth_gguf"


def test_bad_route_value_is_refused():
    with pytest.raises(ValueError, match="gguf_route"):
        pre.choose_route("fast", GB, "q4_k_m", 100 * GB, ".", True)


def test_new_keys_are_known():
    for key in ("gguf_route", "gguf_intermediate", "model_size_gb", "export_check_memory"):
        assert key in TrainModel.KNOWN_KEYS


# ------------------------------------------------------------------ direct route commands
def test_direct_export_converts_to_q8_then_quantizes(tmp_path):
    ran = []

    def run(cmd, **kw):
        ran.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[3]).write_text("x")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    out = _llamacpp.export_gguf_direct(
        tmp_path / "merged", tmp_path / "gguf", "q4_k_m", name="m",
        python="py", convert_script="convert_hf_to_gguf.py", quantize_bin="llama-quantize", run=run)
    assert ran[0][:2] == ["py", "convert_hf_to_gguf.py"]
    assert ran[0][ran[0].index("--outtype") + 1] == "q8_0"
    assert ran[1][0] == "llama-quantize" and ran[1][-1] == "Q4_K_M"
    assert "--allow-requantize" in ran[1]
    assert out == tmp_path / "gguf" / "m.Q4_K_M.gguf"
    assert not list((tmp_path / "gguf").glob("*intermediate*"))


def test_direct_export_q8_is_one_step(tmp_path):
    ran = []

    def run(cmd, **kwargs):
        ran.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).write_text("converted weights")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    path = _llamacpp.export_gguf_direct(tmp_path, tmp_path / "g", "q8_0", python="py",
                                       convert_script="c.py", run=run)
    assert len(ran) == 1 and ran[0][-1] == "q8_0"
    assert path.read_text() == "converted weights"


@pytest.mark.parametrize("quant", ["q8_0", "q4_k_m"])
def test_direct_conversion_failure_preserves_published_gguf(tmp_path, quant):
    out = tmp_path / "gguf"
    out.mkdir()
    published = out / f"m.{quant.upper()}.gguf"
    published.write_text("previous model")

    def run(cmd, **kwargs):
        converting = "--outfile" in cmd
        output_index = cmd.index("--outfile") + 1 if converting else 3
        Path(cmd[output_index]).write_text("incomplete model")
        if converting and quant == "q4_k_m":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "export failed")

    with pytest.raises(RuntimeError, match="export failed"):
        _llamacpp.export_gguf_direct(
            tmp_path, out, quant, name="m", python="py",
            convert_script="c.py", quantize_bin="q", run=run,
        )

    assert published.read_text() == "previous model"
    assert list(out.iterdir()) == [published]


def test_direct_export_failure_is_a_clear_error(tmp_path):
    run = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "boom: bad arch")
    with pytest.raises(RuntimeError, match="(?s)convert_hf_to_gguf.py failed.*boom"):
        _llamacpp.export_gguf_direct(tmp_path, tmp_path / "g", "q4_k_m", python="py",
                                     convert_script="c.py", quantize_bin="q", run=run)


def test_convert_script_found_through_llama_cpp_dir(tmp_path, monkeypatch):
    (tmp_path / "convert_hf_to_gguf.py").write_text("")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path))
    monkeypatch.delenv("LLAMA_CPP_CONVERT", raising=False)
    assert _llamacpp.find_convert_script() == str(tmp_path / "convert_hf_to_gguf.py")


# ------------------------------------------------------------------ 2. memory
def _usage(used):
    return lambda p: Usage(0, used, 0)


def test_cgroup_v2_limit_and_usage(tmp_path):
    (tmp_path / "memory.max").write_text(str(251 * GB))
    (tmp_path / "memory.current").write_text(str(200 * GB))
    shm = tmp_path / "shm"
    shm.mkdir()
    info = pre.memory_info(tmp_path, shm, disk_usage=_usage(30 * GB))
    assert info.source == "cgroup v2" and info.available == 51 * GB
    assert info.shm_used == 30 * GB


def test_cgroup_v1_fallback(tmp_path):
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "memory.limit_in_bytes").write_text(str(64 * GB))
    (tmp_path / "memory" / "memory.usage_in_bytes").write_text(str(4 * GB))
    info = pre.memory_info(tmp_path, None)
    assert info.source == "cgroup v1" and info.available == 60 * GB


def test_unlimited_cgroup_falls_back_to_host_minus_shm(tmp_path):
    (tmp_path / "memory.max").write_text("max")
    (tmp_path / "memory.current").write_text("1")
    shm = tmp_path / "shm"
    shm.mkdir()
    info = pre.memory_info(tmp_path, shm, disk_usage=_usage(10 * GB),
                           host_available=lambda: 100 * GB)
    assert info.source == "host" and info.available == 90 * GB


def test_merge_that_does_not_fit_in_ram_is_refused():
    info = pre.MemoryInfo("cgroup v2", 251 * GB, 200 * GB, 51 * GB, shm_used=30 * GB)
    with pytest.raises(RuntimeError) as err:
        pre.check_merge_memory(70 * GB, info)
    msg = str(err.value)
    assert "16-bit merge" in msg and "51.0 GB" in msg and "/dev/shm" in msg


def test_merge_close_to_the_limit_warns():
    info = pre.MemoryInfo("cgroup v2", 251 * GB, 160 * GB, 91 * GB)
    assert any("close to" in w for w in pre.check_merge_memory(80 * GB, info))


def test_trainer_refuses_before_merging_when_ram_is_short(tmp_path, monkeypatch):
    monkeypatch.setattr(pre, "free_bytes", lambda d: 1000 * GB)
    monkeypatch.setattr(pre, "memory_info",
                        lambda: pre.MemoryInfo("cgroup v2", 251 * GB, 220 * GB, 31 * GB))
    monkeypatch.setattr(pre, "gpu_processes", lambda: [])
    monkeypatch.setattr(_llamacpp, "direct_route_available", lambda: True)
    tm = _trainer(tmp_path, model_size_gb=70)
    with pytest.raises(RuntimeError, match="Not enough memory"):
        tm.save_model_gguf()
    assert tm.model.calls == []
    # export_check_memory: false skips it.
    tm.config["export_check_memory"] = False
    tm.save_model_gguf()
    assert tm.model.calls


def test_other_gpu_process_is_a_warning():
    def run(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd, 0, f"{os.getpid()}, python, 100 MiB\n4242, python train.py, 150000 MiB\n", "")
    procs = pre.gpu_processes(run=run, which=lambda n: "/usr/bin/nvidia-smi")
    assert procs == ["4242, python train.py, 150000 MiB"]
    info = pre.MemoryInfo("host", available=1000 * GB)
    assert any("another GPU process" in w for w in pre.check_merge_memory(GB, info, procs))


def test_no_nvidia_smi_is_not_an_error():
    assert pre.gpu_processes(which=lambda n: None) == []

    def boom(cmd, **kw):
        raise OSError("nvidia-smi crashed")
    assert pre.gpu_processes(run=boom, which=lambda n: "x") == []


# ------------------------------------------------------------------ 3. no ollama
def test_missing_ollama_writes_modelfile_and_prints_create(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(_ollama.shutil, "which", lambda n: None)
    monkeypatch.setattr(_ollama, "ensure_ollama_running",
                        lambda *a, **k: pytest.fail("must not try to start ollama"))
    mf = tmp_path / "Modelfile"
    _ollama.create_and_push_ollama_model("me/m", "latest", "FROM x\n", quantization="q4_k_m",
                                         hf_repo="me/m-GGUF", modelfile_path=str(mf))
    out = capsys.readouterr().out
    assert mf.read_text() == "FROM x\n"
    assert f"ollama create me/m:latest -f {mf} --quantize q4_k_m" in out
    assert "ollama run hf.co/me/m-GGUF" in out


def test_trainer_without_ollama_still_writes_gguf_and_modelfile(tmp_path, monkeypatch, quiet_host, capsys):
    monkeypatch.setattr(_ollama.shutil, "which", lambda n: None)
    monkeypatch.setattr(pre, "free_bytes", lambda d: 1000 * GB)
    tm = _trainer(tmp_path, model_size_gb=1, ollama_model="me/qwen4-tuned",
                  hf_model_name="me/qwen4-tuned-GGUF", huggingface_save_gguf=True)
    monkeypatch.chdir(tmp_path)
    gguf = tm.create_and_push_ollama_model()
    out = capsys.readouterr().out
    assert Path(gguf).is_file() and gguf.endswith(".gguf")
    modelfile = Path(gguf).parent / "Modelfile"
    assert modelfile.read_text().startswith(f"FROM ./{Path(gguf).name}")
    assert f"ollama create me/qwen4-tuned:latest -f {os.path.abspath(modelfile)}" in out
    assert "ollama run hf.co/me/qwen4-tuned-GGUF" in out


# ------------------------------------------------------------------ 4. ChatML Modelfile
QWEN_CHATML = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
               "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n"
               "{% if enable_thinking is defined and enable_thinking is false %}"
               "<think>\n\n</think>\n\n{% endif %}{% endif %}")


def _qwen(tmp_path, model_name="Qwen/Qwen4-35B-A3B", **cfg):
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"model_name": model_name, "hf_model_name": "out",
                 "chat_template": "own", "enable_thinking": False, **cfg}
    tm.hf_tokenizer = types.SimpleNamespace(chat_template=QWEN_CHATML)
    return tm


def _no_unsloth(monkeypatch, content=None):
    save = types.ModuleType("unsloth.save")
    save.create_ollama_modelfile = lambda *a: content
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    monkeypatch.setitem(sys.modules, "unsloth.save", save)


def _stops(content):
    return [m.strip('"') for m in re.findall(r"^PARAMETER stop (.+)$", content, re.M)]


@pytest.mark.parametrize("name", ["Qwen/Qwen4-35B-A3B", "unsloth/Qwen3.5-35B-A3B",
                                  "acme/support-bot-35b"])
def test_qwen_moe_fallback_is_chatml_with_im_end_stop(tmp_path, monkeypatch, name):
    _no_unsloth(monkeypatch)
    content = _qwen(tmp_path, name).prepare_modelfile_content()
    template = content.split('TEMPLATE """', 1)[1].split('"""', 1)[0]
    assert "<|im_start|>assistant" in template and "<|im_end|>" in template
    assert "<|start_header_id|>" not in template
    assert "<|im_end|>" in _stops(content)
    # The trained template writes an empty think block on the reply prompt
    # with thinking off, so the served one does too: on each generation
    # prompt, never inside an assistant turn that has content.
    gen = template.split('ne .Role "assistant") $last }}', 1)[1]
    assert gen.startswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert template.count("<think>") == 2  # messages branch + legacy .Prompt branch
    assert "{{ if .Content }}{{ .Content }}" in template


UNSLOTH_QWEN = ('FROM out\nTEMPLATE """{{ range .Messages }}<|im_start|>'
                '{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n'
                '<think>\n\n</think>\n\n"""\nPARAMETER stop "<|endoftext|>"\n')
PLAIN_CHATML = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
                "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def test_think_block_follows_the_saved_template(tmp_path, monkeypatch):
    """Lead: the served format matches training. The template decides, not a
    hard-coded rule: it writes the block -> kept once; it does not -> removed."""
    _no_unsloth(monkeypatch, UNSLOTH_QWEN)
    content = _qwen(tmp_path).prepare_modelfile_content()
    assert content.count("<think>") == 1
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n" in content
    assert "<|im_end|>" in _stops(content)
    plain = _qwen(tmp_path)
    plain.hf_tokenizer = types.SimpleNamespace(chat_template=PLAIN_CHATML)
    assert "<think>" not in plain.prepare_modelfile_content()


def test_unrenderable_template_falls_back_to_enable_thinking(tmp_path, monkeypatch):
    _no_unsloth(monkeypatch, UNSLOTH_QWEN)
    tm = _qwen(tmp_path)
    tm.hf_tokenizer = types.SimpleNamespace(chat_template="{% broken")
    assert "<think>" not in tm.prepare_modelfile_content()
    on = _qwen(tmp_path, enable_thinking=True)
    on.hf_tokenizer = types.SimpleNamespace(chat_template="{% broken")
    assert "<think>" in on.prepare_modelfile_content()


def test_non_chatml_unsloth_modelfile_is_replaced_for_qwen(tmp_path, monkeypatch):
    _no_unsloth(monkeypatch, 'FROM out\nTEMPLATE """{{ .Prompt }}"""\n')
    content = _qwen(tmp_path).prepare_modelfile_content()
    assert "<|im_start|>assistant" in content


def test_llama_modelfile_untouched(tmp_path, monkeypatch):
    _no_unsloth(monkeypatch)
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"model_name": "meta-llama/Llama-3.1-8B", "hf_model_name": "out"}
    tm.hf_tokenizer = None
    content = tm.prepare_modelfile_content()
    assert "<|im_end|>" not in content and "<|eot_id|>" in _stops(content)
