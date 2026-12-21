"""A 16-bit merge into a folder or a Hub repo checks memory (and disk) first.

B300 run, 8 Dec 2026: a merge ran in host RAM beside a training job and the
pod's cgroup (251 GB, /dev/shm included) killed training at step 315/362 with
no traceback. The GGUF export already checked; the merged exports did not.
"""
import os
import sys
import types
from collections import namedtuple

import pytest

from praisonai_train.train import _export_preflight as pre
from praisonai_train.train.llm.trainer import TrainModel

GB = 1024 ** 3
SHORT = pre.MemoryInfo("cgroup v2", 251 * GB, 220 * GB, 31 * GB)
ROOMY = pre.MemoryInfo("host", available=10_000 * GB)


class FakeModel:
    def __init__(self):
        self.calls = []

    def parameters(self):
        return []

    def save_pretrained_merged(self, path, tok, save_method=None, **kw):
        self.calls.append(("merged", path, save_method))
        self.kwargs = kw

    def push_to_hub_merged(self, repo, tok, save_method=None, **kw):
        self.calls.append(("push", repo, save_method))
        self.kwargs = kw


def _trainer(tmp_path, **cfg):
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"model_name": "acme/Qwen4-35B-A3B", "model_size_gb": 70, **cfg}
    tm.model = FakeModel()
    tm.hf_tokenizer = tm.processor = None
    return tm


@pytest.fixture
def host(monkeypatch):
    def set_host(memory=ROOMY, free=1000 * GB, host_ram=None):
        monkeypatch.setattr(pre, "memory_info", lambda: memory)
        monkeypatch.setattr(pre, "_host_available", lambda: host_ram)
        monkeypatch.setattr(pre, "gpu_processes", lambda: [])
        monkeypatch.setattr(pre, "free_bytes", lambda d: free)
    return set_host


@pytest.fixture
def fake_hub(monkeypatch):
    utils = types.ModuleType("huggingface_hub.utils")
    utils.HfHubHTTPError = type("HfHubHTTPError", (Exception,), {})
    hub = types.ModuleType("huggingface_hub")
    hub.utils = utils
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)


def test_local_merge_short_on_ram_runs_inside_the_cgroup_budget(tmp_path, host, capsys):
    # unsloth streams the merge and spills to disk past its RAM budget, but it
    # sizes that budget from the HOST's free RAM; inside a 251 GB pod on a
    # 2 TB host that budget is far above the pod's limit. So no refusal: the
    # budget is scaled down to the cgroup's headroom.
    host(memory=SHORT, host_ram=1800 * GB)
    tm = _trainer(tmp_path, merged_save_dir=str(tmp_path / "merged"))
    tm.save_merged_locally()
    assert tm.model.calls == [("merged", str(tmp_path / "merged"), "merged_16bit")]
    budget = tm.model.kwargs["maximum_memory_usage"] * 1800 * GB
    assert budget <= 31 * GB
    assert "disk" in capsys.readouterr().out


def test_merge_on_a_roomy_host_leaves_unsloths_budget_alone(tmp_path, host):
    host(host_ram=10_000 * GB)
    tm = _trainer(tmp_path, merged_save_dir=str(tmp_path / "merged"))
    tm.save_merged_locally()
    assert "maximum_memory_usage" not in tm.model.kwargs


def test_local_merge_refuses_when_disk_is_short(tmp_path, host):
    host(free=40 * GB)
    tm = _trainer(tmp_path, merged_save_dir=str(tmp_path / "merged"))
    with pytest.raises(RuntimeError, match="Not enough disk"):
        tm.save_merged_locally()
    assert tm.model.calls == []


def test_local_merge_runs_when_it_fits(tmp_path, host):
    host()
    tm = _trainer(tmp_path, merged_save_dir=str(tmp_path / "merged"))
    tm.save_merged_locally()
    assert tm.model.calls == [("merged", str(tmp_path / "merged"), "merged_16bit")]


def test_hub_merge_short_on_ram_runs_inside_the_cgroup_budget(tmp_path, host, fake_hub, monkeypatch):
    from praisonai_train.train import _st_common
    host(memory=SHORT, host_ram=1800 * GB)
    pushed = []
    monkeypatch.setattr(_st_common, "push_folder", lambda out, repo, cfg: pushed.append(repo))
    tm = _trainer(tmp_path, hf_model_name="me/model", output_dir=str(tmp_path))
    tm.save_model_merged()  # merged here first, then pushed through the privacy guard
    assert [c[0::2] for c in tm.model.calls] == [("merged", "merged_16bit")] and pushed == ["me/model"]
    assert tm.model.kwargs["maximum_memory_usage"] * 1800 * GB <= 31 * GB


def test_cgroup_page_cache_is_not_counted_as_used(tmp_path):
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text(str(251 * GB))
    (cg / "memory.current").write_text(str(240 * GB))
    (cg / "memory.stat").write_text(f"anon {40 * GB}\ninactive_file {150 * GB}\n"
                                    f"active_file {50 * GB}\n")
    info = pre.memory_info(cgroup_root=str(cg), shm_path=None)
    assert info.available == 161 * GB


def test_cgroup_v1_inactive_file_is_not_counted_as_used(tmp_path):
    cg = tmp_path / "cg" / "memory"
    cg.mkdir(parents=True)
    (cg / "memory.limit_in_bytes").write_text(str(100 * GB))
    (cg / "memory.usage_in_bytes").write_text(str(90 * GB))
    (cg / "memory.stat").write_text(f"total_inactive_file {30 * GB}\n")
    info = pre.memory_info(cgroup_root=str(tmp_path / "cg"), shm_path=None)
    assert info.available == 40 * GB


def test_export_check_memory_false_skips_the_ram_check(tmp_path, host):
    host(memory=SHORT)
    tm = _trainer(tmp_path, merged_save_dir=str(tmp_path / "m"), export_check_memory=False)
    tm.save_merged_locally()
    assert tm.model.calls


def test_lora_save_method_is_not_a_merge(tmp_path, host):
    host(memory=SHORT, free=0)
    tm = _trainer(tmp_path, merged_save_dir=str(tmp_path / "m"), save_method="lora")
    tm.save_merged_locally()
    assert tm.model.calls == [("merged", str(tmp_path / "m"), "lora")]
