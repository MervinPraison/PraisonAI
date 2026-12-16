"""The version floors were pip metadata only, and the CUDA pin ignored hardware.

**Floors.** `pyproject.toml` declares `torch>=2.6.0`, `transformers>=4.51.3`
and so on, but nothing checked them at runtime — and pip is routinely bypassed:
`--no-deps`, a hand-built conda env, `setup_conda_env.sh` pinning its own
torch. The failure then arrives as whatever traceback the mismatched package
happens to raise, several imports deep, long after the CLI accepted the run.

**The installer.** Every Linux host got one fixed conda CUDA build and an
x86_64 Miniconda regardless of what was in it. On an aarch64 DGX Spark or a
Blackwell card that produces a working-*looking* environment that fails at the
first kernel; on a CPU-only host it installs a CUDA build that can never run.
And unsloth's companions were installed by separate pip calls after it.
"""

import re
try:
    import tomllib                      # 3.11+
except ModuleNotFoundError:             # 3.10, which pyproject still supports
    import tomli as tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from praisonai_train import preflight as pf

ROOT = Path(__file__).resolve().parents[3]
SETUP_SH = ROOT / "praisonai_train" / "setup" / "setup_conda_env.sh"


# --------------------------------------------------------------------------- #
# The floors match the packaging metadata
# --------------------------------------------------------------------------- #
def _llm_specs():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return data["project"]["optional-dependencies"]["cuda"]


def _spec_name(spec):
    return re.match(r"^([A-Za-z0-9_.-]+)", spec).group(1).lower().replace("-", "_")


def _declared_floors():
    declared = {}
    for spec in _llm_specs():
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*>=\s*([0-9][0-9A-Za-z.]*)", spec)
        if m:
            declared[_spec_name(spec)] = m.group(2)
    return declared


def test_the_floors_match_pyproject():
    """Otherwise the runtime check and pip disagree about what is required.

    A floor that is lower here than in pyproject lets a broken environment
    through; higher, and it refuses one pip would have built. Both directions:
    a floor declared in pyproject but not checked at runtime is the
    `--no-deps` hole this module exists to close.
    """
    floors = {**pf.FLOORS, "gguf": pf.GGUF_MIN_VERSION}
    assert floors == _declared_floors()


def test_gguf_is_in_the_llm_extra():
    """`gguf_file` makes unsloth refuse to load without the `gguf` package."""
    assert _declared_floors().get("gguf") == "0.10.0"


def test_reranker_extra_requires_working_adapter_and_retrieval_evaluation():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    reranker = {req.name: req.specifier for req in map(Requirement, extras["reranker"])}
    embedding = {req.name: req.specifier for req in map(Requirement, extras["embedding"])}

    assert "6.3.0" in reranker["sentence-transformers"]
    assert "6.2.0" not in reranker["sentence-transformers"]
    assert "0.19.1" in reranker["peft"]
    assert "0.18.0" not in reranker["peft"]
    assert "3.4.1" in reranker["datasets"]
    assert "5.0.0" in embedding["sentence-transformers"]


# unsloth 2026.12.5's own lower bounds (pypi.org/pypi/unsloth/2026.12.5/json,
# requires_dist). Our floor may be higher (torch), never lower: below it pip
# would build an environment unsloth refuses at import.
UNSLOTH_2026_12_5_FLOORS = {
    "unsloth_zoo": "2026.12.4", "torch": "2.4.0", "transformers": "4.52.4",
    "trl": "0.18.2", "peft": "0.18.0", "accelerate": "0.34.1",
    "bitsandbytes": "0.45.5", "datasets": "3.4.1", "sentencepiece": "0.2.0",
    "huggingface_hub": "0.34.0",
}


def test_no_floor_is_below_what_unsloth_requires():
    for package, floor in UNSLOTH_2026_12_5_FLOORS.items():
        assert package in pf.FLOORS, f"{package} is not checked"
        assert pf.satisfies(pf.FLOORS[package], floor), (
            f"{package} floor {pf.FLOORS[package]} is below unsloth's {floor}")


def test_unsloth_floor_is_2026_12_5():
    assert pf.FLOORS["unsloth"] == "2026.12.5"


def test_no_upper_bound_blocks_a_newer_transformers():
    """qwen4_moe needs transformers>=5.26, installed with --no-deps over
    unsloth's own `<=5.17`. An upper bound here (or in the runtime check)
    would refuse that working environment."""
    for spec in _llm_specs():
        assert "<" not in spec, f"upper bound in the llm extra: {spec}"
    assert pf.satisfies("5.27.0", pf.FLOORS["transformers"])


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("installed,floor,ok", [
    ("2.6.0", "2.6.0", True),
    ("2.7.1", "2.6.0", True),
    ("2.5.1", "2.6.0", False),
    ("2.10.0", "2.9.0", True),      # not a string comparison
    ("2.9.0", "2.10.0", False),
    ("2025.9.1", "2025.9.1", True),
    ("2025.8.9", "2025.9.1", False),
])
def test_versions_compare_numerically(installed, floor, ok):
    assert pf.satisfies(installed, floor) is ok


def test_a_prerelease_of_the_required_version_counts():
    # Refusing 2.6.0rc1 against a 2.6.0 floor blocks people testing upstream,
    # and unsloth's own checks are release-level too.
    assert pf.satisfies("2.6.0rc1", "2.6.0") is True
    assert pf.satisfies("2.6.0.dev20250101", "2.6.0") is True


def test_a_missing_version_never_satisfies():
    assert pf.satisfies(None, "2.6.0") is False
    assert pf.satisfies("", "2.6.0") is False


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
def test_absent_and_stale_are_reported_differently(monkeypatch):
    # They need different remedies: install versus upgrade.
    monkeypatch.setattr(pf, "installed_version",
                        lambda p: None if p == "torch" else "0.0.1")
    problems = pf.check({"torch": "2.6.0", "trl": "0.18.2"})
    assert ("torch", None, "2.6.0") in problems
    assert ("trl", "0.0.1", "0.18.2") in problems
    text = pf.describe(problems)
    assert "Missing: torch" in text
    assert "trl 0.0.1 is older than the required 0.18.2" in text


def test_the_report_names_a_command_that_installs_everything(monkeypatch):
    monkeypatch.setattr(pf, "installed_version", lambda p: None)
    text = pf.describe(pf.check({"torch": "2.6.0", "trl": "0.18.2"}))
    assert 'pip install -U "torch>=2.6.0" "trl>=0.18.2"' in text


def test_a_healthy_environment_reports_nothing(monkeypatch):
    monkeypatch.setattr(pf, "installed_version", lambda p: "9999.0.0")
    assert pf.check() == []


def test_base_training_preflight_does_not_require_gguf(monkeypatch):
    monkeypatch.setattr(pf, "installed_version", lambda p: None if p == "gguf" else "9999.0.0")
    assert pf.check() == []


def test_the_lazy_import_checks_before_importing(monkeypatch):
    import inspect

    from praisonai_train.train.llm import trainer

    src = inspect.getsource(trainer._lazy_import_training_deps)
    check = src.index("from praisonai_train.preflight import")
    imports = src.index("import torch")
    assert check < imports, (
        "the floors are checked after the imports that would fail on them")


# --------------------------------------------------------------------------- #
# The installer: detection (dry run) and what it actually runs (stubbed tools)
# --------------------------------------------------------------------------- #
import os
import subprocess

_STUB = "#!/bin/bash\n{body}\n"


def _stubs(tmp_path, os_name, arch, cap=None, driver=None):
    """A PATH whose uname / nvidia-smi describe the host we want to pretend to be."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)

    def stub(name, body):
        f = bin_dir / name
        f.write_text(_STUB.format(body=body))
        f.chmod(0o755)

    # Anything with a side effect fails loudly here, so a dry run that stops
    # being dry cannot touch the host (the full-run tests replace these).
    for tool in ("sudo", "apt-get", "wget", "curl", "conda", "pip", "ollama", "dpkg"):
        stub(tool, "echo \"unexpected call: $0 $*\" >&2; exit 97")
    stub("uname", f'case "$1" in -s) echo {os_name};; -m) echo {arch};; *) echo {os_name};; esac')
    if cap:
        stub("nvidia-smi", f"""case "$*" in
  -L) echo "GPU 0: Fake GPU (UUID: GPU-0)";;
  *compute_cap*) echo "{cap}";;
  *) echo "| NVIDIA-SMI 580.00   Driver Version: 580.00   CUDA Version: {driver}     |";;
esac""")
    else:
        stub("nvidia-smi", "exit 9")      # present but no GPU
    return bin_dir


def _run(tmp_path, bin_dir, dry_run=True, extra_env=None):
    # The host's own /proc/driver/nvidia must not decide a simulated host.
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path / "home"),
           "PRAISONAI_NVIDIA_PROC_DIR": str(tmp_path / "no-nvidia-proc")}
    if dry_run:
        env["PRAISONAI_SETUP_DRY_RUN"] = "1"
    env.update(extra_env or {})
    (tmp_path / "home").mkdir(exist_ok=True)
    return subprocess.run(["bash", str(SETUP_SH)], env=env, capture_output=True,
                          text=True, timeout=60)


@pytest.mark.parametrize("os_name,arch,cap,driver,index,miniconda", [
    # DGX Spark: aarch64 + GB10 (sm_121) + a CUDA 13 driver.
    ("Linux", "aarch64", "12.1", "13.0", "cu130", "Linux-aarch64"),
    # Blackwell on an older driver still needs a cu128+ build.
    ("Linux", "x86_64", "12.0", "12.8", "cu128", "Linux-x86_64"),
    # B300 (sm_103) and B200 (sm_100): data-centre Blackwell, same rule.
    ("Linux", "x86_64", "10.3", "13.0", "cu130", "Linux-x86_64"),
    ("Linux", "x86_64", "10.0", "12.8", "cu128", "Linux-x86_64"),
    ("Linux", "x86_64", "10.0", "12.6", "cpu", "Linux-x86_64"),
    # Ampere / Ada / Hopper: cu126, or cu124 when the driver is older.
    ("Linux", "x86_64", "8.6", "12.8", "cu126", "Linux-x86_64"),
    ("Linux", "x86_64", "9.0", "12.4", "cu124", "Linux-x86_64"),
    ("Linux", "x86_64", None, None, "cpu", "Linux-x86_64"),
])
def test_the_installer_chooses_the_wheel_for_this_host(
        tmp_path, os_name, arch, cap, driver, index, miniconda):
    out = _run(tmp_path, _stubs(tmp_path, os_name, arch, cap, driver))
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"PyTorch wheel index: {index}" in out.stdout, out.stdout
    assert f"Miniconda3-latest-{miniconda}.sh" in out.stdout
    assert "Dry run: nothing installed." in out.stdout


def test_a_driver_too_old_for_any_cuda_build_is_warned(tmp_path):
    out = _run(tmp_path, _stubs(tmp_path, "Linux", "x86_64", "8.6", "11.8"))
    assert "no PyTorch CUDA build matches this driver" in out.stdout
    assert "PyTorch wheel index: cpu" in out.stdout


def test_macos_keeps_its_conda_pytorch(tmp_path):
    out = _run(tmp_path, _stubs(tmp_path, "Darwin", "arm64"))
    assert out.returncode == 0, out.stderr
    assert "MacOSX-arm64" in out.stdout
    assert "PyTorch wheel index: conda (macOS)" in out.stdout


def test_an_unknown_linux_architecture_is_refused(tmp_path):
    out = _run(tmp_path, _stubs(tmp_path, "Linux", "riscv64"))
    assert out.returncode == 1
    assert "Unsupported Linux architecture: riscv64" in out.stdout


def _full_run(tmp_path, os_name, arch, cap=None, driver=None, extra_env=None):
    """Run the real script end to end with every side-effecting tool stubbed."""
    bin_dir = _stubs(tmp_path, os_name, arch, cap, driver)
    log = tmp_path / "calls.log"
    pip = bin_dir / "fake-pip"
    pip.write_text(_STUB.format(body=f'''echo "pip $*" >> {log}
case "$1 $2" in
  "show torch") echo "Version: 2.13.0+cu130";;
  "show torchvision") echo "Version: 0.28.0+cu130";;
esac'''))
    pip.chmod(0o755)
    for name, body in {
        "conda": f'echo "conda $*" >> {log}; [ "$1" = run ] && echo {pip}; true',
        "dpkg": "exit 0", "ollama": "exit 0", "sudo": f'echo "sudo $*" >> {log}',
        "wget": f'echo "wget $*" >> {log}', "curl": f'echo "curl $*" >> {log}',
    }.items():
        f = bin_dir / name
        f.write_text(_STUB.format(body=body))
        f.chmod(0o755)
    activate = tmp_path / "home" / "miniconda" / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("")
    out = _run(tmp_path, bin_dir, dry_run=False, extra_env=extra_env)
    assert out.returncode == 0, out.stdout + out.stderr
    return log.read_text().splitlines()


def _installs(calls):
    return [c for c in calls if c.startswith("pip install") and "--upgrade pip" not in c]


def test_torch_comes_only_from_the_selected_index(tmp_path):
    """With PyPI as an extra index, pip took PyPI's newest torch, which can be
    built for a newer CUDA than the driver runs. --index-url allows only the
    selected build."""
    installs = _installs(_full_run(tmp_path, "Linux", "aarch64", "12.1", "13.0"))
    torch_line = installs[0]
    assert "https://download.pytorch.org/whl/cu130" in torch_line
    assert "--extra-index-url" not in torch_line
    assert "torch>=" in torch_line and "torchvision" in torch_line
    assert "unsloth" not in torch_line


def test_unsloth_and_its_companions_install_in_one_resolve_with_torch_held(tmp_path):
    """Separate pip calls after unsloth could move trl / datasets /
    transformers outside the bounds unsloth set; one resolve cannot. torch is
    held at what the first step installed."""
    calls = _full_run(tmp_path, "Linux", "aarch64", "12.1", "13.0")
    rest = [c for c in _installs(calls) if "unsloth>=" in c]
    assert len(rest) == 1, calls
    line = rest[0]
    for pkg in ("unsloth>=", "unsloth_zoo>=", "trl>=", "transformers>=", "datasets>=",
                "peft>=", "bitsandbytes>=", "praisonai-train"):
        assert pkg in line, f"{pkg} is not in the single resolve"
    assert " -c " in line and "torch>=" not in line
    constraints = line.split(" -c ", 1)[1].split()[0]
    assert open(constraints).read().split() == ["torch==2.13.0+cu130", "torchvision==0.28.0+cu130"]
    assert "hf_transfer" not in line


def test_newer_transformers_is_opt_in_and_no_deps(tmp_path):
    default = _installs(_full_run(tmp_path, "Linux", "aarch64", "12.1", "13.0"))
    assert not any("--no-deps" in c for c in default)
    (tmp_path / "b").mkdir()
    calls = _installs(_full_run(tmp_path / "b", "Linux", "aarch64", "12.1", "13.0",
                                extra_env={"PRAISONAI_TRANSFORMERS": "5.27.0"}))
    assert calls[-1] == "pip install --no-deps transformers==5.27.0"


def test_linux_conda_no_longer_pins_a_cuda_build(tmp_path):
    calls = _full_run(tmp_path, "Linux", "x86_64", "8.6", "12.8")
    create = [c for c in calls if c.startswith("conda create")]
    assert create and "pytorch" not in create[0], create


def test_the_installer_specs_equal_the_llm_extra(tmp_path):
    out = _run(tmp_path, _stubs(tmp_path, "Linux", "x86_64", "8.6", "12.8"))
    line = next(l for l in out.stdout.splitlines() if l.startswith("Packages: "))
    script = {_spec_name(s): s for s in line[len("Packages: "):].split()}
    torch_line = next(l for l in out.stdout.splitlines() if l.startswith("PyTorch packages: "))
    script.update({_spec_name(s): s for s in torch_line[len("PyTorch packages: "):]
                   .split(" (only", 1)[0].split()})
    for spec in _llm_specs():
        name = _spec_name(spec)
        assert name in script, f"{name} is in the llm extra but not installed"
        assert script[name] == spec, f"installer {script[name]!r} != pyproject {spec!r}"


def test_a_cpu_host_is_warned_that_training_will_refuse(tmp_path):
    # trainer.py raises on a missing CUDA GPU, so an installer that silently
    # builds a CPU env hands the user a working-looking dead end.
    out = _run(tmp_path, _stubs(tmp_path, "Linux", "x86_64"))
    assert "no GPU detected" in out.stdout


def test_the_script_still_parses():
    assert subprocess.run(["bash", "-n", str(SETUP_SH)]).returncode == 0


# --------------------------------------------------------------------------- #
# The installed PyTorch has kernels for this GPU
# --------------------------------------------------------------------------- #
# A cu126 build (or an old praison_env) on Blackwell passes every version
# floor and then dies at the first kernel with "no kernel image is available".
CU126 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
CU130 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]


@pytest.mark.parametrize("cap,arches", [
    ((10, 3), CU126),                  # B300 on a cu126 build
    ((10, 0), CU126),                  # B200
    ((12, 1), CU126),                  # GB10 / DGX Spark
    ((10, 3), ["sm_90", "sm_100a"]),   # an arch-specific cubin runs on its own arch only
])
def test_a_torch_without_kernels_for_the_gpu_is_reported(cap, arches):
    msg = pf.cuda_arch_problem(cap, arches, torch_version="2.7.0+cu126")
    assert msg and f"sm_{cap[0]}{cap[1]}" in msg and "2.7.0+cu126" in msg
    assert "cu128" in msg and "praison_env" in msg


@pytest.mark.parametrize("cap,arches", [
    ((10, 3), CU130),                  # sm_100 cubins run on sm_103
    ((12, 1), CU130),                  # sm_120 cubins run on sm_121
    ((9, 0), CU126),
    ((8, 9), CU126),                   # Ada runs sm_86 cubins
    ((13, 0), CU130),                  # newer GPU: PTX compute_120 JIT-compiles
    ((10, 0), ["sm_100a"]),
])
def test_a_torch_with_kernels_for_the_gpu_is_quiet(cap, arches):
    assert pf.cuda_arch_problem(cap, arches) is None


@pytest.mark.parametrize("cap,arches", [(None, CU126), ((10, 3), []), ((10, 3), None)])
def test_unknown_capability_or_arch_list_never_blocks(cap, arches):
    assert pf.cuda_arch_problem(cap, arches) is None


def _validate(monkeypatch, cap, arches):
    from praisonai_train.train.llm import trainer as trainer_mod

    class _Cuda:
        is_available = staticmethod(lambda: True)
        get_device_capability = staticmethod(lambda *a: cap)
        get_arch_list = staticmethod(lambda: arches)

    class _Torch:
        cuda = _Cuda()
        __version__ = "2.7.0+cu126"

    monkeypatch.setattr(trainer_mod, "torch", _Torch(), raising=False)
    monkeypatch.setattr("praisonai_train.preflight.build_tool_problems", lambda *a, **k: [])
    monkeypatch.setattr("praisonai_train.preflight.environment_problems", lambda *a, **k: [])
    obj = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    obj.config = {"model_name": "unsloth/Qwen3-0.6B", "max_seq_length": 512,
                  "dataset": [{"name": "x"}], "huggingface_save": False,
                  "backend": "cuda"}  # pinned: auto resolves to mlx on an Apple Silicon host
    obj.validate_config()


def test_training_refuses_a_torch_without_kernels_for_the_gpu(monkeypatch):
    with pytest.raises(ValueError, match="sm_103"):
        _validate(monkeypatch, (10, 3), CU126)


def test_training_accepts_a_torch_with_kernels_for_the_gpu(monkeypatch):
    _validate(monkeypatch, (10, 3), CU130)


# --------------------------------------------------------------------------- #
# The installed PyTorch targets a CUDA the driver runs
# --------------------------------------------------------------------------- #
# pip takes PyPI's newest torch, which can be a cu130 wheel on a CUDA 12.x
# driver: nvidia-smi sees the GPU, torch.cuda.is_available() is False, and
# unsloth refuses to import, so infer / export fail with no hint why.
@pytest.mark.parametrize("driver", ["12.6", "12.4", "12.9"])
def test_a_torch_newer_than_the_driver_is_reported(driver):
    msg = pf.cuda_driver_problem("13.0", driver, torch_version="2.14.1+cu130",
                                 compute_cap="8.6")
    assert msg and "2.14.1+cu130" in msg and f"CUDA {driver}" in msg
    assert "https://download.pytorch.org/whl/cu12" in msg


@pytest.mark.parametrize("driver,cap,index", [
    ("12.9", "8.6", "cu126"), ("12.4", "8.0", "cu124"),
    ("12.8", "12.0", "cu128"), ("13.0", "10.0", "cu130"), ("13.0", "9.0", "cu126"),
])
def test_the_wheel_index_matches_the_driver_and_gpu(driver, cap, index):
    """pip's default resolve takes PyPI's newest torch (cu130); the message names
    the index this driver runs, Blackwell only on cu128 or newer."""
    assert pf._pick_torch_index(driver, cap) == index
    if driver.startswith("12"):
        msg = pf.cuda_driver_problem("13.0", driver, compute_cap=cap)
        assert f"https://download.pytorch.org/whl/{index}" in msg
        assert "setup-conda-env" in msg


@pytest.mark.parametrize("driver", ["12.2", "11.8", None, "unknown"])
def test_no_index_fits_an_older_or_unknown_driver(driver):
    assert pf._pick_torch_index(driver, "8.6") is None


def test_a_driver_with_no_matching_wheel_keeps_the_generic_advice():
    msg = pf.cuda_driver_problem("13.0", "12.2")
    assert "GPU architecture" in msg and "download.pytorch.org/whl/" not in msg


@pytest.mark.parametrize("cap", [None, "unknown", "10.0", "12.0"])
def test_driver_hint_needs_a_compatible_gpu_and_wheel(cap):
    msg = pf.cuda_driver_problem("13.0", "12.6", compute_cap=cap)
    assert "GPU architecture" in msg and "download.pytorch.org/whl/" not in msg


def test_the_python_table_matches_the_installer_table():
    """setup_conda_env.sh and the runtime advice must pick the same wheel."""
    block = re.search(r'TORCH_INDEX_TABLE="\n(.*?)\n"', SETUP_SH.read_text(), re.S).group(1)
    rows = tuple(tuple(line.split()) for line in block.splitlines() if line.strip())
    assert rows == pf._TORCH_INDEX_TABLE


@pytest.mark.parametrize("capabilities,index", [
    ("12.0\n", "cu128"),
    ("8.6\n9.0\n", "cu126"),
    ("8.6\n12.0\n", None),
    ("8.6\n[Not Supported]\n", None),
    ("\n", None),
])
def test_the_probe_passes_the_gpu_compute_capability(monkeypatch, capabilities, index):
    import subprocess

    _fake_torch(monkeypatch, "13.0", available=False)

    def run(cmd, **kw):
        out = (capabilities if "--query-gpu=compute_cap" in cmd
               else "| Driver Version: 570.00  CUDA Version: 12.8 |\n")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    msg = pf.torch_driver_problem(which=lambda n: "/usr/bin/" + n)
    assert msg and (f"whl/{index}" in msg if index else "download.pytorch.org/whl/" not in msg)


@pytest.mark.parametrize("torch_cuda,driver", [
    ("12.4", "12.6"), ("12.8", "12.6"), ("13.0", "13.0"), (None, "12.6"),
    ("13.0", None), ("13.0", "unknown"),
])
def test_a_driver_that_runs_the_build_or_unknown_versions_are_quiet(torch_cuda, driver):
    assert pf.cuda_driver_problem(torch_cuda, driver) is None


def _fake_torch(monkeypatch, cuda, available):
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.__version__ = f"2.14.1+cu{(cuda or '').replace('.', '')}"
    torch.version = types.SimpleNamespace(cuda=cuda)
    torch.cuda = types.SimpleNamespace(is_available=lambda: available)
    monkeypatch.setitem(sys.modules, "torch", torch)


def _smi(cuda="12.6", code=0):
    import subprocess

    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd, code, stdout=f"| NVIDIA-SMI 560.35.03  Driver Version: 560.35.03  "
                              f"CUDA Version: {cuda}     |\n", stderr="")
    return run, calls


def test_the_probe_reads_the_driver_from_nvidia_smi(monkeypatch):
    _fake_torch(monkeypatch, "13.0", available=False)
    run, _ = _smi("12.6")
    msg = pf.torch_driver_problem(which=lambda n: "/usr/bin/" + n, run=run)
    assert msg and "CUDA 13.0" in msg and "CUDA 12.6" in msg


@pytest.mark.parametrize("cuda,available,smi,code", [
    ("13.0", True, "/usr/bin/nvidia-smi", 0),   # GPU usable: nothing to report
    (None, False, "/usr/bin/nvidia-smi", 0),     # CPU build: not a driver mismatch
    ("13.0", False, None, 0),                    # no nvidia-smi: cannot tell
    ("13.0", False, "/usr/bin/nvidia-smi", 9),   # nvidia-smi fails: no GPU / driver
])
def test_the_probe_stays_quiet_when_it_cannot_blame_the_driver(monkeypatch, cuda, available,
                                                               smi, code):
    _fake_torch(monkeypatch, cuda, available)
    run, calls = _smi("12.6", code)
    assert pf.torch_driver_problem(which=lambda n: smi, run=run) is None
    if available or cuda is None:
        assert calls == [], "nvidia-smi is only asked when torch sees no GPU"


def test_the_lazy_import_names_the_driver_mismatch_when_unsloth_refuses(monkeypatch):
    """unsloth raises NotImplementedError at import without a usable GPU; the
    trainer turns that into the driver/torch message instead."""
    import builtins

    from praisonai_train.train.llm import trainer as trainer_mod

    real_import = builtins.__import__

    def refuse_unsloth(name, *a, **k):
        if name == "unsloth":
            raise NotImplementedError("Unsloth cannot find any torch accelerator? You need a GPU.")
        return real_import(name, *a, **k)

    monkeypatch.setattr(pf, "check", lambda *a, **k: [])
    monkeypatch.setattr(pf, "torch_driver_problem", lambda: "built for CUDA 13.0 ... whl/cu126")
    monkeypatch.setattr(builtins, "__import__", refuse_unsloth)
    with pytest.raises(RuntimeError, match="whl/cu126") as info:
        trainer_mod._lazy_import_training_deps()
    assert isinstance(info.value.__cause__, NotImplementedError)


def test_the_lazy_import_keeps_the_unsloth_error_when_the_driver_is_not_to_blame(monkeypatch):
    import builtins

    from praisonai_train.train.llm import trainer as trainer_mod

    real_import = builtins.__import__

    def refuse_unsloth(name, *a, **k):
        if name == "unsloth":
            raise NotImplementedError("no accelerator")
        return real_import(name, *a, **k)

    monkeypatch.setattr(pf, "check", lambda *a, **k: [])
    monkeypatch.setattr(pf, "torch_driver_problem", lambda: None)
    monkeypatch.setattr(builtins, "__import__", refuse_unsloth)
    with pytest.raises(NotImplementedError, match="no accelerator"):
        trainer_mod._lazy_import_training_deps()
