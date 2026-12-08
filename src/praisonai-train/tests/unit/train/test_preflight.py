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

from praisonai_train import preflight as pf

ROOT = Path(__file__).resolve().parents[3]
SETUP_SH = ROOT / "praisonai_train" / "setup" / "setup_conda_env.sh"


# --------------------------------------------------------------------------- #
# The floors match the packaging metadata
# --------------------------------------------------------------------------- #
def _llm_specs():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return data["project"]["optional-dependencies"]["llm"]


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
    floors = {k.lower(): v for k, v in pf.FLOORS.items()}
    assert floors == _declared_floors()


# unsloth 2026.12.4's own lower bounds (pypi.org/pypi/unsloth/2026.12.4/json,
# requires_dist). Our floor may be higher (torch), never lower: below it pip
# would build an environment unsloth refuses at import.
UNSLOTH_2026_12_4_FLOORS = {
    "unsloth_zoo": "2026.12.3", "torch": "2.4.0", "transformers": "4.52.4",
    "trl": "0.18.2", "peft": "0.18.0", "accelerate": "0.34.1",
    "bitsandbytes": "0.45.5", "datasets": "3.4.1", "sentencepiece": "0.2.0",
    "huggingface_hub": "0.34.0",
}


def test_no_floor_is_below_what_unsloth_requires():
    for package, floor in UNSLOTH_2026_12_4_FLOORS.items():
        assert package in pf.FLOORS, f"{package} is not checked"
        assert pf.satisfies(pf.FLOORS[package], floor), (
            f"{package} floor {pf.FLOORS[package]} is below unsloth's {floor}")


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
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path / "home")}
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
    # Ampere / Ada / Hopper: cu126, or cu124 when the driver is older.
    ("Linux", "x86_64", "8.6", "12.8", "cu126", "Linux-x86_64"),
    ("Linux", "x86_64", "9.0", "12.4", "cu124", "Linux-x86_64"),
    ("Linux", "x86_64", None, None, "cpu", "Linux-x86_64"),
])
def test_the_installer_chooses_the_wheel_for_this_host(
        tmp_path, os_name, arch, cap, driver, index, miniconda):
    out = _run(tmp_path, _stubs(tmp_path, os_name, arch, cap, driver))
    assert out.returncode == 0, out.stdout + out.stderr
    if index == "cpu" and "accelerator: cuda" in out.stdout:
        pytest.skip("this host has a real NVIDIA driver under /proc")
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


def _full_run(tmp_path, os_name, arch, cap=None, driver=None):
    """Run the real script end to end with every side-effecting tool stubbed."""
    bin_dir = _stubs(tmp_path, os_name, arch, cap, driver)
    log = tmp_path / "calls.log"
    pip = bin_dir / "fake-pip"
    pip.write_text(_STUB.format(body=f'echo "pip $*" >> {log}'))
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
    out = _run(tmp_path, bin_dir, dry_run=False)
    assert out.returncode == 0, out.stdout + out.stderr
    return log.read_text().splitlines()


def test_unsloth_and_its_companions_install_in_one_resolve(tmp_path):
    """Separate pip calls after unsloth could move trl / datasets /
    transformers outside the bounds unsloth set; one resolve cannot."""
    calls = _full_run(tmp_path, "Linux", "aarch64", "12.1", "13.0")
    installs = [c for c in calls if c.startswith("pip install") and "--upgrade pip" not in c]
    assert len(installs) == 1, installs
    line = installs[0]
    for pkg in ("unsloth>=", "unsloth_zoo>=", "trl>=", "transformers>=", "datasets>=",
                "peft>=", "bitsandbytes>=", "torch>=", "torchvision"):
        assert pkg in line, f"{pkg} is not in the single resolve"
    assert "--extra-index-url https://download.pytorch.org/whl/cu130" in line
    assert "hf_transfer" not in line


def test_linux_conda_no_longer_pins_a_cuda_build(tmp_path):
    calls = _full_run(tmp_path, "Linux", "x86_64", "8.6", "12.8")
    create = [c for c in calls if c.startswith("conda create")]
    assert create and "pytorch" not in create[0], create


def test_the_installer_specs_equal_the_llm_extra(tmp_path):
    out = _run(tmp_path, _stubs(tmp_path, "Linux", "x86_64", "8.6", "12.8"))
    line = next(l for l in out.stdout.splitlines() if l.startswith("Packages: "))
    script = {_spec_name(s): s for s in line[len("Packages: "):].split()}
    for spec in _llm_specs():
        name = _spec_name(spec)
        assert name in script, f"{name} is in the llm extra but not installed"
        assert script[name] == spec, f"installer {script[name]!r} != pyproject {spec!r}"


def test_a_cpu_host_is_warned_that_training_will_refuse(tmp_path):
    # trainer.py raises on a missing CUDA GPU, so an installer that silently
    # builds a CPU env hands the user a working-looking dead end.
    out = _run(tmp_path, _stubs(tmp_path, "Linux", "x86_64"))
    if "accelerator: cuda" in out.stdout:
        pytest.skip("this host has a real NVIDIA driver under /proc")
    assert "no GPU detected" in out.stdout


def test_the_script_still_parses():
    assert subprocess.run(["bash", "-n", str(SETUP_SH)]).returncode == 0
