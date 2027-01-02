"""``praisonai_code.cli.main`` keeps its helpers and fills its own availability flags."""
import subprocess
import sys

import pytest

from praisonai_code.cli import main

LAZY = {"_get_inbuilt_tools": "get_inbuilt_tools", "_get_generate_config": "get_generate_config",
        "_get_auto_generator": "get_auto_generator", "_get_agents_generator": "get_agents_generator"}
FLAGS = ["GRADIO_AVAILABLE", "CREWAI_AVAILABLE", "AUTOGEN_AVAILABLE", "PRAISONAI_AVAILABLE",
         "TRAIN_AVAILABLE", "CALL_MODULE_AVAILABLE"]


@pytest.mark.parametrize("name,target", LAZY.items())
def test_wrapper_helpers(monkeypatch, name, target):
    seen = []
    module = type("M", (), {target: staticmethod(lambda: "value")})
    monkeypatch.setattr("praisonai_code._wrapper_bridge.import_wrapper_module",
                        lambda n: seen.append(n) or module)
    assert getattr(main, name)() == "value"
    assert seen == ["praisonai.cli.legacy.inbuilt_tools"]


@pytest.mark.parametrize("name", ["registry", "validators", "workflow_framework"])
def test_framework_modules(monkeypatch, name):
    monkeypatch.setattr("praisonai_code._wrapper_bridge.import_wrapper_module", lambda n: n)
    function = {"workflow_framework": "workflow"}.get(name, name)
    assert getattr(main, f"_fw_{function}_module")() == f"praisonai.framework_adapters.{name}"


SHARED = ["_AVAILABILITY_FLAGS", "_compute_availability_flag", "stream_subprocess", "_get_call_module", *LAZY,
          "_fw_registry_module", "_fw_validators_module", "_fw_workflow_module"]


@pytest.mark.parametrize("name", SHARED)
def test_helpers_have_one_definition(name):
    from praisonai_code.cli.legacy import praison_ai

    assert getattr(main, name) is getattr(praison_ai, name)


def test_flags_are_filled_in_this_module_only_on_use():
    code = (f"from praisonai_code.cli import main\nflags = {FLAGS}\n"
            "assert not set(flags) & set(vars(main))\n"
            "assert main.PRAISONAI_AVAILABLE is True and 'PRAISONAI_AVAILABLE' in vars(main)\n"
            "main._ensure_availability_flags()\n"
            "assert set(flags) <= set(vars(main))\n"
            "from praisonai_code.cli.legacy import praison_ai\n"
            "assert not set(flags) & set(vars(praison_ai))\n")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stderr == ""


def test_call_module_is_not_installed(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(ImportError) as error:
        main._get_call_module()
    assert str(error.value) == 'Call feature is not installed. Install with: pip install "praisonai[call]"'


def test_stream_subprocess(capfd):
    main.stream_subprocess([sys.executable, "-c", "print('one'); print('two')"])
    assert capfd.readouterr().out == "one\ntwo\n"
    with pytest.raises(subprocess.CalledProcessError) as error:
        main.stream_subprocess([sys.executable, "-c", "raise SystemExit(3)"])
    assert error.value.returncode == 3
