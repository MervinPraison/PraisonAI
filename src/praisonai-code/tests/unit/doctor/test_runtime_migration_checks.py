"""``praisonai doctor runtime``: reports settings without touching those that work."""

import pytest
import yaml

import praisonaiagents.runtime.doctor_registry as doctor_registry
from praisonai_code.cli.features.doctor.checks.runtime_migration_checks import (
    check_runtime_config_migration,
)
from praisonai_code.cli.features.doctor.models import CheckStatus, DoctorConfig
from praisonaiagents.runtime import Finding

MODES = [{}, {"fix": True}, {"fix": True, "execute": True}]
WORKING = "# my team\nroles:\n  coder:\n    role: Coder\n    cli_backend: claude-code\n"


@pytest.fixture
def check(tmp_path, monkeypatch):
    """Run the check on a config text; returns the result and what the folder holds after it."""
    monkeypatch.setattr(doctor_registry, "_default_registry", doctor_registry.DoctorRulesRegistry())
    path = tmp_path / "agents.yaml"

    def run(text, **flags):
        path.write_text(text)
        result = check_runtime_config_migration(DoctorConfig(config_file=str(path), **flags))
        return result, path.read_text(), sorted(p.name for p in tmp_path.iterdir())

    return run


@pytest.mark.parametrize("flags", MODES)
def test_a_working_cli_backend_passes_and_stays(check, flags):
    result, text, files = check(WORKING, **flags)
    assert result.status is CheckStatus.PASS, result
    assert (text, files) == (WORKING, ["agents.yaml"])


@pytest.mark.parametrize("flags", MODES)
def test_a_cli_backend_without_effect_is_reported_and_left_to_the_author(check, flags):
    config = "cli_backend: codex-cli\n" + WORKING
    result, text, files = check(config, **flags)
    assert result.status is CheckStatus.WARN, result
    assert "cli_backend: codex-cli" in result.details and "each role or agent" in result.details
    assert "by hand" in result.remediation
    assert (text, files) == (config, ["agents.yaml"])


class _Rename:
    """A plugin rule with a fix."""

    rule_id = "rename"

    def collect_findings(self, config):
        if "old" not in config:
            return []
        return [Finding(rule_id=self.rule_id, severity="warning", message="'old' is now 'new'")]

    def apply_fix(self, config):
        config["new"] = config.pop("old")
        return config


def test_a_fix_is_previewed_and_written_only_with_execute(check):
    doctor_registry.register_rule(_Rename())

    result, text, _ = check("old: 1\n")
    assert (result.status, text) == (CheckStatus.WARN, "old: 1\n")
    assert "--fix" in result.remediation

    result, text, files = check("old: 1\n", fix=True)
    assert (result.status, text, files) == (CheckStatus.WARN, "old: 1\n", ["agents.yaml"])
    assert '+  "new": 1' in result.details and "--execute" in result.remediation

    result, text, files = check("old: 1\n", fix=True, execute=True)
    assert (result.status, yaml.safe_load(text)) == (CheckStatus.PASS, {"new": 1})
    assert len(files) == 2  # and the backup
