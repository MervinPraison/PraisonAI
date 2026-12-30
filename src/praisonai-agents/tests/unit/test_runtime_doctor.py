"""
Unit tests for runtime doctor migration.

Tests the DoctorContractProtocol and built-in cli_backend migration rule.
"""

import tempfile
import unittest
from typing import Any, Dict

from praisonaiagents.runtime.doctor_protocol import (
    DoctorContractProtocol,
    Finding,
    ConfigDiff,
    RepairPlan,
)
from praisonaiagents.runtime.builtin_rules import CliBackendMigrationRule
from praisonaiagents.runtime.doctor_registry import DoctorRulesRegistry


class TestDoctorContractProtocol(unittest.TestCase):
    """Test the DoctorContractProtocol interface."""
    
    def test_protocol_compliance(self):
        """Test that CliBackendMigrationRule implements the protocol correctly."""
        rule = CliBackendMigrationRule()
        
        # Test required attributes/methods exist
        self.assertTrue(hasattr(rule, 'rule_id'))
        self.assertTrue(hasattr(rule, 'collect_findings'))
        self.assertTrue(hasattr(rule, 'apply_fix'))
        
        # Test rule_id is a string
        self.assertIsInstance(rule.rule_id, str)
        self.assertEqual(rule.rule_id, "cli_backend_migration")


class TestCliBackendMigrationRule(unittest.TestCase):
    """Test the built-in cli_backend migration rule."""
    
    def setUp(self):
        self.rule = CliBackendMigrationRule()
    
    def test_no_cli_backend_config(self):
        """Test config without cli_backend has no findings."""
        config = {
            "framework": "praisonai",
            "topic": "testing",
            "roles": {
                "tester": {
                    "role": "Test agent",
                    "goal": "Run tests",
                    "backstory": "An agent that runs tests"
                }
            }
        }
        
        findings = self.rule.collect_findings(config)
        self.assertEqual(len(findings), 0)
    
    def test_top_level_cli_backend(self):
        """A top-level cli_backend is read by nothing: say so and where it belongs."""
        config = {"framework": "praisonai", "cli_backend": "claude-code", "topic": "testing"}

        finding, = self.rule.collect_findings(config)
        self.assertEqual(finding.rule_id, "cli_backend_migration")
        self.assertEqual(finding.severity, "warning")
        self.assertIn("cli_backend: claude-code", finding.message)
        self.assertIn("each role or agent", finding.fix_description)
        self.assertEqual(finding.context, {"field": "cli_backend", "value": "claude-code", "location": "root"})

    def test_the_users_list_is_not_reported(self):
        """``cli_backend.trusted`` in a user config is read, see config/trust.py."""
        self.assertEqual(self.rule.collect_findings({"cli_backend": {"trusted": [{"id": "claude-code"}]}}), [])

    def test_a_reported_block_is_named_by_its_id(self):
        block = {"id": "claude-code", "overrides": {"env": {"TOKEN": "s3cret"}}}
        finding, = self.rule.collect_findings({"cli_backend": block})
        self.assertIn("cli_backend: claude-code", finding.message)
        self.assertNotIn("s3cret", str(finding))

    def test_working_cli_backend_is_not_reported(self):
        """On a role or agent the setting works and has no replacement."""
        for section in ("roles", "agents"):
            config = {section: {"coder": {"role": "Coder", "cli_backend": "claude-code"}}}
            self.assertEqual(self.rule.collect_findings(config), [])

    def test_fix_never_changes_a_cli_backend(self):
        """The fix neither removes a setting nor writes a runtime that nothing reads."""
        role = {"role": "Coder", "llm": "gpt-4o-mini", "cli_backend": {"id": "claude-code"}}
        for config in (
            {"cli_backend": "claude-code"},
            {"roles": {"coder": role}},
            {"agents": {"coder": role}},
            {"cli_backend": "codex-cli", "roles": {"coder": role}, "models": {"default": {"model": "m"}}},
        ):
            fixed = self.rule.apply_fix(config)
            self.assertEqual(fixed, config)
            self.assertIsNot(fixed, config)


class TestDoctorRulesRegistry(unittest.TestCase):
    """Test the doctor rules registry."""
    
    def setUp(self):
        self.registry = DoctorRulesRegistry()
    
    def test_register_rule(self):
        """Test registering a rule."""
        rule = CliBackendMigrationRule()
        self.registry.register_rule(rule)
        
        rules = self.registry.get_rules()
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].rule_id, "cli_backend_migration")
    
    def test_get_rule_by_id(self):
        """Test getting a rule by ID."""
        rule = CliBackendMigrationRule()
        self.registry.register_rule(rule)
        
        found_rule = self.registry.get_rule("cli_backend_migration")
        self.assertIsNotNone(found_rule)
        self.assertEqual(found_rule.rule_id, "cli_backend_migration")
        
        missing_rule = self.registry.get_rule("nonexistent")
        self.assertIsNone(missing_rule)
    
    def test_collect_all_findings(self):
        """Test collecting findings from all rules."""
        config = {
            "cli_backend": "claude-code",
            "roles": {
                "test": {
                    "cli_backend": "openai-gpt"
                }
            }
        }
        
        rule = CliBackendMigrationRule()
        self.registry.register_rule(rule)
        
        findings = self.registry.collect_all_findings(config)
        self.assertEqual([f.context["location"] for f in findings], ["root"])
    
    def test_apply_all_fixes(self):
        """Test applying fixes from all rules."""
        config = {
            "cli_backend": "claude-code"
        }
        
        rule = CliBackendMigrationRule()
        self.registry.register_rule(rule)
        
        self.assertEqual(self.registry.apply_all_fixes(config), config)


class _RaisingRule:
    """A rule whose apply_fix always raises, to exercise refuse-on-unrecoverable."""

    @property
    def rule_id(self) -> str:
        return "raising_rule"

    def collect_findings(self, config: Dict[str, Any]):
        if "broken" in config:
            return [Finding(rule_id=self.rule_id, severity="error", message="broken")]
        return []

    def apply_fix(self, config: Dict[str, Any]) -> Dict[str, Any]:
        raise ValueError("cannot repair this")


class _InPlaceRule:
    """A rule that mutates-and-returns its argument (in-place repair)."""

    @property
    def rule_id(self) -> str:
        return "in_place_rule"

    def collect_findings(self, config: Dict[str, Any]):
        if config.get("needs_flag") is True:
            return [Finding(rule_id=self.rule_id, severity="warning", message="needs flag")]
        return []

    def apply_fix(self, config: Dict[str, Any]) -> Dict[str, Any]:
        config["needs_flag"] = False
        return config


class _CollectRaisingRule:
    """A rule whose collect_findings raises, to exercise refuse-on-collect."""

    @property
    def rule_id(self) -> str:
        return "collect_raising_rule"

    def collect_findings(self, config: Dict[str, Any]):
        raise RuntimeError("cannot verify config")

    def apply_fix(self, config: Dict[str, Any]) -> Dict[str, Any]:
        return config


class _RenameRule:
    """A rule that renames a field, to exercise a normal repair."""

    rule_id = "rename_rule"

    def collect_findings(self, config: Dict[str, Any]):
        if "old_name" in config:
            return [Finding(rule_id=self.rule_id, severity="warning", message="old name")]
        return []

    def apply_fix(self, config: Dict[str, Any]) -> Dict[str, Any]:
        return {("name" if key == "old_name" else key): value for key, value in config.items()}


class TestRepairPlanSafetyRails(unittest.TestCase):
    """Test the RepairPlan safety contract on the registry."""

    def setUp(self):
        self.registry = DoctorRulesRegistry()
        self.registry.register_rule(_RenameRule())

    def test_dry_run_does_not_mutate_input(self):
        """Dry-run must never mutate the caller's config."""
        config = {"old_name": "x"}
        original = dict(config)

        plan = self.registry.plan_fixes(config, dry_run=True)

        self.assertEqual(config, original)
        self.assertIsInstance(plan, RepairPlan)
        self.assertFalse(plan.applied)
        self.assertEqual(plan.config, {"name": "x"})

    def test_plan_records_diffs(self):
        """Every applied rule records a before/after diff."""
        config = {"old_name": "x"}
        plan = self.registry.plan_fixes(config)

        self.assertTrue(plan.has_changes)
        self.assertEqual(len(plan.diffs), 1)
        diff = plan.diffs[0]
        self.assertIsInstance(diff, ConfigDiff)
        self.assertEqual(diff.rule_id, "rename_rule")
        self.assertEqual((diff.before, diff.after), ({"old_name": "x"}, {"name": "x"}))

    def test_unified_diff_renders(self):
        """Diff preview renders a non-empty unified diff."""
        config = {"old_name": "x"}
        plan = self.registry.plan_fixes(config)
        rendered = plan.render_diffs()
        self.assertIn('-  "old_name": "x"', rendered)
        self.assertIn('+  "name": "x"', rendered)

    def test_no_findings_no_changes(self):
        """Clean config yields an empty plan with no diffs."""
        config = {"framework": "praisonai"}
        plan = self.registry.plan_fixes(config)
        self.assertFalse(plan.has_changes)
        self.assertEqual(plan.diffs, [])
        self.assertEqual(plan.residual_findings, [])

    def test_re_validation_reports_residuals(self):
        """After applying, residual findings are re-collected."""
        config = {"old_name": "x"}
        plan = self.registry.plan_fixes(config)
        # the rename is idempotent -> no residuals left
        self.assertEqual(plan.residual_findings, [])

    def test_refuse_on_unrecoverable(self):
        """A rule that raises is refused, its change discarded, original preserved."""
        registry = DoctorRulesRegistry()
        registry.register_rule(_RaisingRule())
        config = {"broken": True}

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = registry.plan_fixes(config)

        self.assertFalse(plan.has_changes)
        self.assertEqual(len(plan.refused), 1)
        self.assertEqual(plan.refused[0].rule_id, "raising_rule")
        # Original preserved in the plan result
        self.assertEqual(plan.config, {"broken": True})

    def test_backup_written_only_when_applied(self):
        """Backup is only written when not dry_run and backup=True."""
        import os
        import tempfile

        config = {"old_name": "x"}
        with tempfile.TemporaryDirectory() as tmp:
            backup_path = os.path.join(tmp, "cfg.bak.json")

            # Dry-run: no backup written even if requested
            plan = self.registry.plan_fixes(
                config, dry_run=True, backup=True, backup_path=backup_path
            )
            self.assertIsNone(plan.backup_path)
            self.assertFalse(os.path.exists(backup_path))

            # Apply: backup written
            plan = self.registry.plan_fixes(
                config, dry_run=False, backup=True, backup_path=backup_path
            )
            self.assertEqual(plan.backup_path, backup_path)
            self.assertTrue(os.path.exists(backup_path))
            self.assertTrue(plan.applied)

    def test_apply_all_fixes_backward_compatible(self):
        """apply_all_fixes still returns a plain dict."""
        config = {"old_name": "x"}
        result = self.registry.apply_all_fixes(config)
        self.assertIsInstance(result, dict)
        self.assertEqual(result, {"name": "x"})

    def test_in_place_rule_change_recorded(self):
        """A rule that mutates-and-returns its arg still records a diff/change."""
        registry = DoctorRulesRegistry()
        registry.register_rule(_InPlaceRule())
        config = {"needs_flag": True}

        plan = registry.plan_fixes(config)

        self.assertTrue(plan.has_changes)
        self.assertEqual(len(plan.diffs), 1)
        self.assertEqual(plan.diffs[0].rule_id, "in_place_rule")
        self.assertFalse(plan.config["needs_flag"])
        # Caller's config must remain untouched (dry-run).
        self.assertTrue(config["needs_flag"])

    def test_refuse_on_collect_failure(self):
        """A rule whose collect_findings raises is recorded as refused."""
        registry = DoctorRulesRegistry()
        registry.register_rule(_CollectRaisingRule())
        config = {"anything": True}

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = registry.plan_fixes(config)

        self.assertFalse(plan.has_changes)
        self.assertEqual(len(plan.refused), 1)
        self.assertEqual(plan.refused[0].rule_id, "collect_raising_rule")
        self.assertEqual(plan.config, {"anything": True})

    def test_no_op_apply_not_marked_applied(self):
        """apply mode with no changes must not report applied=True."""
        config = {"framework": "praisonai"}
        plan = self.registry.plan_fixes(config, dry_run=False)
        self.assertFalse(plan.has_changes)
        self.assertFalse(plan.applied)

    def test_apply_with_changes_marked_applied(self):
        """apply mode that changes config reports applied=True."""
        config = {"old_name": "x"}
        plan = self.registry.plan_fixes(config, dry_run=False)
        self.assertTrue(plan.has_changes)
        self.assertTrue(plan.applied)

    def test_default_backup_path_no_overwrite(self):
        """Auto-derived backups never overwrite an earlier snapshot."""
        import os
        import glob as _glob

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                config = {"old_name": "x"}
                p1 = self.registry.plan_fixes(config, dry_run=False, backup=True)
                p2 = self.registry.plan_fixes(config, dry_run=False, backup=True)
                self.assertIsNotNone(p1.backup_path)
                self.assertIsNotNone(p2.backup_path)
                self.assertNotEqual(p1.backup_path, p2.backup_path)
                self.assertEqual(len(_glob.glob("doctor-config.bak-*.json")), 2)
            finally:
                os.chdir(cwd)


if __name__ == '__main__':
    unittest.main()