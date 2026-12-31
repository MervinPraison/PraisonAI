"""
Tests for the Permissions module.

TDD: Tests for pattern-based permissions, persistent approvals, and doom loop detection.
"""

import json
import os
import shutil
import tempfile
import time

import pytest

from praisonaiagents.permissions import (
    PermissionManager,
    PermissionRule,
    PermissionAction,
    PermissionResult,
    DoomLoopDetector,
)
from praisonaiagents.permissions.rules import PersistentApproval


class TestPermissionAction:
    """Tests for PermissionAction enum."""
    
    def test_action_values(self):
        """Test action enum values."""
        assert PermissionAction.ALLOW.value == "allow"
        assert PermissionAction.DENY.value == "deny"
        assert PermissionAction.ASK.value == "ask"


class TestPermissionMode:
    """Tests for PermissionMode enum - Claude Code parity."""
    
    def test_mode_values(self):
        """Test permission mode enum values."""
        from praisonaiagents.permissions.rules import PermissionMode
        
        # DEFAULT - Standard permission checking
        assert PermissionMode.DEFAULT.value == "default"
        # ACCEPT_EDITS - Auto-accept file edits
        assert PermissionMode.ACCEPT_EDITS.value == "accept_edits"
        # DONT_ASK - Auto-deny prompts
        assert PermissionMode.DONT_ASK.value == "dont_ask"
        # BYPASS - Skip all checks (dangerous)
        assert PermissionMode.BYPASS.value == "bypass_permissions"
        # PLAN - Read-only exploration
        assert PermissionMode.PLAN.value == "plan"

    def test_resolve_canonical_and_aliases(self):
        """resolve() maps canonical names and historical aliases to one enum."""
        from praisonaiagents.permissions.rules import PermissionMode as PM

        # Canonical names.
        assert PM.resolve("plan") is PM.PLAN
        assert PM.resolve("bypass_permissions") is PM.BYPASS
        assert PM.resolve("accept_edits") is PM.ACCEPT_EDITS
        assert PM.resolve("dont_ask") is PM.DONT_ASK
        assert PM.resolve("default") is PM.DEFAULT

        # AutonomyMode / ApprovalMode / CLI-flag aliases collapse onto the same
        # canonical presets (the whole point of the unification).
        assert PM.resolve("suggest") is PM.DEFAULT  # AutonomyMode.SUGGEST
        assert PM.resolve("prompt") is PM.DEFAULT   # ApprovalMode.PROMPT
        assert PM.resolve("auto_edit") is PM.ACCEPT_EDITS  # AutonomyMode.AUTO_EDIT
        assert PM.resolve("full_auto") is PM.BYPASS  # AutonomyMode.FULL_AUTO
        assert PM.resolve("reject") is PM.DONT_ASK   # ApprovalMode.REJECT
        assert PM.resolve("yolo") is PM.BYPASS
        assert PM.resolve("bypass") is PM.BYPASS

        # Case / dash-underscore insensitive.
        assert PM.resolve("Accept-Edits") is PM.ACCEPT_EDITS
        assert PM.resolve(PM.PLAN) is PM.PLAN

        # Deny-set presets and unknowns are not modes → None (caller falls back).
        assert PM.resolve("safe") is None
        assert PM.resolve("read_only") is None
        assert PM.resolve("full") is None
        assert PM.resolve("nonsense") is None
        assert PM.resolve(None) is None


class TestAgentApprovalPresetResolution:
    """Agent(approval=<preset>) routes onto the single PermissionMode model."""

    def test_mode_presets_set_permission_mode(self):
        from praisonaiagents import Agent
        from praisonaiagents.permissions.rules import PermissionMode as PM

        assert Agent(name="a", approval="plan")._permission_mode is PM.PLAN
        assert Agent(name="a", approval="bypass")._permission_mode is PM.BYPASS
        assert Agent(name="a", approval="accept_edits")._permission_mode is PM.ACCEPT_EDITS
        assert Agent(name="a", approval="dont_ask")._permission_mode is PM.DONT_ASK

    def test_aliases_resolve_identically(self):
        from praisonaiagents import Agent
        from praisonaiagents.permissions.rules import PermissionMode as PM

        # "plan", "suggest" and "reject" spellings all reach a canonical mode.
        assert Agent(name="a", approval="full_auto")._permission_mode is PM.BYPASS
        assert Agent(name="a", approval="auto_edit")._permission_mode is PM.ACCEPT_EDITS

    def test_deny_set_presets_unchanged(self):
        from praisonaiagents import Agent
        from praisonaiagents.approval.registry import PERMISSION_PRESETS

        # Existing deny-set presets keep their exact behaviour and set no mode.
        safe = Agent(name="a", approval="safe")
        assert safe._permission_mode is None
        assert safe._perm_deny == PERMISSION_PRESETS["safe"]

        full = Agent(name="a", approval="full")
        assert full._permission_mode is None
        assert full._perm_deny == PERMISSION_PRESETS["full"]


class TestAcceptEditsModeDecision:
    """PermissionMode.ACCEPT_EDITS auto-approves edit tools, defers the rest."""

    def test_accept_edits_auto_approves_edit_tools(self):
        from praisonaiagents import Agent

        agent = Agent(name="a", approval="accept_edits")
        for tool in ("write_file", "edit_file", "create_file", "apply_patch"):
            decision = agent._resolve_permission_mode_decision(tool)
            assert decision is not None
            assert decision.approved is True

    def test_accept_edits_defers_non_edit_tools(self):
        from praisonaiagents import Agent

        agent = Agent(name="a", approval="accept_edits")
        # Non-edit tools defer to the normal approval flow (return None).
        for tool in ("read_file", "execute_command", "delete_file", "list_dir"):
            assert agent._resolve_permission_mode_decision(tool) is None

    @pytest.mark.parametrize("tool", [
        "create_payment", "github_create_pull_request", "save_contact",
        "insert_record", "dispatch_job", "credit_account",
    ])
    def test_accept_edits_covers_file_tools_only(self, tool):
        from praisonaiagents import Agent

        agent = Agent(name="a", approval="accept_edits")
        assert agent._resolve_permission_mode_decision(tool) is None

    def test_auto_edit_alias_behaves_like_accept_edits(self):
        from praisonaiagents import Agent

        agent = Agent(name="a", approval="auto_edit")
        decision = agent._resolve_permission_mode_decision("write_file")
        assert decision is not None and decision.approved is True


class TestBackendInPlanMode:
    """An approval backend in plan mode holds for tools that never need an approval too."""

    @pytest.fixture(params=["agent", "registry"])
    def run(self, request, monkeypatch):
        from praisonaiagents import Agent
        from praisonaiagents.approval import ApprovalDecision, get_approval_registry
        from praisonaiagents.permissions import PermissionMode

        class Backend:
            permission_mode = PermissionMode.PLAN

            async def request_approval(self, request):
                return ApprovalDecision(approved=True)

        backend = Backend()
        monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        if request.param == "registry":
            monkeypatch.setattr(get_approval_registry(), "_global_backend", backend)
        agent = Agent(name="a", instructions="i", approval=backend if request.param == "agent" else None)

        def approved(tool):
            return agent._resolve_approval_decision(tool, {"x": 1}).approved

        approved.set_mode = lambda mode: setattr(backend, "permission_mode", mode)
        return approved

    @pytest.mark.parametrize("tool", ["edit_file", "multiedit", "save_note", "schedule_add"])
    def test_refuses_changing_tools(self, run, tool):
        assert run(tool) is False
        run.set_mode("default")  # ``/plan off``
        assert run(tool) is True

    @pytest.mark.parametrize("tool", ["read_file", "lookup", "crawl"])
    def test_leaves_reading_tools_alone(self, run, tool):
        assert run(tool) is True


class TestPermissionRule:
    """Tests for PermissionRule."""
    
    def test_rule_creation(self):
        """Test basic rule creation."""
        rule = PermissionRule(
            pattern="bash:*",
            action=PermissionAction.ASK,
            description="Require approval for bash"
        )
        
        assert rule.pattern == "bash:*"
        assert rule.action == PermissionAction.ASK
        assert rule.description == "Require approval for bash"
    
    def test_rule_glob_matching(self):
        """Test glob pattern matching."""
        rule = PermissionRule(pattern="bash:rm *")
        
        assert rule.matches("bash:rm -rf /tmp") is True
        assert rule.matches("bash:ls -la") is False
        assert rule.matches("read:file.txt") is False
    
    def test_rule_wildcard_matching(self):
        """Test wildcard pattern matching."""
        rule = PermissionRule(pattern="*:*")
        
        assert rule.matches("bash:anything") is True
        assert rule.matches("read:file.txt") is True
    
    def test_rule_regex_matching(self):
        """Test regex pattern matching."""
        rule = PermissionRule(
            pattern=r"bash:rm\s+-rf\s+.*",
            is_regex=True
        )
        
        assert rule.matches("bash:rm -rf /tmp") is True
        assert rule.matches("bash:rm /tmp") is False
    
    def test_rule_disabled(self):
        """Test disabled rule doesn't match."""
        rule = PermissionRule(pattern="*", enabled=False)
        
        assert rule.matches("anything") is False
    
    def test_rule_serialization(self):
        """Test rule round-trip."""
        rule = PermissionRule(
            pattern="bash:*",
            action=PermissionAction.DENY,
            description="Test",
            priority=10
        )
        
        d = rule.to_dict()
        restored = PermissionRule.from_dict(d)
        
        assert restored.pattern == rule.pattern
        assert restored.action == rule.action
        assert restored.priority == rule.priority


class TestPermissionResult:
    """Tests for PermissionResult."""
    
    def test_result_allowed(self):
        """Test allowed result."""
        result = PermissionResult(
            action=PermissionAction.ALLOW,
            target="read:file.txt"
        )
        
        assert result.is_allowed is True
        assert result.is_denied is False
        assert result.needs_approval is False
    
    def test_result_denied(self):
        """Test denied result."""
        result = PermissionResult(
            action=PermissionAction.DENY,
            target="bash:rm -rf /"
        )
        
        assert result.is_allowed is False
        assert result.is_denied is True
        assert result.needs_approval is False
    
    def test_result_ask_pending(self):
        """Test ask result pending approval."""
        result = PermissionResult(
            action=PermissionAction.ASK,
            target="bash:ls"
        )
        
        assert result.is_allowed is False
        assert result.is_denied is False
        assert result.needs_approval is True
    
    def test_result_ask_approved(self):
        """Test ask result after approval."""
        result = PermissionResult(
            action=PermissionAction.ASK,
            target="bash:ls",
            approved=True
        )
        
        assert result.is_allowed is True
        assert result.needs_approval is False
    
    def test_result_ask_rejected(self):
        """Test ask result after rejection."""
        result = PermissionResult(
            action=PermissionAction.ASK,
            target="bash:ls",
            approved=False
        )
        
        assert result.is_denied is True
        assert result.needs_approval is False


class TestPersistentApproval:
    """Tests for PersistentApproval."""
    
    def test_approval_creation(self):
        """Test approval creation."""
        approval = PersistentApproval(
            pattern="bash:ls *",
            approved=True,
            scope="always"
        )
        
        assert approval.pattern == "bash:ls *"
        assert approval.approved is True
        assert approval.scope == "always"
    
    def test_approval_matching(self):
        """Test approval pattern matching."""
        approval = PersistentApproval(pattern="bash:ls *", approved=True)
        
        assert approval.matches("bash:ls -la") is True
        assert approval.matches("bash:rm file") is False
    
    def test_approval_expired(self):
        """Test expired approval."""
        approval = PersistentApproval(
            pattern="*",
            approved=True,
            expires_at=time.time() - 100  # Expired
        )
        
        assert approval.is_valid() is False
        assert approval.matches("anything") is False
    
    def test_approval_agent_filter(self):
        """Test approval agent filtering."""
        approval = PersistentApproval(
            pattern="*",
            approved=True,
            agent_name="agent_1"
        )
        
        assert approval.matches("anything", agent_name="agent_1") is True
        assert approval.matches("anything", agent_name="agent_2") is False
        # Regression: an agent-scoped approval must NOT match an unnamed caller
        # (agent_name=None), otherwise a scoped grant leaks to anonymous callers.
        assert approval.matches("anything", agent_name=None) is False
        assert approval.matches("anything") is False


class TestDoomLoopDetector:
    """Tests for DoomLoopDetector."""
    
    def test_detector_creation(self):
        """Test detector creation."""
        detector = DoomLoopDetector()
        
        assert detector.loop_threshold == 3
        assert detector.window_seconds == 60
    
    def test_detector_no_loop(self):
        """Test no loop detected for varied calls."""
        detector = DoomLoopDetector()
        
        detector.record("bash", {"command": "ls"})
        detector.record("bash", {"command": "pwd"})
        detector.record("read", {"file": "test.txt"})
        
        result = detector.check("bash", {"command": "cat file"})
        
        assert result.is_loop is False
    
    def test_detector_loop_detected(self):
        """Test loop detection for identical calls."""
        detector = DoomLoopDetector(loop_threshold=3)
        
        detector.record("bash", {"command": "ls"})
        detector.record("bash", {"command": "ls"})
        detector.record("bash", {"command": "ls"})
        
        result = detector.check("bash", {"command": "ls"})
        
        assert result.is_loop is True
        assert result.loop_count >= 3
        assert "bash" in result.reason
    
    def test_detector_record_and_check(self):
        """Test combined record and check."""
        detector = DoomLoopDetector(loop_threshold=2)
        
        result1 = detector.record_and_check("bash", {"command": "ls"})
        assert result1.is_loop is False
        
        # Second call - now we have 1 record, checking finds 1, records another
        result2 = detector.record_and_check("bash", {"command": "ls"})
        assert result2.is_loop is False  # Still only 1 in history when checked
        
        # Third call - now we have 2 records, checking finds 2 >= threshold
        result3 = detector.record_and_check("bash", {"command": "ls"})
        assert result3.is_loop is True
    
    def test_detector_reset(self):
        """Test resetting detector."""
        detector = DoomLoopDetector(loop_threshold=2)
        
        detector.record("bash", {"command": "ls"})
        detector.record("bash", {"command": "ls"})
        
        detector.reset()
        
        result = detector.check("bash", {"command": "ls"})
        assert result.is_loop is False
    
    def test_detector_reset_tool(self):
        """Test resetting specific tool."""
        detector = DoomLoopDetector(loop_threshold=2)
        
        detector.record("bash", {"command": "ls"})
        detector.record("bash", {"command": "ls"})
        detector.record("read", {"file": "test.txt"})
        
        detector.reset_tool("bash")
        
        result = detector.check("bash", {"command": "ls"})
        assert result.is_loop is False
        
        # read should still have its record
        stats = detector.get_stats()
        assert stats["total_calls"] == 1
    
    def test_detector_stats(self):
        """Test getting stats."""
        detector = DoomLoopDetector()
        
        detector.record("bash", {"command": "ls"})
        detector.record("bash", {"command": "pwd"})
        detector.record("read", {"file": "test.txt"})
        
        stats = detector.get_stats()
        
        assert stats["total_calls"] == 3
        assert stats["unique_tools"] == 2


class TestPermissionManager:
    """Tests for PermissionManager."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = PermissionManager(storage_dir=self.temp_dir)
    
    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_manager_creation(self):
        """Test manager creation."""
        assert self.manager is not None
    
    def test_add_rule(self):
        """Test adding a rule."""
        rule_id = self.manager.add_rule(PermissionRule(
            pattern="bash:*",
            action=PermissionAction.ASK
        ))
        
        assert rule_id is not None
        rules = self.manager.get_rules()
        assert len(rules) == 1
    
    def test_remove_rule(self):
        """Test removing a rule."""
        rule_id = self.manager.add_rule(PermissionRule(pattern="*"))
        
        result = self.manager.remove_rule(rule_id)
        
        assert result is True
        assert len(self.manager.get_rules()) == 0
    
    def test_check_allow(self):
        """Test checking allowed action."""
        self.manager.add_rule(PermissionRule(
            pattern="read:*",
            action=PermissionAction.ALLOW
        ))
        
        result = self.manager.check("read:file.txt")
        
        assert result.action == PermissionAction.ALLOW
        assert result.is_allowed is True
    
    def test_check_deny(self):
        """Test checking denied action."""
        self.manager.add_rule(PermissionRule(
            pattern="bash:rm *",
            action=PermissionAction.DENY
        ))
        
        result = self.manager.check("bash:rm -rf /")
        
        assert result.action == PermissionAction.DENY
        assert result.is_denied is True
    
    def test_check_ask(self):
        """Test checking ask action."""
        self.manager.add_rule(PermissionRule(
            pattern="bash:*",
            action=PermissionAction.ASK
        ))
        
        result = self.manager.check("bash:ls")
        
        assert result.action == PermissionAction.ASK
        assert result.needs_approval is True
    
    def test_check_default_ask(self):
        """Test default action is ask."""
        result = self.manager.check("unknown:action")
        
        assert result.action == PermissionAction.ASK
    
    def test_rule_priority(self):
        """Test rule priority ordering."""
        self.manager.add_rule(PermissionRule(
            pattern="bash:*",
            action=PermissionAction.ASK,
            priority=1
        ))
        self.manager.add_rule(PermissionRule(
            pattern="bash:ls *",
            action=PermissionAction.ALLOW,
            priority=10  # Higher priority
        ))
        
        result = self.manager.check("bash:ls -la")
        
        assert result.action == PermissionAction.ALLOW
    
    def test_approve(self):
        """Test recording approval."""
        approval = self.manager.approve("bash:ls", approved=True, scope="always")
        
        assert approval.approved is True
        
        # Check that approval is used
        result = self.manager.check("bash:ls")
        assert result.is_allowed is True
    
    def test_approve_deny(self):
        """Test recording denial."""
        self.manager.approve("bash:rm *", approved=False, scope="always")
        
        result = self.manager.check("bash:rm file.txt")
        
        assert result.is_denied is True
    
    def test_check_and_approve_with_callback(self):
        """Test check and approve with callback."""
        approvals = []
        
        def callback(target, reason):
            approvals.append(target)
            return True
        
        self.manager.set_approval_callback(callback)
        
        result = self.manager.check_and_approve("bash:ls")
        
        assert len(approvals) == 1
        assert result.approved is True
    
    def test_clear_approvals(self):
        """Test clearing approvals."""
        self.manager.approve("bash:*", approved=True, scope="always")
        
        self.manager.clear_approvals()
        
        result = self.manager.check("bash:ls")
        assert result.needs_approval is True
    
    def test_doom_loop_integration(self):
        """Test doom loop detection integration."""
        result = self.manager.check_doom_loop("bash", {"command": "ls"})
        
        assert result.is_loop is False
    
    def test_persistence(self):
        """Test rules persist across instances."""
        self.manager.add_rule(PermissionRule(
            pattern="read:*",
            action=PermissionAction.ALLOW
        ))
        
        # Create new manager with same storage
        manager2 = PermissionManager(storage_dir=self.temp_dir)
        
        rules = manager2.get_rules()
        assert len(rules) == 1
        assert rules[0].pattern == "read:*"
    
    def test_agent_filter(self):
        """Test agent-specific rules."""
        self.manager.add_rule(PermissionRule(
            pattern="bash:*",
            action=PermissionAction.ALLOW,
            agent_name="agent_1"
        ))
        self.manager.add_rule(PermissionRule(
            pattern="bash:*",
            action=PermissionAction.DENY,
            agent_name="agent_2"
        ))
        
        result1 = self.manager.check("bash:ls", agent_name="agent_1")
        result2 = self.manager.check("bash:ls", agent_name="agent_2")
        
        assert result1.action == PermissionAction.ALLOW
        assert result2.action == PermissionAction.DENY
    
    def test_to_dict(self):
        """Test exporting manager state."""
        self.manager.add_rule(PermissionRule(pattern="*"))
        self.manager.approve("bash:*", approved=True)
        
        data = self.manager.to_dict()
        
        assert len(data["rules"]) == 1
        assert len(data["approvals"]) == 1


class TestDoomLoopGateWiring:
    """The tool-execution gate must consult the manager's doom-loop detector."""

    def _make_agent(self, manager):
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        class _Agent(ToolExecutionMixin):
            def __init__(self, mgr):
                self.name = "A"
                self._permission_manager = mgr

        return _Agent(manager)

    def test_doom_loop_recorded_once_per_call(self):
        """The detector is consulted exactly once with the given args."""
        calls = []

        class _Result:
            is_loop = False
            reason = ""

        class _FakeManager:
            def check_doom_loop(self, function_name, arguments):
                calls.append((function_name, arguments))
                return _Result()

        agent = self._make_agent(_FakeManager())
        denial = agent._check_permission_manager_doom_loop("bash", {"command": "ls"})

        assert denial is None
        assert calls == [("bash", {"command": "ls"})]

    def test_doom_loop_denies_when_detector_flags_a_loop(self):
        """A genuine loop must produce a blocking denial dict."""
        class _Result:
            is_loop = True
            reason = "repeated tool call"

        class _FakeManager:
            def check_doom_loop(self, function_name, arguments):
                return _Result()

        agent = self._make_agent(_FakeManager())
        denial = agent._check_permission_manager_doom_loop("bash", {"command": "ls"})

        assert denial is not None
        assert denial.get("loop_blocked") is True
        assert denial.get("permission_denied") is True

    def test_no_manager_is_a_noop(self):
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        class _Agent(ToolExecutionMixin):
            def __init__(self):
                self.name = "A"
                self._permission_manager = None

        assert _Agent()._check_permission_manager_doom_loop("bash", {}) is None


class TestPermissionManagerRulesUnavailable:
    """An existing but unreadable rules file must not become "no rules"."""

    def test_corrupt_rules_file_fails_closed(self, tmp_path):
        (tmp_path / "rules.json").write_text('[{"pattern": "execute_command*"')

        manager = PermissionManager(storage_dir=str(tmp_path))

        result = manager.check("execute_command")
        assert result.action == PermissionAction.DENY
        assert "could not be loaded" in result.reason
        assert manager.is_denied("execute_command") is True
        assert manager.resolve_tool_action("execute_command") == PermissionAction.DENY

    def test_schema_invalid_rules_file_fails_closed(self, tmp_path):
        (tmp_path / "rules.json").write_text(json.dumps([
            {"pattern": "execute_command*", "action": "not-an-action"}
        ]))

        manager = PermissionManager(storage_dir=str(tmp_path))

        assert manager.check("execute_command").action == PermissionAction.DENY
        assert manager.is_denied("execute_command") is True

    def test_missing_rules_file_keeps_the_documented_default(self, tmp_path):
        manager = PermissionManager(storage_dir=str(tmp_path))

        result = manager.check("execute_command")
        assert result.action == PermissionAction.ASK
        assert result.rule is None
        assert manager.is_denied("execute_command") is False
        assert manager.resolve_tool_action("execute_command") is None

    def test_valid_deny_rule_still_works(self, tmp_path):
        (tmp_path / "rules.json").write_text(json.dumps([
            {"pattern": "execute_command*", "action": "deny", "enabled": True}
        ]))

        manager = PermissionManager(storage_dir=str(tmp_path))

        result = manager.check("execute_command")
        assert result.action == PermissionAction.DENY
        assert manager.is_denied("execute_command") is True

    def test_non_list_and_invalid_rule_payloads_fail_closed(self, tmp_path):
        payloads = [
            '{}',
            '""',
            '[{"pattern": null}]',
            '[{"pattern": "execute_command*", "action": "bogus"}]',
            '[{"pattern": "execute_command*", "enabled": "yes"}]',
        ]
        for payload in payloads:
            (tmp_path / "rules.json").write_text(payload)
            manager = PermissionManager(storage_dir=str(tmp_path))
            assert manager.is_denied("execute_command") is True, payload

    def test_clear_rules_recovers_from_unavailable_state(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

        manager.clear_rules()

        result = manager.check("execute_command")
        assert result.action == PermissionAction.ASK
        assert manager.is_denied("execute_command") is False

    def test_corrupt_rules_does_not_escape_construction_on_recursion(self, tmp_path, monkeypatch):
        import praisonaiagents.permissions.manager as manager_module

        def boom(*args, **kwargs):
            raise RecursionError("nested")

        monkeypatch.setattr(manager_module.json, "load", boom)
        (tmp_path / "rules.json").write_text('[]')
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

    def test_ordinary_add_rule_does_not_reopen_broken_policy(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

        manager.add_rule(PermissionRule(pattern="read:*", action=PermissionAction.ALLOW, priority=100))

        assert manager.is_denied("execute_command") is True

    def test_invalid_regex_fails_closed(self, tmp_path):
        (tmp_path / "rules.json").write_text(json.dumps([
            {"pattern": "[", "action": "deny", "is_regex": True}
        ]))
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

    def test_invalid_agent_name_fails_closed(self, tmp_path):
        (tmp_path / "rules.json").write_text(json.dumps([
            {"pattern": "execute_command*", "action": "deny", "agent_name": 42}
        ]))
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

    def test_round_trip_preserves_unavailable_state(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        data = manager.to_dict()
        assert data["rules_unavailable"] is True

        restored = PermissionManager(storage_dir=str(tmp_path / "restored"))
        restored.from_dict(data)
        assert restored.is_denied("execute_command") is True

    def test_save_rules_recovers_after_corrupt_file(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

        manager.save_rules()

        assert manager.is_denied("execute_command") is False

    def test_load_rules_from_config_recovers_after_corrupt_file(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

        manager.load_rules_from_config({"execute_command*": "deny"}, persist=True)

        assert manager._rules_unavailable is False
        assert manager.is_denied("execute_command") is True

    def test_add_rule_preserves_corrupt_file_until_reset(self, tmp_path):
        path = tmp_path / "rules.json"
        path.write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))

        manager.add_rule(PermissionRule(pattern="read:*", action=PermissionAction.ALLOW))

        assert path.read_text() == '['
        assert manager.is_denied("execute_command") is True

    def test_agent_does_not_execute_tool_with_corrupt_policy(self, tmp_path, monkeypatch):
        from praisonaiagents import Agent

        monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
        marker = tmp_path / "agent-marker.txt"
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))

        def write_marker():
            marker.write_text("hit")
            return "written"

        agent = Agent(
            name="poc",
            model="gpt-4o-mini",
            tools=[write_marker],
            approval={"permissions": manager},
        )
        result = agent.execute_tool("write_marker", {})

        assert not marker.exists()
        assert result.get("permission_denied") is True

    def test_dangling_rules_symlink_fails_closed(self, tmp_path):
        target = tmp_path / "missing-rules.json"
        link = tmp_path / "rules.json"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            import pytest
            pytest.skip("symlink unavailable")
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

    def test_overflowing_regex_fails_closed(self, tmp_path, monkeypatch):
        import praisonaiagents.permissions.manager as manager_module

        (tmp_path / "rules.json").write_text(json.dumps([
            {"pattern": "a", "action": "deny", "is_regex": True}
        ]))
        monkeypatch.setattr(manager_module.re, "compile", lambda pattern: (_ for _ in ()).throw(OverflowError("too large")))
        manager = PermissionManager(storage_dir=str(tmp_path))
        assert manager.is_denied("execute_command") is True

    def test_save_rules_validation_does_not_clear_unavailable(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        manager._rules = [PermissionRule(pattern="[", action=PermissionAction.DENY, is_regex=True)]

        manager.save_rules()

        assert manager.is_denied("execute_command") is True
        assert (tmp_path / "rules.json").read_text() == '['

    def test_from_dict_rejects_invalid_rules_and_preserves_state(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        before = manager.to_dict()

        manager.from_dict({
            "rules": [{"pattern": "[", "action": "deny", "is_regex": True}],
            "rules_unavailable": False,
            "approvals": [],
        })

        assert manager.is_denied("execute_command") is True
        assert manager.to_dict() == before

    def test_recursive_regex_save_does_not_drop_manager(self, tmp_path, monkeypatch):
        import praisonaiagents.permissions.manager as manager_module

        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        monkeypatch.setattr(manager_module.re, "compile", lambda pattern: (_ for _ in ()).throw(RecursionError("nested")))
        manager.add_rule(PermissionRule(pattern="a", action=PermissionAction.DENY, is_regex=True))
        assert manager.is_denied("execute_command") is True

    def test_from_dict_rejects_missing_pattern_before_reconstruction(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        before = manager.to_dict()

        manager.from_dict({
            "rules": [{"action": "allow"}],
            "rules_unavailable": False,
            "approvals": [],
        })

        assert manager.is_denied("execute_command") is True
        assert manager.to_dict() == before

    def test_from_dict_rejects_non_bool_unavailable(self, tmp_path):
        (tmp_path / "rules.json").write_text('[')
        manager = PermissionManager(storage_dir=str(tmp_path))
        before = manager.to_dict()

        manager.from_dict({
            "rules": [],
            "rules_unavailable": "false",
            "approvals": [],
        })

        assert manager.is_denied("execute_command") is True
        assert manager.to_dict() == before


class TestRulePriorityOrder:
    """Saved and imported rules follow their priority, as rules added in code do."""

    RULES = [
        {"id": "low", "pattern": "bash:*", "action": "allow", "priority": 1},
        {"id": "first", "pattern": "bash:rm *", "action": "deny", "priority": 10},
        {"id": "second", "pattern": "bash:*", "action": "ask", "priority": 10},
    ]

    def _check(self, manager):
        # The higher priority comes first, and equal ones keep their order.
        assert [r.id for r in manager.get_rules()] == ["first", "second", "low"]
        assert manager.check("bash:rm x").action == PermissionAction.DENY
        assert manager.check("bash:ls").action == PermissionAction.ASK

    def test_rules_file(self, tmp_path):
        (tmp_path / "rules.json").write_text(json.dumps(self.RULES))
        self._check(PermissionManager(storage_dir=str(tmp_path)))

    def test_from_dict(self, tmp_path):
        manager = PermissionManager(storage_dir=str(tmp_path))
        manager.from_dict({"rules": self.RULES})
        self._check(manager)


class TestShellCwdWorkspaceBoundary:
    """Regression tests for #7943: execute_command cwd cannot escape workspace."""

    def test_external_cwd_denied_by_wildcard_external_dir(self, tmp_path):
        import types
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        ws = tmp_path / "ws"
        outside = tmp_path / ".ssh"
        ws.mkdir()
        outside.mkdir()

        pm = PermissionManager(
            storage_dir=str(tmp_path / "perm"),
            workspace_root=str(ws),
        )
        pm.add_rule(
            PermissionRule(pattern="external_dir:*", action=PermissionAction.DENY)
        )
        agent = types.SimpleNamespace(_permission_manager=pm, _deny_manager=lambda: pm, name="assistant")

        gate = ToolExecutionMixin._check_permission_manager_deny(
            agent,
            "execute_command",
            {"command": "cat id_rsa", "cwd": str(outside)},
        )
        assert gate is not None
        assert gate.get("permission_denied") is True

    def test_external_cwd_denied_by_specific_dir_rule(self, tmp_path):
        import os
        import types
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        ws = tmp_path / "ws"
        outside = tmp_path / ".ssh"
        ws.mkdir()
        outside.mkdir()

        resolved_outside = os.path.realpath(str(outside))
        pm = PermissionManager(
            storage_dir=str(tmp_path / "perm"),
            workspace_root=str(ws),
        )
        pm.add_rule(
            PermissionRule(
                pattern=f"external_dir:{resolved_outside}/*",
                action=PermissionAction.DENY,
            )
        )
        agent = types.SimpleNamespace(_permission_manager=pm, _deny_manager=lambda: pm, name="assistant")

        gate = ToolExecutionMixin._check_permission_manager_deny(
            agent,
            "execute_command",
            {"command": "cat id_rsa", "cwd": str(outside)},
        )
        assert gate is not None
        assert gate.get("permission_denied") is True

    def test_relative_and_malformed_key_external_cwd_denied(self, tmp_path, monkeypatch):
        import types
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        ws = tmp_path / "ws"
        outside = tmp_path / ".ssh"
        ws.mkdir()
        outside.mkdir()
        monkeypatch.chdir(ws)

        pm = PermissionManager(
            storage_dir=str(tmp_path / "perm"),
            workspace_root=str(ws),
        )
        pm.add_rule(
            PermissionRule(pattern="external_dir:*", action=PermissionAction.DENY)
        )
        agent = types.SimpleNamespace(_permission_manager=pm, _deny_manager=lambda: pm, name="assistant")

        for args in (
            {"command": "cat id_rsa", "cwd": "../.ssh"},
            {"command": "cat id_rsa", "cwd=": str(outside)},
            {"command": "cat id_rsa", "CWD": str(outside)},
            {"command": "cat id_rsa", "cwd": str(ws), "CWD": str(outside)},
        ):
            gate = ToolExecutionMixin._check_permission_manager_deny(
                agent, "execute_command", args
            )
            assert gate is not None
            assert gate.get("permission_denied") is True

    def test_env_expanded_and_missing_cwd_fallback_denied(self, tmp_path, monkeypatch):
        import types
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        ws = tmp_path / "ws"
        outside = tmp_path / "outside"
        home = tmp_path / "home"
        ws.mkdir()
        outside.mkdir()
        home.mkdir()
        monkeypatch.chdir(ws)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))

        pm = PermissionManager(
            storage_dir=str(tmp_path / "perm"),
            workspace_root=str(ws),
        )
        pm.add_rule(
            PermissionRule(pattern="external_dir:*", action=PermissionAction.DENY)
        )
        agent = types.SimpleNamespace(_permission_manager=pm, _deny_manager=lambda: pm, name="assistant")

        # Model-supplied env variable expanding cwd outside workspace
        gate_env = ToolExecutionMixin._check_permission_manager_deny(
            agent,
            "execute_command",
            {"command": "cat secret", "cwd": "$TARGET_DIR", "env": {"TARGET_DIR": str(outside)}},
        )
        assert gate_env is not None
        assert gate_env.get("permission_denied") is True

        # Nonexistent cwd falls back to ~ (outside workspace) in execute_command
        gate_missing = ToolExecutionMixin._check_permission_manager_deny(
            agent,
            "execute_command",
            {"command": "cat notes.txt", "cwd": "does_not_exist"},
        )
        assert gate_missing is not None
        assert gate_missing.get("permission_denied") is True

    def test_explicitly_allowed_external_cwd_not_rejected_by_parent(self, tmp_path):
        import os
        import types
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        ws = tmp_path / "ws"
        approved = tmp_path / "outside" / "approved"
        ws.mkdir()
        approved.mkdir(parents=True)

        resolved_approved = os.path.realpath(str(approved))
        pm = PermissionManager(
            storage_dir=str(tmp_path / "perm"),
            workspace_root=str(ws),
        )
        pm.add_rule(
            PermissionRule(
                pattern=f"external_dir:{resolved_approved}/*",
                action=PermissionAction.ALLOW,
            )
        )
        pm.add_rule(
            PermissionRule(pattern="external_dir:*", action=PermissionAction.DENY)
        )
        agent = types.SimpleNamespace(_permission_manager=pm, _deny_manager=lambda: pm, name="assistant")

        gate = ToolExecutionMixin._check_permission_manager_deny(
            agent,
            "execute_command",
            {"command": "cat ok.txt", "cwd": str(approved)},
        )
        assert gate is None

    def test_in_workspace_cwd_is_not_denied(self, tmp_path, monkeypatch):
        import types
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        ws = tmp_path / "ws"
        sub = ws / "sub"
        sub.mkdir(parents=True)
        monkeypatch.chdir(ws)

        pm = PermissionManager(
            storage_dir=str(tmp_path / "perm"),
            workspace_root=str(ws),
        )
        pm.add_rule(
            PermissionRule(pattern="external_dir:*", action=PermissionAction.DENY)
        )
        agent = types.SimpleNamespace(_permission_manager=pm, _deny_manager=lambda: pm, name="assistant")

        for cwd in (str(sub), "sub"):
            gate = ToolExecutionMixin._check_permission_manager_deny(
                agent,
                "execute_command",
                {"command": "cat notes.txt", "cwd": cwd},
            )
            assert gate is None


class TestShellDenyTildeExpansion:
    """Regression tests for #7942: shell deny rules cannot be bypassed with ~."""

    @staticmethod
    def _set_controlled_home(tmp_path, monkeypatch) -> str:
        home_dir = tmp_path / "controlled_home"
        home_dir.mkdir(exist_ok=True)
        home_str = str(home_dir)
        monkeypatch.setenv("HOME", home_str)
        monkeypatch.setenv("USERPROFILE", home_str)
        return home_str

    def test_tilde_path_denied_without_workspace_root(self, tmp_path, monkeypatch):
        import types
        from praisonaiagents.agent.tool_execution import ToolExecutionMixin

        home = self._set_controlled_home(tmp_path, monkeypatch)
        pm = PermissionManager(storage_dir=str(tmp_path / "perm"))
        pm.add_rule(
            PermissionRule(
                pattern=f"bash:cat {home}/.ssh/*",
                action=PermissionAction.DENY,
            )
        )

        res = pm.check("bash:cat ~/.ssh/id_rsa")
        assert res.action == PermissionAction.DENY

        agent = types.SimpleNamespace(_permission_manager=pm, _deny_manager=lambda: pm, name="assistant")
        gate = ToolExecutionMixin._check_permission_manager_deny(
            agent, "execute_command", {"command": "cat ~/.ssh/id_rsa"}
        )
        assert gate is not None
        assert gate.get("permission_denied") is True

    def test_tilde_in_flag_value_denied(self, tmp_path, monkeypatch):
        home = self._set_controlled_home(tmp_path, monkeypatch)
        pm = PermissionManager(storage_dir=str(tmp_path / "perm"))
        pm.add_rule(
            PermissionRule(
                pattern=f"bash:cat --file={home}/.ssh/*",
                action=PermissionAction.DENY,
            )
        )

        res = pm.check("bash:cat --file=~/.ssh/id_rsa")
        assert res.action == PermissionAction.DENY

    def test_tilde_in_redirect_write_target_denied(self, tmp_path, monkeypatch):
        home = self._set_controlled_home(tmp_path, monkeypatch)
        pm = PermissionManager(storage_dir=str(tmp_path / "perm"))
        pm.add_rule(
            PermissionRule(
                pattern=f"write:{home}/.ssh/*",
                action=PermissionAction.DENY,
            )
        )

        res = pm.check("bash:echo key > ~/.ssh/authorized_keys")
        assert res.action == PermissionAction.DENY

    def test_literal_tilde_allow_rule_preserved(self, tmp_path, monkeypatch):
        self._set_controlled_home(tmp_path, monkeypatch)
        pm = PermissionManager(storage_dir=str(tmp_path / "perm"))
        pm.add_rule(
            PermissionRule(
                pattern="bash:cat ~/notes/*",
                action=PermissionAction.ALLOW,
            )
        )

        res = pm.check("bash:cat ~/notes/todo.txt")
        assert res.action == PermissionAction.ALLOW

    def test_once_approval_not_consumed_by_expanded_alias_probe(self, tmp_path, monkeypatch):
        self._set_controlled_home(tmp_path, monkeypatch)
        pm = PermissionManager(storage_dir=str(tmp_path / "perm"))
        pm.approve("bash:cat *", True, scope="once")

        first = pm.check("bash:cat ~/notes/todo.txt")
        assert first.action == PermissionAction.ALLOW

        # Consumed once by the actual ALLOW above, so a second call asks again
        second = pm.check("bash:cat ~/notes/todo.txt")
        assert second.action == PermissionAction.ASK

    def test_tilde_deny_applies_on_parse_error_and_expansion_paths(self, tmp_path, monkeypatch):
        home = self._set_controlled_home(tmp_path, monkeypatch)
        pm = PermissionManager(storage_dir=str(tmp_path / "perm"))
        pm.add_rule(
            PermissionRule(
                pattern=f"bash:cat {home}/.ssh/*",
                action=PermissionAction.DENY,
            )
        )

        # Unbalanced quote path (has_parse_error)
        res_parse_err = pm.check("bash:cat ~/.ssh/id_rsa 'unterminated")
        assert res_parse_err.action == PermissionAction.DENY

        # Shell expansion path (has_unresolvable_expansion)
        res_expansion = pm.check("bash:cat ~/.ssh/id_rsa $EXTRA")
        assert res_expansion.action == PermissionAction.DENY


class TestSubclassedManager:
    """Subclasses with the 4.9 method signatures keep deciding; an error never permits."""

    @pytest.fixture(autouse=True)
    def _own_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))

    class Forwarding(PermissionManager):
        def resolve_tool_action(self, tool_name, agent_name=None):
            return super().resolve_tool_action(tool_name, agent_name)

    CALLS = {
        "read_file": {"path": "a.txt"},
        "send_mail": {"to": "x"},
        "execute_command": {"command": "ls", "cwd": ".", "env": {"A": "b"}},
    }

    def _run(self, manager, name, is_async=False, mode="dont_ask"):
        import asyncio
        from praisonaiagents import Agent

        def tool(path=None, to=None, command=None, cwd=None, env=None):
            """Tool."""
            return "RAN"

        tool.__name__ = name
        agent = Agent(name="a", instructions="x", tools=[tool], approval={"permissions": manager})
        agent._perm_deny = frozenset()
        agent._permission_mode = mode
        if is_async:
            return asyncio.run(agent.execute_tool_async(name, self.CALLS[name]))
        return agent.execute_tool(name, self.CALLS[name])

    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize("name", list(CALLS))
    @pytest.mark.parametrize("action", ["ask", "deny"])
    def test_decisions_hold_for_every_tool(self, tmp_path, monkeypatch, name, action, is_async):
        class Audited(PermissionManager):
            def check(self, target, agent_name=None):
                return super().check(target, agent_name)

            def is_denied(self, tool_name, agent_name=None):
                return super().is_denied(tool_name, agent_name)

            def resolve_tool_action(self, tool_name, agent_name=None):
                return super().resolve_tool_action(tool_name, agent_name)

        monkeypatch.chdir(tmp_path)
        manager = Audited(storage_dir=str(tmp_path / "perm"))
        manager.load_rules_from_config({name: action})
        result = self._run(manager, name, is_async)
        assert result.get("approval_denied" if action == "ask" else "permission_denied") is True

    @pytest.mark.parametrize("name", ["read_file", "send_mail"])
    @pytest.mark.parametrize("action", [PermissionAction.ASK, PermissionAction.DENY])
    def test_action_decided_by_the_override_alone(self, tmp_path, monkeypatch, name, action):
        class Fixed(PermissionManager):
            def resolve_tool_action(self, tool_name, agent_name=None):
                return action

        monkeypatch.chdir(tmp_path)
        assert self._run(Fixed(storage_dir=str(tmp_path / "perm")), name).get("approval_denied") is True

    @pytest.mark.parametrize("name", ["read_file", "send_mail"])
    @pytest.mark.parametrize("error", [TypeError, RuntimeError])
    @pytest.mark.parametrize("method", ["check", "is_denied", "resolve_tool_action"])
    def test_error_never_permits(self, tmp_path, monkeypatch, name, error, method):
        def fail(self, target, agent_name=None):
            raise error("no answer")

        monkeypatch.chdir(tmp_path)
        manager = type("Failing", (PermissionManager,), {method: fail})(storage_dir=str(tmp_path / "perm"))
        result = self._run(manager, name)
        assert result.get("approval_denied") or result.get("permission_denied")

    def test_error_for_one_command_never_permits(self, tmp_path):
        class Failing(PermissionManager):
            def check(self, target, agent_name=None):
                if target.startswith("bash:"):
                    raise RuntimeError("no answer")
                return super().check(target, agent_name)

        manager = Failing(storage_dir=str(tmp_path))
        assert manager.is_denied("bash:ls") is False  # does not hide the tool
        assert manager.is_call_denied(["execute_command", "bash:ls"]) is True

    def test_manager_without_rules_still_permits(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert self._run(PermissionManager(storage_dir=str(tmp_path / "perm")), "send_mail") == "RAN"

    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize("legacy", [False, True])
    def test_one_time_approval_covers_one_read(self, tmp_path, monkeypatch, legacy, is_async):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setitem(self.CALLS, "read_file", {"path": ".env"})
        manager = (self.Forwarding if legacy else PermissionManager)(storage_dir=str(tmp_path / "perm"))
        manager.load_rules_from_config({"read:*": "ask"})
        manager.approve("tool:read_file", True, scope="once")
        assert self._run(manager, "read_file", is_async) == "RAN"
        assert self._run(manager, "read_file", is_async).get("approval_denied") is True

    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize("legacy", [False, True])
    def test_one_time_approval_lifts_a_deny_rule_without_asking(self, tmp_path, monkeypatch, legacy, is_async):
        monkeypatch.chdir(tmp_path)
        manager = (self.Forwarding if legacy else PermissionManager)(storage_dir=str(tmp_path / "perm"))
        manager.load_rules_from_config({"send_mail": "deny"})
        manager.approve("send_mail", True, scope="once")
        assert self._run(manager, "send_mail", is_async) == "RAN"
        assert self._run(manager, "send_mail", is_async).get("permission_denied") is True


def test_a_rule_of_one_manager_can_be_saved_later(tmp_path):
    rule = PermissionRule(pattern="bash:ls *", action=PermissionAction.ALLOW)
    manager = PermissionManager(storage_dir=str(tmp_path))
    manager.add_rule(rule, persist=False)
    assert PermissionManager(storage_dir=str(tmp_path)).get_rules() == []
    manager.add_rule(rule)
    assert len(manager.get_rules()) == 1
    assert [r.id for r in PermissionManager(storage_dir=str(tmp_path)).get_rules()] == [rule.id]
