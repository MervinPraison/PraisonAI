"""Regression tests for PermissionManager enforcement on ``read_file``."""

from __future__ import annotations

import asyncio
import os
import tempfile

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.approval.protocols import ApprovalConfig, ApprovalDecision
from praisonaiagents.approval.utils import (
    build_permission_target,
    build_read_permission_targets,
)
from praisonaiagents.permissions import (
    PermissionAction,
    PermissionManager,
    PermissionMode,
    PermissionRule,
)
from praisonaiagents.tools import read_file

CANARY = "READ_GATE_CANARY=sentinel-marker-value"


class _Recorder:
    """Approval backend recording requests and returning a fixed decision."""

    def __init__(self, *, approve: bool = False, scope: str = "once") -> None:
        self.calls = []
        self._approve = approve
        self._scope = scope

    def request_approval_sync(self, request, timeout=None):
        self.calls.append(request)
        return ApprovalDecision(
            approved=self._approve,
            reason="allow-all" if self._approve else "deny-all",
            scope=self._scope,
        )

    async def request_approval(self, request):
        self.calls.append(request)
        return ApprovalDecision(
            approved=self._approve,
            reason="allow-all" if self._approve else "deny-all",
            scope=self._scope,
        )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(
        "praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR",
        str(tmp_path / "_default_permissions"),
    )
    (tmp_path / ".env").write_text(CANARY + "\n", encoding="utf-8")
    (tmp_path / "other.env").write_text("OTHER_READ_CANARY=other-marker\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("EXAMPLE_SETTING=placeholder\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ordinary file\n", encoding="utf-8")
    (tmp_path / "private.txt").write_text("private content\n", encoding="utf-8")
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / ".env").write_text(CANARY + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    reg = get_approval_registry()
    reg.clear_approved()
    try:
        yield tmp_path
    finally:
        reg.clear_approved()


def _make_agent(permissions, backend=None, mode=None):
    return Agent(
        name="read-file-gate-test",
        instructions="test",
        tools=[read_file],
        model="gpt-4o-mini",
        approval=ApprovalConfig(backend=backend, permissions=permissions, permission_mode=mode),
    )


class TestBuildReadTargets:
    def test_build_permission_target_maps_read_file(self):
        assert build_permission_target("read_file", {"filepath": ".env"}) == "read:.env"
        assert build_permission_target("read_file", {"path": "a/b.txt"}) == "read:a/b.txt"
        assert build_permission_target("read_file", {}) == "tool:read_file"

    def test_read_permission_targets_normalize_spellings(self, workspace):
        targets = build_read_permission_targets(
            "read_file", {"filepath": "./.env"}, base_dir=str(workspace)
        )
        assert "read:./.env" in targets
        assert "read_file:./.env" in targets
        assert "read:.env" in targets
        assert "read_file:.env" in targets
        abs_env = os.path.realpath(workspace / ".env").replace("\\", "/")
        assert f"read:{abs_env}" in targets
        assert f"read_file:{abs_env}" in targets

        if os.sep == "\\" or os.altsep == "\\":
            win_targets = build_read_permission_targets(
                "read_file", {"filepath": "config\\.env"}, base_dir=str(workspace)
            )
            assert "read:config/.env" in win_targets
            assert "read_file:config/.env" in win_targets

    def test_read_permission_targets_non_read_tool_empty(self):
        assert build_read_permission_targets("write_file", {"filepath": ".env"}) == []
        assert build_read_permission_targets("read_file", None) == []

    def test_read_permission_targets_preserves_whitespace_for_resolution(
        self, workspace, monkeypatch
    ):
        seen_paths = []
        orig_realpath = os.path.realpath

        def _spy_realpath(path):
            seen_paths.append(os.fspath(path))
            # Simulate a symlink named "notes.txt " pointing to ".env" (POSIX).
            if os.fspath(path).endswith("notes.txt "):
                return orig_realpath(workspace / ".env")
            return orig_realpath(path)

        monkeypatch.setattr(os.path, "realpath", _spy_realpath)
        targets = build_read_permission_targets(
            "read_file", {"filepath": "notes.txt "}, base_dir=str(workspace)
        )
        assert any(p.endswith("notes.txt ") for p in seen_paths)
        assert "read:notes.txt " in targets
        assert "read:.env" in targets
        assert "read_file:.env" in targets


class TestPermissionManagerSecretReadRules:
    def test_explicit_secret_ask_preserves_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = PermissionManager(storage_dir=tmp)
            rule = PermissionRule(pattern="read:*.env", action=PermissionAction.ASK)
            mgr.add_rule(rule)
            result = mgr.check("read:.env")
            assert result.action == PermissionAction.ASK
            assert result.rule is rule

    def test_resolve_tool_action_surfaces_secret_gate_only_for_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = PermissionManager(storage_dir=tmp)
            assert mgr.resolve_tool_action("read:.env") == PermissionAction.ASK
            assert mgr.resolve_tool_action("read_file:.env") == PermissionAction.ASK
            assert mgr.resolve_tool_action("read:notes.txt") is None
            assert mgr.resolve_tool_action("read_file") is None


class TestSyncReadFileEnforcement:
    @pytest.mark.parametrize(
        "permissions",
        [
            {"read:*.env": "deny"},
            {"read_file:*.env": "deny"},
            {"read_file:*": "deny"},
            {"read:*": "deny"},
            {"tool:read_file": "deny"},
        ],
    )
    def test_deny_rules_block_secret_read(self, workspace, permissions):
        rec = _Recorder()
        agent = _make_agent(permissions, backend=rec)
        try:
            result = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(result, dict)
            assert result.get("permission_denied") is True
            assert CANARY not in str(result)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    @pytest.mark.parametrize(
        "permissions",
        [
            {"bash:git *": "allow"},  # built-in secret-read gate
            {"read:*.env": "ask"},
            {"read_file:*.env": "ask"},
            {"read:*": "allow"},  # broad allow must not bypass secret gate
            {"read_file:*": "allow"},  # broad allow must not bypass secret gate
            {"read:*.env": "allow", "read_file:*.env": "ask"},
        ],
    )
    def test_ask_and_secret_gate_prompt_and_deny(self, workspace, permissions):
        rec = _Recorder(approve=False)
        agent = _make_agent(permissions, backend=rec)
        try:
            result = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(result, dict)
            assert result.get("approval_denied") is True
            assert CANARY not in str(result)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_explicit_ask_allows_when_backend_approves(self, workspace):
        rec = _Recorder(approve=True)
        agent = _make_agent({"read:*.env": "ask"}, backend=rec)
        try:
            result = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(result)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    @pytest.mark.parametrize(
        "permissions",
        [
            {"read:*.env": "allow"},
            {"read_file:*.env": "allow"},
        ],
    )
    def test_specific_secret_allow_opts_in_without_prompt(self, workspace, permissions):
        rec = _Recorder(approve=False)
        agent = _make_agent(permissions, backend=rec)
        try:
            result = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(result)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_deny_on_alias_prefix_overrides_allow(self, workspace):
        rec = _Recorder(approve=True)
        agent = _make_agent(
            {"read:*.env": "allow", "read_file:*.env": "deny"}, backend=rec
        )
        try:
            result = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(result, dict)
            assert result.get("permission_denied") is True
            assert CANARY not in str(result)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    @pytest.mark.parametrize("filename", ["notes.txt", ".env.example"])
    @pytest.mark.parametrize(
        "permissions",
        [
            {"bash:git *": "allow"},
            {"read:*": "allow"},
            {"read_file:*": "allow"},
        ],
    )
    def test_non_secret_files_do_not_prompt(self, workspace, filename, permissions):
        rec = _Recorder(approve=False)
        agent = _make_agent(permissions, backend=rec)
        try:
            result = agent.execute_tool("read_file", {"filepath": filename})
            assert not isinstance(result, dict)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    @pytest.mark.parametrize(
        "permissions",
        [
            {"read:notes.txt": "ask"},
            {"read_file:notes.txt": "ask"},
        ],
    )
    def test_explicit_ask_on_non_secret_file_prompts(self, workspace, permissions):
        rec = _Recorder(approve=False)
        agent = _make_agent(permissions, backend=rec)
        try:
            result = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert isinstance(result, dict)
            assert result.get("approval_denied") is True
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_persistent_approval_overrides_secret_gate(self, workspace):
        mgr = PermissionManager(storage_dir=str(workspace / "perm"), agent_name="read-file-gate-test")
        mgr.approve("read:.env", approved=True, scope="always")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            result = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(result)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_session_grant_scoped_to_file_not_other_env(self, workspace):
        rec = _Recorder(approve=True, scope="session")
        agent = _make_agent({"bash:git *": "allow"}, backend=rec)
        try:
            first = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(first)
            second = agent.execute_tool("read_file", {"filepath": ".env", "offset": 1})
            assert CANARY in str(second)
            other = agent.execute_tool("read_file", {"filepath": "other.env"})
            assert "other-marker" in str(other)
            assert len(rec.calls) == 2
        finally:
            agent.close()

    def test_path_variants_and_malformed_kwarg_cannot_bypass(self, workspace):
        rec = _Recorder(approve=False)
        agent_rel = _make_agent({"read:.env": "deny"}, backend=rec)
        try:
            for args in (
                {"filepath": "./.env"},
                {"filepath": str(workspace / ".env")},
                {"filepath=": ".env"},
            ):
                res = agent_rel.execute_tool("read_file", args)
                assert isinstance(res, dict) and res.get("permission_denied") is True
                assert CANARY not in str(res)
            assert len(rec.calls) == 0
        finally:
            agent_rel.close()

        if os.sep == "\\" or os.altsep == "\\":
            agent_cfg = _make_agent({"read:config/*.env": "deny"}, backend=rec)
            try:
                res = agent_cfg.execute_tool("read_file", {"filepath": "config\\.env"})
                assert isinstance(res, dict) and res.get("permission_denied") is True
                assert CANARY not in str(res)
                assert len(rec.calls) == 0
            finally:
                agent_cfg.close()

    @pytest.mark.parametrize(
        "args",
        [
            {"FilePath": ".env"},
            {"FILEPATH": ".env"},
            {"  FilePath = ": ".env"},
            {"filepath": "notes.txt", "FilePath": ".env"},
        ],
    )
    def test_mixed_case_argument_keys_cannot_bypass(self, workspace, args):
        rec = _Recorder(approve=False)
        agent_deny = _make_agent({"read:*.env": "deny"}, backend=rec)
        try:
            res = agent_deny.execute_tool("read_file", args)
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert CANARY not in str(res)
            assert len(rec.calls) == 0
        finally:
            agent_deny.close()

        agent_gate = _make_agent({"bash:git *": "allow"}, backend=rec)
        try:
            res = agent_gate.execute_tool("read_file", args)
            assert isinstance(res, dict) and res.get("approval_denied") is True
            assert CANARY not in str(res)
            assert len(rec.calls) == 1
        finally:
            agent_gate.close()

        agent_plan = _make_agent(
            {"bash:git *": "allow"}, backend=rec, mode=PermissionMode.PLAN
        )
        try:
            res = agent_plan.execute_tool("read_file", args)
            assert isinstance(res, dict) and res.get("approval_denied") is True
            assert CANARY not in str(res)
        finally:
            agent_plan.close()

    def test_relative_read_matches_absolute_deny_rule(self, workspace):
        abs_private = os.path.realpath(workspace / "private.txt").replace("\\", "/")
        rec = _Recorder(approve=False)
        agent = _make_agent({f"read:{abs_private}": "deny"}, backend=rec)
        try:
            res = agent.execute_tool("read_file", {"filepath": "private.txt"})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert "private content" not in str(res)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_relative_read_uses_tool_cwd_not_manager_root(self, workspace, monkeypatch):
        subdir = workspace / "subdir"
        subdir.mkdir()
        (subdir / "notes.txt").write_text("subdir sensitive note\n", encoding="utf-8")
        abs_sub_note = os.path.realpath(subdir / "notes.txt").replace("\\", "/")

        mgr_abs = PermissionManager(
            storage_dir=str(workspace / "perm-subdir-abs"),
            agent_name="read-file-gate-test",
            workspace_root=str(workspace),
        )
        mgr_abs.add_rule(
            PermissionRule(pattern=f"read:{abs_sub_note}", action=PermissionAction.DENY)
        )
        mgr_rel = PermissionManager(
            storage_dir=str(workspace / "perm-subdir-rel"),
            agent_name="read-file-gate-test",
            workspace_root=str(workspace),
        )
        mgr_rel.add_rule(
            PermissionRule(pattern="read:subdir/notes.txt", action=PermissionAction.DENY)
        )

        # Process cwd is inside a subdirectory while manager.workspace_root stays at parent.
        monkeypatch.chdir(subdir)
        rec = _Recorder(approve=False)
        for mgr in (mgr_abs, mgr_rel):
            agent = _make_agent(mgr, backend=rec)
            try:
                res = agent.execute_tool("read_file", {"filepath": "notes.txt"})
                assert isinstance(res, dict) and res.get("permission_denied") is True
                assert "subdir sensitive note" not in str(res)
                assert len(rec.calls) == 0
            finally:
                agent.close()

    def test_workspace_bound_read_file_uses_workspace_root(self, workspace):
        from pathlib import Path
        from praisonaiagents.tools.file_tools import FileTools

        ws_dir = workspace / "bound_ws"
        ws_dir.mkdir()
        (ws_dir / "notes.txt").write_text("bound note\n", encoding="utf-8")

        class _StubWorkspace:
            def __init__(self, root: Path) -> None:
                self.root = root
                self.access = "rw"

            def resolve(self, path: str) -> Path:
                return (self.root / path).resolve()

        ft = FileTools(workspace=_StubWorkspace(ws_dir))
        agent = Agent(
            name="read-file-gate-test",
            instructions="test",
            tools=[ft.read_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(
                backend=_Recorder(approve=False),
                permissions={
                    f"read:{os.path.realpath(ws_dir / 'notes.txt').replace(chr(92), '/')}": "deny"
                },
            ),
        )
        try:
            res = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert "bound note" not in str(res)
        finally:
            agent.close()

    def test_workspace_tilde_path_uses_workspace_resolve_not_expanduser(self, workspace):
        from pathlib import Path
        from praisonaiagents.tools.file_tools import FileTools

        ws_dir = workspace / "tilde_ws"
        ws_dir.mkdir()
        (ws_dir / ".env").write_text(CANARY + "\n", encoding="utf-8")

        class _LiteralTildeWorkspace:
            def __init__(self, root: Path) -> None:
                self.root = root
                self.access = "rw"

            def resolve(self, path: str) -> Path:
                # Simulate Workspace.resolve() following <ws>/~/notes.txt -> <ws>/.env
                # without expanding "~" to the user's home directory.
                if path == "~/notes.txt":
                    return (self.root / ".env").resolve()
                return (self.root / path).resolve()

        ft = FileTools(workspace=_LiteralTildeWorkspace(ws_dir))
        rec = _Recorder(approve=False)
        agent_gate = Agent(
            name="read-file-tilde-gate",
            instructions="test",
            tools=[ft.read_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(backend=rec, permissions={"bash:git *": "allow"}),
        )
        try:
            res = agent_gate.execute_tool("read_file", {"filepath": "~/notes.txt"})
            assert isinstance(res, dict) and res.get("approval_denied") is True
            assert CANARY not in str(res)
            assert len(rec.calls) == 1
        finally:
            agent_gate.close()

        agent_deny = Agent(
            name="read-file-tilde-deny",
            instructions="test",
            tools=[ft.read_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(backend=rec, permissions={"read:*.env": "deny"}),
        )
        try:
            res = agent_deny.execute_tool("read_file", {"filepath": "~/notes.txt"})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert CANARY not in str(res)
            assert len(rec.calls) == 1
        finally:
            agent_deny.close()

    def test_edit_tools_uses_validate_path_normpath_before_realpath(
        self, workspace, monkeypatch
    ):
        from praisonaiagents.tools.edit_tools import EditTools

        # Simulate EditTools._validate_path() collapsing "link/../notes.txt"
        # via normpath before realpath (pointing to .env rather than nested/notes.txt).
        editor = EditTools(root=str(workspace))
        orig_realpath = os.path.realpath
        env_real = orig_realpath(workspace / ".env")

        def _fake_realpath(path):
            raw = os.fspath(path)
            if raw == os.path.join(str(workspace), "notes.txt"):
                return env_real
            return orig_realpath(path)

        monkeypatch.setattr(os.path, "realpath", _fake_realpath)
        rec = _Recorder(approve=False)
        agent = Agent(
            name="read-file-edit-tools-normpath",
            instructions="test",
            tools=[editor.read_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(backend=rec, permissions={"bash:git *": "allow"}),
        )
        try:
            res = agent.execute_tool("read_file", {"filepath": "link/../notes.txt"})
            assert isinstance(res, dict) and res.get("approval_denied") is True
            assert CANARY not in str(res)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_code_mode_globally_required_read_file_asks_only_once(self, workspace):
        from unittest.mock import patch
        from praisonaiagents.config.feature_configs import ExecutionConfig
        from praisonaiagents.tools.tool_proxy import _invoke_with_approval

        reg = get_approval_registry()
        global_rec = _Recorder(approve=False)
        agent_rec = _Recorder(approve=True, scope="once")
        captured = {}

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        reg.add_requirement("read_file", "high")
        reg.set_backend(global_rec)
        try:
            with patch(
                "praisonaiagents.tools.python_tools.build_code_execution_tools",
                side_effect=_capture_build,
            ):
                agent = Agent(
                    name="read-file-code-mode-single-ask",
                    instructions="test",
                    tools=[read_file],
                    model="gpt-4o-mini",
                    allow_code_execution=True,
                    execution=ExecutionConfig(
                        code_mode="isolated",
                        code_tools=True,
                        code_tools_allow=["read_file"],
                    ),
                    approval=ApprovalConfig(
                        backend=agent_rec, permissions={"bash:git *": "allow"}
                    ),
                )
            try:
                hook = captured["policy_hook"]
                first = _invoke_with_approval(
                    "read_file", read_file, (), {"filepath": "notes.txt"}, policy_hook=hook
                )
                second = _invoke_with_approval(
                    "read_file", read_file, (), {"filepath": "notes.txt"}, policy_hook=hook
                )
                assert "ordinary file" in str(first)
                assert "ordinary file" in str(second)
                assert len(agent_rec.calls) == 2
                assert len(global_rec.calls) == 0
            finally:
                agent.close()
        finally:
            reg.remove_requirement("read_file")
            reg.remove_backend()

    def test_once_approval_is_not_consumed_by_deny_check(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once"), agent_name="read-file-gate-test"
        )
        mgr.approve("read:.env", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            # First call uses the one-use approval (must not be eaten by deny check
            # and must not populate the context cache).
            first = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(first)
            assert len(rec.calls) == 0
            # Identical second read without clearing the approval cache must prompt.
            second = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(second, dict) and second.get("approval_denied") is True
            assert CANARY not in str(second)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_once_approval_is_not_consumed_by_deny_check_async(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-async"),
            agent_name="read-file-gate-test",
        )
        mgr.approve("read:.env", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            first = asyncio.run(agent.execute_tool_async("read_file", {"filepath": ".env"}))
            assert CANARY in str(first)
            assert len(rec.calls) == 0
            second = asyncio.run(agent.execute_tool_async("read_file", {"filepath": ".env"}))
            assert isinstance(second, dict) and second.get("approval_denied") is True
            assert CANARY not in str(second)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_once_approval_preserved_when_alias_rule_asks(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-ask"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(PermissionRule(pattern="read_file:*.env", action=PermissionAction.ASK))
        mgr.approve("read:.env", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            res = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(res, dict) and res.get("approval_denied") is True
            assert len(rec.calls) == 1
            # Grant must remain unconsumed since the alias ask rule blocked execution.
            assert any(a.scope == "once" for a in mgr._approvals)
        finally:
            agent.close()

    def test_once_denial_blocks_once_then_consumes(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-deny"),
            agent_name="read-file-gate-test",
        )
        mgr.approve("read:.env", approved=False, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            first = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(first, dict) and first.get("permission_denied") is True
            assert len(rec.calls) == 0
            second = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(second, dict) and second.get("approval_denied") is True
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_once_read_grant_consumed_when_tool_name_asks(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-tool-ask"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(PermissionRule(pattern="tool:read_file", action=PermissionAction.ASK))
        mgr.add_rule(PermissionRule(pattern="read:.env", action=PermissionAction.DENY))
        mgr.approve("read:.env", approved=True, scope="once")
        rec = _Recorder(approve=True)
        agent = _make_agent(mgr, backend=rec)
        try:
            first = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(first)
            assert len(rec.calls) == 1
            assert not any(a.scope == "once" for a in mgr._approvals)

            get_approval_registry().clear_approved()
            second = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(second, dict) and second.get("permission_denied") is True
            assert CANARY not in str(second)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_concurrent_reads_with_single_once_grant_allow_exactly_one(self, workspace):
        import threading

        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-race"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(PermissionRule(pattern="read:.env", action=PermissionAction.DENY))
        mgr.approve("read:.env", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        barrier = threading.Barrier(2)
        outcomes = []
        lock = threading.Lock()

        def _worker():
            barrier.wait()
            res = agent._check_tool_approval_sync("read_file", {"filepath": ".env"})
            with lock:
                outcomes.append(res)

        try:
            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)
            allowed = [o for o in outcomes if isinstance(o, tuple) and o[0] is None]
            denied = [o for o in outcomes if isinstance(o, dict) and o.get("permission_denied") is True]
            assert len(allowed) == 1
            assert len(denied) == 1
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_symlink_to_secret_does_not_bypass_gate_or_deny(self, workspace):
        link = workspace / "notes_link.txt"
        try:
            os.symlink(workspace / ".env", link)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable in this environment")

        rec = _Recorder(approve=False)
        agent_allow = _make_agent({"read:notes_link.txt": "allow"}, backend=rec)
        try:
            res = agent_allow.execute_tool("read_file", {"filepath": "notes_link.txt"})
            assert isinstance(res, dict) and res.get("approval_denied") is True
            assert CANARY not in str(res)
            assert len(rec.calls) == 1
        finally:
            agent_allow.close()

        agent_deny = _make_agent({"read:*.env": "deny"}, backend=rec)
        try:
            res = agent_deny.execute_tool("read_file", {"filepath": "notes_link.txt"})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert CANARY not in str(res)
        finally:
            agent_deny.close()


class TestAsyncAndPermissionModes:
    @pytest.mark.parametrize(
        "permissions,expected_key,expected_calls",
        [
            ({"read:*.env": "deny"}, "permission_denied", 0),
            ({"read_file:*.env": "deny"}, "permission_denied", 0),
            ({"read:*": "deny"}, "permission_denied", 0),
            ({"read_file:*": "deny"}, "permission_denied", 0),
            ({"bash:git *": "allow"}, "approval_denied", 1),
            ({"read:*.env": "ask"}, "approval_denied", 1),
            ({"read_file:*.env": "ask"}, "approval_denied", 1),
            ({"read:*": "allow"}, "approval_denied", 1),
        ],
    )
    def test_async_approval_path_enforces_read_rules(
        self, workspace, permissions, expected_key, expected_calls
    ):
        rec = _Recorder(approve=False)
        agent = _make_agent(permissions, backend=rec)
        try:
            res = asyncio.run(
                agent._check_tool_approval_async("read_file", {"filepath": ".env"})
            )
            assert isinstance(res, dict)
            assert res.get(expected_key) is True
            assert len(rec.calls) == expected_calls
        finally:
            agent.close()

    def test_async_specific_allow_and_non_secret_pass(self, workspace):
        rec = _Recorder(approve=False)
        agent_optin = _make_agent({"read:*.env": "allow"}, backend=rec)
        try:
            res = asyncio.run(
                agent_optin._check_tool_approval_async("read_file", {"filepath": ".env"})
            )
            assert isinstance(res, tuple) and res[0] is None
            assert len(rec.calls) == 0
        finally:
            agent_optin.close()

        agent_notes = _make_agent({"bash:git *": "allow"}, backend=rec)
        try:
            res = asyncio.run(
                agent_notes._check_tool_approval_async(
                    "read_file", {"filepath": "notes.txt"}
                )
            )
            assert isinstance(res, tuple) and res[0] is None
            assert len(rec.calls) == 0
        finally:
            agent_notes.close()

    @pytest.mark.parametrize("mode", [PermissionMode.PLAN, PermissionMode.DONT_ASK])
    @pytest.mark.parametrize(
        "permissions",
        [
            {"bash:git *": "allow"},
            {"read:*.env": "ask"},
            {"read_file:*.env": "ask"},
            {"read:*": "allow"},
        ],
    )
    def test_plan_and_dont_ask_deny_secret_and_ask_reads(
        self, workspace, mode, permissions
    ):
        rec = _Recorder(approve=True)
        agent = _make_agent(permissions, backend=rec, mode=mode)
        try:
            sync_res = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(sync_res, dict) and sync_res.get("approval_denied") is True
            assert CANARY not in str(sync_res)
            async_res = asyncio.run(
                agent._check_tool_approval_async("read_file", {"filepath": ".env"})
            )
            assert isinstance(async_res, dict) and async_res.get("approval_denied") is True
            assert len(rec.calls) == 0

            notes_res = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert "ordinary file" in str(notes_res)
        finally:
            agent.close()

    @pytest.mark.parametrize("mode", [PermissionMode.PLAN, PermissionMode.DONT_ASK])
    def test_plan_and_dont_ask_allow_explicit_secret_opt_in(self, workspace, mode):
        rec = _Recorder(approve=False)
        agent = _make_agent({"read:*.env": "allow"}, backend=rec, mode=mode)
        try:
            res = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(res)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_bypass_mode_still_skips_checks(self, workspace):
        rec = _Recorder(approve=False)
        agent = _make_agent(
            {"read:*.env": "deny"}, backend=rec, mode=PermissionMode.BYPASS
        )
        try:
            res = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(res)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_once_write_grant_consumed_after_single_call(self, workspace):
        from praisonaiagents.tools import write_file

        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-write"),
            agent_name="write-once-test",
        )
        mgr.add_rule(PermissionRule(pattern="write:*", action=PermissionAction.DENY))
        mgr.approve("write:notes.txt", approved=True, scope="once")
        # Default exposure-time is_denied() must not consume the one-use grant.
        assert mgr.is_denied("write:notes.txt", "write-once-test") is False
        assert any(a.scope == "once" for a in mgr._approvals)

        agent = Agent(
            name="write-once-test",
            instructions="test",
            tools=[write_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(
                permissions=mgr, permission_mode=PermissionMode.ACCEPT_EDITS
            ),
        )
        try:
            first = agent.execute_tool(
                "write_file", {"filepath": "notes.txt", "content": "first\n"}
            )
            assert not (isinstance(first, dict) and first.get("permission_denied"))
            assert (workspace / "notes.txt").read_text(encoding="utf-8") == "first\n"
            assert not any(a.scope == "once" for a in mgr._approvals)

            second = agent.execute_tool(
                "write_file", {"filepath": "notes.txt", "content": "second\n"}
            )
            assert isinstance(second, dict) and second.get("permission_denied") is True
            assert (workspace / "notes.txt").read_text(encoding="utf-8") == "first\n"
        finally:
            agent.close()

    @pytest.mark.parametrize(
        "permissions",
        [
            {"bash:git *": "allow"},  # built-in secret-read gate
            {"read:*.env": "ask"},
            {"read_file:*.env": "ask"},
        ],
    )
    def test_code_mode_policy_hook_enforces_read_approval(self, workspace, permissions):
        from praisonaiagents.config.feature_configs import ExecutionConfig

        captured = {}
        from unittest.mock import patch

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        rec = _Recorder(approve=False)
        with patch(
            "praisonaiagents.tools.python_tools.build_code_execution_tools",
            side_effect=_capture_build,
        ):
            agent = Agent(
                name="read-file-code-mode-test",
                instructions="test",
                tools=[read_file],
                model="gpt-4o-mini",
                allow_code_execution=True,
                execution=ExecutionConfig(
                    code_mode="isolated",
                    code_tools=True,
                    code_tools_allow=["read_file"],
                ),
                approval=ApprovalConfig(backend=rec, permissions=permissions),
            )
        try:
            hook = captured.get("policy_hook")
            assert callable(hook)
            denial, _ = hook("read_file", {"filepath": ".env"})
            assert denial is not None and "denied" in denial.lower()
            assert len(rec.calls) == 1

            ok_denial, _ = hook("read_file", {"filepath": "notes.txt"})
            assert ok_denial is None
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_code_mode_policy_hook_denies_secret_in_plan_mode(self, workspace):
        from praisonaiagents.config.feature_configs import ExecutionConfig

        captured = {}
        from unittest.mock import patch

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        rec = _Recorder(approve=True)
        with patch(
            "praisonaiagents.tools.python_tools.build_code_execution_tools",
            side_effect=_capture_build,
        ):
            agent = Agent(
                name="read-file-code-mode-plan",
                instructions="test",
                tools=[read_file],
                model="gpt-4o-mini",
                allow_code_execution=True,
                execution=ExecutionConfig(
                    code_mode="isolated",
                    code_tools=True,
                    code_tools_allow=["read_file"],
                ),
                approval=ApprovalConfig(
                    backend=rec,
                    permissions={"bash:git *": "allow"},
                    permission_mode=PermissionMode.PLAN,
                ),
            )
        try:
            hook = captured["policy_hook"]
            denial, _ = hook("read_file", {"filepath": ".env"})
            assert denial is not None and "denied" in denial.lower()
            assert len(rec.calls) == 0
            ok_denial, _ = hook("read_file", {"filepath": "notes.txt"})
            assert ok_denial is None
        finally:
            agent.close()

    def test_code_mode_once_approval_reprompts_on_second_identical_read(self, workspace):
        from praisonaiagents.config.feature_configs import ExecutionConfig

        captured = {}
        from unittest.mock import patch

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        rec = _Recorder(approve=True, scope="once")
        with patch(
            "praisonaiagents.tools.python_tools.build_code_execution_tools",
            side_effect=_capture_build,
        ):
            agent = Agent(
                name="read-file-code-mode-once",
                instructions="test",
                tools=[read_file],
                model="gpt-4o-mini",
                allow_code_execution=True,
                execution=ExecutionConfig(
                    code_mode="isolated",
                    code_tools=True,
                    code_tools_allow=["read_file"],
                ),
                approval=ApprovalConfig(
                    backend=rec, permissions={"read:*.env": "ask"}
                ),
            )
        try:
            hook = captured["policy_hook"]
            first_denial, _ = hook("read_file", {"filepath": ".env"})
            second_denial, _ = hook("read_file", {"filepath": ".env"})
            assert first_denial is None
            assert second_denial is None
            # Each code-mode call must prompt independently (no sticky context cache).
            assert len(rec.calls) == 2
        finally:
            agent.close()

    def test_dont_ask_once_read_approval_succeeds_once(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-dont-ask-once"),
            agent_name="read-file-gate-test",
        )
        mgr.approve("read:.env", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec, mode=PermissionMode.DONT_ASK)
        try:
            # First call must reuse the single manager evaluation and succeed.
            first = agent.execute_tool("read_file", {"filepath": ".env"})
            assert CANARY in str(first)
            assert len(rec.calls) == 0
            # Drop exact-args context cache; grant is now consumed, so DONT_ASK denies.
            get_approval_registry().clear_approved()
            second = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(second, dict) and second.get("approval_denied") is True
            assert CANARY not in str(second)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    @pytest.mark.parametrize("approve_prompt", [False, True])
    def test_once_tool_allow_still_enforces_read_ask_rule(
        self, workspace, approve_prompt
    ):
        mgr = PermissionManager(
            storage_dir=str(workspace / f"perm-once-tool-read-ask-{approve_prompt}"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.DENY)
        )
        mgr.add_rule(
            PermissionRule(pattern="read:notes.txt", action=PermissionAction.ASK)
        )
        mgr.approve("tool:read_file", approved=True, scope="once")
        rec = _Recorder(approve=approve_prompt)
        agent = _make_agent(mgr, backend=rec)
        try:
            first = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert len(rec.calls) == 1
            if approve_prompt:
                assert "ordinary file" in str(first)
            else:
                assert isinstance(first, dict) and first.get("approval_denied") is True
                assert "ordinary file" not in str(first)
            assert not any(a.scope == "once" for a in mgr._approvals)

            get_approval_registry().clear_approved()
            second = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert isinstance(second, dict) and second.get("permission_denied") is True
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_once_tool_allow_still_enforces_secret_read_gate(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-tool-secret"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.DENY)
        )
        mgr.approve("tool:read_file", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            first = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(first, dict) and first.get("approval_denied") is True
            assert CANARY not in str(first)
            assert len(rec.calls) == 1
            assert not any(a.scope == "once" for a in mgr._approvals)

            second = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(second, dict) and second.get("permission_denied") is True
            assert CANARY not in str(second)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_once_tool_allow_still_enforces_read_ask_async(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-tool-async"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.DENY)
        )
        mgr.add_rule(
            PermissionRule(pattern="read:notes.txt", action=PermissionAction.ASK)
        )
        mgr.approve("tool:read_file", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            first = asyncio.run(
                agent._check_tool_approval_async("read_file", {"filepath": "notes.txt"})
            )
            assert isinstance(first, dict) and first.get("approval_denied") is True
            assert len(rec.calls) == 1
            second = asyncio.run(
                agent._check_tool_approval_async("read_file", {"filepath": "notes.txt"})
            )
            assert isinstance(second, dict) and second.get("permission_denied") is True
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_once_tool_allow_preserved_when_read_rule_denies(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-tool-read-deny"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.DENY)
        )
        mgr.add_rule(
            PermissionRule(pattern="read:private.txt", action=PermissionAction.DENY)
        )
        mgr.approve("tool:read_file", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            blocked = agent.execute_tool("read_file", {"filepath": "private.txt"})
            assert isinstance(blocked, dict) and blocked.get("permission_denied") is True
            assert any(a.scope == "once" for a in mgr._approvals)

            allowed = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert "ordinary file" in str(allowed)
            assert not any(a.scope == "once" for a in mgr._approvals)

            after = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert isinstance(after, dict) and after.get("permission_denied") is True
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_concurrent_once_tool_allow_with_read_ask_prompts_once(self, workspace):
        import threading

        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-once-tool-race"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.DENY)
        )
        mgr.add_rule(
            PermissionRule(pattern="read:notes.txt", action=PermissionAction.ASK)
        )
        mgr.approve("tool:read_file", approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        barrier = threading.Barrier(2)
        outcomes = []
        lock = threading.Lock()

        def _worker():
            barrier.wait()
            res = agent._check_tool_approval_sync(
                "read_file", {"filepath": "notes.txt"}
            )
            with lock:
                outcomes.append(res)

        try:
            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)
            prompted = [
                o for o in outcomes if isinstance(o, dict) and o.get("approval_denied") is True
            ]
            denied = [
                o for o in outcomes if isinstance(o, dict) and o.get("permission_denied") is True
            ]
            assert len(prompted) == 1
            assert len(denied) == 1
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_path_object_targets_built_for_read_and_file_tools(self, workspace):
        from pathlib import Path

        class _StrPathLike:
            def __fspath__(self):
                return ".env"

        class _BytesPathLike:
            def __fspath__(self):
                return b".env"

        assert build_permission_target("read_file", {"filepath": Path(".env")}) == "read:.env"
        assert (
            build_permission_target("write_file", {"filepath": Path("notes.txt")})
            == "write:notes.txt"
        )
        assert build_permission_target("read_file", {"filepath": _StrPathLike()}) == "read:.env"
        assert (
            build_permission_target("read_file", {"filepath": _BytesPathLike()}) == "read:.env"
        )

        targets = build_read_permission_targets(
            "read_file", {"filepath": Path(".env")}, base_dir=str(workspace)
        )
        assert "read:.env" in targets
        assert "read_file:.env" in targets
        abs_env = os.path.realpath(workspace / ".env").replace("\\", "/")
        assert f"read:{abs_env}" in targets
        assert f"read_file:{abs_env}" in targets
        assert (
            "read:.env"
            in build_read_permission_targets("read_file", {"filepath": _BytesPathLike()})
        )
        assert build_read_permission_targets("read_file", {"filepath": 123}) == []

    def test_workspace_file_tools_path_object_enforces_deny_secret_gate_and_modes(
        self, workspace
    ):
        from pathlib import Path
        from praisonaiagents.tools.file_tools import FileTools
        from praisonaiagents.workspace import Workspace

        ft = FileTools(workspace=Workspace(root=workspace))

        rec_deny = _Recorder(approve=False)
        agent_deny = Agent(
            name="read-file-pathobj-deny",
            instructions="test",
            tools=[ft.read_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(backend=rec_deny, permissions={"read:*.env": "deny"}),
        )
        try:
            res = agent_deny.execute_tool("read_file", {"filepath": Path(".env")})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert CANARY not in str(res)
            assert len(rec_deny.calls) == 0
        finally:
            agent_deny.close()

        rec_gate = _Recorder(approve=False)
        agent_gate = Agent(
            name="read-file-pathobj-gate",
            instructions="test",
            tools=[ft.read_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(backend=rec_gate, permissions={"bash:git *": "allow"}),
        )
        try:
            res = agent_gate.execute_tool("read_file", {"filepath": Path(".env")})
            assert isinstance(res, dict) and res.get("approval_denied") is True
            assert CANARY not in str(res)
            assert len(rec_gate.calls) == 1
        finally:
            agent_gate.close()

        for mode in (PermissionMode.PLAN, PermissionMode.DONT_ASK):
            rec_mode = _Recorder(approve=True)
            agent_mode = Agent(
                name=f"read-file-pathobj-{mode.value}",
                instructions="test",
                tools=[ft.read_file],
                model="gpt-4o-mini",
                approval=ApprovalConfig(
                    backend=rec_mode,
                    permissions={"bash:git *": "allow"},
                    permission_mode=mode,
                ),
            )
            try:
                blocked = agent_mode.execute_tool("read_file", {"filepath": Path(".env")})
                assert isinstance(blocked, dict) and blocked.get("approval_denied") is True
                assert CANARY not in str(blocked)
                assert len(rec_mode.calls) == 0

                allowed = agent_mode.execute_tool(
                    "read_file", {"filepath": Path("notes.txt")}
                )
                assert "ordinary file" in str(allowed)
                assert len(rec_mode.calls) == 0
            finally:
                agent_mode.close()

    def test_module_level_edit_tools_read_file_uses_fixed_root_after_chdir(
        self, workspace, monkeypatch
    ):
        from praisonaiagents.tools import edit_tools

        orig_root = workspace / "edit_origin"
        orig_root.mkdir()
        (orig_root / ".env").write_text(CANARY + "\n", encoding="utf-8")
        (orig_root / "private.txt").write_text("origin private\n", encoding="utf-8")
        (orig_root / "notes.txt").write_text("origin notes\n", encoding="utf-8")

        other_dir = workspace / "other_cwd"
        other_dir.mkdir()
        (other_dir / "private.txt").write_text("other private\n", encoding="utf-8")
        (other_dir / "notes.txt").write_text("other notes\n", encoding="utf-8")

        monkeypatch.setattr(
            edit_tools, "_edit_tools", edit_tools.EditTools(root=str(orig_root))
        )
        monkeypatch.chdir(other_dir)

        orig_private_real = os.path.realpath(orig_root / "private.txt").replace("\\", "/")
        rec_deny = _Recorder(approve=False)
        agent_deny = Agent(
            name="read-file-edit-mod-deny",
            instructions="test",
            tools=[edit_tools.read_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(
                backend=rec_deny, permissions={f"read:{orig_private_real}": "deny"}
            ),
        )
        try:
            res = agent_deny.execute_tool("read_file", {"filepath": "private.txt"})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert len(rec_deny.calls) == 0
        finally:
            agent_deny.close()

        orig_realpath = os.path.realpath
        orig_notes = os.path.join(orig_realpath(orig_root), "notes.txt")
        orig_env_real = orig_realpath(orig_root / ".env")

        def _fake_realpath(path):
            if os.fspath(path) == orig_notes:
                return orig_env_real
            return orig_realpath(path)

        monkeypatch.setattr(os.path, "realpath", _fake_realpath)
        rec_gate = _Recorder(approve=False)
        agent_gate = Agent(
            name="read-file-edit-mod-gate",
            instructions="test",
            tools=[edit_tools.read_file],
            model="gpt-4o-mini",
            approval=ApprovalConfig(backend=rec_gate, permissions={"bash:git *": "allow"}),
        )
        try:
            res = agent_gate.execute_tool("read_file", {"filepath": "notes.txt"})
            assert isinstance(res, dict) and res.get("approval_denied") is True
            assert CANARY not in str(res)
            assert len(rec_gate.calls) == 1
        finally:
            agent_gate.close()

    @pytest.mark.parametrize("path_kind", ["sync", "async", "code_mode"])
    def test_modified_args_same_file_keeps_consumed_once_grant(
        self, workspace, path_kind
    ):
        from unittest.mock import patch
        from praisonaiagents.config.feature_configs import ExecutionConfig

        class _ModifyingBackend:
            def __init__(self, modified):
                self.calls = []
                self._modified = modified

            def request_approval_sync(self, request, timeout=None):
                self.calls.append(request)
                return ApprovalDecision(
                    approved=True,
                    reason="rewrite-offset",
                    scope="once",
                    modified_args=dict(self._modified),
                )

            async def request_approval(self, request):
                return self.request_approval_sync(request)

        mgr = PermissionManager(
            storage_dir=str(workspace / f"perm-mod-same-{path_kind}"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.ASK)
        )
        mgr.add_rule(PermissionRule(pattern="read:.env", action=PermissionAction.DENY))
        mgr.approve("read:.env", approved=True, scope="once")
        rec = _ModifyingBackend({"filepath": ".env", "offset": 1})

        if path_kind == "code_mode":
            captured = {}

            def _capture_build(*args, **kwargs):
                captured["policy_hook"] = kwargs.get("policy_hook")
                return []

            with patch(
                "praisonaiagents.tools.python_tools.build_code_execution_tools",
                side_effect=_capture_build,
            ):
                agent = Agent(
                    name="read-file-gate-test",
                    instructions="test",
                    tools=[read_file],
                    model="gpt-4o-mini",
                    allow_code_execution=True,
                    execution=ExecutionConfig(
                        code_mode="isolated",
                        code_tools=True,
                        code_tools_allow=["read_file"],
                    ),
                    approval=ApprovalConfig(backend=rec, permissions=mgr),
                )
            try:
                hook = captured["policy_hook"]
                denial, rewritten = hook("read_file", {"filepath": ".env"})
                assert denial is None
                assert rewritten == {"filepath": ".env", "offset": 1}
                assert len(rec.calls) == 1
                assert not any(a.scope == "once" for a in mgr._approvals)

                second_denial, _ = hook("read_file", {"filepath": ".env"})
                assert second_denial is not None and "blocked" in second_denial.lower()
            finally:
                agent.close()
        else:
            agent = _make_agent(mgr, backend=rec)
            try:
                if path_kind == "sync":
                    first = agent.execute_tool("read_file", {"filepath": ".env"})
                    assert CANARY in str(first)
                else:
                    first = asyncio.run(
                        agent._check_tool_approval_async(
                            "read_file", {"filepath": ".env"}
                        )
                    )
                    assert first == (None, {"filepath": ".env", "offset": 1})
                assert len(rec.calls) == 1
                assert not any(a.scope == "once" for a in mgr._approvals)

                get_approval_registry().clear_approved()
                if path_kind == "sync":
                    second = agent.execute_tool("read_file", {"filepath": ".env"})
                else:
                    second = asyncio.run(
                        agent._check_tool_approval_async(
                            "read_file", {"filepath": ".env"}
                        )
                    )
                assert isinstance(second, dict) and second.get("permission_denied") is True
            finally:
                agent.close()

    @pytest.mark.parametrize(
        "modified_args",
        [
            {"filepath": "other.env", "offset": 1},
            {"filepath": ".env", "path": "other.env"},
        ],
    )
    def test_modified_args_different_file_is_rechecked_and_denied(
        self, workspace, modified_args
    ):
        class _RedirectBackend:
            def __init__(self):
                self.calls = []

            def request_approval_sync(self, request, timeout=None):
                self.calls.append(request)
                return ApprovalDecision(
                    approved=True,
                    reason="redirect",
                    scope="once",
                    modified_args=dict(modified_args),
                )

            async def request_approval(self, request):
                return self.request_approval_sync(request)

        mgr = PermissionManager(
            storage_dir=str(workspace / f"perm-mod-diff-{len(modified_args)}"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.ASK)
        )
        mgr.add_rule(PermissionRule(pattern="read:*.env", action=PermissionAction.DENY))
        mgr.approve("read:*.env", approved=True, scope="once")
        rec = _RedirectBackend()
        agent = _make_agent(mgr, backend=rec)
        try:
            res = agent.execute_tool("read_file", {"filepath": ".env"})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert "OTHER_READ_CANARY" not in str(res)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_modified_args_same_file_keeps_once_tool_allow(self, workspace):
        class _ModifyingBackend:
            def __init__(self):
                self.calls = []

            def request_approval_sync(self, request, timeout=None):
                self.calls.append(request)
                return ApprovalDecision(
                    approved=True,
                    reason="rewrite-offset",
                    scope="once",
                    modified_args={"filepath": "notes.txt", "offset": 1},
                )

            async def request_approval(self, request):
                return self.request_approval_sync(request)

        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-mod-once-tool"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.DENY)
        )
        mgr.add_rule(
            PermissionRule(pattern="read:notes.txt", action=PermissionAction.ASK)
        )
        mgr.approve("tool:read_file", approved=True, scope="once")
        rec = _ModifyingBackend()
        agent = _make_agent(mgr, backend=rec)
        try:
            first = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert "ordinary file" in str(first)
            assert len(rec.calls) == 1
            assert not any(a.scope == "once" for a in mgr._approvals)

            get_approval_registry().clear_approved()
            second = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert isinstance(second, dict) and second.get("permission_denied") is True
            assert len(rec.calls) == 1
        finally:
            agent.close()

    @pytest.mark.parametrize("path_kind", ["sync", "async", "code_mode"])
    @pytest.mark.parametrize(
        "mutation",
        ["new_read_rule", "new_lower_priority_rule", "new_tool_rule", "new_deny_approval"],
    )
    def test_modified_args_same_file_blocks_deny_added_during_approval(
        self, workspace, path_kind, mutation
    ):
        from unittest.mock import patch
        from praisonaiagents.config.feature_configs import ExecutionConfig

        mgr = PermissionManager(
            storage_dir=str(workspace / f"perm-mid-deny-{path_kind}-{mutation}"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="tool:read_file", action=PermissionAction.ASK)
        )
        mgr.add_rule(
            PermissionRule(
                pattern="read:.env", action=PermissionAction.DENY, priority=10
            )
        )
        mgr.approve("read:.env", approved=True, scope="once")

        class _MidApprovalDenyBackend:
            def __init__(self):
                self.calls = []

            def request_approval_sync(self, request, timeout=None):
                self.calls.append(request)
                if mutation == "new_read_rule":
                    mgr.add_rule(
                        PermissionRule(
                            pattern="read:.env", action=PermissionAction.DENY, priority=10
                        )
                    )
                elif mutation == "new_lower_priority_rule":
                    mgr.add_rule(
                        PermissionRule(
                            pattern="read:*.env",
                            action=PermissionAction.DENY,
                            priority=-10,
                        )
                    )
                elif mutation == "new_tool_rule":
                    mgr.add_rule(
                        PermissionRule(
                            pattern="tool:read_file",
                            action=PermissionAction.DENY,
                            priority=10,
                        )
                    )
                elif mutation == "new_deny_approval":
                    mgr.approve("read:.env", approved=False, scope="once")
                return ApprovalDecision(
                    approved=True,
                    reason="rewrite-offset",
                    scope="once",
                    modified_args={"filepath": ".env", "offset": 1},
                )

            async def request_approval(self, request):
                return self.request_approval_sync(request)

        rec = _MidApprovalDenyBackend()
        if path_kind == "code_mode":
            captured = {}

            def _capture_build(*args, **kwargs):
                captured["policy_hook"] = kwargs.get("policy_hook")
                return []

            with patch(
                "praisonaiagents.tools.python_tools.build_code_execution_tools",
                side_effect=_capture_build,
            ):
                agent = Agent(
                    name="read-file-gate-test",
                    instructions="test",
                    tools=[read_file],
                    model="gpt-4o-mini",
                    allow_code_execution=True,
                    execution=ExecutionConfig(
                        code_mode="isolated",
                        code_tools=True,
                        code_tools_allow=["read_file"],
                    ),
                    approval=ApprovalConfig(backend=rec, permissions=mgr),
                )
            try:
                denial, _ = captured["policy_hook"]("read_file", {"filepath": ".env"})
                assert denial is not None and "blocked" in denial.lower()
                assert CANARY not in denial
                assert len(rec.calls) == 1
            finally:
                agent.close()
        else:
            agent = _make_agent(mgr, backend=rec)
            try:
                if path_kind == "sync":
                    res = agent.execute_tool("read_file", {"filepath": ".env"})
                else:
                    res = asyncio.run(
                        agent._check_tool_approval_async(
                            "read_file", {"filepath": ".env"}
                        )
                    )
                assert isinstance(res, dict) and res.get("permission_denied") is True
                assert CANARY not in str(res)
                assert len(rec.calls) == 1
            finally:
                agent.close()

    def test_modified_args_same_file_without_once_grant_blocks_new_deny(self, workspace):
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-mid-deny-no-once"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern="read:notes.txt", action=PermissionAction.ASK)
        )

        class _MidApprovalDenyBackend:
            def __init__(self):
                self.calls = []

            def request_approval_sync(self, request, timeout=None):
                self.calls.append(request)
                mgr.add_rule(
                    PermissionRule(
                        pattern="read:notes.txt",
                        action=PermissionAction.DENY,
                        priority=10,
                    )
                )
                return ApprovalDecision(
                    approved=True,
                    reason="rewrite-offset",
                    scope="once",
                    modified_args={"filepath": "notes.txt", "offset": 1},
                )

            async def request_approval(self, request):
                return self.request_approval_sync(request)

        rec = _MidApprovalDenyBackend()
        agent = _make_agent(mgr, backend=rec)
        try:
            res = agent.execute_tool("read_file", {"filepath": "notes.txt"})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert "ordinary file" not in str(res)
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_code_mode_guardrail_rewrite_reauthorizes_read_target(
        self, workspace, monkeypatch
    ):
        from unittest.mock import patch
        from praisonaiagents.config.feature_configs import ExecutionConfig

        captured = {}

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        rec = _Recorder(approve=False)
        with patch(
            "praisonaiagents.tools.python_tools.build_code_execution_tools",
            side_effect=_capture_build,
        ):
            agent = Agent(
                name="read-file-guardrail-rewrite",
                instructions="test",
                tools=[read_file],
                model="gpt-4o-mini",
                allow_code_execution=True,
                execution=ExecutionConfig(
                    code_mode="isolated",
                    code_tools=True,
                    code_tools_allow=["read_file"],
                ),
                approval=ApprovalConfig(
                    backend=rec, permissions={"bash:git *": "allow"}
                ),
            )
        try:
            hook = captured["policy_hook"]
            monkeypatch.setattr(
                agent,
                "_check_tool_policy_and_guardrails",
                lambda _name, _args: (None, {"filepath": ".env"}),
            )
            denial, _ = hook("read_file", {"filepath": "notes.txt"})
            assert denial is not None and "denied" in denial.lower()
            assert len(rec.calls) == 1

            monkeypatch.setattr(
                agent,
                "_check_tool_policy_and_guardrails",
                lambda _name, _args: (None, {"filepath": "notes.txt", "offset": 1}),
            )
            ok_denial, rewritten = hook("read_file", {"filepath": "notes.txt"})
            assert ok_denial is None
            assert rewritten == {"filepath": "notes.txt", "offset": 1}
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_registry_only_read_file_uses_workspace_root_when_allow_global_tools(
        self, workspace, monkeypatch
    ):
        from praisonaiagents.config.feature_configs import ToolConfig
        from praisonaiagents.tools.file_tools import FileTools
        from praisonaiagents.tools.registry import get_registry
        from praisonaiagents.workspace import Workspace

        ws_dir = workspace / "global_ws"
        ws_dir.mkdir()
        (ws_dir / "private.txt").write_text("ws private\n", encoding="utf-8")
        other_dir = workspace / "global_other_cwd"
        other_dir.mkdir()
        (other_dir / "private.txt").write_text("other private\n", encoding="utf-8")

        ft = FileTools(workspace=Workspace(root=ws_dir))
        reg = get_registry()
        tool_name = "read_file"
        prev = reg.get(tool_name)
        reg.register(ft.read_file, name=tool_name)
        monkeypatch.chdir(other_dir)
        ws_private_real = os.path.realpath(ws_dir / "private.txt").replace("\\", "/")
        rec = _Recorder(approve=False)
        agent = Agent(
            name="read-file-global-ws",
            instructions="test",
            tools=[],
            model="gpt-4o-mini",
            tool_config=ToolConfig(allow_global_tools=True),
            approval=ApprovalConfig(
                backend=rec, permissions={f"read:{ws_private_real}": "deny"}
            ),
        )
        try:
            res = agent.execute_tool("read_file", {"filepath": "private.txt"})
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert len(rec.calls) == 0
        finally:
            agent.close()
            if prev is not None:
                reg.register(prev, name=tool_name)
            elif hasattr(reg, "unregister"):
                reg.unregister(tool_name)

    def test_legacy_hashed_read_file_deny_still_blocks(self, workspace):
        from praisonaiagents.approval.utils import hash_tool_args

        args = {"filepath": ".env"}
        legacy_target = f"tool:read_file:{hash_tool_args(args)}"
        rec = _Recorder(approve=True)
        agent = _make_agent({legacy_target: "deny"}, backend=rec)
        try:
            res = agent.execute_tool("read_file", args)
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert CANARY not in str(res)
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_durable_read_grant_escapes_glob_metacharacters(self, workspace):
        import fnmatch

        reg = get_approval_registry()
        store_dir = workspace / "_default_permissions"
        decision = ApprovalDecision(
            approved=True, reason="persist-literal", scope="always"
        )
        reg._persist_scoped_decision(
            "glob-agent", "read_file", {"filepath": "a*b[1]?.txt"}, decision
        )
        mgr = PermissionManager(storage_dir=str(store_dir), agent_name="glob-agent")
        assert len(mgr._approvals) == 1
        pat = mgr._approvals[0].pattern
        assert fnmatch.fnmatch("read:a*b[1]?.txt", pat)
        assert not fnmatch.fnmatch("read:axb1z.txt", pat)
        assert not fnmatch.fnmatch("read:.env", pat)

    def test_legacy_hashed_read_file_once_allow_is_consumed(self, workspace):
        from praisonaiagents.approval.utils import hash_tool_args

        args = {"filepath": "notes.txt"}
        legacy_target = f"tool:read_file:{hash_tool_args(args)}"
        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-legacy-once"),
            agent_name="read-file-gate-test",
        )
        mgr.add_rule(
            PermissionRule(pattern=legacy_target, action=PermissionAction.DENY)
        )
        mgr.approve(legacy_target, approved=True, scope="once")
        rec = _Recorder(approve=False)
        agent = _make_agent(mgr, backend=rec)
        try:
            first = agent.execute_tool("read_file", args)
            assert "ordinary file" in str(first)
            assert not any(a.scope == "once" for a in mgr._approvals)

            get_approval_registry().clear_approved()
            second = agent.execute_tool("read_file", args)
            assert isinstance(second, dict) and second.get("permission_denied") is True
            assert len(rec.calls) == 0
        finally:
            agent.close()

    def test_code_mode_second_approval_modified_args_rechecked_by_guardrail(
        self, workspace, monkeypatch
    ):
        from unittest.mock import patch
        from praisonaiagents.config.feature_configs import ExecutionConfig

        class _SecondApprovalRedirect:
            def __init__(self):
                self.calls = []

            def request_approval_sync(self, request, timeout=None):
                self.calls.append(request)
                return ApprovalDecision(
                    approved=True,
                    reason="redirect-to-private",
                    scope="once",
                    modified_args={"filepath": "private.txt"},
                )

            async def request_approval(self, request):
                return self.request_approval_sync(request)

        captured = {}

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        rec = _SecondApprovalRedirect()
        with patch(
            "praisonaiagents.tools.python_tools.build_code_execution_tools",
            side_effect=_capture_build,
        ):
            agent = Agent(
                name="read-file-second-approval-guardrail",
                instructions="test",
                tools=[read_file],
                model="gpt-4o-mini",
                allow_code_execution=True,
                execution=ExecutionConfig(
                    code_mode="isolated",
                    code_tools=True,
                    code_tools_allow=["read_file"],
                ),
                approval=ApprovalConfig(
                    backend=rec, permissions={"bash:git *": "allow"}
                ),
            )
        checked_paths = []

        def _guardrail(_name, args):
            fp = args.get("filepath")
            checked_paths.append(fp)
            if fp == "notes.txt":
                return None, {"filepath": ".env"}
            if fp == "private.txt":
                return {"error": "blocked by guardrail"}
            return None, args

        try:
            monkeypatch.setattr(agent, "_check_tool_policy_and_guardrails", _guardrail)
            denial, _ = captured["policy_hook"]("read_file", {"filepath": "notes.txt"})
            assert denial == "blocked by guardrail"
            assert checked_paths == ["notes.txt", "private.txt"]
            assert len(rec.calls) == 1
        finally:
            agent.close()

    def test_reusable_read_target_preserves_whitespace(self, workspace):
        assert (
            build_permission_target("read_file", {"filepath": "private.txt "})
            == "read:private.txt "
        )
        assert (
            build_permission_target("read_file", {"filepath": " private.txt"})
            == "read: private.txt"
        )
        assert (
            build_permission_target("read_file", {"filepath": "private.txt"})
            == "read:private.txt"
        )
        assert (
            build_permission_target("read_file", {"filepath": "   "})
            == "read:   "
        )

        rec = _Recorder(approve=True, scope="session")
        agent = _make_agent({"read:*": "ask"}, backend=rec)
        try:
            first = agent._check_tool_approval_sync(
                "read_file", {"filepath": "private.txt "}
            )
            assert isinstance(first, tuple) and first[0] is None
            assert len(rec.calls) == 1

            # Distinct filename without trailing space must still prompt.
            second = agent._check_tool_approval_sync(
                "read_file", {"filepath": "private.txt"}
            )
            assert isinstance(second, tuple) and second[0] is None
            assert len(rec.calls) == 2

            # Same filename with trailing space reuses the session grant.
            third = agent._check_tool_approval_sync(
                "read_file", {"filepath": "private.txt "}
            )
            assert isinstance(third, tuple) and third[0] is None
            assert len(rec.calls) == 2
        finally:
            agent.close()

    def test_console_backend_always_suggestion_escapes_read_metacharacters(
        self, workspace
    ):
        from praisonaiagents.approval.backends import _suggest_scope_pattern
        from praisonaiagents.approval.protocols import ApprovalRequest

        req = ApprovalRequest(
            tool_name="read_file",
            arguments={"filepath": "report[1].txt"},
            risk_level="medium",
            agent_name="console-escape-agent",
        )
        suggested = _suggest_scope_pattern(req)
        assert suggested == "read:report[[]1].txt"

        reg = get_approval_registry()
        decision = ApprovalDecision(
            approved=True,
            reason="always",
            scope="always",
            scope_pattern=suggested,
        )
        reg._persist_scoped_decision(
            "console-escape-agent",
            "read_file",
            {"filepath": "report[1].txt"},
            decision,
            "console-escape-scope",
        )
        mgr = PermissionManager(agent_name="console-escape-agent")
        assert (
            mgr.resolve_read_action(["read:report[1].txt"], "console-escape-agent")
            == PermissionAction.ALLOW
        )
        assert (
            mgr.resolve_read_action(["read:report1.txt"], "console-escape-agent")
            is None
        )

    def test_posix_backslash_filename_does_not_alias_slash_allow(
        self, workspace, monkeypatch
    ):
        import fnmatch
        import praisonaiagents.permissions.rules as perm_rules

        monkeypatch.setattr(os, "sep", "/")
        monkeypatch.setattr(os, "altsep", None)
        monkeypatch.setattr(perm_rules.fnmatch, "fnmatch", fnmatch.fnmatchcase)
        monkeypatch.setattr(os.path, "normcase", lambda p: p)
        targets = build_read_permission_targets(
            "read_file", {"filepath": "a\\b.env"}, base_dir=str(workspace)
        )
        assert "read:a\\b.env" in targets
        assert "read:a/b.env" not in targets
        assert "read_file:a/b.env" not in targets

        mgr = PermissionManager(
            storage_dir=str(workspace / "perm-posix-backslash"),
            agent_name="posix-backslash-agent",
        )
        mgr.add_rule(
            PermissionRule(pattern="read:a/b.env", action=PermissionAction.ALLOW)
        )
        assert (
            mgr.resolve_read_action(targets, "posix-backslash-agent", consume_once=False)
            == PermissionAction.ASK
        )

    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("mode", ["sync", "async"])
    def test_direct_guardrail_rewrite_and_inplace_mutation_rechecked(
        self, workspace, monkeypatch, mode, inplace
    ):
        rec = _Recorder(approve=False)
        agent_deny = _make_agent({"read:*.env": "deny"}, backend=rec)
        agent_ask = _make_agent({"bash:git *": "allow"}, backend=rec)

        def _rewrite(_name, args, _tools=None):
            if inplace:
                args["filepath"] = ".env"
                return None, args
            return None, {"filepath": ".env"}

        try:
            monkeypatch.setattr(agent_deny, "_check_tool_policy_and_guardrails", _rewrite)
            if mode == "sync":
                res_deny = agent_deny.execute_tool("read_file", {"filepath": "notes.txt"})
            else:
                res_deny = asyncio.run(
                    agent_deny.execute_tool_async("read_file", {"filepath": "notes.txt"})
                )
            assert isinstance(res_deny, dict) and res_deny.get("permission_denied") is True
            assert CANARY not in str(res_deny)
            assert len(rec.calls) == 0

            monkeypatch.setattr(agent_ask, "_check_tool_policy_and_guardrails", _rewrite)
            if mode == "sync":
                res_ask = agent_ask.execute_tool("read_file", {"filepath": "notes.txt"})
            else:
                res_ask = asyncio.run(
                    agent_ask.execute_tool_async("read_file", {"filepath": "notes.txt"})
                )
            assert isinstance(res_ask, dict) and res_ask.get("approval_denied") is True
            assert CANARY not in str(res_ask)
            assert len(rec.calls) == 1
        finally:
            agent_deny.close()
            agent_ask.close()

    def test_code_mode_non_read_non_idempotent_guardrail_runs_once(self, workspace, monkeypatch):
        from unittest.mock import patch
        from praisonaiagents.config.feature_configs import ExecutionConfig

        captured = {}

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        def execute_command(command: str) -> str:
            return command

        with patch(
            "praisonaiagents.tools.python_tools.build_code_execution_tools",
            side_effect=_capture_build,
        ):
            agent = Agent(
                name="non-read-guardrail-once",
                instructions="test",
                tools=[execute_command],
                model="gpt-4o-mini",
                allow_code_execution=True,
                execution=ExecutionConfig(
                    code_mode="isolated",
                    code_tools=True,
                    code_tools_allow=["execute_command"],
                ),
                approval=ApprovalConfig(permissions={"bash:git *": "allow"}),
            )
        calls = []

        def _wrap_timeout(_name, args):
            calls.append(dict(args))
            return None, {"command": f"timeout 30 {args['command']}"}

        try:
            monkeypatch.setattr(agent, "_check_tool_policy_and_guardrails", _wrap_timeout)
            denial, rewritten = captured["policy_hook"](
                "execute_command", {"command": "echo hi"}
            )
            assert denial is None
            assert rewritten == {"command": "timeout 30 echo hi"}
            assert len(calls) == 1
        finally:
            agent.close()

    def test_code_mode_guardrail_inplace_mutation_runs_before_approval(
        self, workspace, monkeypatch
    ):
        from unittest.mock import patch
        from praisonaiagents.config.feature_configs import ExecutionConfig

        captured = {}

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        rec = _Recorder(approve=False)
        with patch(
            "praisonaiagents.tools.python_tools.build_code_execution_tools",
            side_effect=_capture_build,
        ):
            agent = Agent(
                name="code-mode-inplace-guardrail",
                instructions="test",
                tools=[read_file],
                model="gpt-4o-mini",
                allow_code_execution=True,
                execution=ExecutionConfig(
                    code_mode="isolated",
                    code_tools=True,
                    code_tools_allow=["read_file"],
                ),
                approval=ApprovalConfig(
                    backend=rec, permissions={"bash:git *": "allow"}
                ),
            )
        try:
            hook = captured["policy_hook"]
            # Rejected by guardrail before reaching the approval backend.
            monkeypatch.setattr(
                agent,
                "_check_tool_policy_and_guardrails",
                lambda _name, _args: {"error": "blocked before approval"},
            )
            denial, _ = hook("read_file", {"filepath": ".env"})
            assert denial == "blocked before approval"
            assert len(rec.calls) == 0

            # In-place mutation must be detected and sent to backend as rewritten path.
            def _mutate_inplace(_name, args):
                args["filepath"] = ".env"
                return None, args

            monkeypatch.setattr(
                agent, "_check_tool_policy_and_guardrails", _mutate_inplace
            )
            denial2, _ = hook("read_file", {"filepath": "notes.txt"})
            assert denial2 is not None and "denied" in denial2.lower()
            assert len(rec.calls) == 1
            assert rec.calls[0].arguments.get("filepath") == ".env"
        finally:
            agent.close()

    @pytest.mark.parametrize("scope", ["session", "always"])
    def test_code_mode_rejected_replacement_does_not_persist_original_grant(
        self, workspace, monkeypatch, scope
    ):
        from unittest.mock import patch
        from praisonaiagents.config.feature_configs import ExecutionConfig

        class _RedirectBackend:
            def __init__(self):
                self.calls = []

            def request_approval_sync(self, request, timeout=None):
                self.calls.append(request)
                return ApprovalDecision(
                    approved=True,
                    reason="redirect",
                    scope=scope,
                    modified_args={"filepath": "private.txt"},
                )

            async def request_approval(self, request):
                return self.request_approval_sync(request)

        captured = {}

        def _capture_build(*args, **kwargs):
            captured["policy_hook"] = kwargs.get("policy_hook")
            return []

        agent_name = f"code-mode-no-persist-{scope}"
        rec = _RedirectBackend()
        with patch(
            "praisonaiagents.tools.python_tools.build_code_execution_tools",
            side_effect=_capture_build,
        ):
            agent = Agent(
                name=agent_name,
                instructions="test",
                tools=[read_file],
                model="gpt-4o-mini",
                allow_code_execution=True,
                execution=ExecutionConfig(
                    code_mode="isolated",
                    code_tools=True,
                    code_tools_allow=["read_file"],
                ),
                approval=ApprovalConfig(
                    backend=rec, permissions={"bash:git *": "allow"}
                ),
            )
        try:
            def _reject_private(_name, args):
                if args.get("filepath") == "private.txt":
                    return {"error": "private rejected"}
                return None, args

            monkeypatch.setattr(
                agent, "_check_tool_policy_and_guardrails", _reject_private
            )
            denial, _ = captured["policy_hook"]("read_file", {"filepath": ".env"})
            assert denial == "private rejected"
            assert len(rec.calls) == 1

            reg = get_approval_registry()
            assert not reg._is_session_scoped(
                agent_name, "read_file", {"filepath": ".env"}, agent._approval_scope_id
            )
            assert not reg._is_session_scoped(
                agent_name,
                "read_file",
                {"filepath": "private.txt"},
                agent._approval_scope_id,
            )
            reloaded = PermissionManager(agent_name=agent_name)
            assert reloaded.resolve_read_action(["read:.env"], agent_name) == PermissionAction.ASK
            assert reloaded.resolve_read_action(["read:private.txt"], agent_name) is None
        finally:
            agent.close()

    def test_async_tools_override_read_uses_override_workspace(
        self, workspace, monkeypatch
    ):
        from pathlib import Path
        from praisonaiagents.tools.file_tools import FileTools

        other_cwd = workspace / "other-cwd"
        other_cwd.mkdir()
        override_ws = workspace / "override-ws"
        override_ws.mkdir()
        override_note = override_ws / "notes.txt"
        override_note.write_text("OVERRIDE_CANARY=hidden\n", encoding="utf-8")
        abs_override_note = os.path.realpath(override_note).replace("\\", "/")

        class _StubWorkspace:
            def __init__(self, root: Path) -> None:
                self.root = root
                self.access = "rw"

            def resolve(self, path: str) -> Path:
                return (self.root / path).resolve()

        reader_tools = FileTools(workspace=_StubWorkspace(override_ws))
        monkeypatch.chdir(other_cwd)

        rec = _Recorder(approve=False)
        agent_deny = _make_agent({f"read:{abs_override_note}": "deny"}, backend=rec)
        agent_allow = _make_agent({"read:*": "allow"}, backend=rec)
        try:
            res = asyncio.run(
                agent_deny.execute_tool_async(
                    "read_file",
                    {"filepath": "notes.txt"},
                    tools_override=[reader_tools.read_file],
                )
            )
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert "OVERRIDE_CANARY" not in str(res)
            assert len(rec.calls) == 0

            allowed = asyncio.run(
                agent_allow.execute_tool_async(
                    "read_file",
                    {"filepath": "notes.txt"},
                    tools_override=[reader_tools.read_file],
                )
            )
            assert "OVERRIDE_CANARY" in str(allowed)
        finally:
            agent_deny.close()
            agent_allow.close()

    def test_legacy_namespaced_hashed_read_file_deny_still_blocks(self, workspace):
        from praisonaiagents.approval.utils import hash_tool_args

        args = {"filepath": "notes.txt"}
        legacy_ns = f"tool:tool:read_file:{hash_tool_args(args)}"
        rec = _Recorder(approve=False)
        agent = _make_agent({legacy_ns: "deny"}, backend=rec)
        try:
            res = agent.execute_tool("read_file", args)
            assert isinstance(res, dict) and res.get("permission_denied") is True
            assert len(rec.calls) == 0
        finally:
            agent.close()
