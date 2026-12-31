"""Unit tests for steward comment author association checks and workflow guards."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from praisonai_code.ship import onboard
from praisonai_code.ship.steward import read_pr_state


def _make_runner(*, comments=(), thread_nodes=()):
    calls = []
    view = {
        "number": 11,
        "url": "https://github.com/org/repo/pull/11",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "headRefName": "feat/topic",
        "baseRefName": "main",
        "statusCheckRollup": [],
        "labels": [],
        "comments": list(comments),
    }
    gql = {
        "data": {
            "viewer": {"login": "steward-bot"},
            "repository": {
                "pullRequest": {
                    "reviewThreads": {"nodes": list(thread_nodes)},
                }
            },
        }
    }

    def runner(cmd, **kw):
        calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "view"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(view), stderr="")
        if cmd[:3] == ["gh", "api", "graphql"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(gql), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return runner, calls


def _thread_node(tid: str, login: str, body: str, association=None):
    comment = {"author": {"login": login}, "body": body}
    if association is not None:
        comment["authorAssociation"] = association
    return {
        "id": tid,
        "isResolved": False,
        "isOutdated": False,
        "path": "app.py",
        "line": 10,
        "comments": {"nodes": [comment]},
    }


@pytest.mark.parametrize("association", ["NONE", "FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER", "CONTRIBUTOR", "", None])
def test_pr_comments_skip_unassociated_authors_by_default(association):
    comment = {"id": "c_ext", "author": {"login": "external"}, "body": "@praisonai update readme"}
    stop_comment = {"id": "c_stop", "author": {"login": "external"}, "body": "@praisonai stop"}
    if association is not None:
        comment["authorAssociation"] = association
        stop_comment["authorAssociation"] = association

    runner, _ = _make_runner(comments=[comment, stop_comment])
    state = read_pr_state("11", run=runner)
    assert state.directives == []
    assert state.stopped is False


@pytest.mark.parametrize("association", ["OWNER", "MEMBER", "COLLABORATOR"])
def test_pr_comments_accept_trusted_associations_by_default(association):
    comments = [
        {
            "id": "c_ok",
            "author": {"login": "maintainer"},
            "authorAssociation": association,
            "body": "@praisonai refine docstring",
        }
    ]
    runner, _ = _make_runner(comments=comments)
    state = read_pr_state("11", run=runner)
    assert state.directives == [("c_ok", "refine docstring")]


@pytest.mark.parametrize("association", ["NONE", "FIRST_TIME_CONTRIBUTOR", "CONTRIBUTOR", None])
def test_review_threads_skip_unassociated_authors_by_default(association):
    nodes = [
        _thread_node("T_ext", "external", "please rename this", association=association),
        _thread_node("T_col", "maintainer", "please add a test", association="COLLABORATOR"),
    ]
    runner, calls = _make_runner(thread_nodes=nodes)
    state = read_pr_state("11", run=runner)
    assert [t.id for t in state.threads] == ["T_col"]
    gql_cmd = next(" ".join(c) for c in calls if c[:3] == ["gh", "api", "graphql"])
    assert "authorAssociation" in gql_cmd


def test_explicit_allowed_authors_overrides_default_association_check():
    comments = [
        {
            "id": "c_guest",
            "author": {"login": "guest"},
            "authorAssociation": "NONE",
            "body": "@praisonai add typing",
        },
        {
            "id": "c_owner",
            "author": {"login": "repo-owner"},
            "authorAssociation": "OWNER",
            "body": "@praisonai format code",
        },
    ]
    nodes = [
        _thread_node("T_guest", "guest", "check edge case", association="NONE"),
        _thread_node("T_owner", "repo-owner", "check logs", association="OWNER"),
    ]
    runner, _ = _make_runner(comments=comments, thread_nodes=nodes)
    state = read_pr_state("11", run=runner, allowed_authors=["guest"])
    assert state.directives == [("c_guest", "add typing")]
    assert [t.id for t in state.threads] == ["T_guest"]


def test_generated_workflow_includes_author_association_guard(tmp_path: Path):
    def fake_git(cmd, **kw):
        if cmd[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{tmp_path}\n", stderr="")
        if cmd[:3] == ["git", "rev-parse", "--abbrev-ref"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="main\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    onboard.init_repo(
        tmp_path,
        github=True,
        run=fake_git,
        env={"OPENAI_API_KEY": "sk-test"},
        which=lambda name: f"/usr/bin/{name}" if name == "gh" else None,
        find_spec=lambda _: None,
    )
    wf_raw = (tmp_path / ".github" / "workflows" / "openship.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_raw)
    steward_if = wf["jobs"]["steward"]["if"]
    review_if = wf["jobs"]["review"]["if"]

    for expr in (steward_if, review_if):
        assert "github.event.comment.author_association" in expr
        for role in ("'OWNER'", "'MEMBER'", "'COLLABORATOR'"):
            assert role in expr

    # Both comment-based branches of steward job check author_association
    assert steward_if.count("github.event.comment.author_association == 'OWNER'") >= 2
