import subprocess

import pytest

from praisonaiagents.tools import github_tools


def _fake_git_factory(responses, calls, cwds=None):
    """Build a fake subprocess.run that records calls and serves canned output."""
    cwds = cwds if cwds is not None else []

    def fake_run(cmd, check=False, capture_output=False, text=False, cwd=None):
        calls.append(cmd)
        cwds.append(cwd)
        assert cmd[0] == "git"
        key = tuple(cmd[1:])
        # Match on a prefix of the git args
        for prefix, result in responses.items():
            if key[: len(prefix)] == prefix:
                stdout, rc = result
                if rc != 0 and check:
                    raise subprocess.CalledProcessError(rc, cmd, stderr="boom")
                return subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return fake_run


def _run_tool(func, *args, **kwargs):
    # FunctionTool.__call__ forwards positional/keyword args to the wrapped fn.
    return func(*args, **kwargs)


def _call(monkeypatch, responses):
    calls = []
    monkeypatch.setattr(subprocess, "run", _fake_git_factory(responses, calls))
    return calls


def test_default_branch_auto_creates_agent_branch(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("main\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "fix parser")
    assert "praisonai/" in result
    assert "default branch 'main'" in result
    # push must target the new agent branch, never main, never --force
    push_cmds = [c for c in calls if c[:2] == ["git", "push"]]
    assert push_cmds, "expected a push"
    for c in push_cmds:
        assert "--force" not in c
        assert "main" not in c
        assert any(a.startswith("praisonai/") for a in c)


def test_explicit_main_refused(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("praisonai/work\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "fix", branch="main")
    # target==default triggers auto-branch (rule 2) rather than a hard refusal
    assert "praisonai/" in result
    push_cmds = [c for c in calls if c[:2] == ["git", "push"]]
    for c in push_cmds:
        assert "main" not in c


def test_release_branch_refused(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("praisonai/work\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
        ("config", "user.email"): ("me@example.com\n", 0),
        ("merge-base", "origin/main", "HEAD"): ("abc123\n", 0),
        ("log", "--format=%ae", "abc123..HEAD"): ("other@x.com\nme@example.com\n", 0),
        # No local release/v2 yet: it is created from HEAD, so HEAD's commits are pushed.
        ("show-ref", "--verify", "--quiet", "refs/heads/release/v2"): ("", 1),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "fix", branch="release/v2")
    assert "Error" in result
    assert "authored by someone else" in result
    assert not [c for c in calls if c[:2] == ["git", "push"]]


def test_override_allows_unsafe(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("release/v2\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
        ("show-ref", "--verify", "--quiet", "refs/remotes/origin/release/v2"): ("", 1),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(
        github_tools.github_commit_and_push,
        "fix",
        branch="release/v2",
        allow_unsafe_branch=True,
    )
    assert "Successfully" in result
    push_cmds = [c for c in calls if c[:2] == ["git", "push"]]
    assert push_cmds
    for c in push_cmds:
        assert "--force" not in c


def test_diverged_remote_refused_no_force(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("feature/x\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
        ("config", "user.email"): ("me@example.com\n", 0),
        ("merge-base", "origin/main", "HEAD"): ("abc\n", 0),
        ("log", "--format=%ae", "abc..HEAD"): ("me@example.com\n", 0),
        ("show-ref", "--verify", "--quiet", "refs/remotes/origin/feature/x"): ("", 0),
        ("merge-base", "--is-ancestor", "origin/feature/x", "HEAD"): ("", 1),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "fix", branch="feature/x")
    assert "Error" in result
    assert "diverged" in result
    # no push, and certainly no --force anywhere
    for c in calls:
        assert "--force" not in c
    assert not [c for c in calls if c[:2] == ["git", "push"]]


def test_agent_branch_flow_unchanged(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("praisonai/mywork\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "fix")
    assert "Successfully committed and pushed" in result
    assert "praisonai/mywork" in result
    push_cmds = [c for c in calls if c[:2] == ["git", "push"]]
    assert push_cmds
    for c in push_cmds:
        assert "praisonai/mywork" in c
        assert "--force" not in c


def test_no_changes_returns_early(monkeypatch):
    responses = {("status", "--porcelain"): ("", 0)}
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "noop")
    assert result == "No changes to commit."
    assert not [c for c in calls if c[:2] == ["git", "push"]]


def test_existing_local_target_not_reset(monkeypatch):
    # Agent is on one branch but targets an existing local branch; the tool
    # must switch with a plain checkout (never ``-B``) so the target's
    # local-only commits are preserved.
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("praisonai/current\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
        ("show-ref", "--verify", "--quiet", "refs/heads/praisonai/other"): ("", 0),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(
        github_tools.github_commit_and_push, "fix", branch="praisonai/other"
    )
    assert "Successfully" in result
    checkouts = [c for c in calls if c[:2] == ["git", "checkout"]]
    assert checkouts, "expected a checkout to the target branch"
    for c in checkouts:
        assert "-B" not in c, "existing branch must not be force-reset with -B"


def test_diverged_agent_branch_refused_no_force(monkeypatch):
    # Divergence (force-push) is never overridable and applies even to
    # agent-prefixed branches.
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("praisonai/work\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
        ("show-ref", "--verify", "--quiet", "refs/remotes/origin/praisonai/work"): ("", 0),
        ("merge-base", "--is-ancestor", "origin/praisonai/work", "HEAD"): ("", 1),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "fix")
    assert "Error" in result
    assert "diverged" in result
    for c in calls:
        assert "--force" not in c
    assert not [c for c in calls if c[:2] == ["git", "push"]]


def test_refusal_leaves_changes_uncommitted(monkeypatch):
    # A refused push must not commit first — the working changes must survive
    # so a retry can succeed.
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("release/v2\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
        ("config", "user.email"): ("me@example.com\n", 0),
        ("merge-base", "origin/main", "HEAD"): ("abc\n", 0),
        ("log", "--format=%ae", "abc..HEAD"): ("other@x.com\n", 0),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "fix", branch="release/v2")
    assert "Error" in result
    assert not [c for c in calls if c[:2] == ["git", "commit"]]
    assert not [c for c in calls if c[:2] == ["git", "push"]]


def test_slugify_and_auto_branch():
    assert github_tools._slugify("Fix: parser!! bug") == "fix-parser-bug"
    name = github_tools._auto_branch_name("Fix parser")
    assert name.startswith("praisonai/fix-parser-")
    assert github_tools._branch_push_safety("praisonai/anything") is None


def test_create_branch_validates_full_ref(monkeypatch):
    # Validation must check the literal ``refs/heads/<name>`` ref so Git cannot
    # expand checkout shorthand (e.g. ``@{-1}``) before ``checkout -B`` runs.
    responses = {
        ("rev-parse", "--is-inside-work-tree"): ("true\n", 0),
    }
    calls = _call(monkeypatch, responses)
    _run_tool(github_tools.github_create_branch, "praisonai/fix")
    ref_checks = [c for c in calls if c[:2] == ["git", "check-ref-format"]]
    assert ref_checks, "expected a check-ref-format validation"
    for c in ref_checks:
        assert "--branch" not in c, "must not use --branch (expands shorthand)"
        assert "refs/heads/praisonai/fix" in c


def test_create_branch_rejects_checkout_shorthand(monkeypatch):
    # ``@{-1}`` is a valid checkout shorthand but an invalid full ref, so it must
    # be rejected before any checkout runs (no destructive branch reset).
    responses = {
        ("rev-parse", "--is-inside-work-tree"): ("true\n", 0),
        ("check-ref-format", "refs/heads/@{-1}"): ("", 1),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_create_branch, "@{-1}")
    assert "invalid branch name" in result
    assert not [c for c in calls if c[:2] == ["git", "checkout"]]


def test_create_branch_accepts_slash_names(monkeypatch):
    # Ordinary slash-containing branch names must still be created.
    responses = {
        ("rev-parse", "--is-inside-work-tree"): ("true\n", 0),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_create_branch, "feature/new-thing")
    assert "Successfully" in result
    checkouts = [c for c in calls if c[:2] == ["git", "checkout"]]
    assert checkouts, "expected a checkout for a valid branch name"
    assert ["git", "checkout", "-B", "feature/new-thing"] in checkouts


def test_repo_path_used_as_cwd_for_every_git_call(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("praisonai/work\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
    }
    calls, cwds = [], []
    monkeypatch.setattr(subprocess, "run", _fake_git_factory(responses, calls, cwds))
    result = _run_tool(github_tools.github_commit_and_push, "fix", repo_path="/repo")
    assert "Successfully" in result
    assert calls and all(c == "/repo" for c in cwds)


def test_never_stages_untracked_with_add_dot(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("praisonai/work\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
    }
    calls = _call(monkeypatch, responses)
    _run_tool(github_tools.github_commit_and_push, "fix", paths=["new.py"])
    adds = [c for c in calls if c[:2] == ["git", "add"]]
    # scoped to cwd so a subdirectory call cannot stage sibling edits
    assert ["git", "add", "-u", "--", "."] in adds
    assert ["git", "add", "-u"] not in adds
    assert ["git", "add", "--", "new.py"] in adds
    assert ["git", "add", "."] not in adds
    # untracked files are not considered when checking for changes
    status = [c for c in calls if c[:2] == ["git", "status"]]
    assert all("--untracked-files=no" in c for c in status)


def test_refusal_leaves_index_untouched(monkeypatch):
    responses = {
        ("status", "--porcelain"): ("M file\n", 0),
        ("rev-parse", "--abbrev-ref", "HEAD"): ("release/v2\n", 0),
        ("symbolic-ref", "refs/remotes/origin/HEAD"): ("refs/remotes/origin/main\n", 0),
        ("config", "user.email"): ("me@example.com\n", 0),
        ("merge-base", "origin/main", "HEAD"): ("abc\n", 0),
        ("log", "--format=%ae", "abc..HEAD"): ("other@x.com\n", 0),
    }
    calls = _call(monkeypatch, responses)
    result = _run_tool(github_tools.github_commit_and_push, "fix", branch="release/v2")
    assert "Error" in result
    assert not [c for c in calls if c[:2] == ["git", "add"]]


def _git_repo_with_two_pushed_branches(tmp_path, monkeypatch):
    """Clone of a bare remote with ``feature-a`` checked out and ``feature-b``
    pushed and in sync with its remote. Neither branch contains the other."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)

    def git(*args, cwd):
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout

    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    git("init", "-q", "--bare", str(remote), cwd=tmp_path)
    git("init", "-q", str(work), cwd=tmp_path)
    git("config", "user.email", "me@example.com", cwd=work)
    git("config", "user.name", "me", cwd=work)
    git("config", "commit.gpgsign", "false", cwd=work)
    git("remote", "add", "origin", str(remote), cwd=work)
    (work / "a.txt").write_text("a\n")
    git("add", "a.txt", cwd=work)
    git("commit", "-qm", "init", cwd=work)
    git("push", "-q", "origin", "HEAD:refs/heads/main", cwd=work)
    git("fetch", "-q", "origin", cwd=work)
    git("symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main", cwd=work)
    base = git("rev-parse", "HEAD", cwd=work).strip()
    for name in ("feature-a", "feature-b"):
        git("checkout", "-qb", name, base, cwd=work)
        (work / f"{name}.txt").write_text(name + "\n")
        git("add", f"{name}.txt", cwd=work)
        git("commit", "-qm", f"{name} work", cwd=work)
        git("push", "-q", "-u", "origin", name, cwd=work)
    git("checkout", "-q", "feature-a", cwd=work)
    return work, git


def test_push_to_other_existing_branch_checks_that_branch(tmp_path, monkeypatch):
    # Current branch is feature-a; feature-b is in sync with origin. The
    # divergence check must compare origin/feature-b with feature-b, not
    # with feature-a, so the push is not refused.
    work, git = _git_repo_with_two_pushed_branches(tmp_path, monkeypatch)
    (work / "a.txt").write_text("a\nmore\n")

    result = github_tools.github_commit_and_push(
        "update a", branch="feature-b", repo_path=str(work)
    )

    assert result == "Successfully committed and pushed changes to branch 'feature-b'"
    assert git("log", "-1", "--format=%s", "origin/feature-b", cwd=work).strip() == "update a"


def test_foreign_commits_on_other_target_branch_refused(tmp_path, monkeypatch):
    # The foreign-author check must inspect the branch being pushed
    # (feature-b), not the branch that happens to be checked out.
    work, git = _git_repo_with_two_pushed_branches(tmp_path, monkeypatch)
    git("checkout", "-q", "feature-b", cwd=work)
    (work / "other.txt").write_text("x\n")
    git("add", "other.txt", cwd=work)
    git(
        "-c", "user.email=other@example.com", "-c", "user.name=other",
        "commit", "-qm", "someone else", cwd=work,
    )
    git("checkout", "-q", "feature-a", cwd=work)
    (work / "a.txt").write_text("a\nmore\n")

    result = github_tools.github_commit_and_push(
        "update a", branch="feature-b", repo_path=str(work)
    )

    assert result.startswith("Error: refusing to push to 'feature-b'")
    assert "other@example.com" in result
    assert git("rev-parse", "--abbrev-ref", "HEAD", cwd=work).strip() == "feature-a"
