"""A branch, checkpoint or snapshot name reaches git as that name and nothing else."""
import subprocess

import pytest

from praisonaiagents.checkpoints import CheckpointService
from praisonaiagents.skills import remote
from praisonaiagents.snapshot import FileSnapshot
from praisonaiagents.tools.github_tools import github_commit_and_push


def _git(*args, cwd):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture(autouse=True)
def _local_git(tmp_path, monkeypatch):
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL",
                 "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "EMAIL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("PRAISONAI_GIT_ALLOW_UNSAFE_BRANCH", raising=False)


def _clone(root, default="main"):
    """A bare remote with one commit on ``default``, and a clone of it."""
    origin, seed, mine = root / "origin.git", root / "seed", root / "mine"
    _git("init", "-q", "--bare", str(origin), cwd=root)
    _git("symbolic-ref", "HEAD", f"refs/heads/{default}", cwd=origin)
    (root / "gitconfig").write_text("[user]\n\tname = me\n\temail = me@example.com\n")
    _git("clone", "-q", str(origin), str(seed), cwd=root)
    _git("checkout", "-q", "-B", default, cwd=seed)
    (seed / "f.txt").write_text("1\n")
    _git("add", "f.txt", cwd=seed)
    _git("commit", "-q", "-m", "first", cwd=seed)
    _git("push", "-q", "-u", "origin", default, cwd=seed)
    _git("clone", "-q", str(origin), str(mine), cwd=root)
    return origin, mine


def _subjects(repo, ref):
    return _git("log", "--format=%s", ref, "--", cwd=repo).splitlines()


@pytest.mark.parametrize("branch, name", [("+docs", "+docs"), ("refs/heads/docs", "docs")])
def test_a_new_branch_gets_the_given_name(tmp_path, branch, name):
    origin, mine = _clone(tmp_path)
    (mine / "f.txt").write_text("2\n")

    result = github_commit_and_push("second", branch=branch, repo_path=str(mine))

    assert result.endswith(f"to branch '{name}'")
    assert _subjects(origin, f"refs/heads/{name}") == ["second", "first"]


@pytest.mark.parametrize("branch", [None, "feature"])
@pytest.mark.parametrize("setup", [("tag", "feature"), ("config", "push.default", "upstream")])
def test_push_goes_to_the_branch_of_the_same_name(tmp_path, setup, branch):
    origin, mine = _clone(tmp_path)
    _git("checkout", "-q", "-b", "feature", "--track", "origin/main", cwd=mine)
    _git(*setup, cwd=mine)
    if branch:
        _git("checkout", "-q", "main", cwd=mine)
    (mine / "f.txt").write_text("2\n")

    result = github_commit_and_push("second", branch=branch, repo_path=str(mine))

    assert result.endswith("to branch 'feature'")
    assert _subjects(origin, "refs/heads/feature") == ["second", "first"]
    assert _subjects(origin, "refs/heads/main") == ["first"]
    assert _git("rev-parse", "--symbolic-full-name", "feature@{u}", cwd=mine) == (
        "refs/remotes/origin/feature"
    )


@pytest.mark.parametrize("default, setup", [
    ("release/1.0", ("status",)),
    ("main", ("tag", "main")),
    ("main", ("symbolic-ref", "refs/remotes/origin/HEAD", "refs/heads/main")),
])
def test_default_branch_gets_an_agent_branch(tmp_path, default, setup):
    origin, mine = _clone(tmp_path, default=default)
    _git(*setup, cwd=mine)
    (mine / "f.txt").write_text("2\n")

    result = github_commit_and_push("second", repo_path=str(mine))

    assert f"default branch '{default}'" in result
    assert _subjects(origin, f"refs/heads/{default}") == ["first"]
    assert "refs/heads/praisonai/" in _git("for-each-ref", cwd=origin)


def test_author_check_uses_the_remote_branch(tmp_path):
    origin, mine = _clone(tmp_path)
    _git("checkout", "-q", "-b", "feature", cwd=mine)
    (mine / "f.txt").write_text("2\n")
    _git("-c", "user.email=other@example.com", "commit", "-q", "-am", "other", cwd=mine)
    _git("branch", "origin/main", cwd=mine)  # a local branch, not the remote one
    (mine / "f.txt").write_text("3\n")

    result = github_commit_and_push("third", repo_path=str(mine))

    assert "authored by someone else" in result
    assert _git("for-each-ref", "--format=%(refname)", cwd=origin) == "refs/heads/main"


@pytest.mark.asyncio
async def test_checkpoint_diff_takes_only_checkpoints(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    service = CheckpointService(workspace_dir=str(work), storage_dir=str(tmp_path / "store"))
    assert await service.initialize()
    ids = []
    for text in ("1\n", "2\n"):
        (work / "a.txt").write_text(text)
        ids.append((await service.save(text.strip())).checkpoint.id)

    option = "--src-prefix=a/"
    (work / "a.txt").write_text("3\n")
    for args in ((option,), (option, ids[0]), (ids[0], option), ("HEAD~1^{tree}",)):
        diff = await service.diff(*args)
        assert (diff.files, diff.from_checkpoint) == ([], "")
    (work / "a.txt").write_text("2\n")

    for args in ((ids[0], ids[1]), (ids[0][:8], ids[1][:8]), ("HEAD~1",), ()):
        diff = await service.diff(*args)
        assert [f.path for f in diff.files] == ["a.txt"]
        assert diff.from_checkpoint == ids[0][:8]
    assert [c.id for c in await service.list_checkpoints(limit=1)] == ids[1:]
    assert await service.list_checkpoints(limit="-stat") == []


def test_snapshot_diff_and_restore_take_only_snapshots(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    snapshot = FileSnapshot(str(work), snapshot_dir=str(tmp_path / "store"))
    ids = []
    for text in ("1\n", "2\n"):
        (work / "HEAD").write_text(text)  # a file name that is also a git name
        ids.append(snapshot.track(text.strip()).commit_hash)

    option = "--src-prefix=a/"
    for args in ((option, ids[0]), (ids[0], option), ("HEAD~1^{tree}",)):
        assert snapshot.diff(*args) == []
    assert not snapshot.restore("-f", files=["HEAD"])
    with pytest.raises(ValueError):
        snapshot.list_snapshots(limit="-stat")

    assert [d.path for d in snapshot.diff(ids[0])] == ["HEAD"]
    assert snapshot.restore(ids[0][:8])
    assert (work / "HEAD").read_text() == "1\n"


def test_skill_source_address_follows_the_end_of_options(tmp_path, monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 1, "", "offline")

    monkeypatch.setattr(remote.subprocess, "run", run)
    remote.GitRemoteSkillSource("--no-checkout", ref="v1").fetch(tmp_path / "cache")
    assert commands[0][-3:-1] == ["--", "--no-checkout"]


def test_the_commits_of_the_named_branch_are_checked_not_those_of_head(tmp_path):
    from praisonaiagents.tools.github_tools import github_commit_and_push

    origin, mine = _clone(tmp_path)
    _git("checkout", "-q", "-b", "feature", cwd=mine)
    (mine / "g.txt").write_text("theirs\n")
    _git("add", "g.txt", cwd=mine)
    _git("commit", "-q", "-m", "theirs", "--author", "other <other@example.com>", cwd=mine)
    _git("checkout", "-q", "main", cwd=mine)
    (mine / "f.txt").write_text("2\n")
    result = github_commit_and_push("mine", branch="feature", repo_path=str(mine))
    assert "authored by someone else" in result
    assert "feature" not in _git("branch", "--list", cwd=origin)
