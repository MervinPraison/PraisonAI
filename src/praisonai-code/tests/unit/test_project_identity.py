"""Tests for git-aware, path-independent project identity (Issue #2917).

The CLI scopes session history by a project id. Previously that id was a hash
of the absolute git-root path, so moving/cloning a repo or using ``git
worktree`` orphaned session history. ``resolve_project_identity`` now derives a
repository-following identity (git remote → root commit → cached id → path).
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from praisonai_code.cli.utils import project as project_mod
from praisonai_code.cli.utils.project import (
    get_git_root_commit,
    get_legacy_project_id,
    get_project_id,
    normalize_git_remote,
    resolve_project_identity,
)


def _git_out(cwd, *args):
    """Like ``_git`` but returns stdout (``_git`` discards it)."""
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
        env={**os.environ,
             "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e.com",
             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e.com"},
    ).stdout


def _git(cwd, *args):
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@e.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@e.com",
        },
    )


def _has_git() -> bool:
    try:
        subprocess.run(["git", "--version"], check=True, capture_output=True)
        return True
    except Exception:
        return False


requires_git = pytest.mark.skipif(not _has_git(), reason="git not available")


def test_normalize_git_remote_equivalent_forms_collapse():
    https = normalize_git_remote("https://github.com/owner/repo.git")
    ssh = normalize_git_remote("git@github.com:owner/repo.git")
    no_git = normalize_git_remote("https://github.com/owner/repo")
    creds = normalize_git_remote("https://user:token@github.com/owner/repo.git")
    assert https == "github.com/owner/repo"
    assert https == ssh == no_git == creds


def test_normalize_git_remote_case_insensitive_host():
    assert normalize_git_remote("https://GitHub.com/Owner/Repo.git") == "github.com/Owner/Repo"


def test_normalize_git_remote_invalid_returns_none():
    assert normalize_git_remote("") is None
    assert normalize_git_remote("not-a-url") is None


def test_normalize_git_remote_hostless_file_url():
    # Host-less remotes must still yield a stable identity from their path
    # instead of falling through to root-commit/cached-id/path (Greptile P2).
    assert normalize_git_remote("file:///srv/repos/project.git") == "srv/repos/project"
    assert normalize_git_remote("file:///srv/repos/project.git") == normalize_git_remote(
        "file:///srv/repos/project"
    )


def test_non_git_dir_uses_path_source(tmp_path):
    pid, source = resolve_project_identity(str(tmp_path))
    assert source == "path"
    assert pid == get_legacy_project_id(str(tmp_path))
    assert len(pid) == 8


@requires_git
def test_same_remote_two_paths_share_identity(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        _git(d, "init")
        _git(d, "remote", "add", "origin", "https://github.com/owner/repo.git")

    id_a, src_a = resolve_project_identity(str(a))
    id_b, src_b = resolve_project_identity(str(b))
    assert src_a == src_b == "git-remote"
    assert id_a == id_b


@requires_git
def test_relocated_repo_keeps_identity(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init")
    _git(src, "remote", "add", "origin", "git@github.com:owner/repo.git")
    before, _ = resolve_project_identity(str(src))

    moved = tmp_path / "moved"
    src.rename(moved)
    after, _ = resolve_project_identity(str(moved))
    assert before == after


@requires_git
def test_root_commit_identity_when_no_remote(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "f.txt").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    pid, source = resolve_project_identity(str(repo))
    assert source == "root-commit"
    assert len(pid) == 8


@requires_git
def test_worktrees_share_identity(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "f.txt").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", str(wt))

    id_repo, _ = resolve_project_identity(str(repo))
    id_wt, _ = resolve_project_identity(str(wt))
    assert id_repo == id_wt


@requires_git
def test_cached_id_when_no_remote_or_commit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")

    pid, source = resolve_project_identity(str(repo))
    assert source == "cached-id"
    assert (repo / ".git" / "praisonai-project").exists()
    # Stable across calls.
    pid2, _ = resolve_project_identity(str(repo))
    assert pid == pid2


@requires_git
def test_root_commit_stable_across_orphan_branches(tmp_path):
    # Switching between unmerged orphan branches must not change identity
    # (Greptile P2): root commit is enumerated across all refs, deterministically.
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "f.txt").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    id_main, src_main = resolve_project_identity(str(repo))
    assert src_main == "root-commit"

    _git(repo, "checkout", "--orphan", "other")
    (repo / "g.txt").write_text("y")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "orphan")
    id_other, src_other = resolve_project_identity(str(repo))
    assert src_other == "root-commit"
    assert id_main == id_other


@requires_git
def test_cached_id_loser_reads_persisted_winner(tmp_path, monkeypatch):
    # Simulate a concurrent first-run losing the exclusive create: it must
    # return the persisted winner, not its own unpersisted id (Greptile P1).
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")

    winner, _ = resolve_project_identity(str(repo))
    cached_file = repo / ".git" / "praisonai-project"
    persisted = cached_file.read_text().strip()

    from praisonai_code.cli.utils.project import get_or_create_cached_id

    # Now a fresh call must reuse the persisted id, never mint a new one.
    again = get_or_create_cached_id(str(repo))
    assert again == persisted
    later, _ = resolve_project_identity(str(repo))
    assert later == winner


def test_get_project_id_returns_only_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(
        project_mod, "resolve_project_identity", lambda path=None: ("abcd1234", "path")
    )
    assert get_project_id(str(tmp_path)) == "abcd1234"


@requires_git
def test_root_commit_choice_is_pinned_not_recomputed(tmp_path):
    """Identity must survive the repo *gaining* a root commit.

    The selection used to be ``min()`` over every root SHA. That is stable for
    a fixed set of roots but not as the set grows: creating an orphan branch
    adds a root, and about half the time the new SHA sorts below the original
    (measured 10/20 on fresh repos), silently reassigning the project id and
    orphaning the very session history the selection exists to protect. This
    test failed roughly one run in two.

    Preferring the oldest root fixes the common case but not two roots created
    in the same second -- routine in scripted setup -- so the resolved SHA is
    pinned in the git common dir on first use.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "f.txt").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    original_root = _git_out(repo, "rev-list", "--max-parents=0", "--all").strip()
    first = get_git_root_commit(str(repo))
    assert first == original_root

    # Ten orphan branches: with the old min(), at least one new root sorting
    # below the original is near-certain.
    for i in range(10):
        _git(repo, "checkout", "--orphan", f"orphan{i}")
        (repo / f"g{i}.txt").write_text(str(i))
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", f"orphan{i}")
        assert get_git_root_commit(str(repo)) == original_root, (
            f"identity changed after adding orphan branch {i}"
        )


@requires_git
def test_the_pin_is_shared_by_every_worktree(tmp_path):
    """A linked worktree must resolve the same identity as its main checkout.

    The pin lives in ``--git-common-dir`` for this reason; a per-worktree
    ``.git`` file would give each worktree its own project id.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "f.txt").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    main_id, _ = resolve_project_identity(str(repo))

    linked = tmp_path / "linked"
    _git(repo, "worktree", "add", "-b", "wt", str(linked))
    linked_id, _ = resolve_project_identity(str(linked))

    assert linked_id == main_id


@requires_git
def test_a_pin_naming_a_vanished_commit_is_not_trusted(tmp_path):
    """A rewritten history must re-choose rather than return a dead SHA."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "f.txt").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    real_root = get_git_root_commit(str(repo))

    pin = Path(_git_out(repo, "rev-parse", "--git-common-dir").strip())
    if not pin.is_absolute():
        pin = (repo / pin).resolve()
    (pin / "praisonai-root-commit").write_text("0" * 40)

    assert get_git_root_commit(str(repo)) == real_root


@requires_git
def test_a_vanished_pin_is_repaired_not_merely_ignored(tmp_path):
    """A stale pin must be *rewritten*, not just distrusted.

    If a dead pin were only ignored, every later resolve would recompute the
    root -- reintroducing the same-second tie-break flip the pin exists to
    prevent. So the first resolve must heal the pin to the freshly chosen root,
    restoring persistent stability rather than leaving recomputation forever.
    Once re-chosen, adding a later root must not change the pinned identity.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "f.txt").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    real_root = get_git_root_commit(str(repo))

    pin_file = project_mod._git_meta_path(str(repo), "praisonai-root-commit")
    assert pin_file is not None
    pin_file.write_text("0" * 40)

    # First resolve after the pin went stale re-chooses...
    assert get_git_root_commit(str(repo)) == real_root
    # ...and repairs the pin on disk so it is trusted from now on.
    assert pin_file.read_text(encoding="utf-8").strip() == real_root

    # Adding a later root must not change the (now-valid) pinned identity.
    _git(repo, "checkout", "--orphan", "later")
    (repo / "g.txt").write_text("y")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "later")
    assert get_git_root_commit(str(repo)) == real_root


def _count_root_lookups(monkeypatch):
    lookups = []
    real = project_mod.get_git_root

    def counting(path=None):
        lookups.append(path)
        return real(path)

    monkeypatch.setattr(project_mod, "get_git_root", counting)
    return lookups


def test_resolve_looks_up_the_git_root_once_outside_a_repo(tmp_path, monkeypatch):
    """Every identity strategy shares one ``git rev-parse --show-toplevel``.

    Each strategy used to run its own, so one resolve outside a repository
    spawned the same failing lookup five times.
    """
    expected = get_legacy_project_id(str(tmp_path))
    lookups = _count_root_lookups(monkeypatch)

    assert resolve_project_identity(str(tmp_path)) == (expected, "path")
    assert lookups == [str(tmp_path)]


@requires_git
def test_resolve_looks_up_the_git_root_once_inside_a_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    lookups = _count_root_lookups(monkeypatch)

    # No remote and no commits: falls all the way through to the cached id.
    cached_id, source = resolve_project_identity(str(repo))
    assert source == "cached-id"
    assert lookups == [str(repo)]

    (repo / "f.txt").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    del lookups[:]
    root_id, source = resolve_project_identity(str(repo))
    assert source == "root-commit"
    assert root_id != cached_id
    assert lookups == [str(repo)]


def test_project_session_store_resolves_the_identity_once(tmp_path, monkeypatch):
    from praisonai_code.cli.state.project_sessions import ProjectSessionStore
    from praisonai_code.cli.utils.project import get_project_sessions_dir

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    work = tmp_path / "work"
    work.mkdir()
    resolved = []
    real = project_mod.resolve_project_identity

    def counting(path=None):
        resolved.append(path)
        return real(path)

    monkeypatch.setattr(project_mod, "resolve_project_identity", counting)
    store = ProjectSessionStore(str(work))

    assert resolved == [str(work)]
    assert store.project_id == get_legacy_project_id(str(work))
    assert Path(store.session_dir) == get_project_sessions_dir(str(work))


@requires_git
def test_messages_kept_after_a_failed_write_follow_a_new_project_id(tmp_path, monkeypatch):
    from praisonai_code.cli.state.project_sessions import ProjectSessionStore

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    work = tmp_path / "work"
    work.mkdir()
    store = ProjectSessionStore(str(work))
    assert store.add_message("s", "user", "stored")
    with monkeypatch.context() as patch:
        patch.setattr(store, "_atomic_write_json", lambda *args, **kwargs: False)
        assert store.add_message("s", "user", "kept") is False

    _git(work, "init")
    _git(work, "commit", "--allow-empty", "-m", "init")
    renamed = ProjectSessionStore(str(work))
    assert renamed.project_id != store.project_id
    assert [m["content"] for m in renamed.get_chat_history("s")] == ["stored", "kept"]


def test_every_session_file_is_copied_to_a_new_project_id(tmp_path, monkeypatch):
    from praisonai_code.cli.state.project_sessions import _migrate_legacy_sessions
    from praisonaiagents.session.store import DefaultSessionStore

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    # More messages than the default window of 100, and one kept after a failed write.
    texts = [str(i) for i in range(120)]
    long = {"session_id": "long", "messages": [
        {"role": "user", "content": text, "timestamp": float(i)} for i, text in enumerate(texts)]}
    (old / "long.json").write_text(json.dumps(long))
    store = DefaultSessionStore(session_dir=str(old), retention="keep_all")
    with monkeypatch.context() as patch:
        patch.setattr(store, "_atomic_write_json", lambda *args, **kwargs: False)
        assert store.add_message("long", "user", "kept") is False
    for i in range(5):
        (old / f"plain{i}.json").write_text(json.dumps({"session_id": f"plain{i}", "messages": []}))
        # The short file name of older releases; reading the session renames the file.
        (old / f"a_{i}.json").write_text(json.dumps({"session_id": f"a:{i}", "messages": []}))
        (old / f"list{i}.json").write_text(json.dumps({"session_id": ["x"], "messages": []}))
        (old / f"deep{i}.json").write_text("[" * 200000)

    _migrate_legacy_sessions(new, old)
    copied = {path.name for path in new.iterdir()}
    assert {f"{name}{i}.json" for name in ("plain", "list", "deep") for i in range(5)} <= copied
    after = DefaultSessionStore(session_dir=str(new), retention="keep_all")
    assert all(after.session_exists(f"a:{i}") for i in range(5))
    session = json.loads((new / "long.json").read_text())
    assert [m["content"] for m in session["messages"]] == [*texts, "kept"]
