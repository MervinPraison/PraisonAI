"""The rules of .praisonignore and .gitignore match the paths that git matches."""

import os
import shutil
import subprocess

import pytest

from praisonaiagents.knowledge import Knowledge
from praisonaiagents.knowledge.indexing import IgnoreMatcher

CASES = [
    # rule, path of a file, ignored
    ("src/build", "src/build/x.txt", True),
    ("src/build", "a/src/build/x.txt", False),
    ("src/build/", "a/src/build/x.txt", False),
    ("src/build/", "src/build/x.txt", True),
    ("/build", "build/x.txt", True),
    ("/build", "src/build/x.txt", False),
    ("build/", "src/build/x.txt", True),
    ("build/", "build", False),
    ("build", "src/build", True),
    ("doc/*.txt", "doc/a.txt", True),
    ("doc/*.txt", "doc/sub/b.txt", False),
    ("doc/?.txt", "doc/a.txt", True),
    ("a?b", "a/b", False),
    ("*/temp", "x/temp/a.txt", True),
    ("*/temp", "x/y/temp/a.txt", False),
    ("**/logs", "x/logs/b.txt", True),
    ("doc/**/b.txt", "doc/x/y/b.txt", True),
    ("*.log", "x/y/a.log", True),
    ("foo\\ bar.txt", "foo bar.txt", True),
    ("\\#x.txt", "#x.txt", True),
    ("\\!x.txt", "!x.txt", True),
    ("a\\*.txt", "a*.txt", True),
    ("a\\*.txt", "ab.txt", False),
    ("**/a\\[1].txt", "x/a[1].txt", True),
    ("notes.txt  ", "notes.txt", True),
    ("name\\ ", "name ", True),
    ("name\\ ", "name", False),
    ("name\\\\ ", "name", False),
    ("name\\", "name", False),
    ("/", "a/b.txt", False),
    ("!", "a/b.txt", False),
]


# Several rules in one file; the same lists are in ignore-like-git.test.ts.
LISTS = [
    ([".env", "!apps/web"], "apps/web/.env", True),
    (["apps/web", "!apps/web"], "apps/web/a.txt", False),
    (["!a.log", "*.log"], "a.log", True),
    (["*.log", "!a.log"], "a.log", False),
    (["*", "!*/", "!*.txt"], "src/secret.key", True),
    (["*", "!*/", "!*.txt"], "src/a.txt", False),
    (["*", "!src/**/", "!*.txt"], "src/lib/secret.key", True),
]


@pytest.mark.parametrize("rules, path, ignored", LISTS)
def test_rules_in_order_match_what_git_matches(rules, path, ignored):
    assert IgnoreMatcher(rules).should_ignore(path) is ignored


@pytest.mark.parametrize("rule, path, ignored", CASES)
def test_a_rule_matches_what_git_matches(rule, path, ignored):
    assert IgnoreMatcher([rule]).should_ignore(path) is ignored
    assert IgnoreMatcher([rule]).should_ignore("./" + path) is ignored
    assert IgnoreMatcher([rule]).should_ignore(path.replace("/", "\\")) is ignored


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_the_table_agrees_with_git(tmp_path):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, env=env)
    for rules, path, ignored in [([rule], path, ignored) for rule, path, ignored in CASES] + LISTS:
        (tmp_path / ".gitignore").write_text("".join(rule + "\n" for rule in rules), encoding="utf-8")
        found = subprocess.run(["git", "-C", str(tmp_path), "check-ignore", "-q", "--no-index", path], env=env)
        assert (found.returncode == 0) is ignored, (rules, path)


def test_only_a_folder_matches_a_rule_that_ends_with_a_slash():
    assert IgnoreMatcher(["build/"]).should_ignore("build", is_folder=True) is True
    assert IgnoreMatcher(["build/*"]).should_ignore("build", is_folder=True) is False


def test_case_does_not_matter_where_file_names_ignore_it(monkeypatch):
    monkeypatch.setattr(IgnoreMatcher, "_ignore_case", True)
    assert IgnoreMatcher(["*.PDF"]).should_ignore("Docs/a.pdf") is True
    monkeypatch.setattr(IgnoreMatcher, "_ignore_case", False)
    assert IgnoreMatcher(["*.PDF"]).should_ignore("Docs/a.pdf") is False


@pytest.mark.parametrize("rules, stored, read", [
    ("src/build\n", ["guide.txt", "main.txt"], False),
    ("src/build\n!src/build/keep.txt\n", ["guide.txt", "keep.txt", "main.txt"], True),
])
def test_index_does_not_read_ignored_folders(tmp_path, monkeypatch, rules, stored, read):
    for name in ("guide.txt", "src/main.txt", "src/build/out.txt", "src/build/keep.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("text", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(rules, encoding="utf-8")
    listed, scandir = [], os.scandir
    monkeypatch.setattr(os, "scandir", lambda path=".": (listed.append(str(path)), scandir(path))[1])
    added = []

    def add(self, source, **scope):
        added.append(os.path.basename(str(source)))
        return {"results": [{"id": "1"}]}

    monkeypatch.setattr(Knowledge, "add", add)
    Knowledge().index(str(tmp_path), user_id="u", include_glob=["*.txt"])

    assert sorted(added) == stored
    assert (str(tmp_path / "src" / "build") in listed) is read
