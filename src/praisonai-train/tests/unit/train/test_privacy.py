"""No personal information leaves the machine: one sanitiser for every card
and pushed text file, and a push that refuses (naming file and line) when a
file it would upload still holds a home path, host, user, email, token, IP
or SSH target. An explicit override is logged."""
import json
import logging
import sys
import types

import pytest

from praisonai_train import _privacy
from praisonai_train.train import _st_common as common

SECRET = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3"


@pytest.fixture(autouse=True)
def _machine(tmp_path, monkeypatch):
    home = tmp_path / "alice"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "config").write_text(
        "Host dgxspark\n  HostName 10.0.0.7\nHost github.com\nHost *\n  User x\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO", "")  # restored after the test
    monkeypatch.setattr(_privacy.socket, "gethostname", lambda: "alice-mbp.local")
    monkeypatch.setattr(_privacy.getpass, "getuser", lambda: "alice")
    return home


LEAKY = ("base /Users/alice/models/qwen and /home/bob/data.jsonl, C:\\Users\\carol\\m, ~/runs\n"
         "built on alice-mbp by alice, ssh bob@dgxbox or dgxspark at 192.168.1.20\n"
         f"mail a.b@example.com token {SECRET} sk-abcdefghijklmnopqrstuv ghp_abcdefghijklmnopqrstuv\n"
         "tmp /tmp/run1 and /private/var/folders/x/y")


def test_scrub_removes_every_kind():
    clean = _privacy.scrub(LEAKY)
    for bad in ("/Users", "/home", "carol", "~/", "alice", "bob@", "dgxspark", "192.168",
                "example.com", SECRET, "sk-abc", "ghp_", "/tmp", "/private"):
        assert bad not in clean, bad
    assert _privacy.leaks(clean) == []
    assert "Qwen/Qwen3-0.6B" in _privacy.scrub("base_model: Qwen/Qwen3-0.6B")  # hub ids stay
    assert _privacy.scrub("see github.com/org/repo") == "see github.com/org/repo"


def test_leaks_name_the_line():
    kinds = dict(_privacy.leaks("fine\nsaved in /home/bob/x\n"))
    assert kinds == {2: "path"}


class _Api:
    def __init__(self, token=None):
        self.sent = sent = {}
        _Api.last = self

    def create_repo(self, *a, **k):
        pass

    def upload_folder(self, repo_id, folder_path, ignore_patterns=None, commit_message=None):
        import fnmatch
        import os
        for root, _d, files in os.walk(folder_path):  # filtered as huggingface_hub does
            for name in files:
                rel = os.path.relpath(os.path.join(root, name), folder_path)
                if not any(fnmatch.fnmatch(rel, p) for p in ignore_patterns or []):
                    with open(os.path.join(root, name), "rb") as fh:
                        self.sent[rel] = fh.read()

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=None):
        self.sent[path_in_repo] = path_or_fileobj


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_Api))
    return _Api


def test_pushed_card_and_adapter_config_carry_no_personal_info(tmp_path, _machine, hub):
    data = _machine / "data" / "rows.jsonl"
    base = _machine / "models" / "base"
    data.parent.mkdir()
    base.mkdir(parents=True)
    data.write_text("{}")
    cfg = {"task": "tts", "model_name": str(base), "dataset": str(data), "hf_model_name": "me/m",
           "output_dir": str(tmp_path / "out")}

    def save(out):
        (tmp_path / "out" / "final").mkdir(parents=True, exist_ok=True)
        (tmp_path / "out" / "final" / "adapter_config.json").write_text(json.dumps(
            {"base_model_name_or_path": str(base), "task_type": "CAUSAL_LM"}))

    common.run_stages(common.open_timeline(cfg), cfg, {"model": str(base), "train_rows": 3},
                      fit=lambda: {}, save=save)
    sent = hub.last.sent
    assert set(sent) >= {"README.md", "adapter_config.json", "eval.json"}
    for name, body in sent.items():
        text = body.decode() if isinstance(body, bytes) else body
        for bad in ("alice", str(tmp_path), SECRET, "/private", "rows.jsonl"):
            assert bad not in text, (name, bad)
    local = json.loads((tmp_path / "out" / "final" / "adapter_config.json").read_text())
    assert local["base_model_name_or_path"] == str(base)  # the local copy still reloads


def test_push_refuses_a_planted_leak_naming_file_and_line(tmp_path, hub):
    out = tmp_path / "final"
    out.mkdir()
    (out / "notes.txt").write_text("ok\nrun on dgxspark\n")
    with pytest.raises(_privacy.PersonalInfoError, match=r"notes\.txt:2.*host"):
        common.push_folder(str(out), "me/m", {})
    assert not hasattr(hub, "last") or "notes.txt" not in hub.last.sent


def test_override_is_explicit_and_logged(tmp_path, hub, monkeypatch, caplog):
    out = tmp_path / "final"
    out.mkdir()
    (out / "notes.txt").write_text("run on dgxspark\n")
    with caplog.at_level(logging.WARNING):
        common.push_folder(str(out), "me/m", {"allow_personal_info": True})
    assert "allow_personal_info" in caplog.text and "notes.txt" in hub.last.sent
    from praisonai_train.train import tasks
    seen = {}

    class T:
        def __init__(self, config_path):
            seen["env"] = __import__("os").environ.get("PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO")

        def train(self):
            pass

    tasks.cli(T, "x")(["train", "--allow-personal-info"])
    assert seen["env"] == "1"


def test_a_normal_folder_from_a_local_base_is_pushed_scrubbed_not_refused(tmp_path, _machine, hub):
    out = tmp_path / "final"
    out.mkdir()
    base = str(_machine / "models" / "base")
    (out / "tokenizer_config.json").write_text(json.dumps({"name_or_path": base}))
    (out / "generation_config.json").write_text(json.dumps({"_from_model_config": base}))
    (out / "chat_template.jinja").write_text("{{ bos }}{% for m in messages %}{{ m }}{% endfor %}")
    (out / "README.md").write_text("load revision model@main from the box on gpu")
    (out / "training_args.bin").write_bytes(b"\x80pickle " + base.encode())
    (out / "checkpoint-1").mkdir()
    (out / "checkpoint-1" / "training_args.bin").write_bytes(b"\x80pickle")
    common.push_folder(str(out), "me/m", {})
    sent = hub.last.sent
    assert not any(n.endswith("training_args.bin") for n in sent)  # pickled args never go up
    tok = sent["tokenizer_config.json"]
    assert b"alice" not in tok and b"/private" not in tok and b"name_or_path" in tok
    assert "chat_template.jinja" in sent and "generation_config.json" in sent


def test_short_or_common_aliases_and_users_do_not_refuse(tmp_path, _machine, hub, monkeypatch):
    (_machine / ".ssh" / "config").write_text("Host gpu box mac\nHost dgxspark\n")
    monkeypatch.setattr(_privacy.getpass, "getuser", lambda: "ubuntu")
    out = tmp_path / "final"
    out.mkdir()
    (out / "notes.txt").write_text("trained on a gpu box, see the mac notes, ubuntu 24.04\n")
    common.push_folder(str(out), "me/m", {})
    assert "notes.txt" in hub.last.sent
