"""Every model this tool uploaded became a public repository.

`private` was never passed to `push_to_hub_merged` / `push_to_hub_gguf` in any
of the three places that push — `train/llm/trainer.py`, `train_vision.py` and
`upload_vision.py`. Unsloth accepts the flag (`save.py:2654`,
`create_huggingface_repo(private=...)`); nothing here forwarded it. A model
fine-tuned on private data was published on completion, silently.

Two more defects came from the same duplication: only the LLM copy translated a
rejected token into an actionable message, and only the LLM copy checked that
the directory it was about to delete was a local path rather than a Hub repo id.
"""

import os
import sys
import types

import pytest

from praisonai_train import _hub


# --------------------------------------------------------------------------- #
# private by default
# --------------------------------------------------------------------------- #
def test_a_push_is_private_unless_asked_otherwise():
    # The default matters more than the flag: publishing is one click in the Hub
    # UI, unpublishing something already crawled is not.
    assert _hub.hub_push_kwargs({})["private"] is True


def test_publishing_is_possible_but_deliberate():
    assert _hub.hub_push_kwargs({"hf_private": False})["private"] is False


def test_a_yaml_string_false_still_publishes():
    # YAML gives "false" as a string through some paths; without the trainer's
    # coercion that is truthy and would silently keep the repo private.
    flag = lambda v, default=False: (
        default if v is None else str(v).strip().lower() not in {"false", "no", "0", ""})
    assert _hub.hub_push_kwargs({"hf_private": "false"}, flag=flag)["private"] is False
    assert _hub.hub_push_kwargs({"hf_private": "true"}, flag=flag)["private"] is True


def test_the_default_coercion_reads_string_false_as_public():
    # The vision callers pass no `flag`, so the built-in coercion must itself
    # read a YAML string "false"/"0"/"no" as opt-out — otherwise bool("false")
    # is True and a stated public wish is silently kept private.
    assert _hub.hub_push_kwargs({"hf_private": "false"})["private"] is False
    assert _hub.hub_push_kwargs({"hf_private": "0"})["private"] is False
    assert _hub.hub_push_kwargs({"hf_private": "no"})["private"] is False
    assert _hub.hub_push_kwargs({"hf_private": "true"})["private"] is True
    assert _hub.hub_push_kwargs({})["private"] is True


def test_the_token_still_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_abc")
    assert _hub.hub_push_kwargs({})["token"] == "hf_abc"


def test_optional_metadata_is_only_sent_when_set():
    bare = _hub.hub_push_kwargs({})
    assert "commit_message" not in bare and "tags" not in bare
    rich = _hub.hub_push_kwargs({"commit_message": "v2", "tags": ["praisonai"]})
    assert rich["commit_message"] == "v2"
    assert rich["tags"] == ["praisonai"]


# --------------------------------------------------------------------------- #
# every push site actually uses it
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("module", [
    "praisonai_train.train.llm.trainer",
    "praisonai_train.train_vision",
    "praisonai_train.upload_vision",
])
def test_no_push_site_hardcodes_a_bare_token(module):
    # The defect's signature: `token=os.getenv("HF_TOKEN")` as the *only* kwarg,
    # which is what made every repo public.
    import importlib
    import inspect
    src = inspect.getsource(importlib.import_module(module))
    for line in src.splitlines():
        if "push_to_hub" in line:
            continue
    assert 'token=os.getenv("HF_TOKEN")\n        )' not in src, (
        f"{module} still pushes with a bare token and no privacy flag")
    assert "hub_push_kwargs" in src, f"{module} does not use the shared push options"


# --------------------------------------------------------------------------- #
# the rmtree guard, which only one copy had
# --------------------------------------------------------------------------- #
def test_a_hub_repo_id_is_never_treated_as_a_path(tmp_path, monkeypatch):
    # upload_vision deleted config["hf_model_name"] if a directory of that name
    # existed, with no check that the value was a local path.
    monkeypatch.chdir(tmp_path)
    victim = tmp_path / "me" / "model"
    victim.mkdir(parents=True)
    (victim / "important.bin").write_text("x")
    _hub.clean_local_repo_dir("me/model")
    assert victim.exists(), "a namespaced Hub repo id was deleted as a path"


def test_a_plain_local_directory_is_still_cleaned(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stale = tmp_path / "outdir"
    stale.mkdir()
    (stale / "old.bin").write_text("x")
    _hub.clean_local_repo_dir("outdir")
    assert not stale.exists(), "the stale output directory was not cleaned"


def test_cleaning_something_that_is_not_there_is_harmless():
    _hub.clean_local_repo_dir("definitely-not-a-directory-anywhere")
    _hub.clean_local_repo_dir("")
    _hub.clean_local_repo_dir(None)


# --------------------------------------------------------------------------- #
# error translation, which only one copy had
# --------------------------------------------------------------------------- #
class _Resp:
    def __init__(self, code):
        self.status_code = code


class _Err(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.response = _Resp(code)


def test_a_rejected_token_says_what_to_do():
    with pytest.raises(RuntimeError) as e:
        _hub.raise_hf_push_error(_Err(401), "me/model")
    msg = str(e.value)
    assert "hf auth login" in msg and "HF_TOKEN" in msg
    assert "huggingface-cli" not in msg  # huggingface_hub >= 1.0 ships only `hf`
    assert "me/model" in msg


def test_a_forbidden_repo_is_distinguished_from_a_bad_token():
    # 401 and 403 need opposite responses: get a token, versus you have one but
    # it cannot write here.
    with pytest.raises(RuntimeError) as e:
        _hub.raise_hf_push_error(_Err(403), "someoneelse/model")
    assert "write" in str(e.value)
    assert "login" not in str(e.value)


def test_an_unclassified_failure_still_names_the_repo():
    with pytest.raises(RuntimeError) as e:
        _hub.raise_hf_push_error(_Err(500), "me/model")
    assert "me/model" in str(e.value)


def test_a_rejected_token_on_a_trainer_push_names_the_hf_command():
    from praisonai_train.train.llm.trainer import TrainModel
    tm = TrainModel.__new__(TrainModel)
    tm.config = {}
    with pytest.raises(RuntimeError) as e:
        tm._raise_hf_push_error(_Err(401), "me/model")
    assert "hf auth login" in str(e.value) and "huggingface-cli" not in str(e.value)


# --------------------------------------------------------------------------- #
# commit_message and tags reach the Hub
# --------------------------------------------------------------------------- #
@pytest.fixture
def uploads(monkeypatch, tmp_path):
    """Every upload as (name, message, text); nothing leaves this computer."""
    sent = []

    class HfApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, *a, **k):
            pass

        def upload_folder(self, repo_id, folder_path, ignore_patterns=None, **kw):
            sent.append(("folder", kw.get("commit_message"), ""))

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, **kw):
            text = path_or_fileobj.decode() if isinstance(path_or_fileobj, bytes) else ""
            sent.append((path_in_repo, kw.get("commit_message"), text))

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=HfApi))
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils",
                        types.SimpleNamespace(HfHubHTTPError=type("HfHubHTTPError", (Exception,), {})))
    return sent


class _Merged:
    def save_pretrained_merged(self, path, saver, **kw):
        with open(os.path.join(path, "config.json"), "w") as fh:
            fh.write("{}")


CARD = "---\nlibrary_name: peft\ntags: [praisonai-train, llm]\n---\n\n# Model\n"


@pytest.mark.parametrize("config, message", [({"commit_message": "v2"}, "v2"), ({}, None)])
def test_commit_message_of_a_merged_push(uploads, tmp_path, config, message):
    _hub.push_merged(_Merged(), None, "me/m", {"output_dir": str(tmp_path), **config})
    assert [(name, sent) for name, sent, _ in uploads] == [("folder", message), ("config.json", message)]


@pytest.mark.parametrize("config, message", [({"commit_message": "v2"}, "v2"), ({}, "Upload GGUF")])
def test_commit_message_of_a_gguf_push(uploads, tmp_path, monkeypatch, config, message):
    from praisonai_train import _privacy
    monkeypatch.setattr(_privacy, "check_gguf", lambda path, config: None)
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    _hub.upload_ggufs([str(tmp_path / "m.gguf")], "me/m", config)
    assert [(name, sent) for name, sent, _ in uploads] == [("m.gguf", message)]


@pytest.mark.parametrize("tags, line", [
    (["tamil", "lora"], 'tags: [praisonai-train, llm, "tamil", "lora"]'),
    ("tamil", 'tags: [praisonai-train, llm, "tamil"]'),
    (["llm", "no", "license:mit", "tamil", "tamil"],
     'tags: [praisonai-train, llm, "no", "license:mit", "tamil"]'),
    (None, "tags: [praisonai-train, llm]"),
])
def test_tags_and_message_go_out_with_the_card(uploads, tmp_path, tags, line):
    (tmp_path / "README.md").write_text(CARD)
    config = {"tags": tags, "commit_message": "v2"}
    assert _hub.push_card(str(tmp_path), "me/m", config) is True
    ((name, message, card),) = uploads
    assert (name, message) == ("README.md", "v2")
    assert card == CARD.replace("tags: [praisonai-train, llm]", line)


def test_tags_already_on_the_card_are_not_repeated():
    from praisonai_train.train.model_card import add_tags
    once = add_tags(CARD, {"tags": ["tamil"]})
    assert add_tags(once, {"tags": ["tamil", "lora"]}) == CARD.replace(
        "llm]", 'llm, "tamil", "lora"]')


def test_a_card_from_someone_else_is_not_changed(capsys):
    from praisonai_train.train.model_card import add_tags
    card = "---\ntags:\n- mine\n---\n# Mine\n"
    assert add_tags(card, {"tags": ["tamil"]}) == card
    assert "tags were not added" in capsys.readouterr().out


def test_tags_without_a_card_are_reported(uploads, tmp_path, capsys):
    assert _hub.push_card(str(tmp_path), "me/m", {"tags": ["tamil"]}) is False
    assert uploads == []
    assert "tags were not sent" in capsys.readouterr().out


def test_the_card_of_a_run_has_the_tags(tmp_path):
    from praisonai_train.train import model_card
    model_card.write(str(tmp_path), {"task": "embedding", "model_name": "org/base", "tags": ["tamil"]}, {})
    assert 'tags: [praisonai-train, embedding, "tamil"]' in (tmp_path / "README.md").read_text()


def test_a_blank_commit_message_is_left_to_the_hub():
    from praisonai_train._hub import commit_kwargs

    assert commit_kwargs({"commit_message": "  "}) == {}
    assert commit_kwargs({"commit_message": ""}) == {}
    assert commit_kwargs({"commit_message": "done"}) == {"commit_message": "done"}


def test_commit_message_is_scrubbed_unless_personal_info_is_allowed(monkeypatch, tmp_path):
    from praisonai_train import _privacy

    home = tmp_path / "alice"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.setenv("PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO", "")
    monkeypatch.setattr(_privacy.socket, "gethostname", lambda: "alice-mbp")
    monkeypatch.setattr(_privacy.getpass, "getuser", lambda: "alice")

    secret = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3"
    leaky = f"  trained by alice@example.com at /Users/alice/run token {secret}  "

    for result in (
        _hub.commit_kwargs({"commit_message": leaky}),
        _hub.hub_push_kwargs({"commit_message": leaky}),
    ):
        msg = result["commit_message"]
        assert "alice@example.com" not in msg
        assert "/Users/alice/run" not in msg
        assert secret not in msg
        assert "trained by" in msg

    for result in (
        _hub.commit_kwargs({"commit_message": leaky, "allow_personal_info": True}),
        _hub.hub_push_kwargs({"commit_message": leaky, "allow_personal_info": True}),
    ):
        assert result["commit_message"] == leaky.strip()

    assert "commit_message" not in _hub.hub_push_kwargs({"commit_message": "   "})


def test_upload_ggufs_scrubs_commit_message_and_falls_back_on_blank(uploads, tmp_path, monkeypatch):
    from praisonai_train import _privacy

    monkeypatch.setenv("PRAISONAI_TRAIN_ALLOW_PERSONAL_INFO", "")
    monkeypatch.setattr(_privacy.socket, "gethostname", lambda: "alice-mbp")
    monkeypatch.setattr(_privacy.getpass, "getuser", lambda: "alice")
    monkeypatch.setattr(_privacy, "check_gguf", lambda path, config: None)

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    secret = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3"
    leaky = f"  from /Users/alice/run by alice@example.com {secret}  "

    _hub.upload_ggufs([str(gguf)], "me/m", {"commit_message": leaky})
    _hub.upload_ggufs([str(gguf)], "me/m", {"commit_message": leaky, "allow_personal_info": True})
    _hub.upload_ggufs([str(gguf)], "me/m", {"commit_message": "   "})

    scrubbed_msg, raw_msg, blank_msg = (sent for _name, sent, _body in uploads)
    assert "alice@example.com" not in scrubbed_msg
    assert "/Users/alice/run" not in scrubbed_msg
    assert secret not in scrubbed_msg
    assert raw_msg == leaky.strip()
    assert blank_msg == "Upload GGUF"
