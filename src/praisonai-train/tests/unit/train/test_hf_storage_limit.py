"""A private push refused at commit for storage says so and keeps the file.

B300 run, 8 Dec 2026: a 36.1 GB Q4_K_M GGUF uploaded to 100% and was then
refused at commit with HTTP 400 "Private storage limit reached for user ...".
The Hub has no API for the private storage limit, so the push names the size
first and, when refused, says what happened and where the file still is.
"""
import struct
import sys
import types

import pytest

from praisonai_train.train.llm.trainer import TrainModel

GB = 1024 ** 3


class HfHubHTTPError(Exception):
    def __init__(self, msg, status):
        super().__init__(msg)
        self.response = types.SimpleNamespace(status_code=status)


@pytest.fixture
def hub(monkeypatch):
    calls = {"refuse": False, "uploads": []}

    class Api:
        def __init__(self, token=None):
            pass

        def create_repo(self, repo, private=True, exist_ok=True):
            calls["private"] = private

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=None):
            calls["uploads"].append(path_in_repo)
            if calls["refuse"]:
                raise HfHubHTTPError(
                    "400 Bad Request: Private storage limit reached for user someone", 400)

    utils = types.ModuleType("huggingface_hub.utils")
    utils.HfHubHTTPError = HfHubHTTPError
    mod = types.ModuleType("huggingface_hub")
    mod.HfApi, mod.utils = Api, utils
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return calls


def _trainer():
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"hf_model_name": "me/model-gguf"}
    return tm


def _gguf(tmp_path, size=3 * GB):
    path = tmp_path / "model.Q4_K_M.gguf"
    with open(path, "wb") as f:  # a real (empty-metadata) header: the privacy guard reads it
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
        f.truncate(size)
    return path


def test_storage_refusal_names_the_limit_and_the_kept_file(tmp_path, hub):
    hub["refuse"] = True
    gguf = _gguf(tmp_path)
    with pytest.raises(RuntimeError) as err:
        _trainer().push_model_gguf(saved_gguf=str(gguf))
    msg = str(err.value)
    assert "private storage" in msg.lower() and str(gguf) in msg and "hf_private" in msg
    assert gguf.exists()


def test_private_push_states_the_size_before_uploading(tmp_path, hub, capsys):
    _trainer().push_model_gguf(saved_gguf=str(_gguf(tmp_path)))
    out = capsys.readouterr().out
    assert hub["private"] is True and hub["uploads"]
    assert "3.0 GB" in out and "private storage" in out.lower()


def test_other_400_errors_keep_the_generic_message():
    exc = HfHubHTTPError("400 Bad Request: invalid repo name", 400)
    with pytest.raises(RuntimeError, match="upload to 'me/x' failed"):
        TrainModel._raise_hf_push_error(exc, "me/x")
