"""The dataset source in every shape it arrives in (a string, {name, split},
or the CLI's [{name: ...}]) and local paths read against the right folder."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonai_train.train import _st_common as common


@pytest.mark.parametrize("dataset, want", [
    ("org/ds", ("org/ds", None)),
    ({"name": "org/ds", "split": "test"}, ("org/ds", "test")),
    ([{"name": "org/ds"}], ("org/ds", None)),  # what `praisonai-train llm` writes
    ([], (None, None)),
])
def test_dataset_source_shapes(dataset, want):
    assert common.dataset_source({"dataset": dataset}) == want


def test_local_dataset_path_is_none_for_hub_ids(tmp_path):
    (tmp_path / "d.jsonl").write_text("{}")
    assert common.local_dataset_path({"dataset": [{"name": str(tmp_path / "d.jsonl")}]}) \
        == str(tmp_path / "d.jsonl")
    assert common.local_dataset_path({"dataset": "org/not-on-disk"}) is None


def _image_folder(root, column):
    from PIL import Image
    folder = root / "data"
    folder.mkdir()
    with open(folder / "metadata.jsonl", "w") as fh:
        for i in range(4):
            Image.new("RGB", (8, 8), (i * 40, 0, 0)).save(folder / f"{i}.png")
            fh.write(json.dumps({column: f"{i}.png", "text": f"red {i}"}) + "\n")
    return folder


@pytest.mark.parametrize("shape,column", [
    ("string", "file_name"),
    ("cli-list", "file_name"),
    ("string", "image"),
    ("cli-list", "custom_image"),
])
def test_image_folder_given_relative_reads_each_image_once(tmp_path, monkeypatch, shape, column):
    pytest.importorskip("PIL")
    from praisonai_train.train.image.trainer import ImageTrainer
    _image_folder(tmp_path, column)
    monkeypatch.chdir(tmp_path)
    dataset = "data" if shape == "string" else [{"name": "data"}]
    t = ImageTrainer(config={
        "model_name": "m", "dataset": dataset, "eval_size": 1, "image_column": column,
    })
    train, held = t.load_dataset()
    assert len(train) + len(held) == 4
    assert sorted(c for _, c in train + held) == [f"red {i}" for i in range(4)]


def test_speech_folder_loads_requested_split(tmp_path, monkeypatch):
    from praisonai_train.train.speech.trainer import SpeechTrainer

    clips = tmp_path / "clips"
    clips.mkdir()
    load_dataset = Mock(return_value=["held-out clip"])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    trainer = SpeechTrainer(config={
        "model_name": "m", "dataset": [{"name": str(clips), "split": "test"}],
    })

    assert trainer.load_raw() == ["held-out clip"]
    load_dataset.assert_called_once_with("audiofolder", data_dir=str(clips), split="test")


def test_waveform_reads_paths_relative_to_audio_directory(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("scipy")
    from praisonai_train.train._audio import load_waveform

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    sf.write(corpus / "a.wav", np.zeros(800, dtype="float32"), 8000)
    sf.write(tmp_path / "a.wav", np.ones(400, dtype="float32"), 8000)
    monkeypatch.chdir(tmp_path)

    assert load_waveform("a.wav", 16000, str(corpus)).shape == (1600,)
    assert load_waveform("a.wav", 8000).shape == (400,)


@pytest.mark.parametrize("config, want", [
    ({}, True),                                   # no LoRA: every weight trains
    ({"lora_r": 0}, True),
    ({"lora_r": 16}, False),
    ({"lora_r": 16, "full_finetuning": True}, True),
    ({"lora_r": 0, "full_finetuning": False}, False),  # an explicit choice wins
])
def test_full_finetuning_when_there_is_no_lora(config, want):
    assert common.full_finetuning(config) is want


def test_codecs_run_on_the_gpu_when_there_is_one(monkeypatch):
    torch = pytest.importorskip("torch")
    from praisonai_train.train._audio import codec_device
    assert codec_device({"codec_device": "cpu"}) == "cpu"  # an explicit choice wins
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert codec_device({}) == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert codec_device({}) == "cpu"


def test_eval_dataset_replaces_the_split(tmp_path):
    pytest.importorskip("datasets")
    import json as _json
    from praisonai_train.train import _st_common as common
    tr, ev = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    tr.write_text("\n".join(_json.dumps({"text": f"t{i}"}) for i in range(10)))
    ev.write_text("\n".join(_json.dumps({"text": f"e{i}"}) for i in range(5)))
    cfg = {"dataset": str(tr), "eval_size": 0.2, "seed": 1}
    train, held = common.load_raw_splits(cfg)
    assert len(train) == 8 and len(held) == 2 and set(held["text"]) <= {f"t{i}" for i in range(10)}
    train, held = common.load_raw_splits({**cfg, "eval_dataset": str(ev), "max_eval_samples": 3})
    assert len(train) == 10 and held["text"] == ["e0", "e1", "e2"]
