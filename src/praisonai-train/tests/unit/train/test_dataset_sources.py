"""The dataset source in every shape it arrives in (a string, {name, split},
or the CLI's [{name: ...}]) and local paths read against the right folder."""
import json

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


def _image_folder(root):
    from PIL import Image
    folder = root / "data"
    folder.mkdir()
    with open(folder / "metadata.jsonl", "w") as fh:
        for i in range(4):
            Image.new("RGB", (8, 8), (i * 40, 0, 0)).save(folder / f"{i}.png")
            fh.write(json.dumps({"file_name": f"{i}.png", "text": f"red {i}"}) + "\n")
    return folder


@pytest.mark.parametrize("shape", ["string", "cli-list"])
def test_image_folder_given_relative_reads_each_image_once(tmp_path, monkeypatch, shape):
    pytest.importorskip("PIL")
    from praisonai_train.train.image.trainer import ImageTrainer
    _image_folder(tmp_path)
    monkeypatch.chdir(tmp_path)
    dataset = "data" if shape == "string" else [{"name": "data"}]
    t = ImageTrainer(config={"model_name": "m", "dataset": dataset, "eval_size": 1})
    train, held = t.load_dataset()
    assert len(train) + len(held) == 4
    assert sorted(c for _, c in train + held) == [f"red {i}" for i in range(4)]


def test_waveform_paths_resolve_against_the_data_folder_then_cwd(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("scipy")
    from praisonai_train.train._audio import load_waveform
    (tmp_path / "clips").mkdir()
    sf.write(tmp_path / "clips" / "a.wav", np.zeros(800, dtype="float32"), 8000)
    assert load_waveform("clips/a.wav", 16000, str(tmp_path)).shape == (1600,)
    monkeypatch.chdir(tmp_path)  # a path that exists from cwd is used as is
    assert load_waveform("clips/a.wav", 8000, "/elsewhere").shape == (800,)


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
