"""Subject fidelity in eval.json: does a subject (DreamBooth) LoRA reproduce the
subject? A prompt-level CLIP score can fall while the subject gets far closer
(seen: CLIP 26.97 -> 25.73, DINOv2 similarity 0.10 -> 0.72), so eval.json
needs the DINOv2 cosine of the samples to the instance photos. The embedder is
mocked: no network, no model download."""
import pytest

from praisonai_train.train.image import trainer as img

torch = pytest.importorskip("torch")

VECS = {"subject": [1.0, 0.0], "near": [0.8, 0.6], "other": [0.0, 1.0]}


def _fake_embed(calls):
    def embed(model_name, images):
        calls.append((model_name, list(images)))
        return torch.tensor([VECS[i] for i in images])
    return embed


def test_instance_images_are_the_rows_captioned_with_instance_prompt():
    recs = [("a", "photo of sks dog"), ("b", "a cat"), ("c", "photo of sks dog")]
    assert img.instance_images(recs, {"instance_prompt": "photo of sks dog"}) == ["a", "c"]
    assert img.instance_images(recs, {}) == []


def test_subject_fidelity_is_mean_cosine_of_samples_to_instance_photos(monkeypatch):
    calls = []
    monkeypatch.setattr(img, "dino_embed", _fake_embed(calls))
    score = img.subject_fidelity("dino", ["subject", "other"], ["subject", "near"])
    # cos: subject-subject 1, subject-near .8, other-subject 0, other-near .6
    assert score == pytest.approx((1 + 0.8 + 0 + 0.6) / 4)
    assert len(calls) == 1  # the model is loaded once for samples and photos


def test_sample_scores_adds_subject_fidelity_only_when_asked_and_photos_exist(monkeypatch):
    monkeypatch.setattr(img, "dino_embed", _fake_embed([]))
    cfg = {"eval_subject_model": "facebook/dinov2-small"}
    assert img.sample_scores(cfg, ["near"], ["p"], ["subject"]) == {
        "subject_fidelity": pytest.approx(0.8)}
    assert img.sample_scores(cfg, ["near"], ["p"], []) == {}  # no instance images: off
    assert img.sample_scores({}, ["near"], ["p"], ["subject"]) == {}  # not configured: off


def test_sample_scores_keeps_the_clip_score(monkeypatch):
    monkeypatch.setattr(img, "clip_score", lambda model, images, prompts: 25.0)
    assert img.sample_scores({"eval_clip_model": "clip"}, ["x"], ["p"], []) == {
        "clip_score": 25.0}
