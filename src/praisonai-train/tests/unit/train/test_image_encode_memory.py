"""With cache_latents, _encode turns images into latents a batch at a time: it never
holds every full-size pixel tensor at once (5,481 images at 768 px were ~39 GB)."""
import random

import pytest

torch = pytest.importorskip("torch")

from praisonai_train.train.image import trainer as image_trainer


class _Adapter:
    def __init__(self, live):
        self.live = live

    def to_latents(self, pipe, x):
        self.live["now"] -= x.shape[0]  # these pixels are consumed by the VAE
        return x[:, :1, :2, :2] * 2

    def encode(self, pipe, caps, res):
        return {"emb": torch.arange(len(caps), dtype=torch.float32).unsqueeze(1)}


def _trainer(monkeypatch, cache, bs=2):
    live = {"now": 0, "peak": 0}

    def to_pixels(img, res, crop, rng):
        live["now"] += 1
        live["peak"] = max(live["peak"], live["now"])
        return torch.full((3, 4, 4), float(img))

    monkeypatch.setattr(image_trainer, "to_pixels", to_pixels)
    t = image_trainer.ImageTrainer.__new__(image_trainer.ImageTrainer)
    t.config = {"resolution": 4, "center_crop": True, "train_batch_size": bs, "cache_latents": cache}
    t.pipe, t.adapter = object(), _Adapter(live)
    return t, live


def test_cached_latents_are_made_a_batch_at_a_time(monkeypatch):
    t, live = _trainer(monkeypatch, cache=True, bs=2)
    recs = [(i, f"cap {i % 3}") for i in range(10)]
    items = t._encode(recs, random.Random(0))
    assert live["peak"] <= 2
    assert [float(px.flatten()[0]) for px, _ in items] == [2.0 * i for i in range(10)]
    assert all(px.shape == (1, 1, 2, 2) for px, _ in items)
    assert set(items[4][1]) == {"emb"}


def test_without_cache_pixels_are_kept(monkeypatch):
    t, _ = _trainer(monkeypatch, cache=False)
    items = t._encode([(7, "a"), (8, "b")], random.Random(0))
    assert [float(px.flatten()[0]) for px, _ in items] == [7.0, 8.0]
    assert items[0][0].shape == (3, 4, 4)
