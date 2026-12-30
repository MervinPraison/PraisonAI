"""get_config() never returns None, whatever state another thread left behind."""
from praisonaiagents.config import loader


def test_an_empty_cache_is_filled_again(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    # What remains when clear_config_cache() runs while another thread loads.
    monkeypatch.setattr(loader, "_config_cache", None)
    monkeypatch.setattr(loader, "_config_loaded", True)
    assert loader.get_config().defaults is not None
    assert loader.get_default("model", "fallback") == "fallback"
