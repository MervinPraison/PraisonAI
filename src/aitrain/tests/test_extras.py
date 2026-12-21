"""aitrain offers every praisonai-train extra, each forwarding to the same name."""

import tomllib
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]


def _extras(package):
    data = tomllib.loads((SRC / package / "pyproject.toml").read_text())
    return data["project"].get("optional-dependencies", {})


def test_every_train_extra_is_forwarded():
    ours = _extras("aitrain")
    assert set(ours) == set(_extras("praisonai-train"))
    for name, deps in ours.items():
        assert deps == [f"praisonai-train[{name}]"], name
