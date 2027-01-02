"""Names ``praisonai`` serves on demand are listed in ``praisonai.__all__``."""

import pytest

import praisonai


@pytest.mark.parametrize(
    "name",
    ["aembed", "aembedding", "EmbeddingResult", "build_host_app", "configure_host"],
)
def test_name_is_in_all_and_star_import(name):
    assert name in praisonai.__all__

    namespace = {}
    exec("from praisonai import *", namespace)  # noqa: S102 - a literal, to test the star import

    assert namespace[name] is getattr(praisonai, name)
