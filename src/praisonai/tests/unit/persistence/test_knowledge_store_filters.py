"""A knowledge store applies ``filters`` or says that it cannot."""

import ast
import importlib
import inspect
import pathlib

import pytest

from praisonai.persistence.knowledge.base import KnowledgeStore, refuse_filters

FOLDER = pathlib.Path(inspect.getfile(KnowledgeStore)).parent


def _methods():
    for path in sorted(FOLDER.glob("*.py")):
        if path.name == "base.py":
            continue
        for cls in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(cls, ast.ClassDef):
                for node in cls.body:
                    if isinstance(node, ast.FunctionDef) and any(a.arg == "filters" for a in node.args.args):
                        yield path.stem, cls.name, node


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def test_every_store_uses_its_filters():
    methods = list(_methods())
    assert len(methods) > 30
    assert not [f"{m}.{n.name}" for m, _, n in methods if "filters" not in _names(n)]


REFUSING = sorted({(m, c, n.name) for m, c, n in _methods() if "refuse_filters" in _names(n)})


@pytest.mark.parametrize("module, cls, method", REFUSING, ids=[f"{m}-{n}" for m, _, n in REFUSING])
def test_filters_are_refused_before_the_store_is_asked(module, cls, method):
    store_class = getattr(importlib.import_module(f"praisonai.persistence.knowledge.{module}"), cls)
    args = {"collection": "docs", "collection_name": "docs", "query_embedding": [0.1], "limit": 5, "filters": {"user": "a"}, "score_threshold": None}
    takes = inspect.signature(getattr(store_class, method)).parameters
    # The stand-in has no client: a request would fail with another error.
    with pytest.raises(NotImplementedError, match="cannot apply filters"):
        getattr(store_class, method)(object(), **{k: v for k, v in args.items() if k in takes})


@pytest.mark.parametrize("empty", [None, {}])
def test_no_filter_is_no_error(empty):
    refuse_filters(empty, "Any", "search")


BOTH = sorted({(m, c) for m, c, n in _methods() if n.name == "delete" and "refuse_filters" not in _names(n)})


@pytest.mark.parametrize("ids", [["1"], []])  # an empty list names no document, not every match
@pytest.mark.parametrize("module, cls", BOTH, ids=[m for m, _ in BOTH])
def test_a_delete_with_ids_does_not_ignore_its_filters(module, cls, ids):
    store_class = getattr(importlib.import_module(f"praisonai.persistence.knowledge.{module}"), cls)
    with pytest.raises(ValueError, match="ids or filters"):
        store_class.delete(object(), "docs", ids=ids, filters={"user": "a"})
