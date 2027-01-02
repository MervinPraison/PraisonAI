"""The tool, resource and prompt registries load, look up and page alike."""

import threading

import pytest

from praisonai_mcp.mcp_server.registry import (
    MAX_PAGE_SIZE,
    MCPPromptRegistry,
    MCPResourceRegistry,
    MCPToolRegistry,
    encode_cursor,
)

# (class, attribute that holds the definitions, argument name of ``get``, schema field holding the key)
REGISTRIES = [
    pytest.param((MCPToolRegistry, "_tools", "name", "name"), id="tools"),
    pytest.param((MCPResourceRegistry, "_resources", "uri", "uri"), id="resources"),
    pytest.param((MCPPromptRegistry, "_prompts", "name", "name"), id="prompts"),
]


@pytest.fixture(params=REGISTRIES)
def case(request):
    return request.param


def _handler():
    """Say nothing."""


def _filled(cls, count):
    registry = cls()
    for i in range(count):
        registry.register(f"k{i:03d}", _handler)
    return registry


def test_empty_registry(case):
    registry = case[0]()
    assert registry.list_all() == []
    assert registry.list_schemas() == []
    assert registry.list_paginated() == ([], None)


def test_one_page(case):
    registry = _filled(case[0], 3)
    schemas, cursor = registry.list_paginated()
    assert schemas == registry.list_schemas()
    assert [s[case[3]] for s in schemas] == ["k000", "k001", "k002"]
    assert cursor is None


def test_following_the_cursors_gives_every_item_once(case):
    registry = _filled(case[0], 7)
    seen, cursor, pages = [], None, 0
    while True:
        schemas, cursor = registry.list_paginated(cursor=cursor, page_size=3)
        seen += schemas
        pages += 1
        if cursor is None:
            break
    assert pages == 3
    assert seen == registry.list_schemas()


def test_page_size_above_the_maximum_is_clamped(case):
    registry = _filled(case[0], MAX_PAGE_SIZE + 5)
    schemas, cursor = registry.list_paginated(page_size=MAX_PAGE_SIZE * 10)
    assert len(schemas) == MAX_PAGE_SIZE
    assert cursor == encode_cursor(MAX_PAGE_SIZE)


def test_cursor_that_cannot_be_read(case):
    registry = _filled(case[0], 3)
    with pytest.raises(ValueError) as error:
        registry.list_paginated(cursor=encode_cursor("abc"))
    assert str(error.value) == "Invalid cursor: invalid literal for int() with base 10: 'abc'"


@pytest.mark.parametrize("count, offset", [(3, 3), (3, 99), (3, -1), (0, 0)])
def test_cursor_out_of_range(case, count, offset):
    registry = _filled(case[0], count)
    with pytest.raises(ValueError) as error:
        registry.list_paginated(cursor=encode_cursor(offset))
    assert str(error.value) == f"Invalid cursor: offset {offset} out of range"


def test_get_known_and_unknown_key(case):
    cls, _, argument, field = case
    registry = _filled(cls, 2)
    assert registry.get("k001").to_mcp_schema()[field] == "k001"
    assert registry.get(**{argument: "k001"}) is registry.get("k001")
    assert registry.get("nope") is None


def test_the_dictionary_is_read_by_name_on_every_call(case):
    cls, attribute, _, _ = case
    registry = _filled(cls, 2)
    setattr(registry, attribute, {})
    assert registry.list_all() == []
    assert registry.get("k000") is None


@pytest.mark.parametrize("read", ["get", "list_all", "list_schemas", "list_paginated"])
def test_loader_runs_once(case, read):
    registry = case[0]()
    calls = []
    registry.register_lazy(lambda: calls.append(registry.register("k", _handler)))
    for _ in range(2):
        getattr(registry, read)(*(["k"] if read == "get" else []))
    assert len(calls) == 1
    assert len(registry.list_all()) == 1


def test_failing_loader_is_logged_and_not_run_again(case, caplog):
    registry = case[0]()
    calls = []

    def broken():
        calls.append("broken")
        raise RuntimeError("boom")

    registry.register_lazy(broken)
    registry.register_lazy(lambda: registry.register("k", _handler))
    assert len(registry.list_all()) == 1
    assert len(registry.list_all()) == 1
    assert calls == ["broken"]
    assert "Lazy loader failed: boom" in caplog.text


def test_loader_may_register_and_list_in_the_same_registry(case):
    registry = case[0]()
    seen = []

    def loader():
        registry.register("a", _handler)
        seen.append(len(registry.list_all()))
        registry.register("b", _handler)

    registry.register_lazy(loader)
    assert len(registry.list_all()) == 2
    assert seen == [1]


def test_second_caller_waits_for_a_slow_loader(case):
    registry = case[0]()
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        registry.register("k", _handler)

    registry.register_lazy(slow)
    calling = threading.Event()
    lengths = []

    def read():
        lengths.append(len(registry.list_all()))

    def read_second():
        calling.set()
        read()

    first = threading.Thread(target=read, daemon=True)
    second = threading.Thread(target=read_second, daemon=True)
    first.start()
    assert started.wait(5)
    second.start()
    assert calling.wait(5)
    second.join(0.5)
    waiting = second.is_alive()  # the loader is still running, so it must not have returned
    release.set()
    first.join(5)
    second.join(5)
    assert waiting
    assert lengths == [1, 1]
