"""
Pytest configuration for PraisonAI Agents tests.

Provides fixtures and markers for testing, including:
- live: Tests that require real API keys (opt-in)
- slow: Tests that take longer to run
- asyncio: Async test support (works with or without pytest-asyncio)
"""

import asyncio
import gc
import inspect
import os
import socketserver
import sys
import pytest

# Keep the test suite off the network for things it never meant to fetch.
# These are set before any praisonaiagents/litellm import so they take effect.
#
#   litellm downloads model_prices_and_context_window.json from
#   raw.githubusercontent.com the first time it prices a response, so even a
#   fully-mocked LLM test reached out. Its bundled copy is equivalent for
#   tests, and using it also stops the suite failing or stalling when offline.
#
#   huggingface_hub downloads tokenizers on first use, which pulled
#   huggingface.co into knowledge tests that only construct a config.
#
# A test that genuinely needs live data opts back in with monkeypatch.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# ``shutdown()`` returns only after ``serve_forever`` finishes its current poll,
# 0.5 seconds by default. Hundreds of tests stop a local stub server each, so
# that wait alone was most of the suite's run time.
socketserver.BaseServer.serve_forever.__defaults__ = (0.01,)

# These servers write headers and body separately. On a reused connection the
# kernel holds the body back until the client's delayed ACK, about 40 ms per reply.
socketserver.StreamRequestHandler.disable_nagle_algorithm = True

# Add the local package to the path for development testing
_package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _package_root not in sys.path:
    sys.path.insert(0, _package_root)

# Check if pytest-asyncio is installed (without importing it)
import importlib.util
_PYTEST_ASYNCIO_INSTALLED = importlib.util.find_spec("pytest_asyncio") is not None


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """
    Run async test functions using asyncio.run() when pytest-asyncio is not installed.
    This allows async tests to work in minimal environments without pytest-asyncio.
    When pytest-asyncio IS installed, defer to it by returning None.
    """
    if _PYTEST_ASYNCIO_INSTALLED:
        # Let pytest-asyncio handle it
        return None
    
    # Check if this is an async function
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        # Get the function and its arguments
        testfunction = pyfuncitem.obj
        funcargs = pyfuncitem.funcargs
        
        # Filter to only include parameters the function accepts
        sig = inspect.signature(testfunction)
        filtered_args = {
            k: v for k, v in funcargs.items() 
            if k in sig.parameters
        }
        
        # Run the async function
        asyncio.run(testfunction(**filtered_args))
        return True
    
    return None


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "live: mark test as requiring real API keys (deselect with '-m \"not live\"')"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "asyncio: mark test as async (handled by local plugin when pytest-asyncio not installed)"
    )


def pytest_collection_modifyitems(config, items):
    """Skip live and network tests unless explicitly enabled.

    PRAISONAI_ALLOW_NETWORK was already set to '0' by two workflows and by the
    praisonai-code test CLI, but nothing on this side read it -- a switch wired
    to nothing, while network-marked tests ran anyway. Honouring it here makes
    "unit: pure unit tests - no network" (pytest.ini) actually hold, and stops
    the suite depending on a reachable third-party service.
    """
    if os.environ.get("PRAISONAI_LIVE_TESTS") != "1":
        skip_live = pytest.mark.skip(reason="Live tests disabled. Set PRAISONAI_LIVE_TESTS=1 to enable.")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip_live)

    # Wall-clock assertions fail whenever other xdist workers load the CPU,
    # on main too, which teaches everyone to ignore red. They run serially
    # instead: CI has a dedicated step, locally use ``pytest -m perf``.
    if os.environ.get("PYTEST_XDIST_WORKER"):
        skip_perf = pytest.mark.skip(reason="Timing test; run serially with: pytest -m perf")
        for item in items:
            if "perf" in item.keywords:
                item.add_marker(skip_perf)

    if os.environ.get("PRAISONAI_ALLOW_NETWORK") != "1":
        skip_net = pytest.mark.skip(
            reason="Network tests disabled. Set PRAISONAI_ALLOW_NETWORK=1 to enable."
        )
        for item in items:
            if "network" in item.keywords:
                item.add_marker(skip_net)


def pytest_collection_finish(session):
    """Keep the collected tests out of the garbage collector's full passes.

    The whole suite has more than 24,000 tests. A full pass over them stops every
    thread for one to three seconds, so a tool with 0.8 seconds could time out
    although it did nothing wrong. Nothing here is garbage before the run ends.
    """
    gc.collect()
    gc.freeze()


def pytest_sessionfinish(session):
    """Undo the freeze of the run, for a process that goes on after it."""
    gc.unfreeze()


_ALLOWED_HOST_PREFIXES = ("127.", "10.", "192.168.", "169.254.")
_ALLOWED_HOSTS = {"::1", "localhost", "0.0.0.0", ""}


def _is_local(host):
    if not isinstance(host, str):
        return False
    return host in _ALLOWED_HOSTS or host.startswith(_ALLOWED_HOST_PREFIXES)


@pytest.fixture(autouse=True)
def _no_unmarked_network(request, monkeypatch):
    """Fail a unit test that reaches the internet instead of letting it bill.

    Several tests here made real, billed provider calls on every run simply
    because nothing stopped them -- a module-level skipif on key *presence*
    reads as "we have a key, so go ahead" rather than "the operator asked for
    this". Silent egress is the failure mode: the test passes, the bill grows,
    and nobody looks. Anything genuinely needing the network says so with the
    `network` or `live` marker (both gated by env in
    pytest_collection_modifyitems above), and is exempt here.

    Loopback and private ranges stay open, so local servers, fixtures and
    sandboxes are unaffected.
    """
    if request.node.get_closest_marker("network") or request.node.get_closest_marker("live"):
        return
    if os.environ.get("PRAISONAI_ALLOW_NETWORK") == "1":
        return

    import socket

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _blocked(addr):
        host = addr[0] if isinstance(addr, tuple) else addr
        return not _is_local(host)

    def _explain(addr):
        return (
            f"{request.node.nodeid} tried to connect to {addr!r}. Unit tests must "
            "not reach the network: stub the call, or mark the test "
            "@pytest.mark.network (or @pytest.mark.live for a paid provider) so "
            "it is skipped unless explicitly enabled."
        )

    def guarded_connect(self, addr):
        if _blocked(addr):
            raise RuntimeError(_explain(addr))
        return real_connect(self, addr)

    def guarded_connect_ex(self, addr):
        if _blocked(addr):
            raise RuntimeError(_explain(addr))
        return real_connect_ex(self, addr)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)


@pytest.fixture(autouse=True)
def _keep_registered_secrets_per_test():
    """Forget the secrets a test registered, or they mask later tests' output.

    The registry is process-wide: a key such as ``test`` would mask that
    word in every log and artifact that follows.
    """
    def registry():
        return getattr(sys.modules.get("praisonaiagents.secrets"), "redaction_values", set())

    before = set(registry())
    yield
    registry().intersection_update(before)


@pytest.fixture(autouse=True)
def _keep_user_rules_approval_per_test():
    """Undo ``let_user_rules_approve(False)`` after a test that serves an agent.

    ``launch()`` and A2A switch it off for the whole process, as a server
    should. Left off, the user's allow rules answer nothing in later tests.
    """
    def rules():
        return sys.modules.get("praisonaiagents.permissions.user_rules")

    before = getattr(rules(), "_approve", True)
    yield
    if rules() is not None:
        rules().let_user_rules_approve(before)


def _snapshot_tool_registry():
    """Capture the process-global ToolRegistry state without importing it."""
    mod = sys.modules.get("praisonaiagents.tools.registry")
    reg = getattr(mod, "_global_registry", None)
    if reg is None:
        return None
    with reg._lock:
        return (
            reg,
            dict(reg._tools),
            dict(reg._availability_cache),
            dict(reg._availability_last_success),
            reg._discovered,
            reg._discovery_enabled,
            reg._availability_grace,
            reg._availability_cache_ttl,
        )


def _restore_tool_registry(snapshot) -> None:
    """Restore the process-global ToolRegistry to a captured snapshot."""
    mod = sys.modules.get("praisonaiagents.tools.registry")
    if mod is None:
        return
    if snapshot is None:
        current = getattr(mod, "_global_registry", None)
        if current is not None and hasattr(current, "clear"):
            current.clear()
        mod._global_registry = None
        return

    (
        reg,
        tools,
        cache,
        last_success,
        discovered,
        discovery_enabled,
        grace,
        ttl,
    ) = snapshot
    mod._global_registry = reg
    with reg._lock:
        reg._tools.clear()
        reg._tools.update(tools)
        reg._availability_cache.clear()
        reg._availability_cache.update(cache)
        reg._availability_last_success.clear()
        reg._availability_last_success.update(last_success)
        reg._discovered = discovered
        reg._discovery_enabled = discovery_enabled
        reg._availability_grace = grace
        reg._availability_cache_ttl = ttl


@pytest.fixture(autouse=True)
def _keep_registered_tools_per_test():
    """Forget the tools a test registered, or they leak into later tests.

    ``@tool``, ``register_tool()``, and ``get_registry().register()`` all
    mutate the process-global ``ToolRegistry``. Restoring the registry after
    each test stops registered tools, ``clear()`` calls, and availability
    tuning from bleeding across tests in the same worker.
    """
    snapshot = _snapshot_tool_registry()
    try:
        yield
    finally:
        _restore_tool_registry(snapshot)


def clear_warning_registries():
    """Clear every loaded module's ``__warningregistry__``.

    Reads the module's own ``__dict__`` and never calls ``getattr``: a lazy
    module (transformers leaves ~190 behind) answers unknown attributes through
    a module-level ``__getattr__`` that imports the real module. After one
    failed optional import, getattr retried it before every later test and each
    errored at setup -- 500 errors in a full run (T-01).
    """
    import sys
    import types

    for module in list(sys.modules.values()):
        if isinstance(module, types.ModuleType):
            registry = module.__dict__.get("__warningregistry__")
            if registry:
                registry.clear()


@pytest.fixture(autouse=True)
def _clear_warning_registries():
    """Let a test see a warning an earlier test already triggered.

    Python records each (message, category, lineno) it has warned about in the
    emitting module's __warningregistry__ and stays silent thereafter. So a
    test asserting `pytest.warns(DeprecationWarning)` passed alone and failed
    in a full run purely because some earlier test had already tripped the same
    warning -- five tests across test_parameter_naming, test_param_consolidation
    and test_gap_closure behaved that way, with nothing wrong in either the
    test or the code.

    Clearing the registries before each test makes the assertion depend on the
    code under test rather than on what ran before it.
    """
    clear_warning_registries()

    # praisonaiagents.utils.deprecation keeps its own "warn once per process"
    # set (_warned_params) to keep Agent.__init__ off a hot path. That is the
    # right production behaviour, but it means only the FIRST test in a process
    # can ever observe a given parameter deprecation. Clear it too, so these
    # tests assert the code's behaviour rather than their position in the run.
    try:
        from praisonaiagents.utils import deprecation as _deprecation
        _deprecation._warned_params.clear()
    except Exception:  # noqa: BLE001 - never let test setup fail on this
        pass

    yield


@pytest.fixture
def openai_api_key():
    """Get OpenAI API key from environment, skip if not available."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        pytest.skip("OPENAI_API_KEY not set")
    return key


@pytest.fixture
def live_test_enabled():
    """Check if live tests are enabled."""
    if os.environ.get("PRAISONAI_LIVE_TESTS") != "1":
        pytest.skip("Live tests disabled. Set PRAISONAI_LIVE_TESTS=1 to enable.")
    return True


# =============================================================================
# GLOBAL STATE CLEANUP FIXTURES (autouse)
# =============================================================================
# These fixtures prevent test pollution from global mutable state.
# They run automatically before each test to reset shared registries.
# =============================================================================

@pytest.fixture(autouse=True)
def _reset_circuit_breaker_registry():
    """Reset the global circuit breaker registry between tests.
    
    CircuitBreaker._registry is a class-level dict that persists across tests.
    Tests that create circuit breakers pollute the registry for later tests.
    """
    yield
    try:
        from praisonaiagents.llm.circuit_breaker import CircuitBreaker
        CircuitBreaker._registry.clear()
    except (ImportError, AttributeError):
        pass


@pytest.fixture(autouse=True)
def _reset_display_callbacks():
    """Restore display callback dicts between tests.
    
    sync_display_callbacks and async_display_callbacks are module-level dicts
    that get mutated by enable_editor_output() and similar functions.
    Tests that register callbacks pollute the dict for later tests.
    """
    try:
        import praisonaiagents.main as _main
        saved_sync = dict(_main.sync_display_callbacks)
        saved_async = dict(_main.async_display_callbacks)
    except (ImportError, AttributeError):
        yield
        return
    
    yield
    
    _main.sync_display_callbacks.clear()
    _main.sync_display_callbacks.update(saved_sync)
    _main.async_display_callbacks.clear()
    _main.async_display_callbacks.update(saved_async)

@pytest.fixture(autouse=True)
def _reset_module_shadowing():
    """Remove submodules from praisonaiagents namespace after tests to restore __getattr__.
    
    If 'from praisonaiagents.embedding import xyz' is called, Python adds the 'embedding'
    module object to praisonaiagents.__dict__, which overrides the __getattr__ proxy for
    lazy loading. This resets it so proxy tests don't fail mysteriously depending on run order.
    """
    yield
    import sys
    try:
        import praisonaiagents
        # Remove embedding module shadowing
        if hasattr(praisonaiagents, 'embedding') and isinstance(praisonaiagents.embedding, type(sys)):
            delattr(praisonaiagents, 'embedding')
    except (ImportError, AttributeError):
        pass


@pytest.fixture(autouse=True)
def _reset_deprecation_warn_once():
    """Clear the process-wide 'already warned' set before each test.

    warn_deprecated_param keeps a module-level `_warned_params` set so a user
    sees each deprecation once per process rather than on every Agent
    construction. That is right for users and fatal for tests: whichever test
    constructs an Agent with a given deprecated parameter FIRST gets the
    warning, and every later test asserting the same warning sees nothing --
    even inside `warnings.catch_warnings()` with `simplefilter("always")`,
    because the suppression is not the warnings filter.

    That made five tests across three files pass alone and fail in the full
    suite, purely on collection order.
    """
    try:
        from praisonaiagents.utils import deprecation
    except ImportError:
        yield
        return
    deprecation._warned_params.clear()
    yield
    deprecation._warned_params.clear()


@pytest.fixture(autouse=True)
def _release_chroma_clients():
    """Drop ChromaDB's global client cache after each test.

    Chroma caches a System per persist path in
    SharedSystemClient._identifier_to_system, and that cache outlives the
    directory. When a test builds a store under a temp dir and the dir is then
    removed, the cached client -- and its memory-mapped sqlite file -- stays
    alive. A later test that resolves to the same path reuses it and touches a
    mapping whose backing file is gone, which the kernel answers with SIGBUS or
    SIGSEGV rather than an exception.

    That crashed the whole run (exit 138/139) inside an unrelated test under
    pytest-randomly seed 7, and disappeared entirely when tests/unit/knowledge
    was excluded. Clearing the cache costs a client rebuild per knowledge test
    and removes the dangling mapping.
    """
    yield
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
    except Exception:
        return
    try:
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
