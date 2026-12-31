import pytest
import os
import socketserver
import sys
import asyncio
import warnings
import gc
from unittest.mock import Mock, patch

# ``shutdown()`` returns only after ``serve_forever`` finishes its current poll,
# 0.5 seconds by default, and every test with a local stub server waits for it.
socketserver.BaseServer.serve_forever.__defaults__ = (0.01,)



def pytest_configure(config):
    """Register custom markers to avoid warnings."""
    # litellm fetches its model-cost map from a remote GitHub URL at import
    # time (litellm/__init__.py). Under the network guard that outbound call is
    # blocked, so any unit test that freshly imports litellm (e.g. constructing
    # an LLM) fails with NetworkBlockedError. Force litellm to use its bundled
    # local cost map so imports stay fully offline. Set before any test module
    # imports litellm; skip if the environment already opts in to live network.
    if os.environ.get('PRAISONAI_ALLOW_NETWORK') != '1' and os.environ.get('PRAISONAI_LIVE_TESTS') != '1':
        os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

    config.pluginmanager.import_plugin("tests._pytest_plugins.test_gating")
    config.pluginmanager.import_plugin("tests._pytest_plugins.network_guard")
    config.addinivalue_line("markers", "real: Test requires real API keys")
    config.addinivalue_line("markers", "integration: Integration test")
    config.addinivalue_line("markers", "network: Test requires network access")
    config.addinivalue_line("markers", "e2e: End-to-end test")
    config.addinivalue_line("markers", "provider_anthropic: Anthropic provider test")
    config.addinivalue_line("markers", "provider_openai: OpenAI provider test")
    config.addinivalue_line("markers", "provider_google: Google provider test")
    config.addinivalue_line("markers", "local_service: Test requires local service")
    config.addinivalue_line("markers", "offline: Fully mocked - opt out of provider/network auto-marking")
    config.addinivalue_line("markers", "allow_sleep: Allow real sleep in test")
    config.addinivalue_line("markers", "slow: Slow running test")
    config.addinivalue_line("markers", "xdist_group: Group for xdist parallelization")
    config.addinivalue_line("markers", "no_session_isolation: Disable session isolation")
    config.addinivalue_line("markers", "unit: Unit test")
    config.addinivalue_line("markers", "flaky: Flaky test")


    
# Suppress aiohttp unclosed session warnings during tests
warnings.filterwarnings("ignore", message="Unclosed client session")
warnings.filterwarnings("ignore", message="Unclosed connector")

@pytest.fixture(scope="function")
def event_loop():
    """Create a function-scoped event loop for async tests.
    
    This matches pytest.ini's asyncio_default_fixture_loop_scope=function.
    Required for fixtures that use async operations.
    """
    policy = asyncio.DefaultEventLoopPolicy()
    loop = policy.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()



@pytest.fixture(autouse=True)
def _reset_framework_availability_cache():
    """Drop the process-global optional-framework availability memo per test.

    ``praisonai_code._framework_availability`` memoises answers in a module-global
    ``_cache``. Without per-test invalidation, an answer computed while a test has
    stubbed ``importlib.util.find_spec`` / ``importlib.metadata.distribution`` leaks
    into later tests in the same process. The process-default framework adapter
    registry keeps a second memo (``_avail_cache``) fed from the same probe via
    ``adapter.is_available()``, so a stubbed answer can outlive its patch there too.
    Reset both before and after each test so a stubbed answer never outlives the
    patch that produced it.
    """
    def _invalidate():
        try:
            from praisonai_code import _framework_availability
        except ImportError:
            pass
        else:
            _framework_availability.invalidate()
        try:
            from praisonai.framework_adapters.registry import get_default_registry
        except ImportError:
            pass
        else:
            get_default_registry().invalidate_availability()

    _invalidate()
    yield
    _invalidate()


@pytest.fixture(autouse=True)
def cleanup_async_resources():
    """Collect newly unreachable cycles after each test without touching its event loop."""
    yield
    # Scan newly allocated objects. The automatic collector handles older
    # generations without rescanning the entire suite's live heap per test.
    gc.collect(0)


@pytest.fixture(autouse=True)
def _keep_registered_secrets_per_test():
    """Forget the secrets a test registered, or they mask later tests' output.

    The registry is process-wide: a key such as ``test`` would mask that
    word in every log that follows.
    """
    def registry():
        return getattr(sys.modules.get("praisonaiagents.secrets"), "redaction_values", set())

    before = set(registry())
    yield
    registry().intersection_update(before)


# Correct paths for src/praisonai/tests/conftest.py
# Go up 3 levels to reach root (tests -> praisonai -> src -> root)
_agents_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'praisonai-agents')
if os.path.exists(_agents_path) and _agents_path not in sys.path:
    sys.path.insert(0, _agents_path)

# Go up 2 levels to reach src, then to praisonai
_wrapper_path = os.path.join(os.path.dirname(__file__), '..')
if os.path.exists(_wrapper_path) and _wrapper_path not in sys.path:
    sys.path.insert(0, _wrapper_path)

@pytest.fixture
def mock_llm_response():
    """Mock LLM response for testing."""
    return {
        'choices': [{'message': {'content': 'Test response from LLM'}}]
    }

@pytest.fixture
def sample_agent_config():
    """Sample agent configuration for testing."""
    return {
        'name': 'TestAgent',
        'role': 'Test Specialist',
        'goal': 'Perform testing tasks',
        'backstory': 'An expert testing agent',
        'llm': {
            'model': 'gpt-6-luna',
            'api_key': 'test-key'
        }
    }

@pytest.fixture
def sample_task_config():
    """Sample task configuration for testing."""
    return {
        'name': 'test_task',
        'description': 'A test task',
        'expected_output': 'Test output'
    }

@pytest.fixture
def mock_vector_store():
    """Mock vector store for RAG testing."""
    with patch('chromadb.Client') as mock_client:
        mock_collection = Mock()
        mock_collection.query.return_value = {
            'documents': [['Sample document content']],
            'metadatas': [[{'source': 'test.pdf'}]]
        }
        mock_client.return_value.get_or_create_collection.return_value = mock_collection
        yield mock_client

@pytest.fixture
def mock_duckduckgo():
    """Mock DuckDuckGo search for testing."""
    try:
        import duckduckgo_search  # noqa: F401 - Check if available
    except ImportError:
        pytest.skip("duckduckgo_search not installed")
    
    with patch('duckduckgo_search.DDGS') as mock_ddgs:
        mock_instance = mock_ddgs.return_value
        mock_instance.text.return_value = [
            {
                'title': 'Test Result 1',
                'href': 'https://example.com/1',
                'body': 'Test content 1'
            },
            {
                'title': 'Test Result 2', 
                'href': 'https://example.com/2',
                'body': 'Test content 2'
            }
        ]
        yield mock_ddgs



@pytest.fixture
def temp_directory(tmp_path):
    """Create a temporary directory for testing."""
    return tmp_path

@pytest.fixture(autouse=True)
def setup_test_environment(request):
    """Setup test environment before each test.

    For non-live unit/mock tests, fills missing provider API keys with placeholders
    so imports and guardrails do not crash. Keys already present in the environment
    (e.g. from ~/.bashrc or CI secrets) are never overwritten.
    """
    # Only set test API keys for non-real tests
    # Real tests (marked with @pytest.mark.real) should use actual environment variables
    is_real_test = False
    
    # Check if this test is marked as a real test, network test, or provider test
    if hasattr(request, 'node') and hasattr(request.node, 'iter_markers'):
        for marker in request.node.iter_markers():
            if marker.name in ('real', 'network', 'e2e') or marker.name.startswith('provider_'):
                is_real_test = True
                break
    
    # Also check if the test file is in the integration/live/e2e directory
    if hasattr(request, 'fspath') and request.fspath:
        test_path = str(request.fspath)
        if '/integration/' in test_path or '\\integration\\' in test_path:
            is_real_test = True
        if '/live/' in test_path or '\\live\\' in test_path:
            is_real_test = True
        if '/e2e/' in test_path or '\\e2e\\' in test_path:
            is_real_test = True
    
    # Store original values to restore later
    original_values = {}
    
    if not is_real_test:
        # Placeholder keys only where unset — preserves keys from the parent shell
        # (e.g. ~/.bashrc / ~/.zshrc) so local agentic unit tests can call real APIs.
        test_keys = {
            'OPENAI_API_KEY': 'test-key',
            'ANTHROPIC_API_KEY': 'test-key',
            'GOOGLE_API_KEY': 'test-key',
            'GEMINI_API_KEY': 'test-key',
            'XAI_API_KEY': 'test-key',
            'GROQ_API_KEY': 'test-key',
            'COHERE_API_KEY': 'test-key',
        }

        for key, value in test_keys.items():
            original_values[key] = os.environ.get(key)
            # Only set placeholder when the key is absent (preserves explicit empty strings)
            if key not in os.environ:
                os.environ[key] = value
    
    yield
    
    # Cleanup after test - restore original values
    if not is_real_test:
        for key, original_value in original_values.items():
            if original_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original_value


@pytest.fixture(autouse=True)
def fast_sleep(request, monkeypatch):
    """
    Replace time.sleep and asyncio.sleep with near-instant versions for unit tests.
    
    This fixture is automatically applied to all tests but can be disabled by:
    - Marking the test with @pytest.mark.allow_sleep
    - Marking the test with @pytest.mark.integration, @pytest.mark.e2e, or @pytest.mark.local_service
    - Marking the test with @pytest.mark.flaky
    """
    # Check if test should use real sleep
    if hasattr(request, 'node') and hasattr(request.node, 'iter_markers'):
        for marker in request.node.iter_markers():
            if marker.name in ('allow_sleep', 'integration', 'e2e', 'local_service', 'flaky'):
                return  # Don't patch sleep for these tests
    
    # Check path-based exclusions
    if hasattr(request, 'fspath') and request.fspath:
        test_path = str(request.fspath)
        if any(p in test_path for p in ['/integration/', '/e2e/', '/live/']):
            return  # Don't patch sleep for integration/e2e/live tests
    
    import time
    import asyncio
    
    # Patch time.sleep to be near-instant (0.001s max)
    original_sleep = time.sleep
    def fast_time_sleep(seconds):
        original_sleep(min(seconds, 0.001))
    monkeypatch.setattr(time, 'sleep', fast_time_sleep)
    
    # Patch asyncio.sleep to be near-instant
    original_async_sleep = asyncio.sleep
    async def fast_async_sleep(seconds):
        await original_async_sleep(min(seconds, 0.001))
    monkeypatch.setattr(asyncio, 'sleep', fast_async_sleep) 
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call":
        report.duration = call.stop - call.start

def pytest_report_teststatus(report, config):
    """Add duration to the test status output if it's a call report."""
    if hasattr(report, 'wasxfail'):
        return None  # keep pytest's xfailed/xpassed status, not "skipped"
    if report.when == 'call':
        duration = getattr(report, 'duration', 0)
        category, short, verbose = '', '', ''
        if report.passed:
            category = 'passed'
        elif report.failed:
            category = 'failed'
        elif report.skipped:
            category = 'skipped'
        
        if category:
            return category, short, f"{report.outcome.upper()} ({duration:.4f}s)"
    return None


@pytest.fixture(autouse=True)
def _keep_user_rules_approval_per_test():
    """Undo ``let_user_rules_approve(False)``, which a server sets for its whole process."""
    from praisonaiagents.permissions import user_rules

    before = user_rules.user_rules_approve()
    yield
    user_rules.let_user_rules_approve(before)
