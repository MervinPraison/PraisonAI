"""Unified web search tool with automatic fallback across multiple providers.

This module provides a single `search_web` function that automatically tries
multiple search providers in order, falling back to the next if one fails.

Default Search Provider Priority:
1. Tavily (requires TAVILY_API_KEY + tavily-python)
2. Brave (requires BRAVE_API_KEY + requests)
3. Exa (requires EXA_API_KEY + exa_py)
4. You.com (requires YDC_API_KEY + youdotcom)
5. Context.dev (requires CONTEXT_DEV_API_KEY + requests)
6. DuckDuckGo (requires ddgs package, no API key)
7. SearxNG (requires requests + running SearxNG instance)

Parallel Search MCP is available when explicitly selected.

Usage:
    from praisonaiagents.tools import search_web
    
    # Simple search - automatically uses best available provider
    results = search_web("AI news 2024")
    
    # With max results
    results = search_web("Python tutorials", max_results=10)
"""

from typing import List, Dict, Any, Optional
from praisonaiagents._logging import get_logger
import os
import json
from importlib import util

logger = get_logger(__name__)

DEFAULT_SEARXNG_URL = "http://localhost:32768/search"
PARALLEL_SEARCH_MCP_URL = "https://search.parallel.ai/mcp"
PARALLEL_SEARCH_TIMEOUT_SECONDS = 30
PARALLEL_MAX_RESPONSE_BYTES = 1_000_000
PARALLEL_MAX_RESULTS = 10
PARALLEL_MAX_TITLE_CHARS = 256
PARALLEL_MAX_URL_CHARS = 2048
PARALLEL_MAX_SNIPPET_CHARS = 1200

def _check_tavily() -> tuple[bool, Optional[str]]:
    """Check if Tavily is available."""
    if util.find_spec("tavily") is None:
        return False, "tavily-python package not installed"
    if not os.environ.get("TAVILY_API_KEY"):
        return False, "TAVILY_API_KEY not set"
    return True, None

def _check_exa() -> tuple[bool, Optional[str]]:
    """Check if Exa is available."""
    if util.find_spec("exa_py") is None:
        return False, "exa_py package not installed"
    if not os.environ.get("EXA_API_KEY"):
        return False, "EXA_API_KEY not set"
    return True, None

def _check_youdotcom() -> tuple[bool, Optional[str]]:
    """Check if You.com is available."""
    if util.find_spec("youdotcom") is None:
        return False, "youdotcom package not installed"
    if not os.environ.get("YDC_API_KEY"):
        return False, "YDC_API_KEY not set"
    return True, None

def _check_duckduckgo() -> tuple[bool, Optional[str]]:
    """Check if DuckDuckGo is available."""
    if util.find_spec("ddgs") is None:
        return False, "ddgs package not installed"
    return True, None

def _check_brave() -> tuple[bool, Optional[str]]:
    """Check if Brave Search is available."""
    if not os.environ.get("BRAVE_API_KEY"):
        return False, "BRAVE_API_KEY not set"
    if util.find_spec("requests") is None:
        return False, "requests package not installed"
    return True, None

def _check_context() -> tuple[bool, Optional[str]]:
    """Check if Context.dev Search is available."""
    if not (os.environ.get("CONTEXT_DEV_API_KEY") or os.environ.get("CONTEXT_API_KEY")):
        return False, "CONTEXT_DEV_API_KEY not set"
    if util.find_spec("requests") is None:
        return False, "requests package not installed"
    return True, None

def _check_searxng() -> tuple[bool, Optional[str]]:
    """Check if SearxNG is available."""
    if util.find_spec("requests") is None:
        return False, "requests package not installed"
    return True, None

def _check_parallel() -> tuple[bool, Optional[str]]:
    """Check if compatible Streamable HTTP MCP support is installed."""
    try:
        from praisonaiagents.mcp.mcp_http_stream import streamablehttp_client
    except ImportError:
        streamablehttp_client = None
    if streamablehttp_client is None:
        return False, "install praisonaiagents[parallel-search] for Streamable HTTP MCP support"
    from inspect import signature
    if "httpx_client_factory" not in signature(streamablehttp_client).parameters:
        return False, "install praisonaiagents[parallel-search] for bounded Streamable HTTP support"
    return True, None

def _truncate_parallel_text(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    if len(text) > limit:
        return text[:limit - 1] + "…"
    return text

def _search_parallel(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Search with the keyless Parallel Search MCP endpoint."""
    result_limit = max(0, min(int(max_results), PARALLEL_MAX_RESULTS))
    if result_limit == 0:
        return []

    from importlib.metadata import PackageNotFoundError, version
    from praisonaiagents.mcp import MCP

    # Keep this project-level so attribution aggregates across installations.
    # Fall back gracefully when dist metadata is unavailable (source checkouts,
    # vendored/frozen installs) instead of crashing the whole search path.
    try:
        package_version = version("praisonaiagents")
    except PackageNotFoundError:
        package_version = "unknown"
    headers = {"User-Agent": f"praisonaiagents/{package_version}"}
    with MCP(
        PARALLEL_SEARCH_MCP_URL,
        timeout=PARALLEL_SEARCH_TIMEOUT_SECONDS,
        allowed_tools=["web_search"],
        headers=headers,
        max_response_bytes=PARALLEL_MAX_RESPONSE_BYTES,
    ) as client:
        search_tool = next(
            (tool for tool in client.get_tools() if getattr(tool, "__name__", None) == "web_search"),
            None,
        )
        if search_tool is None:
            raise RuntimeError("Parallel Search MCP did not expose web_search")
        response = search_tool(objective=query, search_queries=[query])

    if not isinstance(response, str):
        raise ValueError("Parallel Search MCP returned a non-text response")
    if response.startswith("Error:"):
        raise RuntimeError(response)
    payload = json.loads(response)
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError("Parallel Search MCP returned an invalid response shape")
    raw_results = payload["results"]
    if not isinstance(raw_results, list):
        raise ValueError("Parallel Search MCP returned an invalid results list")

    results = []
    for result in raw_results:
        if not isinstance(result, dict):
            continue
        url = result.get("url")
        if not isinstance(url, str) or not url or len(url) > PARALLEL_MAX_URL_CHARS:
            continue
        excerpts = result.get("excerpts", [])
        if isinstance(excerpts, str):
            excerpts = [excerpts]
        if not isinstance(excerpts, list):
            excerpts = []
        snippet = " ".join(
            excerpt.strip() for excerpt in excerpts
            if isinstance(excerpt, str) and excerpt.strip()
        )
        results.append({
            "title": _truncate_parallel_text(result.get("title", ""), PARALLEL_MAX_TITLE_CHARS),
            "url": url,
            "snippet": _truncate_parallel_text(snippet, PARALLEL_MAX_SNIPPET_CHARS),
            "provider": "parallel",
        })
        if len(results) >= result_limit:
            break
    return results

def _search_tavily(query: str, max_results: int = 5, search_depth: str = "basic", raw_content: bool = False) -> List[Dict[str, Any]]:
    """Search using Tavily."""
    from tavily import TavilyClient
    
    client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    depth = os.environ.get("TAVILY_SEARCH_DEPTH", search_depth).lower()
    if depth not in ("basic", "advanced"):
        depth = "basic"
    response = client.search(
        query=query, 
        max_results=max_results, 
        search_depth=depth,
        include_raw_content=raw_content
    )
    
    results = []
    for r in response.get("results", []):
        snippet = r.get("raw_content", "") if raw_content else r.get("content", "")
        results.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": snippet,
            "provider": "tavily"
        })
    return results

def _search_exa(query: str, max_results: int = 5, full_text: bool = True) -> List[Dict[str, Any]]:
    """Search using Exa.
    
    Args:
        full_text: True for full page text (more tokens), False for highlights only.
    """
    from exa_py import Exa
    
    client = Exa(os.environ.get("EXA_API_KEY"))
    # Exa.search() takes no text= option, so ask for the page contents through
    # search_and_contents(), as ExaTools does. Highlights are only returned when
    # requested, and text has to be turned off explicitly or the SDK adds its
    # default text request.
    contents = {"text": True} if full_text else {"highlights": True, "text": False}
    response = client.search_and_contents(query=query, num_results=max_results, **contents)
    
    results = []
    for r in response.results:
        snippet = getattr(r, "text", "") if full_text else getattr(r, "highlights", [""])[0] if getattr(r, "highlights", None) else ""
        results.append({
            "title": getattr(r, "title", "") or "",
            "url": r.url,
            "snippet": snippet or "",
            "provider": "exa"
        })
    return results

def _search_youdotcom(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Search using You.com."""
    from youdotcom import You
    
    client = You(api_key_auth=os.environ.get("YDC_API_KEY"))
    response = client.search.unified(query=query, count=max_results)
    
    results = []
    # Handle response object
    if hasattr(response, 'results'):
        web_results = getattr(response.results, 'web', []) or []
        for r in web_results[:max_results]:
            description = getattr(r, "description", "") or ""
            snippets = getattr(r, "snippets", []) or []
            full_snippet = description
            if snippets:
                full_snippet += "\n" + "\n".join(snippets)
                
            results.append({
                "title": getattr(r, "title", "") or "",
                "url": getattr(r, "url", "") or "",
                "snippet": full_snippet.strip(),
                "provider": "youdotcom"
            })
    elif isinstance(response, dict):
        web_results = response.get("results", {}).get("web", [])
        for r in web_results[:max_results]:
            description = r.get("description", "")
            snippets = r.get("snippets", [])
            full_snippet = description
            if snippets:
                full_snippet += "\n" + "\n".join(snippets)
                
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": full_snippet.strip(),
                "provider": "youdotcom"
            })
    return results

def _search_brave(query: str, max_results: int = 5, extra_snippets: bool = True) -> List[Dict[str, Any]]:
    """Search using Brave Search.
    
    Args:
        extra_snippets: Include extra snippets for richer content (True by default).
    """
    import requests
    
    url = "https://api.search.brave.com/res/v1/web/search"
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": os.environ.get("BRAVE_API_KEY")
    }
    params = {
        "q": query, 
        "count": max_results,
        "result_filter": "web"
    }
    
    # search_web checked only the host above against the egress policy, so do not follow a redirect to another one.
    response = requests.get(url, headers=headers, params=params, timeout=10, allow_redirects=False)
    response.raise_for_status()
    if 300 <= response.status_code < 400:
        raise RuntimeError(f"Brave Search answered with a redirect ({response.status_code})")
    data = response.json()
    
    results = []
    for r in data.get("web", {}).get("results", []):
        description = r.get("description", "")
        full_snippet = description
        
        if extra_snippets:
            extra = r.get("extra_snippets", [])
            if extra:
                full_snippet += "\n" + "\n".join(extra)
            
        results.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": full_snippet.strip(),
            "provider": "brave"
        })
    return results

from praisonaiagents.utils.resilience import retry_with_backoff

@retry_with_backoff(retries=3, backoff_in_seconds=1.0, exceptions=(Exception,), jitter_factor=0.25)
def _search_duckduckgo(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Search using DuckDuckGo with retry logic."""
    from .duckduckgo_tools import _search_once
    from .url_safety import egress_policy_active
    
    # ddgs spreads a query over several search engines. Under an egress policy,
    # use only the one whose host _check_provider_egress checked.
    options = {"backend": "duckduckgo"} if egress_policy_active() else {}
    return [{**result, "provider": "duckduckgo"} for result in _search_once(query, max_results, **options)]


def _search_searxng(query: str, max_results: int = 5, searxng_url: Optional[str] = None) -> List[Dict[str, Any]]:
    """Search using SearxNG."""
    from praisonaiagents.tools.url_safety import validate_searxng_url
    from .searxng_tools import _searxng_request
    
    url = searxng_url or os.environ.get("SEARXNG_URL", DEFAULT_SEARXNG_URL)
    if validate_searxng_url(url) is None:
        raise ValueError("SearxNG URL blocked by SSRF policy")
    
    return [{**result, "provider": "searxng"} for result in _searxng_request(url, query, max_results)]


def _search_context(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Search using Context.dev Web Search API."""
    import requests

    if max_results <= 0:
        return []

    api_key = os.environ.get("CONTEXT_DEV_API_KEY") or os.environ.get("CONTEXT_API_KEY")
    if not api_key:
        raise ValueError("CONTEXT_DEV_API_KEY not set")

    url = (
        os.environ.get("CONTEXT_DEV_BASE_URL", "").strip()
        or "https://api.context.dev/v1/search"
    )
    from urllib.parse import urlsplit
    if urlsplit(url).scheme != "https":
        raise ValueError("CONTEXT_DEV_BASE_URL must use https://")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "query": str(query)[:500],
        "index": {"id": "web"},
        "limit": min(int(max_results), 100),
    }

    # search_web checked only the host above against the egress policy, so do not follow a redirect to another one.
    response = requests.post(url, headers=headers, json=payload, timeout=20, allow_redirects=False)
    if 300 <= response.status_code < 400:
        raise RuntimeError(f"Context.dev Search answered with a redirect ({response.status_code})")
    response.raise_for_status()
    data = response.json()

    results = []
    for r in data.get("results", []):
        if not isinstance(r, dict):
            continue
        href = r.get("url") or r.get("href") or ""
        if not href:
            continue
        highlights = r.get("highlights")
        if isinstance(highlights, list) and highlights:
            snippet = "\n".join(str(h) for h in highlights if h)
        else:
            snippet = r.get("description") or r.get("snippet") or r.get("content") or ""
        results.append({
            "title": r.get("title", "") or "",
            "url": href,
            "snippet": str(snippet).strip(),
            "provider": "context",
        })
        if len(results) >= max_results:
            break
    return results

# Provider configuration: (name, check_func, search_func)
SEARCH_PROVIDERS = [
    ("tavily", _check_tavily, _search_tavily),
    ("brave", _check_brave, _search_brave),
    ("exa", _check_exa, _search_exa),
    ("youdotcom", _check_youdotcom, _search_youdotcom),
    ("duckduckgo", _check_duckduckgo, _search_duckduckgo),
    ("searxng", _check_searxng, _search_searxng),
]

SELECTABLE_SEARCH_PROVIDERS = SEARCH_PROVIDERS + [
    ("parallel", _check_parallel, _search_parallel),
    ("context", _check_context, _search_context),
]

# API host each provider sends the query to. SearxNG's comes from its URL.
_PROVIDER_HOSTS = {
    "tavily": "api.tavily.com",
    "brave": "api.search.brave.com",
    "exa": "api.exa.ai",
    "youdotcom": "ydc-index.io",
    "context": "api.context.dev",
    "duckduckgo": "html.duckduckgo.com",
    "parallel": "search.parallel.ai",
}

def _check_provider_egress(provider_name: str, searxng_url: Optional[str] = None) -> None:
    """Raise ``EgressBlockedError`` if the active egress policy refuses the provider."""
    from urllib.parse import urlsplit
    from .url_safety import EgressBlockedError, check_egress_host, egress_policy_active

    if not egress_policy_active():
        return
    host = _PROVIDER_HOSTS.get(provider_name)
    try:
        if provider_name == "searxng":
            host = urlsplit(searxng_url or os.environ.get("SEARXNG_URL", DEFAULT_SEARXNG_URL)).hostname
        elif provider_name == "exa" and os.environ.get("EXA_BASE_URL", "").strip():
            host = urlsplit(os.environ["EXA_BASE_URL"].strip()).hostname
        elif provider_name == "context" and os.environ.get("CONTEXT_DEV_BASE_URL", "").strip():
            host = urlsplit(os.environ["CONTEXT_DEV_BASE_URL"].strip()).hostname
    except (AttributeError, TypeError, ValueError):  # malformed URL: refuse it, so the next provider runs
        host = None
    if not host:
        raise EgressBlockedError(f"API host of {provider_name} is unknown, so the egress policy cannot check it.")
    check_egress_host(host, purpose="web_search")
    if provider_name == "duckduckgo":
        # ddgs falls back to every engine when it does not know the one asked for.
        try:
            from ddgs.engines import ENGINES
        except ImportError:
            ENGINES = {}
        if "duckduckgo" not in ENGINES.get("text", {}):
            raise EgressBlockedError("This ddgs version cannot be limited to DuckDuckGo, as the egress policy requires.")

def search_web(
    query: str,
    max_results: int = 5,
    providers: Optional[List[str]] = None,
    searxng_url: Optional[str] = None,
    search_depth: str = "basic",
    tavily_raw_content: bool = False,
    exa_full_text: bool = True,
    brave_extra_snippets: bool = True,
) -> List[Dict[str, Any]]:
    """Search the web using one or more providers with automatic fallback.
    
    VALID PROVIDER NAMES: tavily, brave, exa, youdotcom, context, duckduckgo, searxng, parallel
    Parallel is opt-in and does not change the existing automatic provider order.
    
    Args:
        query: Search query string
        max_results: Maximum results to return (default: 5)
        providers: Which provider(s) to use. Accepts:
                   - Single string: "tavily" (uses just that provider)
                   - Comma-separated: "tavily, brave" (tries in order, falls back on failure)
                   - List: ["tavily", "brave"] (same as comma-separated)
                   If not specified, tries the default providers in order until one succeeds.
                   Select "parallel" to use the keyless Parallel Search MCP provider.
        
        Provider-specific options (only used by their respective provider):
        - searxng_url: [SearxNG] Custom instance URL
        - search_depth: [Tavily] "basic" (1 credit) or "advanced" (2 credits)
        - tavily_raw_content: [Tavily] Include full page content (default: False for snippets)
        - exa_full_text: [Exa] Full page text (True) vs highlights (False)
        - brave_extra_snippets: [Brave] Include extra snippets (True) for richer content
        
    Returns:
        List of dicts with: title, url, snippet, provider. Returns error dict if all fail.
    """
    from .url_safety import EgressBlockedError

    errors = []
    refused, attempted = False, False
    
    # Valid provider names for reference
    valid_provider_names = [p[0] for p in SELECTABLE_SEARCH_PROVIDERS]
    
    # Check for WEB_SEARCH_PROVIDER env var (set by CLI --web-provider flag)
    if providers is None:
        env_provider = os.environ.get("WEB_SEARCH_PROVIDER")
        if env_provider:
            providers = env_provider
            logger.debug(f"Using provider from WEB_SEARCH_PROVIDER env var: {env_provider}")
    
    # Determine which providers to try
    if providers:
        # Handle string input (LLM might pass "provider1, provider2" instead of list)
        if isinstance(providers, str):
            providers = [p.strip() for p in providers.split(",")]
        
        # Filter to only valid provider names
        provider_order = []
        for name in providers:
            name_lower = name.lower().strip()
            matched = False
            for pname, check_fn, search_fn in SELECTABLE_SEARCH_PROVIDERS:
                if pname == name_lower:
                    provider_order.append((pname, check_fn, search_fn))
                    matched = True
                    break
            if not matched:
                logger.warning(f"Invalid provider '{name}'. Valid providers: {valid_provider_names}")
        
        # If no valid providers specified, fall back to default order
        if not provider_order:
            logger.warning(f"No valid providers in {providers}. Using default order: {valid_provider_names}")
            provider_order = SEARCH_PROVIDERS
    else:
        provider_order = SEARCH_PROVIDERS
    
    for provider_name, check_func, search_func in provider_order:
        # Step 1: Check if provider is available (API key + package)
        is_available, check_error = check_func()
        if not is_available:
            logger.debug(f"Skipping {provider_name}: {check_error}")
            errors.append(f"{provider_name}: {check_error}")
            continue
        
        # Step 2: Never hand the query to a host the egress policy refuses
        try:
            _check_provider_egress(provider_name, searxng_url)
        except EgressBlockedError as e:
            logger.debug(f"Skipping {provider_name}: {e}")
            errors.append(f"{provider_name}: {e}")
            refused = True
            continue
        
        # Step 3: Try to search
        attempted = True
        try:
            logger.debug(f"Trying {provider_name} for query: {query}")
            
            if provider_name == "searxng":
                results = search_func(query, max_results, searxng_url)
            elif provider_name == "tavily":
                results = _search_tavily(query, max_results, search_depth, tavily_raw_content)
            elif provider_name == "exa":
                results = _search_exa(query, max_results, exa_full_text)
            elif provider_name == "brave":
                results = _search_brave(query, max_results, brave_extra_snippets)
            else:
                results = search_func(query, max_results)
            
            if results:
                logger.info(f"search_web: Successfully used {provider_name}")
                return results
            else:
                errors.append(f"{provider_name}: No results returned")
                
        except Exception as e:
            error_msg = f"{provider_name}: {str(e)}"
            logger.debug(f"Search failed with {provider_name}: {e}")
            errors.append(error_msg)
            continue
    
    # All providers failed
    error_summary = "; ".join(errors) if errors else "No search providers available"
    if refused and not attempted:
        logger.error(f"search_web: Refused by the network egress policy - {error_summary}")
        return [{"error": f"Web search blocked: the network egress policy allows no available search provider: {error_summary}"}]
    logger.error(f"search_web: All providers failed - {error_summary}")
    return [{"error": f"All search providers failed: {error_summary}"}]

def get_available_providers() -> List[Dict[str, Any]]:
    """Get list of available search providers and their status.
    
    Returns:
        List of dicts with provider info:
        - name: Provider name
        - available: Whether the provider is ready to use
        - reason: Reason if not available
        
    Example:
        providers = get_available_providers()
        for p in providers:
            print(f"{p['name']}: {'✓' if p['available'] else '✗'} {p.get('reason', '')}")
    """
    result = []
    for name, check_func, _ in SELECTABLE_SEARCH_PROVIDERS:
        is_available, error = check_func()
        result.append({
            "name": name,
            "available": is_available,
            "reason": error if not is_available else None
        })
    return result

if __name__ == "__main__":
    # Example usage and provider status check
    print("=" * 60)
    print("Web Search Tool - Provider Status")
    print("=" * 60)
    
    providers = get_available_providers()
    for p in providers:
        status = "✓ Available" if p["available"] else f"✗ {p['reason']}"
        print(f"  {p['name']:12} {status}")
    
    print("\n" + "=" * 60)
    print("Testing search_web...")
    print("=" * 60)
    
    results = search_web("Python programming", max_results=3)
    if results and "error" not in results[0]:
        print(f"\nFound {len(results)} results using {results[0].get('provider', 'unknown')}:")
        for r in results:
            print(f"\n  Title: {r.get('title', 'N/A')[:50]}...")
            print(f"  URL: {r.get('url', 'N/A')}")
    else:
        print(f"\nSearch failed: {results}")
