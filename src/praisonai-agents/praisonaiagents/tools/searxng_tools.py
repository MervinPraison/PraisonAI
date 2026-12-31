"""SearxNG search functionality.

Usage:
from praisonaiagents.tools import searxng_search
results = searxng_search("AI news")

or 
from praisonaiagents.tools import searxng
results = searxng("AI news")
"""

from typing import List, Dict, Optional
import logging
import os
from importlib import util

logger = logging.getLogger(__name__)

DEFAULT_SEARXNG_URL = "http://localhost:32768/search"


def _resolve_searxng_url(searxng_url: Optional[str] = None) -> str:
    """Return explicit SearxNG URL, ``SEARXNG_URL`` env var, or the default."""
    return (searxng_url or "").strip() or os.environ.get("SEARXNG_URL", "").strip() or DEFAULT_SEARXNG_URL

def _searxng_request(url: str, query: str, max_results: int) -> List[Dict]:
    """Send one search to a URL that passed ``validate_searxng_url``."""
    from praisonaiagents.tools.url_safety import safe_fetch, searxng_allowlist
    
    params = {
        'q': query,
        'format': 'json',
        'engines': 'google,bing,duckduckgo',  # Multiple engines
        'safesearch': '1'  # Safe search enabled
    }
    
    response = safe_fetch(url, params=params, timeout=10, allowlist=searxng_allowlist())
    response.raise_for_status()
    
    # Standardize to PraisonAI format
    return [
        {
            "title": result.get("title", ""),
            "url": result.get("url", ""),
            "snippet": result.get("content", "")
        }
        for result in response.json().get('results', [])[:max_results]
    ]

def searxng_search(
    query: str, 
    max_results: int = 5,
    searxng_url: Optional[str] = None
) -> List[Dict]:
    """Perform an internet search using SearxNG instance.
    
    Args:
        query: Search query string
        max_results: Maximum number of results to return
        searxng_url: SearxNG instance URL (defaults to SEARXNG_URL env var or localhost:32768)
        
    Returns:
        List[Dict]: Search results with title, url, and snippet keys
                   Returns error dict on failure
    """
    # Check if httpx is available
    if util.find_spec("httpx") is None:
        error_msg = "SearxNG search requires httpx package. Install with: pip install httpx"
        logger.error(error_msg)
        return [{"error": error_msg}]
    
    try:
        import httpx
        from praisonaiagents.tools.url_safety import validate_searxng_url
        
        url = _resolve_searxng_url(searxng_url)
        if validate_searxng_url(url) is None:
            error_msg = "SearxNG URL blocked by SSRF policy"
            logger.error(error_msg)
            return [{"error": error_msg}]
        
        return _searxng_request(url, query, max_results)
        
    except httpx.ConnectError:
        error_msg = f"Could not connect to SearxNG at {url}. Ensure SearxNG is running."
        logger.error(error_msg)
        return [{"error": error_msg}]
    except httpx.TimeoutException:
        error_msg = "SearxNG search request timed out"
        logger.error(error_msg)
        return [{"error": error_msg}]
    except httpx.HTTPError as e:
        error_msg = f"SearxNG search request failed: {e}"
        logger.error(error_msg)
        return [{"error": error_msg}]
    except (ValueError, KeyError) as e:
        error_msg = f"Error parsing SearxNG response: {e}"
        logger.error(error_msg)
        return [{"error": error_msg}]

def searxng(query: str, max_results: int = 5, searxng_url: Optional[str] = None) -> List[Dict]:
    """Alias for searxng_search function."""
    return searxng_search(query, max_results, searxng_url)

if __name__ == "__main__":
    # Example usage
    results = searxng_search("Python programming")
    for result in results:
        print(f"\nTitle: {result.get('title')}")
        print(f"URL: {result.get('url')}")
        print(f"Snippet: {result.get('snippet')}")