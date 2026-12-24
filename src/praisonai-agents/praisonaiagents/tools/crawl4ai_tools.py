"""Crawl4AI web crawling and extraction tools.

Crawl4AI provides async web crawling with JavaScript rendering, content extraction,
and LLM-based data extraction capabilities.

Usage:
    from praisonaiagents.tools import crawl4ai, crawl4ai_extract
    
    # Simple crawl
    result = await crawl4ai("https://example.com")
    print(result["markdown"])
    
    # Extract structured data
    result = await crawl4ai_extract(
        "https://example.com/products",
        schema={"name": "Products", "baseSelector": ".product", ...}
    )
    
    # Or use the class directly
    from praisonaiagents.tools import Crawl4AITools
    tools = Crawl4AITools()
    result = await tools.crawl("https://example.com")
"""

from typing import List, Dict, Any, Optional, Union
import logging
from praisonaiagents._logging import get_logger
import asyncio
from importlib import util

logger = logging.getLogger(__name__)

def _is_safe_crawl_url(url: str) -> bool:
    """Return True when *url* passes SSRF checks for crawling.

    Mirrors ``web_crawl_tools._is_safe_crawl_url`` so every crawl entry point is
    guarded consistently. ``raw://`` inline-HTML inputs bypass the network and
    are exempt. (#4189)
    """
    if isinstance(url, str) and url.startswith("raw://"):
        return True
    from praisonaiagents.tools.url_safety import is_safe_http_url

    return is_safe_http_url(url)


async def _route_guard(route) -> None:
    """Abort a browser request whose http(s) URL fails the SSRF check."""
    url = route.request.url
    if url.startswith(("http://", "https://")) and not await asyncio.to_thread(_is_safe_crawl_url, url):
        await route.abort()
    else:
        await route.fallback()


async def _guard_page(page, context=None, **kwargs):
    """crawl4ai hook: every page request (subresources, meta-refresh and script
    navigations) must pass the SSRF check before the browser sends it."""
    await page.route("**/*", _route_guard)
    return page


def _guard_crawler(crawler):
    """Install :func:`_guard_page` on a crawl4ai crawler and return it.

    HTTP 3xx hops are followed inside the browser without reaching the route
    handler, so results also go through :func:`_refuse_blocked_final`.

    The browser resolves and connects on its own, so its requests cannot all be
    pinned to a checked address: a redirect hop is sent before the final URL is
    checked (its response is not returned). Strict setups should also add a
    network egress rule that blocks internal addresses for the crawler host."""
    crawler.crawler_strategy.set_hook("on_page_context_created", _guard_page)
    return crawler


def _refuse_blocked_final(result):
    """Mark a crawl result failed when its final URL fails the SSRF check."""
    final = getattr(result, "redirected_url", None) or ""
    if final.startswith(("http://", "https://")) and not _is_safe_crawl_url(final):
        result.success = False
        result.error_message = f"URL blocked by SSRF safety check: {final}"
    return result


def _blocked_url_result(url: str) -> Dict[str, Any]:
    """Uniform error payload for a URL rejected by SSRF validation."""
    return {
        "error": f"URL blocked by SSRF safety check: {url}",
        "success": False,
    }


def _check_crawl4ai_available() -> tuple[bool, Optional[str]]:
    """Check if Crawl4AI and its Playwright browser binaries are available.

    Returns:
        Tuple of (is_available, error_message)
    """
    if util.find_spec("crawl4ai") is None:
        return False, (
            "crawl4ai package is not installed. "
            "Install it with: pip install 'praisonaiagents[crawl]'"
        )

    # Check that Playwright browser binaries have been downloaded.
    # `playwright install` is a post-install OS step that pip never runs.
    # We check the standard ms-playwright cache directory directly — no
    # API calls, no process launches, no private internals.
    try:
        import os, pathlib
        ms_pw = pathlib.Path(os.environ.get(
            "PLAYWRIGHT_BROWSERS_PATH",
            pathlib.Path.home() / ".cache" / "ms-playwright"
        ))
        if ms_pw.exists() and not list(ms_pw.glob("chromium-*")):
            return False, (
                "Playwright browsers are not installed.\n"
                "Run this command once to download them:\n"
                "  playwright install chromium\n"
                "Or for Docker/CI: playwright install chromium --with-deps"
            )
        # If ms_pw doesn't exist yet, skip — _get_crawler will catch it.
    except Exception as e:
        # Browser check failed - not critical, _get_crawler will handle it
        get_logger(__name__).debug(f"Browser availability check failed: {e}")

    return True, None


class Crawl4AITools:
    """Crawl4AI web crawling and extraction tools.
    
    Provides methods for:
    - crawl: Basic web crawling with markdown output
    - crawl_many: Crawl multiple URLs concurrently
    - extract_css: Extract data using CSS selectors
    - extract_llm: Extract data using LLM
    
    Example:
        from praisonaiagents.tools import Crawl4AITools
        
        tools = Crawl4AITools()
        result = await tools.crawl("https://example.com")
        print(result["markdown"])
    """
    
    def __init__(
        self,
        headless: bool = True,
        verbose: bool = False,
        browser_type: str = "chromium"
    ):
        """Initialize Crawl4AITools.
        
        Args:
            headless: Run browser in headless mode (default True)
            verbose: Enable verbose logging (default False)
            browser_type: Browser type - "chromium", "firefox", or "webkit"
        """
        self.headless = headless
        self.verbose = verbose
        self.browser_type = browser_type
        self.logger = get_logger(__name__)
        self._crawler = None
    
    async def _get_crawler(self):
        """Get or create AsyncWebCrawler instance."""
        is_available, error = _check_crawl4ai_available()
        if not is_available:
            raise ImportError(error)

        from crawl4ai import AsyncWebCrawler, BrowserConfig

        if self._crawler is None:
            browser_config = BrowserConfig(
                headless=self.headless,
                verbose=self.verbose,
                browser_type=self.browser_type
            )
            self._crawler = _guard_crawler(AsyncWebCrawler(config=browser_config))
            try:
                await self._crawler.start()
            except Exception as e:
                self._crawler = None
                err_str = str(e)
                if "Executable doesn't exist" in err_str or "playwright install" in err_str:
                    raise RuntimeError(
                        "Playwright browser not found. Run:\n"
                        "  playwright install chromium\n"
                        "Then retry. For Docker/CI use:\n"
                        "  playwright install chromium --with-deps"
                    ) from None
                raise

        return self._crawler

    
    async def close(self):
        """Close the crawler and release resources."""
        if self._crawler is not None:
            await self._crawler.close()
            self._crawler = None
    
    async def crawl(
        self,
        url: str,
        word_count_threshold: int = 10,
        css_selector: Optional[str] = None,
        excluded_tags: Optional[List[str]] = None,
        exclude_external_links: bool = False,
        js_code: Optional[Union[str, List[str]]] = None,
        wait_for: Optional[str] = None,
        screenshot: bool = False,
        pdf: bool = False,
        bypass_cache: bool = True
    ) -> Dict[str, Any]:
        """Crawl a single URL and return content.
        
        Args:
            url: The URL to crawl
            word_count_threshold: Minimum words per text block (default 10)
            css_selector: CSS selector to focus on specific content
            excluded_tags: HTML tags to exclude (e.g., ["nav", "footer"])
            exclude_external_links: Remove external links from content
            js_code: JavaScript code to execute before crawling
            wait_for: Wait condition - "css:selector" or "js:() => boolean"
            screenshot: Capture screenshot (base64)
            pdf: Generate PDF
            bypass_cache: Skip cache and fetch fresh content (default True)
            
        Returns:
            Dict with 'markdown', 'html', 'cleaned_html', 'links', 'media', etc.
        """
        if not _is_safe_crawl_url(url):
            self.logger.warning("Crawl4AI crawl blocked unsafe URL: %s", url)
            return _blocked_url_result(url)
        try:
            crawler = await self._get_crawler()
            
            from crawl4ai import CrawlerRunConfig, CacheMode
            
            config = CrawlerRunConfig(
                word_count_threshold=word_count_threshold,
                css_selector=css_selector,
                excluded_tags=excluded_tags or [],
                exclude_external_links=exclude_external_links,
                js_code=js_code,
                wait_for=wait_for,
                screenshot=screenshot,
                pdf=pdf,
                cache_mode=CacheMode.BYPASS if bypass_cache else CacheMode.ENABLED
            )
            
            result = _refuse_blocked_final(await crawler.arun(url=url, config=config))
            
            if not result.success:
                return {"error": f"Crawl failed: {result.error_message}", "success": False}
            
            response = {
                "success": True,
                "url": result.url,
                "markdown": result.markdown.raw_markdown if hasattr(result.markdown, 'raw_markdown') else str(result.markdown),
                "html": result.html,
                "cleaned_html": result.cleaned_html,
                "links": result.links,
                "media": result.media,
                "metadata": result.metadata
            }
            
            if hasattr(result.markdown, 'fit_markdown') and result.markdown.fit_markdown:
                response["fit_markdown"] = result.markdown.fit_markdown
            
            if screenshot and result.screenshot:
                response["screenshot"] = result.screenshot
            
            if pdf and result.pdf:
                response["pdf"] = result.pdf
            
            return response
            
        except Exception as e:
            self.logger.error(f"Crawl4AI crawl error: {e}")
            return {"error": f"Crawl4AI crawl error: {str(e)}", "success": False}
    
    async def crawl_many(
        self,
        urls: List[str],
        word_count_threshold: int = 10,
        css_selector: Optional[str] = None,
        bypass_cache: bool = True,
        stream: bool = False
    ) -> List[Dict[str, Any]]:
        """Crawl multiple URLs concurrently.
        
        Args:
            urls: List of URLs to crawl
            word_count_threshold: Minimum words per text block
            css_selector: CSS selector to focus on specific content
            bypass_cache: Skip cache and fetch fresh content
            stream: If True, returns async generator
            
        Returns:
            List of crawl results
        """
        # Partition while preserving positional correspondence: callers that pair
        # inputs to outputs by index must see blocked entries in their original
        # slot, not moved to the front (#4189).
        safe_urls = []
        for u in urls:
            if not _is_safe_crawl_url(u):
                self.logger.warning("Crawl4AI crawl_many blocked unsafe URL: %s", u)
            else:
                safe_urls.append(u)

        def _ordered(fetched: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
            return [
                fetched.get(u, _blocked_url_result(u))
                if _is_safe_crawl_url(u)
                else _blocked_url_result(u)
                for u in urls
            ]

        if not safe_urls:
            return [_blocked_url_result(u) for u in urls]
        try:
            crawler = await self._get_crawler()
            
            from crawl4ai import CrawlerRunConfig, CacheMode
            
            config = CrawlerRunConfig(
                word_count_threshold=word_count_threshold,
                css_selector=css_selector,
                cache_mode=CacheMode.BYPASS if bypass_cache else CacheMode.ENABLED,
                stream=stream
            )

            fetched: Dict[str, Dict[str, Any]] = {}

            def _record(result) -> None:
                if _refuse_blocked_final(result).success:
                    fetched[result.url] = {
                        "success": True,
                        "url": result.url,
                        "markdown": result.markdown.raw_markdown if hasattr(result.markdown, 'raw_markdown') else str(result.markdown),
                        "html": result.html
                    }
                else:
                    fetched[result.url] = {
                        "success": False,
                        "url": result.url,
                        "error": result.error_message
                    }

            if stream:
                async for result in await crawler.arun_many(safe_urls, config=config):
                    _record(result)
            else:
                for result in await crawler.arun_many(safe_urls, config=config):
                    _record(result)

            return _ordered(fetched)
            
        except Exception as e:
            self.logger.error(f"Crawl4AI crawl_many error: {e}")
            return [{"error": f"Crawl4AI crawl_many error: {str(e)}", "success": False}]
    
    async def extract_css(
        self,
        url: str,
        schema: Dict[str, Any],
        js_code: Optional[Union[str, List[str]]] = None,
        wait_for: Optional[str] = None,
        bypass_cache: bool = True
    ) -> Dict[str, Any]:
        """Extract structured data using CSS selectors.
        
        Args:
            url: The URL to crawl (or "raw://<html>" for raw HTML)
            schema: Extraction schema with baseSelector and fields
            js_code: JavaScript to execute before extraction
            wait_for: Wait condition before extraction
            bypass_cache: Skip cache
            
        Returns:
            Dict with 'data' containing extracted items
            
        Example schema:
            {
                "name": "Products",
                "baseSelector": "div.product",
                "fields": [
                    {"name": "title", "selector": "h2", "type": "text"},
                    {"name": "price", "selector": ".price", "type": "text"},
                    {"name": "link", "selector": "a", "type": "attribute", "attribute": "href"}
                ]
            }
        """
        if not _is_safe_crawl_url(url):
            self.logger.warning("Crawl4AI extract_css blocked unsafe URL: %s", url)
            return _blocked_url_result(url)
        try:
            crawler = await self._get_crawler()
            
            from crawl4ai import CrawlerRunConfig, CacheMode
            from crawl4ai.extraction_strategy import JsonCssExtractionStrategy
            
            extraction_strategy = JsonCssExtractionStrategy(schema, verbose=self.verbose)
            
            config = CrawlerRunConfig(
                extraction_strategy=extraction_strategy,
                js_code=js_code,
                wait_for=wait_for,
                cache_mode=CacheMode.BYPASS if bypass_cache else CacheMode.ENABLED
            )
            
            result = _refuse_blocked_final(await crawler.arun(url=url, config=config))
            
            if not result.success:
                return {"error": f"Extraction failed: {result.error_message}", "success": False}
            
            import json
            try:
                data = json.loads(result.extracted_content) if result.extracted_content else []
            except json.JSONDecodeError:
                data = result.extracted_content
            
            return {
                "success": True,
                "url": result.url,
                "data": data,
                "count": len(data) if isinstance(data, list) else 1
            }
            
        except Exception as e:
            self.logger.error(f"Crawl4AI extract_css error: {e}")
            return {"error": f"Crawl4AI extract_css error: {str(e)}", "success": False}
    
    async def extract_llm(
        self,
        url: str,
        instruction: str,
        schema: Optional[Dict[str, Any]] = None,
        provider: str = "openai/gpt-6-luna",
        api_token: Optional[str] = None,
        js_code: Optional[Union[str, List[str]]] = None,
        wait_for: Optional[str] = None,
        bypass_cache: bool = True
    ) -> Dict[str, Any]:
        """Extract structured data using LLM.
        
        Args:
            url: The URL to crawl
            instruction: Instructions for the LLM on what to extract
            schema: Optional Pydantic-style JSON schema for structured output
            provider: LLM provider string (e.g., "openai/gpt-6-luna", "ollama/llama3.3")
            api_token: API token for the provider (uses env var if not provided)
            js_code: JavaScript to execute before extraction
            wait_for: Wait condition before extraction
            bypass_cache: Skip cache
            
        Returns:
            Dict with 'data' containing extracted content
        """
        if not _is_safe_crawl_url(url):
            self.logger.warning("Crawl4AI extract_llm blocked unsafe URL: %s", url)
            return _blocked_url_result(url)
        try:
            crawler = await self._get_crawler()
            
            import os
            from crawl4ai import CrawlerRunConfig, CacheMode, LLMConfig
            from crawl4ai.extraction_strategy import LLMExtractionStrategy
            
            # Get API token from env if not provided
            if api_token is None and "openai" in provider.lower():
                api_token = os.environ.get("OPENAI_API_KEY")
            
            llm_config = LLMConfig(provider=provider, api_token=api_token)
            
            # Older crawl4ai versions always send a temperature, which GPT-6 Luna
            # refuses unless its reasoning is off.
            from praisonaiagents.llm.model_capabilities import is_gpt6_luna_model
            strategy_kwargs = {}
            if is_gpt6_luna_model(provider):
                strategy_kwargs["extra_args"] = {
                    "reasoning_effort": "none",
                    "allowed_openai_params": ["reasoning_effort"],
                    # A LiteLLM whose model list predates Luna refuses it anyway.
                    "drop_params": True,
                }
            
            extraction_strategy = LLMExtractionStrategy(
                llm_config=llm_config,
                schema=schema,
                extraction_type="schema" if schema else "block",
                instruction=instruction,
                verbose=self.verbose,
                **strategy_kwargs
            )
            
            config = CrawlerRunConfig(
                extraction_strategy=extraction_strategy,
                js_code=js_code,
                wait_for=wait_for,
                cache_mode=CacheMode.BYPASS if bypass_cache else CacheMode.ENABLED
            )
            
            result = _refuse_blocked_final(await crawler.arun(url=url, config=config))
            
            if not result.success:
                return {"error": f"LLM extraction failed: {result.error_message}", "success": False}
            
            import json
            try:
                data = json.loads(result.extracted_content) if result.extracted_content else None
            except json.JSONDecodeError:
                data = result.extracted_content
            
            return {
                "success": True,
                "url": result.url,
                "data": data
            }
            
        except Exception as e:
            self.logger.error(f"Crawl4AI extract_llm error: {e}")
            return {"error": f"Crawl4AI extract_llm error: {str(e)}", "success": False}

# Standalone async functions for easy access

async def crawl4ai(
    url: str,
    css_selector: Optional[str] = None,
    js_code: Optional[str] = None,
    wait_for: Optional[str] = None,
    screenshot: bool = False
) -> Dict[str, Any]:
    """Crawl a URL and return markdown content.
    
    Args:
        url: The URL to crawl
        css_selector: CSS selector to focus on specific content
        js_code: JavaScript to execute before crawling
        wait_for: Wait condition - "css:selector" or "js:() => boolean"
        screenshot: Capture screenshot
        
    Returns:
        Dict with 'markdown', 'html', 'links', 'media', etc.
        
    Example:
        result = await crawl4ai("https://example.com")
        print(result["markdown"])
    """
    is_available, error = _check_crawl4ai_available()
    if not is_available:
        logger.error(error)
        return {"error": error, "success": False}
    
    tools = Crawl4AITools()
    try:
        result = await tools.crawl(
            url=url,
            css_selector=css_selector,
            js_code=js_code,
            wait_for=wait_for,
            screenshot=screenshot
        )
        return result
    finally:
        await tools.close()

async def crawl4ai_many(
    urls: List[str],
    css_selector: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Crawl multiple URLs concurrently.
    
    Args:
        urls: List of URLs to crawl
        css_selector: CSS selector to focus on specific content
        
    Returns:
        List of crawl results
        
    Example:
        results = await crawl4ai_many(["https://example.com", "https://example.org"])
    """
    is_available, error = _check_crawl4ai_available()
    if not is_available:
        logger.error(error)
        return [{"error": error, "success": False}]
    
    tools = Crawl4AITools()
    try:
        return await tools.crawl_many(urls=urls, css_selector=css_selector)
    finally:
        await tools.close()

async def crawl4ai_extract(
    url: str,
    schema: Dict[str, Any],
    js_code: Optional[str] = None,
    wait_for: Optional[str] = None
) -> Dict[str, Any]:
    """Extract structured data using CSS selectors.
    
    Args:
        url: The URL to crawl
        schema: Extraction schema with baseSelector and fields
        js_code: JavaScript to execute before extraction
        wait_for: Wait condition before extraction
        
    Returns:
        Dict with 'data' containing extracted items
        
    Example:
        schema = {
            "name": "Products",
            "baseSelector": "div.product",
            "fields": [
                {"name": "title", "selector": "h2", "type": "text"},
                {"name": "price", "selector": ".price", "type": "text"}
            ]
        }
        result = await crawl4ai_extract("https://example.com/products", schema)
    """
    is_available, error = _check_crawl4ai_available()
    if not is_available:
        logger.error(error)
        return {"error": error, "success": False}
    
    tools = Crawl4AITools()
    try:
        return await tools.extract_css(
            url=url,
            schema=schema,
            js_code=js_code,
            wait_for=wait_for
        )
    finally:
        await tools.close()

async def crawl4ai_llm_extract(
    url: str,
    instruction: str,
    schema: Optional[Dict[str, Any]] = None,
    provider: str = "openai/gpt-6-luna"
) -> Dict[str, Any]:
    """Extract data using LLM.
    
    Args:
        url: The URL to crawl
        instruction: Instructions for the LLM
        schema: Optional JSON schema for structured output
        provider: LLM provider (default "openai/gpt-6-luna")
        
    Returns:
        Dict with 'data' containing extracted content
        
    Example:
        result = await crawl4ai_llm_extract(
            "https://example.com/about",
            instruction="Extract company name, founding year, and description"
        )
    """
    is_available, error = _check_crawl4ai_available()
    if not is_available:
        logger.error(error)
        return {"error": error, "success": False}
    
    tools = Crawl4AITools()
    try:
        return await tools.extract_llm(
            url=url,
            instruction=instruction,
            schema=schema,
            provider=provider
        )
    finally:
        await tools.close()

# Synchronous wrappers for convenience

def crawl4ai_sync(
    url: str,
    css_selector: Optional[str] = None,
    js_code: Optional[str] = None,
    wait_for: Optional[str] = None
) -> Dict[str, Any]:
    """Synchronous version of crawl4ai.
    
    Args:
        url: The URL to crawl
        css_selector: CSS selector to focus on specific content
        js_code: JavaScript to execute
        wait_for: Wait condition
        
    Returns:
        Dict with crawl results
    """
    from ..utils.async_bridge import run_coroutine_from_any_context
    return run_coroutine_from_any_context(crawl4ai(url, css_selector, js_code, wait_for), timeout=None)

def crawl4ai_extract_sync(
    url: str,
    schema: Dict[str, Any],
    js_code: Optional[str] = None
) -> Dict[str, Any]:
    """Synchronous version of crawl4ai_extract.
    
    Args:
        url: The URL to crawl
        schema: Extraction schema
        js_code: JavaScript to execute
        
    Returns:
        Dict with extracted data
    """
    from ..utils.async_bridge import run_coroutine_from_any_context
    return run_coroutine_from_any_context(crawl4ai_extract(url, schema, js_code), timeout=None)

if __name__ == "__main__":
    # Example usage
    async def main():
        print("=" * 60)
        print("Crawl4AI Tools - Example Usage")
        print("=" * 60)
        
        is_available, error = _check_crawl4ai_available()
        if not is_available:
            print(f"\nCrawl4AI is not available: {error}")
            print("\nTo use Crawl4AI tools:")
            print("1. Install the package: pip install crawl4ai")
            print("2. Run setup: crawl4ai-setup")
        else:
            print("Crawl4AI is available!")
            
            # Example crawl
            print("\n1. Basic Crawl")
            print("-" * 30)
            result = await crawl4ai("https://example.com")
            if result.get("success"):
                print(f"URL: {result['url']}")
                print(f"Markdown length: {len(result.get('markdown', ''))}")
                print(f"Links found: {len(result.get('links', {}).get('internal', []))}")
            else:
                print(f"Error: {result.get('error')}")
            
            print("\n" + "=" * 60)
            print("Demonstration Complete")
            print("=" * 60)
    
    asyncio.run(main())
