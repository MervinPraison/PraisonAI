"""Unified web crawling tool with provider fallback.

Similar to search_web, this tool auto-detects available providers and uses the best one.

Provider priority:
1. Tavily Extract (TAVILY_API_KEY) - highest quality
2. Crawl4AI (no API key needed, but requires crawl4ai package)
3. Basic HTTP fetch (fallback, no dependencies)

Usage:
    from praisonaiagents.tools import web_crawl, crawl_web
    
    # Crawl a URL
    content = web_crawl("https://example.com")
    
    # Crawl multiple URLs
    contents = web_crawl(["https://example.com", "https://example.org"])
"""

import os
from praisonaiagents._logging import get_logger
from typing import Any, Dict, List, Optional, Union

logger = get_logger(__name__)

_CRAWL_PROVIDERS = ("tavily", "crawl4ai", "httpx")


def _check_crawl_provider(name: str, *, log_refusal: bool = True) -> tuple[bool, Optional[str]]:
    """Return ``(available, reason)`` for one known crawl provider."""
    from importlib import util

    if name == "tavily":
        if not os.environ.get("TAVILY_API_KEY"):
            return False, "TAVILY_API_KEY not set"
        if util.find_spec("tavily") is None:
            return False, "tavily-python package not installed"
        from .web_search import _provider_refusal
        refusal = _provider_refusal("tavily")
        if refusal:
            if log_refusal:
                logger.warning(refusal)
            return False, refusal
        return True, None
    if name == "crawl4ai":
        if util.find_spec("crawl4ai") is None:
            return False, "crawl4ai package not installed"
        return True, None
    if name == "httpx":
        return True, None
    return False, f"unknown provider {name!r}"


def _get_available_crawl_providers() -> List[str]:
    """Get list of available crawl providers based on installed packages and API keys."""
    return [name for name in _CRAWL_PROVIDERS if _check_crawl_provider(name)[0]]

def _crawl_with_tavily(urls: List[str]) -> List[Dict[str, Any]]:
    """Crawl URLs using Tavily Extract."""
    from tavily import TavilyClient
    
    client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    results = []
    
    for url in urls:
        try:
            response = client.extract(urls=[url])
            if response and response.get("results"):
                result = response["results"][0]
                results.append({
                    "url": url,
                    "content": result.get("raw_content", ""),
                    "title": result.get("title", ""),
                    "provider": "tavily",
                })
            else:
                results.append({
                    "url": url,
                    "content": "",
                    "error": "No content extracted",
                    "provider": "tavily",
                })
        except Exception as e:
            results.append({
                "url": url,
                "content": "",
                "error": str(e),
                "provider": "tavily",
            })
    
    return results

def _crawl_with_crawl4ai(urls: List[str]) -> List[Dict[str, Any]]:
    """Crawl URLs using Crawl4AI."""
    import asyncio
    from crawl4ai import AsyncWebCrawler
    from .crawl4ai_tools import _guard_crawler, _refuse_blocked_final

    async def _crawl_async():
        results = []
        async with _guard_crawler(AsyncWebCrawler()) as crawler:
            for url in urls:
                if not _is_safe_crawl_url(url):
                    results.append({
                        "url": url,
                        "content": "",
                        "error": "URL blocked by SSRF policy",
                        "provider": "crawl4ai",
                    })
                    continue
                try:
                    result = _refuse_blocked_final(await crawler.arun(url=url))
                    if (result.error_message or "").startswith("URL blocked by SSRF"):
                        raise ValueError(result.error_message)
                    results.append({
                        "url": url,
                        "content": result.markdown if hasattr(result, 'markdown') else str(result),
                        "title": result.title if hasattr(result, 'title') else "",
                        "provider": "crawl4ai",
                    })
                except Exception as e:
                    results.append({
                        "url": url,
                        "content": "",
                        "error": str(e),
                        "provider": "crawl4ai",
                    })
        return results
    
    # Run async crawler
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # If we're already in an async context, create a new task
            import concurrent.futures
            from ..trace.context_events import copy_context_to_callable
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(copy_context_to_callable(asyncio.run), _crawl_async())
                return future.result()
        else:
            return loop.run_until_complete(_crawl_async())
    except RuntimeError:
        return asyncio.run(_crawl_async())

def _is_safe_crawl_url(url: str) -> bool:
    """Return True when a URL passes SSRF checks for crawling."""
    from praisonaiagents.tools.url_safety import is_safe_http_url

    return is_safe_http_url(url)


def _fence_for(text: str) -> str:
    """Return a backtick fence long enough to safely wrap ``text``.

    Markdown fenced blocks must use a run of backticks longer than any run that
    appears in the enclosed content, otherwise the content closes the fence
    early. Minimum length is three.
    """
    import re

    longest = 0
    for match in re.finditer(r"`+", text):
        longest = max(longest, len(match.group(0)))
    return "`" * max(3, longest + 1)


def _inline_code(text: str) -> str:
    """Wrap ``text`` as inline code, choosing a delimiter that survives backticks."""
    import re

    longest = 0
    for match in re.finditer(r"`+", text):
        longest = max(longest, len(match.group(0)))
    delim = "`" * (longest + 1)
    if longest:
        # Pad with spaces so a leading/trailing backtick does not merge with the
        # delimiter (CommonMark rule for inline code spans).
        return f"{delim} {text} {delim}"
    return f"{delim}{text}{delim}"


def _html_to_markdown(html: str, base_url: Optional[str] = None) -> tuple:
    """Convert HTML to lightweight Markdown using only the standard library.

    Preserves headings, lists, links (with targets), and fenced code blocks so
    that structure survives the dependency-free fetch path. Returns a tuple of
    ``(markdown, title)``.

    ``base_url`` is used to resolve relative link targets so preserved links
    point at their intended page.
    """
    from html.parser import HTMLParser
    from html import unescape
    import urllib.parse
    import re

    # Sentinel markers wrap fenced code regions so post-processing whitespace
    # cleanup can skip them without altering whitespace-sensitive examples.
    _CODE_OPEN = "\x00CODE_OPEN\x00"
    _CODE_CLOSE = "\x00CODE_CLOSE\x00"

    _MARKUP_KIND = {"a": "a", "strong": "strong", "b": "strong", "em": "em", "i": "em"}

    class _MarkdownParser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.parts: List[str] = []
            self.title = ""
            self._skip_depth = 0
            self._in_title = False
            self._in_pre = 0
            self._in_code = 0
            self._li_depth = 0
            # One entry per open <table> (plus one for stray cells): cells seen
            # in the current row, where that row's output starts, and whether
            # we're inside a cell. Nested tables get their own entry so they
            # don't clobber the outer row.
            self._tables: List[List[Any]] = [[0, 0, False]]
            self._href: Optional[str] = None
            self._link_start: Optional[int] = None
            self._pre_buffer: Optional[List[str]] = None
            self._code_buffer: Optional[List[str]] = None
            self._list_stack: List[Dict[str, Any]] = []
            # For each open <a>/<strong>/<em> (b and i count as strong and em):
            # whether its opener wrote Markdown, so the closer can match it.
            self._markup_open: Dict[str, List[bool]] = {"a": [], "strong": [], "em": []}

        _SKIP_TAGS = {"script", "style", "head", "noscript"}
        _BLOCK_TAGS = {
            "p", "div", "section", "article", "header", "footer", "main",
            "table", "tr", "blockquote", "ul", "ol",
        }

        def _newline(self, count: int = 1) -> None:
            self.parts.append("\n" * count)

        def handle_starttag(self, tag, attrs):
            if tag in self._SKIP_TAGS:
                self._skip_depth += 1
                if tag == "head":
                    # still want <title> inside head
                    self._skip_depth -= 1
                    return
                return
            if self._skip_depth:
                return
            if tag == "title":
                self._in_title = True
                return
            code = self._pre_buffer if self._pre_buffer is not None else self._code_buffer
            kind = _MARKUP_KIND.get(tag)
            if kind:
                self._markup_open[kind].append(code is None)
            if code is not None and (kind or tag == "br"):
                # Markdown markup can't be shown inside code: keep only the
                # text, and turn <br> into the line break it stands for.
                if tag == "br":
                    code.append("\n" if self._pre_buffer is not None else " ")
                return
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                level = int(tag[1])
                self._newline(2)
                self.parts.append("#" * level + " ")
            elif tag == "pre":
                self._in_pre += 1
                if self._in_pre == 1:
                    # Buffer raw text so the closing fence length can be chosen
                    # to be longer than any backtick run inside the block.
                    self._pre_buffer = []
            elif tag == "code":
                self._in_code += 1
                if not self._in_pre and self._code_buffer is None:
                    self._code_buffer = []
            elif tag == "a":
                attr = dict(attrs)
                self._href = attr.get("href")
                self._link_start = len(self.parts)
                self.parts.append("[")
            elif tag in ("ul", "ol"):
                self._list_stack.append({"ordered": tag == "ol", "index": 0})
                self._newline()
            elif tag == "li":
                self._li_depth += 1
                self._newline()
                indent = "  " * (len(self._list_stack) - 1) if self._list_stack else ""
                if self._list_stack and self._list_stack[-1]["ordered"]:
                    self._list_stack[-1]["index"] += 1
                    self.parts.append(f"{indent}{self._list_stack[-1]['index']}. ")
                else:
                    self.parts.append(f"{indent}- ")
            elif tag == "br":
                if not self._li_depth:
                    self._newline()
                else:
                    self.parts.append(" ")
            elif tag in ("strong", "b"):
                self.parts.append("**")
            elif tag in ("em", "i"):
                self.parts.append("*")
            elif tag in ("td", "th"):
                row = self._tables[-1]
                if row[0]:
                    # Separate this cell from the previous one so "<td>Bob</td>
                    # <td>3</td>" doesn't come out as "Bob3". Whitespace between
                    # the cells is dropped so the row stays on one line.
                    i = len(self.parts)
                    while i > row[1] and not self.parts[i - 1].strip():
                        i -= 1
                        self.parts[i] = ""
                    # A closing code fence has to stay on its own line.
                    if i and self.parts[i - 1].endswith(_CODE_CLOSE):
                        self.parts.append("\n| ")
                    else:
                        self.parts.append(" | ")
                row[0] += 1
                row[2] = True
            elif tag in self._BLOCK_TAGS:
                # Inside a list item or table cell, block children (e.g. <p>)
                # must not split the bullet/row from its text; keep them on the
                # same line. Only insert a separating space when the line already
                # has content so we don't produce a double space.
                if tag == "tr":
                    # </td> may be omitted; a new row always closes the cell.
                    self._tables[-1][2] = False
                if self._li_depth or self._tables[-1][2]:
                    if self.parts and not self.parts[-1].endswith((" ", "\n")):
                        self.parts.append(" ")
                else:
                    self._newline(2)
                if tag == "table":
                    self._tables.append([0, len(self.parts), False])
                elif tag == "tr":
                    self._tables[-1][:] = [0, len(self.parts), False]

        def handle_endtag(self, tag):
            if tag in self._SKIP_TAGS and tag != "head":
                if self._skip_depth:
                    self._skip_depth -= 1
                return
            if self._skip_depth:
                return
            if tag == "title":
                self._in_title = False
                return
            kind = _MARKUP_KIND.get(tag)
            if kind:
                opened = self._markup_open[kind]
                if opened:
                    # Close the same way it was opened, even if a code
                    # boundary sits in between.
                    if not opened.pop():
                        return
                elif self._pre_buffer is not None or self._code_buffer is not None:
                    return
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self._newline(2)
            elif tag == "pre":
                if self._in_pre:
                    self._in_pre -= 1
                if self._in_pre == 0 and self._pre_buffer is not None:
                    body = "".join(self._pre_buffer).strip("\n")
                    fence = _fence_for(body)
                    self._newline(2)
                    self.parts.append(f"{_CODE_OPEN}{fence}\n{body}\n{fence}{_CODE_CLOSE}")
                    self._newline(2)
                    self._pre_buffer = None
            elif tag == "code":
                if self._in_code:
                    self._in_code -= 1
                if not self._in_pre and self._code_buffer is not None:
                    self.parts.append(_inline_code("".join(self._code_buffer)))
                    self._code_buffer = None
            elif tag == "a":
                target = self._resolve_href(self._href)
                if target:
                    self.parts.append(f"]({target})")
                else:
                    # no usable href: drop the opening bracket to keep plain text
                    if self._link_start is not None and self._link_start < len(self.parts):
                        self.parts[self._link_start] = ""
                self._href = None
                self._link_start = None
            elif tag in ("ul", "ol"):
                if self._list_stack:
                    self._list_stack.pop()
                self._newline()
            elif tag == "li":
                if self._li_depth:
                    self._li_depth -= 1
            elif tag in ("strong", "b"):
                self.parts.append("**")
            elif tag in ("em", "i"):
                self.parts.append("*")
            elif tag in ("td", "th"):
                self._tables[-1][2] = False
            elif tag in self._BLOCK_TAGS:
                if tag == "table" and len(self._tables) > 1:
                    self._tables.pop()
                elif tag == "tr":
                    self._tables[-1][2] = False
                if self._tables[-1][2]:
                    if self.parts and not self.parts[-1].endswith((" ", "\n")):
                        self.parts.append(" ")
                elif not self._li_depth:
                    self._newline(2)

        def _resolve_href(self, href: Optional[str]) -> Optional[str]:
            if not href:
                return None
            href = href.strip()
            if not href:
                return None
            if base_url:
                try:
                    href = urllib.parse.urljoin(base_url, href)
                except Exception:
                    logger.debug("Could not resolve link %r against %r",
                                 href, base_url, exc_info=True)
            # Escape characters that would prematurely terminate a Markdown link
            # target so the destination stays intact.
            return href.replace(" ", "%20").replace("(", "%28").replace(")", "%29")

        def handle_data(self, data):
            if self._skip_depth:
                return
            if self._in_title:
                self.title += data
                return
            if self._pre_buffer is not None:
                self._pre_buffer.append(data)
            elif self._code_buffer is not None:
                self._code_buffer.append(data)
            else:
                self.parts.append(data)

    parser = _MarkdownParser()
    parser.feed(html)
    parser.close()

    markdown = "".join(parser.parts)

    # Split out fenced code regions so whitespace cleanup never touches them.
    segments = re.split(f"({re.escape(_CODE_OPEN)}.*?{re.escape(_CODE_CLOSE)})", markdown, flags=re.DOTALL)
    rebuilt: List[str] = []
    for segment in segments:
        if segment.startswith(_CODE_OPEN):
            rebuilt.append(segment[len(_CODE_OPEN):-len(_CODE_CLOSE)])
            continue
        # Collapse excessive blank lines and trailing spaces per line (prose only).
        lines = [line.rstrip() for line in segment.split("\n")]
        cleaned: List[str] = []
        blank_run = 0
        for line in lines:
            if line.strip():
                blank_run = 0
                cleaned.append(line)
            else:
                blank_run += 1
                if blank_run <= 2:
                    cleaned.append("")
        rebuilt.append("\n".join(cleaned))

    markdown = "".join(rebuilt).strip()
    return markdown, unescape(parser.title).strip()


# Raw bytes read per page. Only 50,000 characters are returned, so a few MB is
# ample and keeps memory (and HTML parsing) bounded for oversized responses.
_MAX_CRAWL_BYTES = 5 * 1024 * 1024


def _read_capped_httpx(response) -> str:
    """Read at most ``_MAX_CRAWL_BYTES`` from a streamed httpx response."""
    buf = bytearray()
    for chunk in response.iter_bytes(chunk_size=64 * 1024):
        buf += chunk
        if len(buf) >= _MAX_CRAWL_BYTES:
            break
    try:
        return bytes(buf[:_MAX_CRAWL_BYTES]).decode(response.charset_encoding or "utf-8", errors="ignore")
    except LookupError:
        return bytes(buf[:_MAX_CRAWL_BYTES]).decode("utf-8", errors="ignore")


def _crawl_with_httpx(urls: List[str]) -> List[Dict[str, Any]]:
    """Crawl URLs using a basic HTTP fetch."""
    results = []

    for url in urls:
        base_url = url
        try:
            # Pinned to the checked address; every redirect hop re-checked.
            from praisonaiagents.tools import url_safety
            with url_safety.safe_stream(url, timeout=30.0) as response:
                response.raise_for_status()
                content = _read_capped_httpx(response)
                base_url = str(response.url)

            # Convert HTML to structured Markdown using the standard library so
            # headings, lists, links, and code blocks survive on this path.
            try:
                content, title = _html_to_markdown(content, base_url=base_url)
            except Exception:
                # Fall back to the flat-text extraction so the tool never fails.
                import re
                from praisonaiagents.utils.text_spans import remove_tag_spans, remove_tags
                raw = remove_tag_spans(remove_tag_spans(content, "script"), "style")
                title_match = re.search(r'<title[^<>]*>([^<]+)</title>', raw, re.IGNORECASE)
                title = title_match.group(1).strip() if title_match else ""
                content = re.sub(r'\s+', ' ', remove_tags(raw)).strip()

            results.append({
                "url": url,
                "content": content[:50000],  # Limit content size
                "title": title,
                "provider": "httpx",
            })
        except Exception as e:
            results.append({
                "url": url,
                "content": "",
                "error": str(e),
                "provider": "httpx",
            })
    
    return results

def web_crawl(
    urls: Union[str, List[str]],
    provider: Optional[str] = None,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Crawl web pages and extract content.
    
    Auto-detects the best available provider based on installed packages and API keys.
    
    Provider priority:
    1. Tavily Extract (TAVILY_API_KEY) - highest quality
    2. Crawl4AI (no API key needed)
    3. Basic HTTP fetch (fallback)
    
    Args:
        urls: Single URL or list of URLs to crawl
        provider: Optional specific provider to use ('tavily', 'crawl4ai', 'httpx')
        
    Returns:
        Dict or list of dicts with keys: url, content, title, provider, error (if any)
    """
    # Normalize to list
    single_url = isinstance(urls, str)
    if single_url and ',' in urls:
        # LLM may pass comma-separated URLs as a single string
        raw_url_list = [u.strip() for u in urls.split(',') if u.strip()]
        single_url = len(raw_url_list) == 1
    else:
        raw_url_list = [urls] if single_url else urls

    # Validate URLs to prevent SSRF and Local File Read
    url_list = []
    for u in raw_url_list:
        if _is_safe_crawl_url(u):
            url_list.append(u)
        else:
            logger.warning(f"Rejected unsafe crawl URL: {u}")
            
    if not url_list:
        return {"error": "No valid or safe URLs provided. Local and non-http(s) URLs are blocked for security."}

    
    # Get available providers
    available = _get_available_crawl_providers()

    # Honor an explicitly requested provider instead of silently falling back
    if provider is not None and str(provider).strip():
        requested = str(provider).strip().lower()
        if requested not in _CRAWL_PROVIDERS:
            return {
                "error": (
                    f"Unknown crawl provider: {provider!r}. "
                    f"Valid providers: {', '.join(_CRAWL_PROVIDERS)}"
                )
            }
        if requested not in available:
            _, reason = _check_crawl_provider(requested, log_refusal=False)
            detail = f": {reason}" if reason else ""
            return {"error": f"Crawl provider {requested!r} is not available{detail}"}
        selected = requested
    else:
        if not available:
            return {"error": "No crawl providers available"}
        selected = available[0]
    
    logger.debug(f"Using crawl provider: {selected} (available: {available})")
    
    # Crawl with selected provider
    if selected == "tavily":
        results = _crawl_with_tavily(url_list)
    elif selected == "crawl4ai":
        results = _crawl_with_crawl4ai(url_list)
    else:
        results = _crawl_with_httpx(url_list)
    
    return results[0] if single_url else results

# Alias for consistency with search_web naming
crawl_web = web_crawl

def get_available_crawl_providers() -> List[str]:
    """Get list of available crawl providers."""
    return _get_available_crawl_providers()
