"""
Reader Adapters for PraisonAI.

Provides concrete implementations of ReaderProtocol:
- TextReader: Plain text files
- MarkItDownReader: Uses markitdown for documents
- DirectoryReader: Reads all files in a directory
- AutoReader: Automatic file type detection and routing
"""

import os
import glob as glob_module
import logging
import importlib.util
import threading
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Reader plugins are loaded once. ``register_default_readers`` resets the flag
# when it adds a default, because the registry is then new or was cleared.
# Re-entrant, because a plugin may itself read a file while it is imported.
_PLUGIN_LOCK = threading.RLock()
_plugins_loaded = False

# Lazy import flags
_MARKITDOWN_AVAILABLE = None
_LLAMA_INDEX_AVAILABLE = None


def _check_markitdown():
    """Check if markitdown is available."""
    global _MARKITDOWN_AVAILABLE
    if _MARKITDOWN_AVAILABLE is None:
        _MARKITDOWN_AVAILABLE = importlib.util.find_spec("markitdown") is not None
    return _MARKITDOWN_AVAILABLE


def _check_llama_index():
    """Check if llama_index is available."""
    global _LLAMA_INDEX_AVAILABLE
    if _LLAMA_INDEX_AVAILABLE is None:
        _LLAMA_INDEX_AVAILABLE = importlib.util.find_spec("llama_index") is not None
    return _LLAMA_INDEX_AVAILABLE


class TextReader:
    """Simple text file reader."""
    
    name: str = "text"
    supported_extensions: List[str] = ["txt", "text", "log"]
    
    def load(
        self, 
        source: str, 
        *, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Load a text file."""
        from praisonaiagents.knowledge.readers import Document
        
        try:
            with open(source, 'r', encoding='utf-8') as f:
                content = f.read()
            
            doc_metadata = metadata or {}
            doc_metadata.update({
                "source": source,
                "filename": os.path.basename(source),
                "file_type": "text"
            })
            
            return [Document(content=content, metadata=doc_metadata)]
        except Exception as e:
            logger.error(f"Failed to read text file {source}: {e}")
            return []
    
    def can_handle(self, source: str) -> bool:
        """Check if this reader can handle the source."""
        ext = os.path.splitext(source)[1].lower().lstrip(".")
        return ext in self.supported_extensions


class MarkItDownReader:
    """Reader using markitdown for document conversion."""
    
    name: str = "markitdown"
    supported_extensions: List[str] = [
        "pdf", "doc", "docx", "ppt", "pptx", "xls", "xlsx",
        "html", "htm", "md", "markdown", "csv", "json", "xml",
        "jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp",
        "mp3", "wav", "ogg", "m4a", "flac"
    ]
    
    def __init__(self):
        self._converter = None
    
    @property
    def converter(self):
        """Lazy load markitdown converter."""
        if self._converter is None:
            if not _check_markitdown():
                raise ImportError(
                    "markitdown is required for document conversion. "
                    "Install with: pip install markitdown"
                )
            from markitdown import MarkItDown
            self._converter = MarkItDown()
        return self._converter
    
    def load(
        self, 
        source: str, 
        *, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Load a document using markitdown."""
        from praisonaiagents.knowledge.readers import Document
        
        try:
            result = self.converter.convert(source)
            content = result.text_content
            
            if not content:
                logger.warning(f"No content extracted from {source}")
                return []
            
            doc_metadata = metadata or {}
            doc_metadata.update({
                "source": source,
                "filename": os.path.basename(source),
                "file_type": os.path.splitext(source)[1].lower().lstrip(".")
            })
            
            return [Document(content=content, metadata=doc_metadata)]
        except Exception as e:
            logger.error(f"Failed to convert document {source}: {e}")
            return []
    
    def can_handle(self, source: str) -> bool:
        """Check if this reader can handle the source."""
        ext = os.path.splitext(source)[1].lower().lstrip(".")
        return ext in self.supported_extensions and _check_markitdown()


def _ensure_readers_registered() -> None:
    """Idempotently wire the default readers into the core registry at call time.

    The composite readers (Directory/Glob/Auto) delegate to the core reader
    registry. Because this module no longer registers on import (to keep imports
    side-effect free), we ensure the defaults are present the first time a
    composite reader actually runs — the wrapper does its heavy wiring at call
    time, not import time. Safe to call repeatedly (registry.register is a
    keyed upsert on the process-wide singleton).

    Reader plugins are added after the defaults. This is the only place that
    scans for them, so a launch that reads no files does not pay for the scan.
    """
    global _plugins_loaded
    from praisonaiagents.knowledge.readers import get_reader_registry

    registry = get_reader_registry()
    with _PLUGIN_LOCK:
        if registry.get("text") is None:
            register_default_readers()
        if not _plugins_loaded:
            # Set first, so that a plugin that reads a file on import does not
            # start a second scan. Other threads wait for the lock.
            _plugins_loaded = True
            _register_reader_plugins(registry)


def _register_reader_plugins(registry) -> None:
    """Add the readers that installed packages declare in ``praisonai.readers``.

    Existing names and file extensions are kept, so a plugin cannot replace a
    built-in reader or one that the application registered.
    """
    from praisonai._registry import PluginRegistry

    # Reserved even when the defaults are absent, which happens when the
    # application registered only its own "text" reader.
    built_in = (TextReader, MarkItDownReader, DirectoryReader, GlobReader, URLReader, AutoReader)
    reserved_names = {reader.name for reader in built_in}
    # "" would claim every file without an extension.
    reserved_extensions = {"", *TextReader.supported_extensions, *MarkItDownReader.supported_extensions}

    plugins = PluginRegistry(entry_point_group="praisonai.readers")
    for name in plugins.list_names():
        if name in reserved_names or name in registry.list_readers():
            logger.debug("Reader plugin %r skipped: the name is already in use", name)
            continue
        try:
            reader_class = plugins.resolve(name)
            declared = getattr(reader_class, "supported_extensions", None) or []
            if isinstance(declared, str):
                raise TypeError("supported_extensions must be a list, not a string")
            taken = reserved_extensions.union(registry.list_extensions())
            extensions = [ext for ext in declared if ext.lower().lstrip(".") not in taken]
            registry.register(name, reader_class, extensions)
        except Exception as e:
            logger.warning("Reader plugin %r skipped: %s", name, e)


class DirectoryReader:
    """Reader for directories - recursively reads all files."""
    
    name: str = "directory"
    supported_extensions: List[str] = []  # Handles directories, not extensions
    
    def __init__(self, recursive: bool = True, exclude_patterns: Optional[List[str]] = None):
        self.recursive = recursive
        self.exclude_patterns = exclude_patterns or [
            "*.pyc", "__pycache__", ".git", ".svn", "node_modules",
            "*.egg-info", ".env", ".venv", "venv"
        ]
    
    def load(
        self, 
        source: str, 
        *, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Load all files from a directory."""
        from praisonaiagents.knowledge.readers import get_reader_registry

        _ensure_readers_registered()
        if not os.path.isdir(source):
            logger.error(f"Not a directory: {source}")
            return []
        
        documents = []
        registry = get_reader_registry()
        
        # Walk directory
        if self.recursive:
            for root, dirs, files in os.walk(source):
                # Filter out excluded directories
                dirs[:] = [d for d in dirs if not self._should_exclude(d)]
                
                for file in files:
                    if self._should_exclude(file):
                        continue
                    
                    file_path = os.path.join(root, file)
                    reader = registry.get_for_source(file_path)
                    
                    if reader and reader.name != "directory":
                        file_metadata = (metadata or {}).copy()
                        file_metadata["parent_dir"] = source
                        loaded_docs = reader.load(file_path, metadata=file_metadata)
                        documents.extend(loaded_docs)
        else:
            for file in os.listdir(source):
                if self._should_exclude(file):
                    continue
                
                file_path = os.path.join(source, file)
                if os.path.isfile(file_path):
                    reader = registry.get_for_source(file_path)
                    if reader and reader.name != "directory":
                        file_metadata = (metadata or {}).copy()
                        file_metadata["parent_dir"] = source
                        docs = reader.load(file_path, metadata=file_metadata)
                        documents.extend(docs)
        
        return documents
    
    def can_handle(self, source: str) -> bool:
        """Check if this reader can handle the source."""
        return os.path.isdir(source)
    
    def _should_exclude(self, name: str) -> bool:
        """Check if a file/directory should be excluded."""
        import fnmatch
        for pattern in self.exclude_patterns:
            if fnmatch.fnmatch(name, pattern):
                return True
        return False


class GlobReader:
    """Reader for glob patterns."""
    
    name: str = "glob"
    supported_extensions: List[str] = []
    
    def load(
        self, 
        source: str, 
        *, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Load files matching a glob pattern."""
        from praisonaiagents.knowledge.readers import get_reader_registry

        _ensure_readers_registered()
        documents = []
        registry = get_reader_registry()
        
        for file_path in glob_module.glob(source, recursive=True):
            if os.path.isfile(file_path):
                reader = registry.get_for_source(file_path)
                if reader and reader.name not in ("glob", "directory"):
                    file_metadata = (metadata or {}).copy()
                    file_metadata["glob_pattern"] = source
                    docs = reader.load(file_path, metadata=file_metadata)
                    documents.extend(docs)
        
        return documents
    
    def can_handle(self, source: str) -> bool:
        """Check if this is a glob pattern."""
        return "*" in source or "?" in source or "[" in source


class URLReader:
    """Reader for URLs (HTML pages)."""
    
    name: str = "url"
    supported_extensions: List[str] = []
    
    def load(
        self, 
        source: str, 
        *, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Load content from a URL."""
        from praisonaiagents.knowledge.readers import Document
        
        from praisonaiagents.tools.url_safety import safe_fetch

        try:
            # Pinned to the checked address; every redirect hop re-checked.
            response = safe_fetch(source, timeout=30)
            response.raise_for_status()
            content = response.text
            
            # Try to extract text from HTML
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(content, 'html.parser')
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                content = soup.get_text(separator='\n', strip=True)
            except ImportError:
                # Fall back to raw content
                pass
            
            doc_metadata = metadata or {}
            doc_metadata.update({
                "source": source,
                "url": source,
                "file_type": "html"
            })
            
            return [Document(content=content, metadata=doc_metadata)]
        except Exception as e:
            logger.error(f"Failed to fetch URL {source}: {e}")
            return []
    
    def can_handle(self, source: str) -> bool:
        """Check if this is a URL."""
        return source.startswith(("http://", "https://"))


class AutoReader:
    """
    Automatic reader that detects source type and routes to appropriate reader.
    
    Selection policy:
    1. If LlamaIndex reader is installed + supports the type → use it
    2. Else if MarkItDown supports → use it
    3. Else use simple built-in reader
    """
    
    name: str = "auto"
    supported_extensions: List[str] = []  # Handles everything
    
    def load(
        self, 
        source: str, 
        *, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Load from any source type."""
        from praisonaiagents.knowledge.readers import get_reader_registry, detect_source_kind

        _ensure_readers_registered()
        registry = get_reader_registry()
        source_kind = detect_source_kind(source)
        
        # Route based on source kind
        if source_kind == "url":
            reader = registry.get("url")
        elif source_kind == "directory":
            reader = registry.get("directory")
        elif source_kind == "glob":
            reader = registry.get("glob")
        elif source_kind == "file":
            # Find best reader for file type
            reader = registry.get_for_source(source)
            if reader and reader.name == "auto":
                # Avoid infinite recursion - use markitdown or text
                ext = os.path.splitext(source)[1].lower().lstrip(".")
                if ext in MarkItDownReader.supported_extensions and _check_markitdown():
                    reader = registry.get("markitdown")
                else:
                    reader = registry.get("text")
        else:
            # Unknown - try markitdown then text
            if _check_markitdown():
                reader = registry.get("markitdown")
            else:
                reader = registry.get("text")
        
        if reader:
            return reader.load(source, metadata=metadata)
        
        logger.warning(f"No reader found for source: {source}")
        return []
    
    def can_handle(self, source: str) -> bool:
        """AutoReader can handle anything."""
        return True


def register_default_readers():
    """Register all default readers with the registry.

    An installed package can add its own reader through the entry-point group
    ``praisonai.readers``. In the ``pyproject.toml`` of that package::

        [project.entry-points."praisonai.readers"]
        epub = "my_package:EpubReader"

    The class follows ``ReaderProtocol`` (``name``, ``supported_extensions``,
    ``load()``, ``can_handle()``) and is created without arguments. Import heavy
    libraries inside ``load()``. A name or a file extension that is already
    registered is kept. This function does not look for plugins;
    ``AutoReader``, ``DirectoryReader`` and ``GlobReader`` do so when they first
    load something.
    """
    global _plugins_loaded
    from praisonaiagents.knowledge.readers import get_reader_registry

    registry = get_reader_registry()

    # Preserve any existing entry: an application (or a multi-tenant host) may
    # have already registered a custom reader under a built-in name. Wiring the
    # wrapper defaults must never silently replace it, so register only names
    # that are not already present.
    existing = set(registry.list_readers())

    def _register(name, factory, extensions=None):
        if name not in existing:
            registry.register(name, factory, extensions)

    # Register text reader
    _register("text", TextReader, ["txt", "text", "log"])

    # Register markitdown reader
    _register("markitdown", MarkItDownReader, MarkItDownReader.supported_extensions)

    # Register directory reader
    _register("directory", DirectoryReader)

    # Register glob reader
    _register("glob", GlobReader)

    # Register URL reader
    _register("url", URLReader)

    # Register auto reader
    _register("auto", AutoReader)

    if len(registry.list_readers()) > len(existing):
        _plugins_loaded = False

    logger.debug("Registered default readers")


# NOTE: No auto-registration at import time. Registering into the core-SDK
# global singleton as an import side effect violates the "core stays
# lightweight, wrapper does the heavy work at call time" principle and breaks
# multi-tenant runtimes / tests. Callers wire these into the SDK registry
# explicitly (see ``praisonai.adapters.register_default_adapters``), e.g.::
#
#     from praisonai.adapters.readers import register_default_readers
#     register_default_readers()
