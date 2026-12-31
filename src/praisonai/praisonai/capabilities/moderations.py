"""
Moderations Capabilities Module

Provides content moderation functionality via LiteLLM.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Optional, Union, List, Any, Dict

from ._request import call_kwargs


@dataclass
class ModerationResult:
    """Result from content moderation."""
    flagged: bool
    categories: Dict[str, bool] = field(default_factory=dict)
    category_scores: Dict[str, float] = field(default_factory=dict)
    model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_mapping(raw: Any) -> Dict[str, Any]:
    """Convert a moderation categories or category_scores payload into a plain dict."""
    if raw is None or isinstance(raw, (bool, int, float, str, bytes, list, tuple, set)):
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    for method_name in ("model_dump", "dict", "to_dict"):
        dumper = getattr(raw, method_name, None)
        if callable(dumper):
            try:
                dumped = dumper(by_alias=True)
            except TypeError:
                try:
                    dumped = dumper()
                except TypeError:
                    continue
            if isinstance(dumped, Mapping):
                return dict(dumped)
    if is_dataclass(raw) and not isinstance(raw, type):
        return {f.name: getattr(raw, f.name) for f in fields(raw)}
    return {
        name: value
        for name in dir(raw)
        if not name.startswith("_")
        and not callable(value := getattr(raw, name, None))
    }


def _to_results(
    response: Any, model: str, metadata: Optional[Dict[str, Any]]
) -> List[ModerationResult]:
    results = []
    raw_results = _get(response, 'results')
    if not raw_results:
        return results
    for item in raw_results:
        results.append(ModerationResult(
            flagged=bool(_get(item, 'flagged', False)),
            categories=_to_mapping(_get(item, 'categories')),
            category_scores=_to_mapping(_get(item, 'category_scores')),
            model=model,
            metadata=metadata or {},
        ))
    return results


def moderate(
    input: Union[str, List[str]],
    model: str = "omni-moderation-latest",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> List[ModerationResult]:
    """
    Check content for policy violations.
    
    Args:
        input: Text or list of texts to moderate
        model: Model name (e.g., "text-moderation-latest", "text-moderation-stable")
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        List of ModerationResult objects
        
    Example:
        >>> results = moderate("Some text to check")
        >>> if results[0].flagged:
        ...     print("Content flagged!")
    """
    import litellm

    response = litellm.moderation(**call_kwargs(
        {'input': input, 'model': model, 'timeout': timeout},
        {'api_key': api_key, 'api_base': api_base},
        kwargs, metadata,
    ))
    return _to_results(response, model, metadata)


async def amoderate(
    input: Union[str, List[str]],
    model: str = "omni-moderation-latest",
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> List[ModerationResult]:
    """
    Async: Check content for policy violations.
    
    See moderate() for full documentation.
    """
    import litellm

    response = await litellm.amoderation(**call_kwargs(
        {'input': input, 'model': model, 'timeout': timeout},
        {'api_key': api_key, 'api_base': api_base},
        kwargs, metadata,
    ))
    return _to_results(response, model, metadata)
