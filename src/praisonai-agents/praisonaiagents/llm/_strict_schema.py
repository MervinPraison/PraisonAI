"""JSON schemas in the form that OpenAI's strict structured outputs accept."""
from copy import deepcopy
from typing import Any, Dict


def strict_schema(schema: Dict[str, Any], *, close_maps: bool = True) -> Dict[str, Any]:
    """Return a copy of ``schema`` in which every object is closed and requires all its properties.

    A strict request with an open object is refused with a 400. ``close_maps=False`` leaves an
    object alone that says itself which extra keys it takes, such as ``Dict[str, int]``.
    """
    schema = deepcopy(schema)
    _close_objects(schema, close_maps)
    return schema


def _close_objects(schema: Any, close_maps: bool) -> None:
    if not isinstance(schema, dict):
        return
    if schema.get("type") == "object":
        if close_maps or schema.get("additionalProperties") in (None, False):
            schema["additionalProperties"] = False
        if "properties" in schema:
            schema["required"] = list(schema["properties"])
    for key in ("properties", "$defs", "definitions"):
        if isinstance(schema.get(key), dict):
            for part in schema[key].values():
                _close_objects(part, close_maps)
    for key in ("anyOf", "allOf"):
        for part in schema.get(key) or ():
            _close_objects(part, close_maps)
    _close_objects(schema.get("items"), close_maps)
