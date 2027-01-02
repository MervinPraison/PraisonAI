"""JSON Schema generation utilities for tool parameters.

This module provides a shared utility for converting Python type annotations
to JSON Schema format. It handles complex types like Optional, Union, Literal,
and Enum that were previously collapsed to simple "string" types.

Usage:
    from praisonaiagents.tools.schema import annotation_to_json_schema
    
    schema = annotation_to_json_schema(Optional[int])
    # {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    
    schema = annotation_to_json_schema(Literal["fast", "deep"])
    # {"type": "string", "enum": ["fast", "deep"]}
"""

import collections.abc as _cabc
import contextvars
import dataclasses
import enum
import functools
import inspect
import logging
import re
import sys
import types
import weakref
from typing import Any, Union, Literal, get_origin, get_args, get_type_hints, Callable, Dict, Optional, Set, Tuple

logger = logging.getLogger(__name__)


def resolve_type_hints(func: Any, *, include_extras: bool = False) -> Dict[str, Any]:
    """``get_type_hints(func)``, keeping the hints that resolve when another one does not.

    With postponed annotations, one name that is only imported under
    ``TYPE_CHECKING`` or local to a factory makes ``get_type_hints()`` raise for
    the whole function. The tool must still offer every parameter, so each
    annotation is then resolved on its own and the ones that fail are left out.
    """
    try:
        return get_type_hints(func, include_extras=include_extras)
    except Exception as e:  # noqa: BLE001 - evaluates the author's annotations
        logger.debug("Could not resolve every type hint of %r: %s", getattr(func, "__name__", func), e)
    try:
        annotations = dict(getattr(func, "__annotations__", None) or {})
    except Exception:  # noqa: BLE001 - lazy annotations may raise on access
        return {}
    if not annotations:
        return {}
    try:
        unwrapped = inspect.unwrap(func)
    except ValueError:
        unwrapped = func
    globalns = getattr(unwrapped, "__globals__", None)
    if globalns is None:
        module = sys.modules.get(getattr(unwrapped, "__module__", None) or "")
        globalns = getattr(module, "__dict__", None)
    if globalns is None:
        globalns = {}

    def probe():
        """Holds one annotation at a time."""

    hints: Dict[str, Any] = {}
    for name, annotation in annotations.items():
        probe.__annotations__ = {name: annotation}
        try:
            hints.update(get_type_hints(probe, globalns=globalns, include_extras=include_extras))
        except Exception as e:  # noqa: BLE001
            logger.debug("Type hint %r of %r is left out: %s", name, getattr(func, "__name__", func), e)
    return hints


def annotation_to_json_schema(annotation: Any) -> dict:
    """Convert Python type annotation to JSON Schema format.
    
    Handles:
    - Basic types (str, int, float, bool)
    - Optional[T] -> {"anyOf": [T schema, {"type": "null"}]}
    - Union[T1, T2] or T1 | T2 -> {"anyOf": [T1 schema, T2 schema]}
    - Literal["a", "b"] -> {"type": "string", "enum": ["a", "b"]}
    - Enum subclasses -> {"type": "string", "enum": [e.value for e in MyEnum]}
    - List[T] -> {"type": "array", "items": T schema}
    - Dict[K, V] -> {"type": "object", "additionalProperties": V schema}
    
    Args:
        annotation: Python type annotation to convert
        
    Returns:
        dict: JSON Schema representation
    """
    # Handle None type
    if annotation is type(None):
        return {"type": "null"}
    
    # Get typing origin and args
    origin = get_origin(annotation)
    args = get_args(annotation)
    
    # Handle Union types (including Optional[T] which is Union[T, None])
    if origin is Union or origin is types.UnionType:
        schemas = [annotation_to_json_schema(arg) for arg in args]
        
        # Check if this is Optional[T] (Union[T, None])
        null_schemas = [s for s in schemas if s == {"type": "null"}]
        non_null_schemas = [s for s in schemas if s != {"type": "null"}]
        
        if null_schemas and len(non_null_schemas) == 1:
            # This is Optional[T] - simplified format
            return {"anyOf": [non_null_schemas[0], {"type": "null"}]}
        else:
            # General Union type
            return {"anyOf": schemas}
    
    # Handle Literal types
    if origin is Literal or (hasattr(annotation, '__origin__') and 
                           str(annotation.__origin__).endswith('Literal')):
        # Infer type from literal values if all are the same type
        values = list(args)
        if values:
            types_seen = set(type(v) for v in values)
            if len(types_seen) == 1:
                single_type = next(iter(types_seen))
                type_map = {str: "string", int: "integer", float: "number", bool: "boolean"}
                if single_type in type_map:
                    return {"type": type_map[single_type], "enum": values}
        # Mixed types or non-primitive - use enum without type constraint
        return {"enum": values}
    
    # Handle Enum subclasses
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        # Infer type from enum values if all are the same type
        values = [e.value for e in annotation]
        if values:
            types_seen = set(type(v) for v in values)
            if len(types_seen) == 1:
                single_type = next(iter(types_seen))
                type_map = {str: "string", int: "integer", float: "number", bool: "boolean"}
                if single_type in type_map:
                    return {"type": type_map[single_type], "enum": values}
        # Mixed types or non-primitive - use enum without type constraint
        return {"enum": values}
    
    # Handle List types
    if origin is list:
        if args:
            items_schema = annotation_to_json_schema(args[0])
            return {"type": "array", "items": items_schema}
        else:
            return {"type": "array"}

    # Handle other sequence/set-like containers (tuple, set, Sequence, ...)
    if origin in _ARRAY_TYPES or annotation in _ARRAY_TYPES:
        if annotation == Tuple[()] or annotation == tuple[()]:
            return {"type": "array", "maxItems": 0}
        item_args = [a for a in args if a is not Ellipsis]
        if origin is tuple and item_args and Ellipsis not in args:
            # Fixed-length tuple. prefixItems is not accepted by every provider
            # (e.g. strict mode), so items stay a union; casting is positional.
            positional = [annotation_to_json_schema(a) for a in item_args]
            schema = {"type": "array",
                      "items": positional[0] if len(positional) == 1 else {"anyOf": positional},
                      "minItems": len(item_args), "maxItems": len(item_args)}
        else:
            schema = {"type": "array"}
            if item_args:
                schema["items"] = annotation_to_json_schema(item_args[0])
        if origin in _SET_TYPES or annotation in _SET_TYPES:
            schema["uniqueItems"] = True
        return schema

    # Handle Mapping types
    if origin in _MAPPING_TYPES or annotation in _MAPPING_TYPES:
        if len(args) >= 2:
            return {"type": "object", "additionalProperties": annotation_to_json_schema(args[1])}
        return {"type": "object"}

    # Handle Pydantic models, dataclasses and TypedDicts
    if isinstance(annotation, type):
        if hasattr(annotation, "model_json_schema"):
            schema = _inline_refs(annotation.model_json_schema())
            schema.pop("title", None)
            return schema
        if dataclasses.is_dataclass(annotation) or hasattr(annotation, "__required_keys__"):
            return _object_schema_from_hints(annotation)
    
    # Handle Dict types
    if origin is dict:
        if len(args) >= 2:
            value_schema = annotation_to_json_schema(args[1])
            return {"type": "object", "additionalProperties": value_schema}
        else:
            return {"type": "object"}
    
    # Handle basic types
    type_map = {
        str: "string",
        int: "integer", 
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null"
    }
    
    return {"type": type_map.get(annotation, "string")}


_SET_TYPES = (set, frozenset, _cabc.Set, _cabc.MutableSet)
_ARRAY_TYPES = (tuple, _cabc.Sequence, _cabc.MutableSequence, _cabc.Iterable,
                _cabc.Collection) + _SET_TYPES
_MAPPING_TYPES = (_cabc.Mapping, _cabc.MutableMapping)


# Classes currently being expanded, so recursive types stop at a plain object
_EXPANDING: contextvars.ContextVar = contextvars.ContextVar("_schema_expanding", default=frozenset())


def _inline_refs(schema: dict) -> dict:
    """Inline local ``$defs`` refs so nested models and Enums keep their fields.

    A recursive reference stops at a plain object.
    """
    defs = schema.get("$defs") or {}

    schema_maps = {"properties", "patternProperties", "dependentSchemas"}
    schema_lists = {"allOf", "anyOf", "oneOf", "prefixItems"}
    schema_values = {
        "additionalProperties", "contains", "contentSchema", "else", "if",
        "items", "not", "propertyNames", "then", "unevaluatedItems", "unevaluatedProperties",
    }

    def walk(node, seen):
        if not isinstance(node, dict):
            return node
        fields = {key: value for key, value in node.items() if key != "$defs"}
        ref = fields.get("$ref")
        resolved = {}
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref[len("#/$defs/"):].replace("~1", "/").replace("~0", "~")
            resolved = (
                {"type": "object"} if name in seen or name not in defs
                else walk(defs[name], seen | {name})
            )
            fields.pop("$ref")
        for key, value in fields.items():
            if key in schema_maps:
                fields[key] = {name: walk(subschema, seen) for name, subschema in value.items()}
            elif key in schema_lists:
                fields[key] = [walk(subschema, seen) for subschema in value]
            elif key in schema_values:
                fields[key] = walk(value, seen)
        return {**resolved, **fields}

    return walk(schema, frozenset())


def _object_schema_from_hints(cls: type) -> dict:
    """Build an object schema for a dataclass or TypedDict from its type hints."""
    expanding = _EXPANDING.get()
    if cls in expanding:
        return {"type": "object"}
    hints = get_type_hints(cls)
    if dataclasses.is_dataclass(cls):
        # fields() already drops ClassVar/InitVar; keep only constructor inputs
        fields = [f for f in dataclasses.fields(cls) if f.init]
        names = [f.name for f in fields]
        required = [
            f.name for f in fields
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        ]
    else:
        names = list(hints)
        required_keys = set(getattr(cls, "__required_keys__", ()))
        # __required_keys__ can be wrong under postponed annotations; trust markers
        for k, v in get_type_hints(cls, include_extras=True).items():
            marker = getattr(get_origin(v), "_name", None)
            if marker == "Required":
                required_keys.add(k)
            elif marker == "NotRequired":
                required_keys.discard(k)
        required = [k for k in names if k in required_keys]
    token = _EXPANDING.set(expanding | {cls})
    try:
        properties = {k: annotation_to_json_schema(hints[k]) for k in names}
    finally:
        _EXPANDING.reset(token)
    schema = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def fix_array_schemas(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively fix array schemas by adding a missing 'items' attribute.

    Ensures compatibility with strict OpenAI-style function-calling providers
    which require array types to specify the type of items they contain. Also
    normalises nested ``properties``, ``items``, ``additionalProperties`` and
    ``anyOf``/``oneOf``/``allOf`` schema constructs. The original is not mutated.

    Args:
        schema: The schema dictionary to fix

    Returns:
        dict: The fixed schema
    """
    if not isinstance(schema, dict):
        return schema

    fixed_schema = schema.copy()

    if fixed_schema.get("type") == "array" and "items" not in fixed_schema:
        fixed_schema["items"] = {"type": "string"}

    if "properties" in fixed_schema and isinstance(fixed_schema["properties"], dict):
        fixed_properties = {}
        for prop_name, prop_schema in fixed_schema["properties"].items():
            if isinstance(prop_schema, dict):
                fixed_properties[prop_name] = fix_array_schemas(prop_schema)
            else:
                fixed_properties[prop_name] = prop_schema
        fixed_schema["properties"] = fixed_properties

    if "items" in fixed_schema and isinstance(fixed_schema["items"], dict):
        fixed_schema["items"] = fix_array_schemas(fixed_schema["items"])

    if isinstance(fixed_schema.get("additionalProperties"), dict):
        fixed_schema["additionalProperties"] = fix_array_schemas(
            fixed_schema["additionalProperties"]
        )

    for key in ("anyOf", "oneOf", "allOf"):
        if key in fixed_schema and isinstance(fixed_schema[key], list):
            fixed_schema[key] = [fix_array_schemas(s) for s in fixed_schema[key]]

    return fixed_schema


def get_parameter_requirements(sig: inspect.Signature, param_name: str) -> bool:
    """Determine if a parameter is required based on its signature.
    
    A parameter is required if it has no default value. ``Optional[T]``
    only says the value may be ``None``; without a default the call still
    fails when the argument is left out, so it stays required.
    
    Args:
        sig: Function signature
        param_name: Parameter name to check
        
    Returns:
        bool: True if parameter is required
    """
    param = sig.parameters.get(param_name)
    if not param:
        return False
    
    return param.default is inspect.Parameter.empty


_DEFAULT_TYPES = (bool, int, float, str, list, dict)
_UNTYPED_WARNED: Set[str] = set()


def _type_from_default(param: inspect.Parameter) -> Any:
    """Schema type for an unannotated parameter, read from its default (D-14).

    ``n=3`` is an integer, not a string. ``None`` or no default says nothing,
    so the caller keeps its own fallback.
    """
    default = param.default
    if default is inspect.Parameter.empty or default is None:
        return None
    kind = type(default)
    if kind in _DEFAULT_TYPES:
        return kind
    return list if kind is tuple else None


def _warn_if_untyped(function_name: str, sig: inspect.Signature, hints: Dict[str, Any]) -> None:
    """Warn once per tool that has parameters but no type hints at all."""
    if function_name in _UNTYPED_WARNED:
        return
    params = [p for n, p in sig.parameters.items() if n not in ("self", "cls")
              and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
    if params and not any(p.annotation is not inspect.Parameter.empty or p.name in hints for p in params):
        _UNTYPED_WARNED.add(function_name)
        logger.warning(
            f"Tool {function_name!r} has no type hints: parameter types are taken from defaults "
            "(string otherwise). Add type hints so the model gets an exact schema.")


def build_parameters_schema(
    sig: inspect.Signature,
    hints: Dict[str, Any],
    *,
    skip: Optional[Set[str]] = None,
    skip_predicate: Optional[Callable[[str, Any], bool]] = None,
    func_name: str = "unknown",
    docstring: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a JSON Schema for function parameters from signature and type hints.
    
    This is a shared helper that consolidates the duplicate schema generation logic
    previously found in BaseTool, decorator._generate_schema_from_func, and
    decorator._schema_from_function.
    
    Args:
        sig: Function signature from inspect.signature()
        hints: Type hints from typing.get_type_hints()
        skip: Set of parameter names to skip (e.g. {"self", "cls"})
        skip_predicate: Additional predicate to determine if a parameter should be skipped
                       Takes (param_name, param_type) and returns True to skip
        func_name: Function name for error logging
        docstring: Docstring whose ``Args:`` section describes the parameters
        
    Returns:
        dict: JSON Schema with {"type": "object", "properties": {...}, "required": [...]}
    """
    schema = {
        "type": "object",
        "properties": {},
        "required": []
    }
    
    # Default skip set
    if skip is None:
        skip = {"self", "cls"}
    
    param_descriptions = _parse_docstring_args(docstring)
    
    for param_name, _param in sig.parameters.items():
        # Skip explicitly excluded parameters
        if param_name in skip:
            continue

        # Skip *args/**kwargs: they are never individual named parameters the
        # LLM should supply, and marking them "required" produces an invalid
        # schema (and a TypeError if the model honors it). Mirrors the filter
        # build_tool_definition already applies so both builders agree.
        if _param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        # Get type hint (an untyped parameter takes its default's type)
        param_type = hints.get(param_name) or _type_from_default(_param) or Any
        
        # Apply skip predicate if provided
        if skip_predicate and skip_predicate(param_name, param_type):
            continue
        
        # Use existing annotation_to_json_schema for proper type handling
        try:
            prop_schema = annotation_to_json_schema(param_type)
        except Exception as e:
            # Log but continue - allow partial schemas
            logger.debug(f"Could not generate schema for {func_name}.{param_name}: {e}")
            # Default to string type for parameters that fail schema generation
            prop_schema = {"type": "string"}
        
        if param_descriptions.get(param_name):
            prop_schema["description"] = param_descriptions[param_name]
        
        schema["properties"][param_name] = prop_schema
        
        # Check if required using existing logic
        if get_parameter_requirements(sig, param_name):
            schema["required"].append(param_name)
    
    return schema


def _parse_docstring_args(docstring: Optional[str]) -> Dict[str, str]:
    """Parse a docstring's ``Args:`` section into {param_name: description}."""
    import re

    param_descriptions: Dict[str, str] = {}
    if not docstring:
        return param_descriptions

    param_section = re.split(r'\s*Args:[^\S\n]*', docstring)
    if len(param_section) > 1:
        # The Args block ends where the next Google-style section starts, so
        # "Returns:\n    dict: ..." is not read as a parameter named "dict".
        # A header nested in an argument's description is indented deeper.
        next_section = re.compile(
            r'(Returns?|Yields?|Raises|Examples?|Notes?|Warnings?|See Also|Attributes)\s*:\s*$')
        args_indent = None
        for raw_line in param_section[1].split('\n'):
            line = raw_line.strip()
            if not line:
                continue
            indent = len(raw_line) - len(raw_line.lstrip())
            if args_indent is None:
                args_indent = indent
            if indent < args_indent and next_section.match(line):
                break
            if ':' in line:
                param_name, param_desc = line.split(':', 1)
                # Google style may name the type: "city (str): Name of the city."
                param_name = param_name.split('(', 1)[0].strip()
                param_descriptions[param_name] = param_desc.strip()
    return param_descriptions


def _refused_by_openai(function: Any) -> Optional[str]:
    """Why OpenAI would refuse the whole request over this declared tool, or None."""
    if not isinstance(function, dict):
        return None
    name, parameters = function.get("name"), function.get("parameters")
    if not (isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)):
        return "its name may only have letters, digits, '_' and '-', up to 64 of them"
    if parameters and not (isinstance(parameters, dict) and parameters.get("type") == "object"):
        return 'its parameters must be a JSON schema with "type": "object"'
    return None


_BASE_TOOL_CLS = None


def _offered_name(tool: Any) -> Optional[str]:
    """The name under which *tool*, of any supported kind, is offered to the model."""
    global _BASE_TOOL_CLS

    if isinstance(tool, dict):
        function = tool.get("function")
        return (function if isinstance(function, dict) else tool).get("name")
    base_tool = _BASE_TOOL_CLS
    if base_tool is None:
        from .base import BaseTool
        base_tool = _BASE_TOOL_CLS = BaseTool
    name = getattr(tool, "name", None)
    if isinstance(tool, base_tool):
        return name
    if isinstance(getattr(tool, "__original_name__", None), str):
        name = getattr(tool, "__name__", name)  # an MCP tool goes by the name with its server's prefix
    if isinstance(name, str) and name:
        return name
    return getattr(tool, "__name__", None) if callable(tool) else None


# An object with one of these describes or runs itself as a tool.
_TOOL_METHODS = ("to_openai_tool", "get_schema", "run", "_run", "as_tools")
# Settings that the Agent reads from the tool object itself.
_TOOL_SETTINGS = ("check_availability", "input_guardrails", "output_guardrails", "restart_safe",
                  "idempotent", "retry_policy", "to_model_output")


def _named_function(tool: Any) -> Any:
    """*tool* itself, or a named function that calls it when it is a callable without a usable name.

    That is a ``functools.partial``, an object with ``__call__`` or a lambda. Arguments that a
    partial binds are not in the signature, and a call that passes one is refused.
    Tool objects, partials of them and callables without a readable signature stay as they are.
    """
    if (not callable(tool) or getattr(tool, "name", None)
            or getattr(tool, "__name__", None) not in (None, "", "<lambda>")):
        return tool
    inner, fixed = tool, set()
    while isinstance(inner, functools.partial):
        fixed.update(inner.keywords)
        inner = inner.func
    # A partial of a tool object, or of its run(), would lose the tool's approval, guardrails and retry policy.
    runs = getattr(inner, "__self__", None) if getattr(inner, "__name__", None) in ("run", "_run") else None
    if hasattr(runs, "get_schema") or any(
            hasattr(level, method) for level in (tool, inner) for method in _TOOL_METHODS):
        return tool
    # Logged instead of the tool: the repr of a partial shows the values it binds.
    name = getattr(inner, "__name__", None) or type(inner).__name__
    try:
        signature = inspect.signature(tool)
        if inner is not tool:  # those bound by position are gone from it already
            fixed.update(inspect.signature(inner).parameters.keys() - signature.parameters.keys())
    except (TypeError, ValueError) as e:
        logger.debug("Tool %r has no readable signature: %s", name, e)
        return tool

    if inspect.isclass(inner):
        owner, doc = inner.__init__, inner.__doc__
    else:
        owner = inner if hasattr(inner, "__name__") else type(inner).__call__
        doc = owner.__doc__ or inner.__doc__
    # Unlike inspect.get_annotations(), this also resolves the name in Optional["Item"].
    annotations = resolve_type_hints(owner, include_extras=True)
    # The model names every argument, also one that the callable takes by position only.
    by_position = any(p.kind is p.POSITIONAL_ONLY for p in signature.parameters.values())
    signature = signature.replace(parameters=[
        p.replace(annotation=annotations.get(p.name, p.annotation),
                  kind=p.POSITIONAL_OR_KEYWORD if p.kind is p.POSITIONAL_ONLY else p.kind)
        for p in signature.parameters.values() if p.name not in fixed
    ])

    def checked(args, kwargs):
        given = signature.bind(*args, **kwargs)
        if by_position:
            given.apply_defaults()  # one that is left out would end the arguments by position
            args, kwargs = given.args, given.kwargs
        if not fixed:
            return args, kwargs
        # bind() lets these through when the function takes **kwargs. Approval reads "Action=" as "action".
        from ..approval.utils import match_name
        bound = {match_name(name) for name in fixed}
        for name in kwargs:
            if name not in signature.parameters and match_name(name) in bound:
                raise TypeError(f"got an unexpected keyword argument {name!r}")
        return args, kwargs

    if inspect.iscoroutinefunction(owner):
        async def call(*args, **kwargs):
            args, kwargs = checked(args, kwargs)
            return await tool(*args, **kwargs)
    else:
        def call(*args, **kwargs):
            args, kwargs = checked(args, kwargs)
            return tool(*args, **kwargs)

    function = getattr(inner, "__func__", inner)
    if inspect.isfunction(function):
        vars(call).update(vars(function))  # as functools.wraps() does
        vars(call).pop("approval_actions", None)  # read behind __wrapped__, where a partial shows the action it binds
    call.__name__ = call.__qualname__ = "lambda_tool" if name == "<lambda>" else name
    call.__doc__ = doc
    call.__signature__ = signature
    call.__annotations__ = {
        p.name: p.annotation for p in signature.parameters.values() if p.annotation is not p.empty}
    call.__wrapped__ = tool  # approval reads the tool behind a function from here
    call._names_a_callable = True  # see _tool_fingerprint()
    call._bound_arguments = fixed
    for setting in _TOOL_SETTINGS:
        value = getattr(tool, setting, None)
        if value is None:
            value = getattr(inner, setting, None)
        if value is not None:
            setattr(call, setting, value)
    return call


def build_tool_definition(
    func: Callable,
    function_name: Optional[str] = None,
    *,
    fix_array_items: bool = True,
) -> Optional[Dict[str, Any]]:
    """Build an OpenAI-style tool definition from a callable.

    Single source of truth for signature introspection, docstring ``Args:``
    description parsing, the Python->JSON-schema type map and the recursive
    array-``items`` normalisation. Consolidates the previously triplicated
    ``_generate_tool_definition`` implementations in ``agent.py``, ``llm.py`` and
    ``openai_client.py``.

    Args:
        func: The callable (or Langchain/CrewAI tool class) to introspect.
        function_name: Optional explicit tool name; defaults to ``func.__name__``.
        fix_array_items: When True, arrays missing ``items`` are normalised so
            strict providers accept them (the canonical, complete behaviour).

    Returns:
        dict: The tool definition, or None if ``func`` is not callable.
    """
    # Use the declared schema when the tool supplies a distinct name or computes
    # its schema at runtime instead of exposing the wrapped function signature.
    if (
        not inspect.isclass(func)
        and hasattr(func, "get_schema")
        and (
            getattr(func, "name", None) != getattr(func, "__name__", None)
            or _has_dynamic_tool_schema((func,))
        )
    ):
        tool_def = func.get_schema()
        function = tool_def.get("function") if isinstance(tool_def, dict) else None
        problem = _refused_by_openai(function)
        if problem:
            logger.warning("Tool %r is not offered to the model: %s.", getattr(func, "name", None), problem)
            return None
        if fix_array_items and isinstance(function, dict):
            parameters = fix_array_schemas(function.get("parameters"))
            tool_def = {**tool_def, "function": {**function, "parameters": parameters}}
        return tool_def

    # Unwrap Langchain and CrewAI tool classes
    if inspect.isclass(func) and hasattr(func, 'run') and not hasattr(func, '_run'):
        original_func = func
        func = func.run
        function_name = function_name or original_func.__name__
    elif inspect.isclass(func) and hasattr(func, '_run'):
        original_func = func
        func = func._run
        function_name = function_name or original_func.__name__

    if not callable(func):
        return None

    if function_name is None:
        function_name = getattr(func, '__name__', 'unknown')

    sig = inspect.signature(func)

    docstring = inspect.getdoc(func)
    param_descriptions = _parse_docstring_args(docstring)

    hints = resolve_type_hints(func)

    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": []
    }

    from .injected import is_injected_type
    injected_names = getattr(func, "injected_params", None) or {}

    _warn_if_untyped(function_name, sig, hints)
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue

        annotation = hints.get(
            name,
            param.annotation if param.annotation != inspect.Parameter.empty
            else (_type_from_default(param) or str)
        )
        # Framework-injected state is filled at runtime; never expose it to the model.
        if name in injected_names or is_injected_type(annotation):
            continue
        try:
            prop_schema = annotation_to_json_schema(annotation)
        except Exception as e:
            logger.warning(f"Could not generate schema for {function_name}.{name}: {e}")
            prop_schema = {"type": "string"}

        if name in param_descriptions:
            prop_schema["description"] = param_descriptions[name]

        parameters["properties"][name] = prop_schema

        if get_parameter_requirements(sig, name):
            parameters["required"].append(name)

    if fix_array_items:
        parameters = fix_array_schemas(parameters)

    # Use the first paragraph (everything before the first blank line) as the
    # description. This preserves the richer llm.py behaviour and is a superset
    # of the single-line extraction previously used by agent.py/openai_client.py
    # (single-line docstrings yield an identical result on all paths).
    description = docstring.split('\n\n')[0].strip() if docstring else f"Function {function_name}"

    return {
        "type": "function",
        "function": {
            "name": function_name,
            "description": description,
            "parameters": parameters
        }
    }


def first_of_each_name(definitions: list, owner: Any) -> list:
    """Keep the first definition of each function name: a call can reach only that tool.

    Logs one warning per ``owner`` and name, unless the later definition is the same.
    """
    first, kept = {}, []
    for definition in definitions:
        function = definition.get("function") if isinstance(definition, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if name not in first:
            if name:
                first[name] = function
            kept.append(definition)
            continue
        warned = vars(owner).setdefault("_duplicate_tool_names", set())
        if function != first[name] and name not in warned:
            warned.add(name)
            logger.warning(
                "Two different tools are called %r. The model is offered the first one only: %r. "
                "The other one is left out: %r. Rename one of them. For an MCP server, "
                "MCP(...).with_tool_prefix('name') does it.",
                name, _summary(first[name]), _summary(function))
    return kept


def _summary(function: Dict[str, Any]) -> str:
    """The start of a tool's description, for a log line."""
    return str(function.get("description") or "")[:80]


def _tool_fingerprint(tool: Any) -> str:
    """Content-based fingerprint for one tool entry (see ``tools_cache_key``)."""
    if isinstance(tool, (dict, list)):
        import hashlib
        import json
        try:
            blob = json.dumps(tool, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return f"o:{id(tool)}"
        return "d:" + hashlib.sha1(blob.encode()).hexdigest()
    if isinstance(tool, str):
        return f"s:{tool}"
    if isinstance(tool, types.FunctionType) and not hasattr(tool, "_names_a_callable"):
        # Called every turn for every tool: reuse the fingerprint until the
        # function's code, docstring, defaults or annotations are replaced.
        # Not for a function of _named_function(): the stamp would keep the object
        # it wraps, and an Agent which that object refers to, alive for good.
        stamp = tuple(getattr(tool, a, None) for a in _FUNCTION_STAMP_ATTRS)
        cached = _function_fingerprints.get(tool)
        if cached is not None and all(x is y for x, y in zip(cached[0], stamp)):
            return cached[1]
        fingerprint = _callable_fingerprint(tool)
        _function_fingerprints[tool] = (stamp, fingerprint)
        return fingerprint
    if callable(tool):
        return _callable_fingerprint(tool)
    return f"o:{id(tool)}"


_FUNCTION_STAMP_ATTRS = (
    "__code__", "__doc__", "__defaults__", "__kwdefaults__",
    "__annotations__", "__signature__", "__wrapped__", "__qualname__",
)
_function_fingerprints: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _callable_fingerprint(tool: Any) -> str:
    try:
        sig = str(inspect.signature(tool))
    except (TypeError, ValueError):
        sig = ""
    name = getattr(tool, "__qualname__", None) or type(tool).__qualname__
    doc = inspect.getdoc(tool) or ""
    if hasattr(tool, "get_schema"):  # instances of one tool class can differ
        doc += repr([getattr(tool, a, None) for a in ("name", "description", "parameters")])
    return f"c:{getattr(tool, '__module__', '')}.{name}:{id(tool)}:{sig}:{hash(doc)}"


def _has_dynamic_tool_schema(tools: _cabc.Iterable[Any]) -> bool:
    """Whether a tool derives its advertised schema from live state."""
    return any(callable(getattr(tool, "_schema_override", None)) for tool in tools)


def _tool_availability(tool: Any) -> Tuple[bool, Any]:
    """Ask ``tool`` whether it can run now (``ToolAvailabilityProtocol``): ``(available, reason)``.

    An object without a check, or a class, is available. A check that raises means unavailable.
    """
    check = getattr(tool, "check_availability", None)
    if not callable(check) or isinstance(tool, type):
        return True, None
    try:
        result = check()
        available, reason = result if isinstance(result, tuple) else (result, None)  # a plain bool will do
        return bool(available), reason
    except Exception as e:
        return False, f"availability check failed: {e}"


def _is_tool_available(tool: Any, find: Optional[_cabc.Callable[[str], Any]] = None) -> bool:
    """Whether to offer ``tool`` to the model now (``ToolAvailabilityProtocol``).

    ``find`` returns the tool that a name stands for, or None.
    """
    if isinstance(tool, str) and find is not None:
        tool = find(tool)
    available, reason = _tool_availability(tool)
    if not available:
        logger.info("Tool %r is not offered to the model: %s", getattr(tool, "name", tool), reason)
    return available


def _settle_tool_choice(params: Dict[str, Any]) -> None:
    """Keep only a ``tool_choice`` in request ``params`` that fits its formatted ``tools``.

    Providers reject a choice without tools, or of a function that is not among
    them, for example because it is not available now.
    """
    tools, choice = params.get("tools"), params.get("tool_choice")
    if not tools:
        params.pop("tool_choice", None)
    elif isinstance(choice, dict) and choice.get("type") in ("function", "tool"):
        # Chat Completions nests the name under "function", Responses and Anthropic do not.
        name, *offered = [
            (entry["function"] if isinstance(entry.get("function"), dict) else entry).get("name")
            for entry in (choice, *(tool for tool in tools if isinstance(tool, dict)))
        ]
        if name not in offered:
            logger.warning("tool_choice names %r, which is not offered to the model; using 'auto'", name)
            params["tool_choice"] = "auto"


def tools_cache_key(tools: Any) -> str:
    """Cache key for a tools list, keyed on tool *content*, not just name.

    Two different tools sharing a name (factory closures, redefined or
    hot-reloaded functions, MCP tools whose schema changed) must not share a
    formatted-schema cache entry, or the model is sent the wrong schema. The
    order counts too: the first of two tools with one name is offered.
    """
    if tools is None:
        return "none"
    if not tools:
        return "empty"
    return "|".join(_tool_fingerprint(t) for t in tools)
