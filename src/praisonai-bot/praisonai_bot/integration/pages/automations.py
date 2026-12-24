"""Optional L3 page — automation blueprint forms.

Lists the blueprint catalogue and renders each blueprint's slots as an aiui
form derived from ``Blueprint.form_schema()``.  Submitting a form calls the
existing blueprint resolve/materialise/create path, so there is no second
job engine or validation path.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import praisonaiui as aiui
from praisonaiui import ui

from ._blocks import clip

PAGE_ID = "automations"


def _automations_module():
    from praisonai_bot.bots import _automations

    return _automations


def _catalogue():
    return _automations_module()._catalogue()


def list_schemas(catalogue) -> List[Dict[str, Any]]:
    """Return ``form_schema`` dicts for every blueprint in *catalogue*."""
    schemas: List[Dict[str, Any]] = []
    for bp in catalogue.list_blueprints():
        schema = catalogue.form_schema(bp.name)
        if schema is not None:
            schemas.append(schema)
    return schemas


def _field(spec: Dict[str, Any]) -> Dict[str, Any]:
    name = str(spec["name"])
    label = str(spec.get("label") or name)
    value = spec.get("default")
    kind = spec.get("type", "str")
    if kind == "int":
        try:
            default = int(value) if value is not None and not isinstance(value, bool) else 0
        except (TypeError, ValueError):
            default = 0
        return ui.number_input(label, value=default, name=name)
    if kind == "choice":
        return ui.select_input(
            label,
            options=list(spec.get("choices") or []),
            value="" if value is None else str(value),
            name=name,
        )
    if kind == "time":
        return ui.time_input(label, value=None if value is None else str(value), name=name)
    return ui.text_input(
        label,
        value="" if value is None else str(value),
        placeholder=str(spec.get("description") or ""),
        name=name,
    )


def build_automations(
    schemas: Optional[Sequence[Dict[str, Any]]],
    *,
    result: Optional[str] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """The page as an ``aiui.layout``; ``schemas=None`` means unavailable."""
    if error is not None:
        return ui.layout([
            ui.alert("The automation blueprints could not be loaded.", variant="error",
                     title="Automations unavailable"),
            ui.caption(clip(error, 300)),
        ])
    if schemas is None:
        return ui.layout([
            ui.alert("Blueprint support is not available in this installation.",
                     variant="warning", title="Automations not available"),
            ui.empty("Install the PraisonAI scheduler package to configure automations here."),
        ])
    blocks: List[Dict[str, Any]] = []
    if result:
        blocks.append(ui.caption(clip(result, 300)))
    if not schemas:
        blocks.append(ui.empty("No automation blueprints are available."))
        return ui.layout(blocks)
    blocks.append(ui.header("Automation blueprints", level=3))
    for schema in schemas:
        name = str(schema.get("name") or "")
        if not name:
            continue
        fields = [ui.select_input(
            "Blueprint",
            options=[{"value": name, "label": name}],
            value=name,
            name="blueprint",
        )]
        fields.extend(
            _field(spec) for spec in schema.get("fields") or [] if isinstance(spec, dict)
        )
        blocks.append(ui.badge(name, variant="outline"))
        if schema.get("description"):
            blocks.append(ui.caption(clip(schema.get("description"))))
        blocks.append(ui.form(
            PAGE_ID,
            children=fields,
            actions=[{
                "id": name,
                "label": f"Schedule {name}",
                "submit": True,
                "variant": "default",
            }],
        ))
    return ui.layout(blocks)


def _parse_submission(schema: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for spec in schema.get("fields") or []:
        if not isinstance(spec, dict):
            continue
        name = spec.get("name")
        if not name or name not in data:
            continue
        raw = data.get(name)
        if raw is None or raw == "":
            continue  # let resolve_slots fill the blueprint default
        if spec.get("type") == "int":
            if isinstance(raw, bool):
                raise ValueError(f"Slot '{name}' must be an integer")
            try:
                values[name] = int(raw)
            except (TypeError, ValueError):
                raise ValueError(f"Slot '{name}' must be an integer") from None
        else:
            values[name] = str(raw)
    return values


async def _handle_action(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return {"error": "Invalid form submission"}
    automations = _automations_module()
    catalogue = automations._catalogue()
    if catalogue is None:
        return {"error": "Automations are not available (scheduler not installed)."}

    name = data.get("action") or data.get("blueprint")
    if not name:
        params = data.get("_params")
        if isinstance(params, dict):
            name = params.get("blueprint")

    schema = catalogue.form_schema(name) if isinstance(name, str) and name else None
    if schema is None:
        # Enter-key submits carry no action; match by the submitted slot keys.
        submitted = {k for k in data if k not in ("action", "blueprint", "_params")}
        matches = [
            s for s in list_schemas(catalogue)
            if {f.get("name") for f in s.get("fields", []) if isinstance(f, dict)} == submitted
        ]
        if len(matches) == 1:
            schema = matches[0]
            name = schema["name"]
    if schema is None:
        return {"error": f"Blueprint '{name}' not found." if name else "Blueprint not specified."}

    try:
        values = _parse_submission(schema, data)
    except ValueError as exc:
        return {"error": str(exc)}
    result = automations.create_from_blueprint(str(name), slots=values)
    if result.startswith("✅"):
        return {"message": result}
    return {"error": result}


@aiui.page(PAGE_ID, title="Automations", icon="🗓️", group="Control", order=60)
async def automations_page():
    """Dashboard page listing blueprint forms."""
    try:
        catalogue = _catalogue()
        if catalogue is None:
            return build_automations(None)
        return build_automations(list_schemas(catalogue))
    except Exception as exc:  # noqa: BLE001 - shown as the page's error state
        return build_automations(None, error=f"{type(exc).__name__}: {exc}")


@aiui.register_page_action(PAGE_ID)
async def automations_action(data: Dict[str, Any]) -> Dict[str, Any]:
    """Create an automation from a submitted blueprint form."""
    return await _handle_action(data)
