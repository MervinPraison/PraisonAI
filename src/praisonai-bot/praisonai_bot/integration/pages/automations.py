"""Optional L3 page — automation blueprint forms.

Lists the blueprint catalogue and renders each blueprint's slots as an aiui
form derived from ``BlueprintCatalogue.form_schema()``.  Submitting a form
calls the existing blueprint resolve/materialise/create path, so there is no
second job engine or validation path.
"""

from __future__ import annotations

import asyncio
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
        # No default: show an empty box, so a missing value is reported, not sent as 0.
        return ui.number_input(label, value="" if value is None else value, name=name)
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
            submit_label=f"Schedule {name}",
        ))
    return ui.layout(blocks)


def _parse_submission(schema: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    """Submitted form values as slot values, typed the way ``resolve_slots`` expects."""
    values: Dict[str, Any] = {}
    for spec in schema["fields"]:
        name = spec["name"]
        raw = data.get(name)
        if raw is None or (raw == "" and spec["default"] is None):
            continue  # nothing entered: resolve_slots reports it if required
        if spec["type"] == "int":
            try:
                if isinstance(raw, bool) or (isinstance(raw, float) and not raw.is_integer()):
                    raise ValueError(raw)
                values[name] = int(raw)
            except (TypeError, ValueError):
                raise ValueError(f"'{spec['label']}' must be a whole number") from None
        else:
            # A form posts text; give a non-text choice (YAML ``choices: [15, 30]``) its type back.
            text = str(raw)
            values[name] = next((c for c in spec["choices"] or [] if str(c) == text), text)
    return values


def _runs_agent_jobs() -> bool:
    """True when aiui's scheduler is loaded: it runs the jobs created here."""
    try:
        from praisonaiui.features import get_feature
    except ImportError:
        return False
    return get_feature("schedules") is not None


async def _handle_action(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return {"error": "Invalid form submission"}
    automations = _automations_module()
    catalogue = automations._catalogue()
    if catalogue is None:
        return {"error": "Automations are not available (scheduler not installed)."}
    if not _runs_agent_jobs():
        return {"error": "This dashboard has no scheduler to run automations, "
                         "so nothing was scheduled."}

    name = str(data.get("blueprint") or "")
    schema = catalogue.form_schema(name)
    if schema is None:
        return {"error": f"Blueprint '{name}' not found." if name else "Blueprint not specified."}

    try:
        values = _parse_submission(schema, data)
    except ValueError as exc:
        return {"error": str(exc)}
    # Writes the schedule store on disk: keep it off the event loop.
    result = await asyncio.to_thread(automations.create_from_blueprint, name, slots=values)
    if result.startswith("✅"):
        # The dashboard's scheduler lists results; it does not send them to a chat.
        return {"message": f"✅ Automation '{name}' scheduled. "
                           "Its runs and results are listed on the Cron page."}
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
    result = await _handle_action(data)
    if "error" in result:
        # The classic dashboard reads only the HTTP status; aiui turns this into an error one.
        raise ValueError(result["error"])
    return result
