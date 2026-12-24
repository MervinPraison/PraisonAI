"""Tests for blueprint protocol definitions."""

import pytest
from praisonaiagents.scheduler.blueprint_defs import (
    Blueprint,
    BlueprintSlot,
    BlueprintStoreProtocol,
)


class TestBlueprintSlot:
    """Tests for BlueprintSlot dataclass."""

    def test_default_values(self):
        slot = BlueprintSlot(name="hour")
        assert slot.name == "hour"
        assert slot.type == "str"
        assert slot.label == ""
        assert slot.default is None
        assert slot.required is True
        assert slot.choices is None
        assert slot.description == ""

    def test_full_configuration(self):
        slot = BlueprintSlot(
            name="weekdays",
            type="choice",
            label="Days of week",
            default="mon-fri",
            required=True,
            choices=["mon-fri", "daily", "weekends"],
            description="Which days to run",
        )
        assert slot.name == "weekdays"
        assert slot.type == "choice"
        assert slot.label == "Days of week"
        assert slot.default == "mon-fri"
        assert slot.choices == ["mon-fri", "daily", "weekends"]
        assert slot.description == "Which days to run"

    def test_not_required(self):
        slot = BlueprintSlot(name="optional_field", required=False, default="fallback")
        assert slot.required is False
        assert slot.default == "fallback"

    def test_int_type_slot(self):
        slot = BlueprintSlot(name="interval", type="int", default=30)
        assert slot.type == "int"
        assert slot.default == 30


class TestBlueprint:
    """Tests for Blueprint dataclass."""

    def test_minimal_construction(self):
        bp = Blueprint(name="test-bp")
        assert bp.name == "test-bp"
        assert bp.version == "1.0.0"
        assert bp.description == ""
        assert bp.tags == []
        assert bp.category == "general"
        assert bp.slots == []
        assert bp.default_deliver == ""
        assert bp.default_agent == ""
        assert bp.prompt_template == ""
        assert bp.schedule_template == ""
        assert bp.builtin is True

    def test_full_construction(self):
        slots = [
            BlueprintSlot(name="hour", type="int", default=8),
            BlueprintSlot(name="focus", type="choice", choices=["tech", "business"]),
        ]
        bp = Blueprint(
            name="morning-brief",
            version="2.0.0",
            description="Daily morning briefing",
            tags=["daily", "news"],
            category="daily",
            slots=slots,
            default_deliver="telegram",
            default_agent="assistant",
            prompt_template="Provide a briefing about {focus}.",
            schedule_template="cron:{minute} {hour} * * {weekdays_expression}",
            builtin=True,
        )
        assert bp.name == "morning-brief"
        assert len(bp.slots) == 2
        assert bp.default_deliver == "telegram"
        assert bp.prompt_template == "Provide a briefing about {focus}."
        assert "{weekdays_expression}" in bp.schedule_template

    def test_custom_not_builtin(self):
        bp = Blueprint(name="custom-bp", builtin=False)
        assert bp.builtin is False

    def test_form_schema_preserves_slot_order_and_metadata(self):
        bp = Blueprint(
            name="morning-brief",
            description="Daily briefing",
            category="daily",
            slots=[
                BlueprintSlot(
                    name="hour", type="int", label="Delivery hour",
                    default=8, description="Hour in 24h format",
                ),
                BlueprintSlot(
                    name="weekdays", type="choice", default="mon-fri",
                    choices=["mon-fri", "daily"], description="Which days",
                ),
                BlueprintSlot(name="focus", type="str", description="Focus area"),
            ],
        )
        schema = bp.form_schema()
        assert schema["name"] == "morning-brief"
        assert schema["description"] == "Daily briefing"
        assert schema["category"] == "daily"
        assert [f["name"] for f in schema["fields"]] == ["hour", "weekdays", "focus"]

        hour, weekdays, focus = schema["fields"]
        assert hour["label"] == "Delivery hour"
        assert hour["type"] == "int"
        assert hour["default"] == 8
        assert hour["required"] is False
        assert hour["choices"] is None
        assert hour["description"] == "Hour in 24h format"
        assert weekdays["label"] == "weekdays"  # falls back to slot name
        assert weekdays["required"] is False  # default satisfies requirement
        assert weekdays["choices"] == ["mon-fri", "daily"]
        assert focus["required"] is True
        assert focus["default"] is None

    def test_form_schema_is_json_serialisable(self):
        import datetime
        import json

        # YAML reads a bare 2026-01-01 as a date.
        day = datetime.date(2026, 1, 1)
        bp = Blueprint(name="x", slots=[
            BlueprintSlot(name="a", choices=["y"]),
            BlueprintSlot(name="start", default=day, choices=[day]),
        ])
        fields = json.loads(json.dumps(bp.form_schema()))["fields"]
        assert fields[1]["default"] == "2026-01-01"
        assert fields[1]["choices"] == ["2026-01-01"]


class TestBlueprintStoreProtocol:
    """Tests for BlueprintStoreProtocol."""

    def test_matching_class_is_detected(self):
        """A class with the right methods satisfies the protocol."""
        class MyStore:
            def list_blueprints(self, category=None):
                return []

            def get_blueprint(self, name):
                return None

            def register_blueprint(self, bp):
                pass

        store = MyStore()
        assert isinstance(store, BlueprintStoreProtocol)

    def test_missing_method_does_not_match(self):
        """A class missing a method does NOT satisfy the protocol."""
        class BadStore:
            def list_blueprints(self):
                return []

        store = BadStore()
        assert not isinstance(store, BlueprintStoreProtocol)
