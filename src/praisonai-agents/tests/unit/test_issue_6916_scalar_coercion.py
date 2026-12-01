"""Regression tests for issue #6916: Enum, date, UUID, Decimal and Path tool arguments."""
import datetime
import decimal
import enum
import pathlib
import uuid
from typing import Optional

from praisonaiagents.agent.tool_execution import _coerce_value


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


U = "12345678-1234-5678-1234-567812345678"


def test_scalar_types_are_coerced():
    assert _coerce_value("blue", Color) is Color.BLUE
    assert _coerce_value(2, Level) is Level.HIGH
    assert _coerce_value("2024-05-01", datetime.date) == datetime.date(2024, 5, 1)
    assert _coerce_value("2024-05-01T10:30:00", datetime.datetime) == datetime.datetime(2024, 5, 1, 10, 30)
    assert _coerce_value("10:30", datetime.time) == datetime.time(10, 30)
    assert _coerce_value(U, uuid.UUID) == uuid.UUID(U)
    out = _coerce_value("1.10", decimal.Decimal)
    assert out == decimal.Decimal("1.10") and isinstance(out, decimal.Decimal)
    assert _coerce_value("a/b.txt", pathlib.Path) == pathlib.Path("a/b.txt")
    assert _coerce_value("blue", Optional[Color]) is Color.BLUE
    assert _coerce_value(None, Optional[Color]) is None


def test_bad_or_already_typed_values_are_unchanged():
    assert _coerce_value("green", Color) == "green"
    assert _coerce_value("not a date", datetime.date) == "not a date"
    assert _coerce_value(Color.RED, Color) is Color.RED
    p = pathlib.Path("x")
    assert _coerce_value(p, pathlib.Path) is p


def test_cast_arguments_converts_enum_and_date(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from praisonaiagents import Agent

    def book(color: Color, day: datetime.date) -> str:
        return f"{color.value} {day.isoformat()}"

    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", tools=[book])
    args = agent._cast_arguments(book, {"color": "red", "day": "2024-05-01"})
    assert args == {"color": Color.RED, "day": datetime.date(2024, 5, 1)}
