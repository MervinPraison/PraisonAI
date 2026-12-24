"""Parameter descriptions are read from Google-style ``Args:`` docstrings.

Google style lets an argument name its type in parentheses
(``city (str): ...``); the description must still reach the schema. And the
``Args:`` block ends at the next section, so ``Returns:`` entries are not
read as parameters.
"""
from praisonaiagents.tools.schema import _parse_docstring_args, build_tool_definition


def get_weather(city: str, unit: str = "celsius") -> dict:
    """Get the current weather.

    Args:
        city (str): Name of the city.
        unit (str, optional): "celsius" or "fahrenheit".

    Returns:
        dict: Weather data.
    """
    return {}


def search(query: str, limit: int = 5) -> list:
    """Search the index.

    Args:
        query: What to look for.
        limit: How many results to return.

    Example:
        query: this line is an example, not the description
    """
    return []


def test_a_typed_argument_keeps_its_description():
    props = build_tool_definition(get_weather)["function"]["parameters"]["properties"]
    assert props["city"]["description"] == "Name of the city."
    assert props["unit"]["description"] == '"celsius" or "fahrenheit".'


def test_the_returns_section_is_not_read_as_arguments():
    assert _parse_docstring_args(get_weather.__doc__) == {
        "city": "Name of the city.",
        "unit": '"celsius" or "fahrenheit".',
    }


def test_a_later_section_does_not_override_a_description():
    props = build_tool_definition(search)["function"]["parameters"]["properties"]
    assert props["query"]["description"] == "What to look for."
    assert props["limit"]["description"] == "How many results to return."


def test_an_example_nested_in_a_description_does_not_end_the_arguments():
    def convert(date: str, zone: str = "UTC") -> str:
        """Convert a date.

        Args:
            date (str): The date to convert.
                Example:
                    2024-01-31
            zone (str): Name of the time zone.

        Returns:
            str: The converted date.
        """
        return ""

    props = build_tool_definition(convert)["function"]["parameters"]["properties"]
    assert props["date"]["description"] == "The date to convert."
    assert props["zone"]["description"] == "Name of the time zone."
    assert "str" not in _parse_docstring_args(convert.__doc__)
