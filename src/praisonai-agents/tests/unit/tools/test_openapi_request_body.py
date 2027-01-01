"""An OpenAPI 3 request body must be found however the spec spells it.

Real specs often declare the JSON body under a media type with parameters
(``application/json; charset=utf-8``) or share it through
``components/requestBodies``. Either way the operation must still expose the
body's fields and send them as JSON.
"""

import pytest

from praisonaiagents.tools.openapi_toolset import OpenAPIToolset

PET = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _tool(request_body, components=None):
    spec = {
        "openapi": "3.0.0",
        "servers": [{"url": "https://api.example.com"}],
        "components": components or {},
        "paths": {
            "/pets": {"post": {"operationId": "createPet", "requestBody": request_body}}
        },
    }
    return OpenAPIToolset(spec_dict=spec).get_tools()[0]


@pytest.mark.parametrize(
    "media_type",
    [
        "application/json; charset=utf-8",
        "application/json;charset=UTF-8",
        "Application/JSON",
    ],
)
def test_a_json_media_type_with_parameters_is_the_body(media_type):
    tool = _tool({"content": {media_type: {"schema": PET}}})
    assert tool.input_schema["properties"] == {"name": {"type": "string"}}
    assert tool.input_schema["required"] == ["name"]
    assert tool.build_request(name="Rex")["json"] == {"name": "Rex"}


def test_plain_application_json_is_preferred():
    other = {"type": "object", "properties": {"other": {"type": "string"}}}
    tool = _tool(
        {
            "content": {
                "application/json; charset=utf-8": {"schema": other},
                "application/json": {"schema": PET},
            }
        }
    )
    assert set(tool.input_schema["properties"]) == {"name"}


def test_a_non_json_body_is_still_ignored():
    tool = _tool({"content": {"application/xml": {"schema": PET}}})
    assert tool.input_schema["properties"] == {}
    assert tool.body_schema is None


def test_a_request_body_ref_is_resolved():
    tool = _tool(
        {"$ref": "#/components/requestBodies/PetBody"},
        {
            "requestBodies": {
                "PetBody": {"content": {"application/json": {"schema": PET}}}
            }
        },
    )
    assert tool.input_schema["properties"] == {"name": {"type": "string"}}
    assert tool.build_request(name="Rex")["json"] == {"name": "Rex"}
