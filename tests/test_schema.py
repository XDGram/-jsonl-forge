from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from jsonl_forge.schema import SchemaError, Validator, load_schema

SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["id", "prompt", "label"],
    "properties": {
        "id": {"type": "integer", "minimum": 1},
        "prompt": {"type": "string", "minLength": 3, "maxLength": 10},
        "label": {"enum": ["good", "bad"]},
        "score": {"type": ["number", "null"], "exclusiveMinimum": 0, "exclusiveMaximum": 1},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
        "meta": {
            "type": "object",
            "required": ["lang"],
            "properties": {"lang": {"type": "string", "maxLength": 2}},
            "additionalProperties": False,
        },
        "version": {"const": 2},
        "weight": {"type": "number", "maximum": 5},
    },
}

VALID = {"id": 1, "prompt": "hello", "label": "good"}


def errors(instance: Any, schema: Any = SCHEMA) -> list[str]:
    return [str(e) for e in Validator(schema).errors(instance)]


def test_valid_rows() -> None:
    assert errors(VALID) == []
    full = {
        **VALID,
        "score": 0.5,
        "tags": ["a"],
        "meta": {"lang": "en"},
        "version": 2.0,
        "weight": 5,
    }
    assert errors(full) == []
    assert errors({**VALID, "score": None}) == []
    assert errors({**VALID, "id": 3.0}) == []  # 3.0 is an integer in JSON Schema


@pytest.mark.parametrize(
    ("patch", "expected"),
    [
        ({"id": "1"}, "$.id: expected integer, got string"),
        ({"id": True}, "$.id: expected integer, got boolean"),
        ({"id": 1.5}, "$.id: expected integer, got number"),
        ({"id": 0}, "$.id: 0 is not >= 1"),
        ({"prompt": "hi"}, "$.prompt: string is shorter than allowed: 2 characters"),
        ({"prompt": "x" * 11}, "$.prompt: string is longer than allowed: 11 characters"),
        ({"label": "meh"}, '$.label: "meh" is not one of ["good", "bad"]'),
        ({"score": 0}, "$.score: 0 is not > 0"),
        ({"score": 1}, "$.score: 1 is not < 1"),
        ({"score": "x"}, "$.score: expected number or null, got string"),
        ({"tags": []}, "$.tags: array is shorter than allowed: 0 items"),
        ({"tags": ["a", "b", "c"]}, "$.tags: array is longer than allowed: 3 items"),
        ({"tags": ["a", 1]}, "$.tags[1]: expected string, got integer"),
        ({"meta": {}}, "$.meta: missing required property 'lang'"),
        ({"meta": {"lang": "eng"}}, "$.meta.lang: string is longer than allowed"),
        ({"meta": {"lang": "en", "x": 1}}, "$.meta: unexpected property 'x'"),
        ({"meta": []}, "$.meta: expected object, got array"),
        ({"version": 3}, "$.version: must equal 2"),
        ({"weight": 6.5}, "$.weight: 6.5 is not <= 5"),
    ],
)
def test_violations(patch: dict[str, Any], expected: str) -> None:
    found = errors({**VALID, **patch})
    assert len(found) == 1, found
    assert found[0].startswith(expected)


def test_missing_required_and_multiple_errors() -> None:
    found = errors({"prompt": 5})
    assert "$: missing required property 'id'" in found
    assert "$: missing required property 'label'" in found
    assert "$.prompt: expected string, got integer" in found


def test_enum_uses_json_equality() -> None:
    schema = {"enum": [1, "1", None, [1, {"a": True}]]}
    assert errors(1.0, schema) == []
    assert errors(None, schema) == []
    assert errors([1, {"a": True}], schema) == []
    assert errors(True, schema) != []
    assert errors([1, {"a": 1}], schema) != []
    assert errors({"a": 1}, {"enum": [{"a": 1}]}) == []
    assert errors({"a": 1}, {"enum": [{"b": 1}]}) != []


def test_long_values_are_shortened_in_messages() -> None:
    schema = {"enum": ["x" * 100]}
    (message,) = errors("y" * 100, schema)
    assert len(message) < 150
    assert "..." in message


def test_additional_properties_schema_and_odd_keys() -> None:
    schema = {"type": "object", "additionalProperties": {"type": "integer"}}
    assert errors({"a": 1, "b": 2}, schema) == []
    assert errors({"a": 1, "my key": "x"}, schema) == ['$["my key"]: expected integer, got string']


def test_boolean_schemas() -> None:
    assert errors({"a": 1}, True) == []
    assert errors({"a": 1}, {}) == []
    assert errors(1, False) == ["$: no value is allowed here"]
    assert errors({"a": 1}, {"properties": {"a": False}}) == ["$.a: no value is allowed here"]


def test_keywords_ignore_other_types() -> None:
    schema = {"minLength": 2, "minimum": 3, "required": ["a"], "items": {"type": "string"}}
    assert errors(5, schema) == []
    assert errors("abc", schema) == []
    assert errors(True, {"minimum": 3}) == []


def test_annotations_are_allowed() -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "x",
        "title": "t",
        "description": "d",
        "default": 1,
        "examples": [1],
        "$comment": "c",
        "type": "integer",
    }
    assert Validator(schema).is_valid(1)
    assert not Validator(schema).is_valid("1")


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({"pattern": "^a"}, "unsupported keyword(s) pattern"),
        (
            {"properties": {"a": {"minLenght": 1}}},
            "$.properties.a: unsupported keyword(s) minLenght",
        ),
        ({"type": "float"}, "$.type: must be one of"),
        ({"type": []}, "$.type: must be one of"),
        ({"enum": []}, "$.enum: must be a non-empty array"),
        ({"minLength": -1}, "$.minLength: must be a non-negative integer"),
        ({"maxItems": 1.5}, "$.maxItems: must be a non-negative integer"),
        ({"minimum": "3"}, "$.minimum: must be a number"),
        ({"required": "a"}, "$.required: must be an array of strings"),
        ({"properties": []}, "$.properties: must be an object"),
        ({"items": [{"type": "string"}]}, "tuple-form items is not supported"),
        (["not", "a", "schema"], "$: a schema must be an object or a boolean"),
    ],
)
def test_invalid_schemas(schema: Any, message: str) -> None:
    with pytest.raises(SchemaError) as info:
        Validator(schema)
    assert message in str(info.value)


def test_load_schema(tmp_path: Path) -> None:
    good = tmp_path / "s.json"
    good.write_text(json.dumps(SCHEMA))
    assert load_schema(good).is_valid(VALID)
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    with pytest.raises(SchemaError, match="not valid JSON"):
        load_schema(bad)
    with pytest.raises(SchemaError, match="cannot read schema"):
        load_schema(tmp_path / "missing.json")
