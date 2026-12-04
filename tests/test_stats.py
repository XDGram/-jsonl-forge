from __future__ import annotations

from jsonl_forge.io import Row
from jsonl_forge.stats import TopValues, compute_stats, json_type


def _rows(*datas: dict[str, object]) -> list[Row]:
    return [Row(i + 1, d, b"") for i, d in enumerate(datas)]


def test_types_nulls_and_missing() -> None:
    result = compute_stats(
        _rows({"a": 1, "b": "x"}, {"a": None, "b": "yy"}, {"a": 2.5}, {"a": True, "b": [1]})
    )
    a = result.fields["a"].to_dict(result.rows, 5)
    assert result.rows == 4
    assert a["types"] == {"integer": 1, "null": 1, "number": 1, "boolean": 1}
    assert a["null_rate"] == 0.25
    assert a["numeric"] == {"min": 1, "mean": 1.75, "max": 2.5}
    b = result.fields["b"].to_dict(result.rows, 5)
    assert b["missing"] == 1
    assert b["missing_rate"] == 0.25
    assert b["types"] == {"string": 2, "array": 1}


def test_length_percentiles_are_exact_nearest_rank() -> None:
    rows = _rows(*({"t": "x" * n} for n in range(1, 101)))
    length = compute_stats(rows).fields["t"].length_summary()
    assert length == {"min": 1, "mean": 50.5, "p50": 50, "p90": 90, "p99": 99, "max": 100}


def test_nested_paths_and_depth_limit() -> None:
    rows = _rows({"meta": {"lang": "en", "deep": {"x": {"y": 1}}}})
    paths = set(compute_stats(rows).fields)
    assert paths == {"meta", "meta.lang", "meta.deep", "meta.deep.x"}
    assert set(compute_stats(rows, max_depth=1).fields) == {"meta"}


def test_top_values_and_distinct() -> None:
    rows = _rows(*({"label": label} for label in ["good"] * 5 + ["bad"] * 3 + ["meh"]))
    info = compute_stats(rows, top=2).to_dict()["fields"][0]
    assert info["top_values"] == [{"value": "good", "count": 5}, {"value": "bad", "count": 3}]
    assert info["distinct"] == 3
    assert info["top_values_approximate"] is False


def test_top_values_prune_when_high_cardinality() -> None:
    top = TopValues(capacity=10)
    for i in range(100):
        top.add(("s", f"v{i}"))
    for _ in range(50):
        top.add(("s", "hot"))
    assert top.approximate
    assert top.distinct is None
    assert top.most_common(1) == [("hot", 50)]
    assert len(top.counts) <= 20


def test_render_contains_fields_and_summary() -> None:
    rows = _rows(
        {"id": 1, "label": "good", "text": "hello world", "meta": {"n": 3}},
        {"id": 2, "label": "good", "text": "hi", "meta": {"n": "x"}},
        {"id": 3, "label": "bad", "text": "hey", "meta": {"n": 4}},
    )
    text = compute_stats(rows).render()
    assert "rows: 3" in text
    assert "'good' (2)" in text
    assert "(all unique)" in text
    assert "integer 67%, string 33%" in text
    assert "1 … 3" in text


def test_empty_input() -> None:
    result = compute_stats([])
    assert result.to_dict() == {"rows": 0, "malformed_lines": 0, "fields": []}
    assert result.render().startswith("rows: 0")


def test_json_type() -> None:
    assert [json_type(v) for v in (None, True, 1, 1.5, "s", [], {})] == [
        "null",
        "boolean",
        "integer",
        "number",
        "string",
        "array",
        "object",
    ]
