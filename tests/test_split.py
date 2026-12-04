from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from jsonl_forge.io import Row, read_rows
from jsonl_forge.split import SPLIT_NAMES, assign_units, plan_split, split_file, write_split

from .conftest import read_jsonl, write_jsonl


def _dataset(n: int = 1000, seed: int = 0) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    labels = ["good"] * 70 + ["bad"] * 25 + ["rare"] * 5
    rows = []
    for i in range(n):
        rows.append({"id": i, "label": rng.choice(labels), "conv": f"c{rng.randrange(n // 4)}"})
    return rows


def _read(path: str) -> Iterable[Row]:
    return read_rows(path)


def _split(
    tmp_path: Path, rows: list[dict[str, Any]], name: str = "out", **kwargs: Any
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    src = write_jsonl(tmp_path / f"{name}.jsonl", rows)
    out_dir = tmp_path / name
    report = split_file(str(src), out_dir, read=_read, **kwargs)
    parts = {s: read_jsonl(out_dir / f"{s}.jsonl") for s in SPLIT_NAMES}
    return report, parts


def test_split_is_deterministic(tmp_path: Path) -> None:
    rows = _dataset()
    _, a = _split(tmp_path, rows, "a", seed=42, stratify="label", group_by="conv")
    _, b = _split(tmp_path, rows, "b", seed=42, stratify="label", group_by="conv")
    _, c = _split(tmp_path, rows, "c", seed=43, stratify="label", group_by="conv")
    assert a == b
    assert a != c


def test_every_row_lands_in_exactly_one_split_in_input_order(tmp_path: Path) -> None:
    rows = _dataset(500)
    _, parts = _split(tmp_path, rows, seed=1)
    ids = [r["id"] for part in parts.values() for r in part]
    assert sorted(ids) == list(range(500))
    for part in parts.values():
        part_ids = [r["id"] for r in part]
        assert part_ids == sorted(part_ids)


@pytest.mark.parametrize("ratios", [(0.8, 0.1, 0.1), (0.7, 0.15, 0.15), (0.5, 0.5, 0.0)])
def test_proportions_without_groups_are_exact(tmp_path: Path, ratios: tuple[float, ...]) -> None:
    report, parts = _split(tmp_path, _dataset(1000), ratios=ratios, seed=3)
    for name, ratio in zip(SPLIT_NAMES, ratios, strict=True):
        assert abs(len(parts[name]) - ratio * 1000) <= 1
        assert report["splits"][name]["rows"] == len(parts[name])


def test_stratification_keeps_label_proportions(tmp_path: Path) -> None:
    rows = _dataset(2000, seed=5)
    overall = Counter(r["label"] for r in rows)
    report, parts = _split(tmp_path, rows, stratify="label", seed=9)
    for name, part in parts.items():
        counts = Counter(r["label"] for r in part)
        for label, total in overall.items():
            expected = total / len(rows)
            assert counts[label] / len(part) == pytest.approx(expected, abs=0.01), (name, label)
        assert report["splits"][name]["labels"]["good"]["count"] == counts["good"]
    assert set(report["labels"]) == {"good", "bad", "rare"}


def test_stratification_beats_unstratified_on_rare_labels(tmp_path: Path) -> None:
    rows = [{"id": i, "label": "rare" if i % 50 == 0 else "common"} for i in range(500)]
    _, parts = _split(tmp_path, rows, "s", stratify="label", seed=0)
    rare = [sum(r["label"] == "rare" for r in parts[s]) for s in SPLIT_NAMES]
    assert rare == [8, 1, 1]


def test_groups_never_leak_across_splits(tmp_path: Path) -> None:
    rows = _dataset(3000, seed=2)
    report, parts = _split(tmp_path, rows, stratify="label", group_by="conv", seed=11)
    owner: dict[str, str] = {}
    for name, part in parts.items():
        for r in part:
            assert owner.setdefault(r["conv"], name) == name, f"group {r['conv']} leaked"
    assert report["groups_in_multiple_splits"] == 0
    assert report["groups"] == len({r["conv"] for r in rows})
    for name, ratio in zip(SPLIT_NAMES, (0.8, 0.1, 0.1), strict=True):
        assert len(parts[name]) / len(rows) == pytest.approx(ratio, abs=0.02)


def test_mixed_label_groups_use_majority_label() -> None:
    rows = [
        Row(1, {"g": "a", "label": "x"}, b""),
        Row(2, {"g": "a", "label": "y"}, b""),
        Row(3, {"g": "a", "label": "y"}, b""),
        Row(4, {"g": "b", "label": "x"}, b""),
        Row(5, {"g": "c", "label": "z"}, b""),
        Row(6, {"g": "c", "label": "w"}, b""),  # tie -> label that sorts first ("w")
    ]
    plan = plan_split(rows, stratify="label", group_by="g")
    strata = [plan.strata[s] for s in plan.unit_strata]
    assert strata == ["y", "x", "w"]
    assert list(plan.unit_sizes) == [3, 1, 2]


def test_rows_without_group_key_are_their_own_units(tmp_path: Path) -> None:
    rows = [{"id": i, "conv": None if i % 2 else "same"} for i in range(20)]
    report, parts = _split(tmp_path, rows, group_by="conv", seed=0)
    assert report["rows_without_group"] == 10
    homes = [name for name, part in parts.items() if any(r["conv"] == "same" for r in part)]
    assert len(homes) == 1


def test_missing_and_non_string_labels(tmp_path: Path) -> None:
    rows = [{"id": i, "label": [1, 2, 3, None][i % 4]} for i in range(40)] + [{"id": 99}]
    report, _ = _split(tmp_path, rows, stratify="label", seed=0)
    assert set(report["labels"]) == {"1", "2", "3", "null", "<missing>"}


def test_numeric_group_keys(tmp_path: Path) -> None:
    rows = [{"id": i, "g": i % 7} for i in range(70)]
    report, parts = _split(tmp_path, rows, group_by="g", seed=0)
    assert report["groups"] == 7
    for part in parts.values():
        for g in {r["g"] for r in part}:
            assert sum(r["g"] == g for r in part) == 10


def test_assign_units_hits_targets_with_unit_sizes() -> None:
    sizes = [1] * 10
    result = assign_units(sizes, [0] * 10, (0.8, 0.1, 0.1), seed=0)
    assert Counter(result) == {0: 8, 1: 1, 2: 1}
    zero_test = assign_units([1] * 10, [0] * 10, (0.5, 0.5, 0.0), seed=0)
    assert 2 not in zero_test


@pytest.mark.parametrize(
    ("ratios", "message"),
    [((0.5, 0.5), "three ratios"), ((0.9, 0.2, -0.1), "negative"), ((0.5, 0.2, 0.2), "sum to 1")],
)
def test_invalid_ratios(ratios: tuple[float, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        plan_split([], ratios=ratios)


def test_empty_input(tmp_path: Path) -> None:
    report, parts = _split(tmp_path, [])
    assert report["rows"] == 0
    assert all(part == [] for part in parts.values())


def test_input_change_between_passes_is_detected(tmp_path: Path) -> None:
    plan = plan_split([Row(1, {"a": 1}, b"{}")])
    with pytest.raises(RuntimeError, match="input changed"):
        write_split([Row(1, {}, b"{}"), Row(2, {}, b"{}")], plan, tmp_path)
    with pytest.raises(RuntimeError, match="input changed"):
        write_split([], plan, tmp_path)
