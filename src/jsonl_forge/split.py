"""Deterministic train/val/test splitting without leakage.

The split runs in two streaming passes over the input:

1. **Plan.** Every row is mapped to a *unit*: its group (``--group-by``) or the
   row itself. For each unit we record its size and its stratum (the
   ``--stratify`` label; for groups, the group's most common label). Only these
   small per-unit records are kept, never the rows.
2. **Assign.** Units are shuffled with ``random.Random(seed)``, then, stratum
   by stratum and largest unit first, each unit goes to the split that is
   furthest below its target share of that stratum. With unit size 1 this hits
   the requested proportions exactly (up to rounding) in every stratum; with
   groups it is a greedy bin-packing that stays close.
3. **Write.** The input is read again and each row is written to its unit's split.

Because a unit is assigned as a whole, no group can appear in two splits.
The same input and seed always give the same split.
"""

from __future__ import annotations

import os
import random
from array import array
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .fields import MISSING, canonical, get_path
from .io import Row, open_writer

__all__ = ["SPLIT_NAMES", "SplitPlan", "assign_units", "plan_split", "split_file", "write_split"]

SPLIT_NAMES = ("train", "val", "test")
MISSING_LABEL = "<missing>"


def _label_of(value: Any) -> str:
    if value is MISSING:
        return MISSING_LABEL
    return value if isinstance(value, str) else canonical(value)


@dataclass
class SplitPlan:
    """Result of the planning pass: which split every row goes to."""

    ratios: tuple[float, ...]
    seed: int
    stratify: str | None
    group_by: str | None
    strata: list[str] = field(default_factory=list)
    row_units: array[int] = field(default_factory=lambda: array("I"))
    unit_sizes: array[int] = field(default_factory=lambda: array("I"))
    unit_strata: array[int] = field(default_factory=lambda: array("I"))
    unit_split: bytearray = field(default_factory=bytearray)
    rows_without_group: int = 0

    @property
    def rows(self) -> int:
        return len(self.row_units)

    def split_of_row(self, ordinal: int) -> int:
        return self.unit_split[self.row_units[ordinal]]


def plan_split(
    rows: Iterable[Row],
    *,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    stratify: str | None = None,
    group_by: str | None = None,
) -> SplitPlan:
    """First pass: collect units and strata, then assign units to splits."""
    _check_ratios(ratios)
    plan = SplitPlan(tuple(ratios), seed, stratify, group_by)
    stratum_ids: dict[str, int] = {}
    group_ids: dict[str, int] = {}
    # For groups whose rows carry more than one label we need full counts to
    # find the majority; single-label groups (the common case) need none.
    mixed: dict[int, Counter[int]] = {}

    def stratum_id(label: str) -> int:
        sid = stratum_ids.get(label)
        if sid is None:
            sid = stratum_ids[label] = len(plan.strata)
            plan.strata.append(label)
        return sid

    for row in rows:
        label = stratum_id(_label_of(get_path(row.data, stratify))) if stratify else 0
        unit: int | None = None
        if group_by:
            value = get_path(row.data, group_by)
            if value is MISSING or value is None:
                plan.rows_without_group += 1
            else:
                key = value if isinstance(value, str) else canonical(value)
                unit = group_ids.get(key)
                if unit is None:
                    unit = group_ids[key] = len(plan.unit_sizes)
                    plan.unit_sizes.append(0)
                    plan.unit_strata.append(label)
        if unit is None:
            unit = len(plan.unit_sizes)
            plan.unit_sizes.append(0)
            plan.unit_strata.append(label)
        plan.unit_sizes[unit] += 1
        if plan.unit_strata[unit] != label or unit in mixed:
            counts = mixed.get(unit)
            if counts is None:
                counts = mixed[unit] = Counter({plan.unit_strata[unit]: plan.unit_sizes[unit] - 1})
            counts[label] += 1
        plan.row_units.append(unit)

    if not stratify:
        plan.strata = ["all"] if plan.rows else []
    for unit, counts in mixed.items():
        # Majority label; ties go to the label that sorts first, for determinism.
        best = min(counts.items(), key=lambda kv: (-kv[1], plan.strata[kv[0]]))
        plan.unit_strata[unit] = best[0]

    plan.unit_split = assign_units(plan.unit_sizes, plan.unit_strata, ratios, seed)
    return plan


def _check_ratios(ratios: Sequence[float]) -> None:
    if len(ratios) != len(SPLIT_NAMES):
        raise ValueError("expected three ratios (train, val, test)")
    if any(r < 0 for r in ratios):
        raise ValueError("split ratios must not be negative")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1, got {sum(ratios):g}")


def assign_units(
    sizes: Sequence[int], strata: Sequence[int], ratios: Sequence[float], seed: int
) -> bytearray:
    """Assign each unit to a split index, deterministically for a given seed."""
    rng = random.Random(seed)
    order = list(range(len(sizes)))
    rng.shuffle(order)
    by_stratum: dict[int, list[int]] = {}
    for unit in order:
        by_stratum.setdefault(strata[unit], []).append(unit)

    result = bytearray(len(sizes))
    n_splits = len(ratios)
    for stratum in sorted(by_stratum):
        units = by_stratum[stratum]
        units.sort(key=lambda u: -sizes[u])  # stable: shuffled order among equal sizes
        counts = [0] * n_splits
        assigned = 0
        for unit in units:
            size = sizes[unit]
            target_total = assigned + size
            best = max(range(n_splits), key=lambda s: (ratios[s] * target_total - counts[s], -s))
            result[unit] = best
            counts[best] += size
            assigned += size
    return result


def write_split(
    rows: Iterable[Row],
    plan: SplitPlan,
    out_dir: str | os.PathLike[str],
    *,
    suffix: str = ".jsonl",
) -> dict[str, Any]:
    """Second pass: write each row to its split file and return the report."""
    stratify, group_by = plan.stratify, plan.group_by
    counts = [0] * len(SPLIT_NAMES)
    labels: list[Counter[str]] = [Counter() for _ in SPLIT_NAMES]
    groups: list[set[str]] = [set() for _ in SPLIT_NAMES]
    paths = [os.path.join(os.fspath(out_dir), f"{name}{suffix}") for name in SPLIT_NAMES]
    with (
        open_writer(paths[0]) as train,
        open_writer(paths[1]) as val,
        open_writer(paths[2]) as test,
    ):
        writers = (train, val, test)
        for ordinal, row in enumerate(rows):
            if ordinal >= plan.rows:
                raise RuntimeError("input changed between passes")
            split = plan.split_of_row(ordinal)
            writers[split].write_row(row)
            counts[split] += 1
            if stratify:
                labels[split][_label_of(get_path(row.data, stratify))] += 1
            if group_by:
                value = get_path(row.data, group_by)
                if value is not MISSING and value is not None:
                    groups[split].add(value if isinstance(value, str) else canonical(value))
    if sum(counts) != plan.rows:
        raise RuntimeError("input changed between passes")
    return _report(plan, counts, labels, groups, paths)


def _report(
    plan: SplitPlan,
    counts: list[int],
    labels: list[Counter[str]],
    groups: list[set[str]],
    paths: list[str],
) -> dict[str, Any]:
    total = sum(counts)
    splits: dict[str, Any] = {}
    for i, name in enumerate(SPLIT_NAMES):
        entry: dict[str, Any] = {
            "file": paths[i],
            "rows": counts[i],
            "fraction": round(counts[i] / total, 6) if total else 0.0,
            "target": plan.ratios[i],
        }
        if plan.stratify:
            n = counts[i]
            entry["labels"] = {
                label: {"count": c, "fraction": round(c / n, 6) if n else 0.0}
                for label, c in sorted(labels[i].items(), key=lambda kv: (-kv[1], kv[0]))
            }
        if plan.group_by:
            entry["groups"] = len(groups[i])
        splits[name] = entry
    report: dict[str, Any] = {
        "rows": total,
        "seed": plan.seed,
        "ratios": dict(zip(SPLIT_NAMES, plan.ratios, strict=False)),
        "stratify": plan.stratify,
        "group_by": plan.group_by,
        "splits": splits,
    }
    if plan.stratify:
        overall: Counter[str] = Counter()
        for c in labels:
            overall.update(c)
        report["labels"] = {
            label: {"count": c, "fraction": round(c / total, 6) if total else 0.0}
            for label, c in sorted(overall.items(), key=lambda kv: (-kv[1], kv[0]))
        }
    if plan.group_by:
        seen: Counter[str] = Counter()
        for g in groups:
            seen.update(g)
        report["groups"] = len(seen)
        report["groups_in_multiple_splits"] = sum(1 for n in seen.values() if n > 1)
        report["rows_without_group"] = plan.rows_without_group
    return report


def split_file(
    path: str,
    out_dir: str | os.PathLike[str],
    *,
    read: Callable[[str], Iterable[Row]],
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    stratify: str | None = None,
    group_by: str | None = None,
    suffix: str = ".jsonl",
) -> dict[str, Any]:
    """Plan and write a split of the (re-readable) file at ``path``."""
    plan = plan_split(read(path), ratios=ratios, seed=seed, stratify=stratify, group_by=group_by)
    return write_split(read(path), plan, out_dir, suffix=suffix)
