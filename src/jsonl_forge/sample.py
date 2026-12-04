"""Uniform random sampling of streams of unknown length.

:func:`reservoir_sample` implements Algorithm L (Li, 1994): it keeps ``k``
items and, instead of drawing a random number for every item like Algorithm R,
draws how many items to *skip* before the next replacement. Each item ends up
in the sample with probability exactly ``k / n`` and memory is ``O(k)``, so it
works on files far larger than RAM.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

__all__ = ["bernoulli_sample", "reservoir_sample"]

T = TypeVar("T")


def _open_unit(rng: random.Random) -> float:
    """A uniform float in the open interval (0, 1)."""
    while True:
        u = rng.random()
        if u > 0.0:
            return u


def reservoir_sample(items: Iterable[T], k: int, rng: random.Random) -> list[T]:
    """Return ``k`` items chosen uniformly at random (all items if fewer than ``k``).

    The result is in reservoir order, not input order.
    """
    if k < 0:
        raise ValueError("sample size must not be negative")
    iterator = iter(items)
    reservoir = list(islice(iterator, k))
    if k == 0 or len(reservoir) < k:
        return reservoir
    w = math.exp(math.log(_open_unit(rng)) / k)
    while True:
        skip = 0 if w >= 1.0 else math.floor(math.log(_open_unit(rng)) / math.log1p(-w))
        nxt = list(islice(iterator, skip, skip + 1))
        if not nxt:
            return reservoir
        reservoir[rng.randrange(k)] = nxt[0]
        w *= math.exp(math.log(_open_unit(rng)) / k)


def bernoulli_sample(items: Iterable[T], fraction: float, rng: random.Random) -> Iterator[T]:
    """Yield each item independently with probability ``fraction`` (streaming)."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    for item in items:
        if rng.random() < fraction:
            yield item
