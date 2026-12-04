from __future__ import annotations

import random
from collections import Counter

import pytest

from jsonl_forge.sample import bernoulli_sample, reservoir_sample


def test_reservoir_returns_k_distinct_items() -> None:
    sample = reservoir_sample(range(10_000), 100, random.Random(1))
    assert len(sample) == 100
    assert len(set(sample)) == 100
    assert all(0 <= x < 10_000 for x in sample)


def test_reservoir_small_inputs_and_zero() -> None:
    assert sorted(reservoir_sample(range(5), 10, random.Random(0))) == [0, 1, 2, 3, 4]
    assert reservoir_sample(range(5), 5, random.Random(0)) == [0, 1, 2, 3, 4]
    assert reservoir_sample(range(5), 0, random.Random(0)) == []
    assert reservoir_sample([], 3, random.Random(0)) == []
    with pytest.raises(ValueError, match="negative"):
        reservoir_sample(range(5), -1, random.Random(0))


def test_reservoir_is_deterministic_for_a_seed() -> None:
    a = reservoir_sample(range(1000), 10, random.Random(7))
    b = reservoir_sample(range(1000), 10, random.Random(7))
    c = reservoir_sample(range(1000), 10, random.Random(8))
    assert a == b
    assert a != c


def test_reservoir_consumes_a_generator_once() -> None:
    consumed = []

    def gen() -> object:
        for i in range(1000):
            consumed.append(i)
            yield i

    reservoir_sample(gen(), 10, random.Random(0))
    assert consumed == list(range(1000))


def test_reservoir_sampling_is_uniform() -> None:
    """Chi-square test: every item is selected with probability k/n.

    20,000 runs of choosing k=5 from n=20 items. Under uniformity each item is
    expected 5,000 times; with 19 degrees of freedom the 99.9% critical value is
    43.82. The master seed is fixed, so this test is deterministic, not flaky.
    """
    n, k, runs = 20, 5, 20_000
    master = random.Random(20240601)
    counts: Counter[int] = Counter()
    for _ in range(runs):
        counts.update(reservoir_sample(range(n), k, random.Random(master.getrandbits(64))))
    expected = runs * k / n
    chi2 = sum((counts[i] - expected) ** 2 / expected for i in range(n))
    assert chi2 < 43.82, chi2


def test_reservoir_position_is_uniform_for_long_streams() -> None:
    """Early, middle and late items are equally likely (catches skip-logic bias)."""
    n, k, runs = 1000, 10, 3000
    master = random.Random(42)
    buckets: Counter[int] = Counter()
    for _ in range(runs):
        for x in reservoir_sample(range(n), k, random.Random(master.getrandbits(64))):
            buckets[x * 10 // n] += 1
    expected = runs * k / 10
    chi2 = sum((buckets[b] - expected) ** 2 / expected for b in range(10))
    assert chi2 < 27.88, chi2  # 9 degrees of freedom, p = 0.001


def test_bernoulli_sample() -> None:
    picked = list(bernoulli_sample(range(10_000), 0.1, random.Random(3)))
    assert 850 < len(picked) < 1150
    assert picked == sorted(picked)
    assert list(bernoulli_sample(range(10), 0.0, random.Random(3))) == []
    assert list(bernoulli_sample(range(10), 1.0, random.Random(3))) == list(range(10))
    with pytest.raises(ValueError, match="fraction"):
        list(bernoulli_sample(range(10), 1.5, random.Random(3)))
