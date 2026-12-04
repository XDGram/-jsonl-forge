from __future__ import annotations

import random
from typing import Any

import pytest

from jsonl_forge.dedupe import (
    DedupeResult,
    ExactDeduper,
    LSHIndex,
    MinHasher,
    NearDeduper,
    dedupe_rows,
    jaccard,
    key_text,
    normalize_text,
    optimal_bands,
    shingles,
)
from jsonl_forge.io import Row


def _rows(datas: list[dict[str, Any]]) -> list[Row]:
    return [Row(i + 1, d, b"") for i, d in enumerate(datas)]


# ---------------------------------------------------------------- exact


def test_exact_dedupe_keeps_first_occurrence_in_order() -> None:
    rows = _rows(
        [
            {"id": 1, "prompt": "a"},
            {"id": 2, "prompt": "b"},
            {"id": 3, "prompt": "a"},
            {"id": 4, "prompt": "c"},
            {"id": 5, "prompt": "b"},
        ]
    )
    result = DedupeResult()
    kept = list(dedupe_rows(rows, keys=["prompt"], result=result))
    assert [r.data["id"] for r in kept] == [1, 2, 4]
    assert (result.rows_in, result.kept, result.duplicates) == (5, 3, 2)


def test_exact_dedupe_whole_row_and_key_order_insensitive() -> None:
    rows = _rows([{"a": 1, "b": 2}, {"b": 2, "a": 1}, {"a": 1, "b": 3}])
    assert [r.line_no for r in dedupe_rows(rows)] == [1, 3]


def test_exact_dedupe_multiple_keys_and_types() -> None:
    rows = _rows(
        [
            {"p": "x", "c": "1"},
            {"p": "x", "c": 1},  # 1 and "1" are different values
            {"p": "x", "c": "1", "other": True},
            {"p": "y", "c": "1"},
        ]
    )
    assert [r.line_no for r in dedupe_rows(rows, keys=["p", "c"])] == [1, 2, 4]


def test_exact_normalize_ignores_case_and_whitespace() -> None:
    rows = _rows([{"p": "Hello  World"}, {"p": " hello world "}, {"p": "hello"}])
    assert len(list(dedupe_rows(rows, keys=["p"]))) == 3
    assert [r.line_no for r in dedupe_rows(rows, keys=["p"], normalize=True)] == [1, 3]


def test_rows_missing_the_key_are_kept() -> None:
    rows = _rows([{"p": "a"}, {"q": 1}, {"q": 1}, {"p": "a"}])
    result = DedupeResult()
    kept = list(dedupe_rows(rows, keys=["p"], result=result))
    assert [r.line_no for r in kept] == [1, 2, 3]
    assert result.missing_key == 2
    near = DedupeResult()
    assert len(list(dedupe_rows(rows, keys=["p"], near=0.9, result=near))) == 3
    assert near.missing_key == 2


def test_nested_keys() -> None:
    rows = _rows([{"m": {"t": "a"}}, {"m": {"t": "a"}}, {"m": {"t": "b"}}])
    assert len(list(dedupe_rows(rows, keys=["m.t"]))) == 2


def test_exact_cluster_report() -> None:
    rows = _rows([{"p": "a"}, {"p": "b"}, {"p": "a"}, {"p": "a"}])
    result = DedupeResult()
    list(dedupe_rows(rows, keys=["p"], collect_clusters=True, result=result))
    report = result.report()
    assert report["mode"] == "exact"
    assert report["clusters"] == [
        {
            "kept": {"line": 1, "text": "a"},
            "size": 3,
            "duplicates": [
                {"line": 3, "similarity": 1.0, "text": "a"},
                {"line": 4, "similarity": 1.0, "text": "a"},
            ],
        }
    ]


def test_exact_deduper_digest() -> None:
    d = ExactDeduper(["a"])
    assert d.digest({"b": 1}) is None
    digest = d.digest({"a": 1})
    assert digest is not None
    assert len(digest) == 16
    assert d.check(digest, 0) is None
    assert d.check(digest, 1) == 0
    assert len(d) == 1


# ---------------------------------------------------------------- minhash building blocks


def test_shingles_and_jaccard() -> None:
    assert shingles("The quick, brown fox!", 2) == {"the quick", "quick brown", "brown fox"}
    assert shingles("Hello", 3) == {"hello"}
    assert shingles("  ", 3) == set()
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0


def test_key_text() -> None:
    assert key_text({"a": "x", "b": [1]}, ["a", "b"]) == "x\n[1]"
    assert key_text({"a": "x"}, ["z"]) is None
    assert key_text({"b": 1, "a": 2}, []) == '{"a":2,"b":1}'
    assert normalize_text("  A  b ") == "a b"


def test_packed_signature_matches_reference_implementation() -> None:
    hasher = MinHasher(num_perm=64, shingle_size=2, seed=7)
    rng = random.Random(0)
    for _ in range(20):
        words = [f"w{rng.randrange(50)}" for _ in range(rng.randrange(1, 30))]
        items = shingles(" ".join(words), 2)
        assert list(hasher.signature_of(items)) == hasher.reference_signature(items)
    assert list(hasher.signature_of([])) == hasher.reference_signature([]) == [0xFFFFFFFF] * 64


def test_signature_estimates_jaccard() -> None:
    hasher = MinHasher(num_perm=256, shingle_size=1, seed=3)
    a = {f"t{i}" for i in range(100)}
    b = {f"t{i}" for i in range(20, 120)}  # J = 80 / 120
    sa, sb = hasher.signature_of(a), hasher.signature_of(b)
    estimate = sum(x == y for x, y in zip(sa, sb, strict=True)) / 256
    assert estimate == pytest.approx(jaccard(a, b), abs=0.1)


def test_minhasher_validation() -> None:
    with pytest.raises(ValueError, match="num_perm"):
        MinHasher(num_perm=1)
    with pytest.raises(ValueError, match="shingle_size"):
        MinHasher(shingle_size=0)


@pytest.mark.parametrize("threshold", [0.5, 0.7, 0.8, 0.9, 0.95])
def test_optimal_bands_fit_and_put_threshold_on_the_curve(threshold: float) -> None:
    bands, rows = optimal_bands(threshold, 128)
    assert bands * rows <= 128

    def p(s: float) -> float:
        return 1 - (1 - s**rows) ** bands

    assert p(threshold) > 0.6  # recall-weighted: at the threshold most pairs are candidates
    assert p(threshold - 0.3) < 0.1


def test_optimal_bands_validation() -> None:
    with pytest.raises(ValueError, match="threshold"):
        optimal_bands(0.0, 128)


def test_lsh_index() -> None:
    index = LSHIndex(num_perm=8, bands=4, rows=2)
    hasher = MinHasher(num_perm=8, shingle_size=1)
    s1 = hasher.signature_of({"a", "b", "c"})
    i1 = index.add(s1)
    i2 = index.add(s1)  # identical signature lands in the same buckets (list path)
    assert index.candidates(s1) == {i1, i2}
    assert index.similarity(i1, s1) == 1.0
    assert index.best_match(s1, 0.9) == (i1, 1.0)
    other = hasher.signature_of({"x", "y", "z"})
    assert index.best_match(other, 0.9) is None
    with pytest.raises(ValueError, match="bands"):
        LSHIndex(num_perm=8, bands=3, rows=3)


def test_near_deduper_validation() -> None:
    with pytest.raises(ValueError, match="threshold"):
        NearDeduper(threshold=1.5)
    with pytest.raises(ValueError, match="bands"):
        NearDeduper(bands=0)
    assert NearDeduper(num_perm=64, bands=8).index.rows == 8


# ---------------------------------------------------------------- near-duplicate quality


def _doc(rng: random.Random, n: int = 60) -> list[str]:
    return [f"w{rng.randrange(100_000)}" for _ in range(n)]


def _variant(rng: random.Random, words: list[str], edits: int) -> list[str]:
    out = list(words)
    for pos in rng.sample(range(len(out)), edits):
        out[pos] = f"x{rng.randrange(100_000)}"
    return out


def _is_flagged(a: list[str], b: list[str], threshold: float, seed: int) -> bool:
    deduper = NearDeduper(threshold=threshold, num_perm=128, shingle_size=3, seed=seed)
    assert deduper.check(" ".join(a)) is None
    return deduper.check(" ".join(b)) is not None


def test_minhash_finds_known_near_duplicates() -> None:
    """Pairs with true Jaccard >= 0.9 are found at threshold 0.8 (recall >= 95%)."""
    rng = random.Random(1234)
    found = total = 0
    for trial in range(200):
        a = _doc(rng, 200)
        b = _variant(rng, a, 2)  # 2 edits in 200 words -> 3-shingle Jaccard ~0.94
        if jaccard(shingles(" ".join(a), 3), shingles(" ".join(b), 3)) < 0.9:
            continue
        total += 1
        found += _is_flagged(a, b, 0.8, seed=trial)
    assert total >= 150
    assert found / total >= 0.95, (found, total)


def test_minhash_false_positive_rate_is_below_one_percent() -> None:
    """Pairs with true Jaccard <= threshold - 0.2 are flagged less than 1% of the time."""
    rng = random.Random(99)
    flagged = total = 0
    threshold = 0.8
    for trial in range(300):
        a = _doc(rng, 60)
        b = _variant(rng, a, 6)  # ~0.6 or less for 3-shingles
        if jaccard(shingles(" ".join(a), 3), shingles(" ".join(b), 3)) > threshold - 0.2:
            continue
        total += 1
        flagged += _is_flagged(a, b, threshold, seed=trial)
    assert total >= 200
    assert flagged / total < 0.01, (flagged, total)


def test_unrelated_documents_are_never_merged() -> None:
    rng = random.Random(5)
    rows = _rows([{"t": " ".join(_doc(rng, 30))} for _ in range(1000)])
    result = DedupeResult()
    kept = list(dedupe_rows(rows, keys=["t"], near=0.7, result=result))
    assert len(kept) == 1000
    assert result.duplicates == 0


def test_near_dedupe_rows_and_report() -> None:
    base = "the quick brown fox jumps over the lazy dog near the quiet river bank today"
    rows = _rows(
        [
            {"id": 1, "t": base},
            {"id": 2, "t": "something completely different about databases and indexes"},
            {"id": 3, "t": base.upper()},  # exact after normalisation
            {"id": 4, "t": base + " again"},  # near
            {"id": 5, "t": ""},
            {"id": 6, "t": "   "},  # both empty -> identical
        ]
    )
    result = DedupeResult()
    kept = list(dedupe_rows(rows, keys=["t"], near=0.7, collect_clusters=True, result=result))
    assert [r.data["id"] for r in kept] == [1, 2, 5]
    report = result.report()
    assert report["mode"] == "near"
    assert report["bands"] * report["rows_per_band"] <= report["num_perm"]
    clusters = {c["kept"]["line"]: c for c in report["clusters"]}
    assert [d["line"] for d in clusters[1]["duplicates"]] == [3, 4]
    assert clusters[1]["duplicates"][0]["similarity"] == 1.0
    assert 0.7 <= clusters[1]["duplicates"][1]["similarity"] < 1.0
    assert [d["line"] for d in clusters[5]["duplicates"]] == [6]


def test_near_dedupe_is_deterministic() -> None:
    rng = random.Random(8)
    docs = [_doc(rng, 40) for _ in range(50)]
    texts = [" ".join(d) for d in docs] + [" ".join(_variant(rng, d, 1)) for d in docs[:20]]
    rows = _rows([{"t": t} for t in texts])
    first = [r.line_no for r in dedupe_rows(rows, keys=["t"], near=0.8)]
    second = [r.line_no for r in dedupe_rows(rows, keys=["t"], near=0.8)]
    assert first == second
    assert len(first) < 70


def test_preview_truncation() -> None:
    rows = _rows([{"t": "word " * 100}, {"t": "word " * 100}])
    result = DedupeResult()
    list(dedupe_rows(rows, keys=["t"], collect_clusters=True, result=result))
    text = result.report()["clusters"][0]["kept"]["text"]
    assert len(text) == 200
    assert text.endswith("…")
