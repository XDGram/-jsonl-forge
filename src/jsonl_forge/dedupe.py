"""Exact and near-duplicate detection.

Exact mode hashes the canonical JSON of the key fields with BLAKE2b and keeps a
set of 16-byte digests, so memory grows with the number of *unique keys*, never
with row size.

Near mode implements MinHash with locality-sensitive hashing (LSH):

1. The key text is lower-cased, split into words, and turned into a set of
   *shingles* (runs of ``shingle_size`` consecutive words).
2. Each shingle is hashed to 64 bits with BLAKE2b. ``num_perm`` random hash
   functions ``h_i(x) = (a_i * x + b_i) mod 2**64`` play the role of random
   permutations, and the signature is ``min_x h_i(x)`` for each ``i`` (top 32
   bits kept). For two sets A and B, ``P[min h(A) == min h(B)] = J(A, B)``, the
   Jaccard similarity, so the fraction of equal signature slots estimates J.
3. The signature is cut into ``bands`` bands of ``rows`` slots. Two documents
   that agree on every slot of at least one band become *candidates*; the
   probability of that is ``1 - (1 - J**rows)**bands``, an S-curve whose
   steepness is set by choosing ``bands`` and ``rows`` for the threshold.
4. Candidates are verified with the full signature, and a row is a duplicate
   when its estimated similarity to an already-kept row is at least the
   threshold.

All ``num_perm`` hash functions are evaluated in one big-integer
multiply-add: the ``a_i`` and ``b_i`` are packed into 128-bit lanes of a single
Python ``int``, so ``A * x + B`` computes every ``a_i * x + b_i`` at once in C,
and the lanes are unpacked through a ``memoryview``. That makes pure-Python
MinHash about 3x faster than a per-permutation loop.

Clusters are star-shaped: every duplicate is attached to the first kept row it
matched, and duplicates are never indexed themselves.
"""

from __future__ import annotations

import hashlib
import random
import re
from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from operator import eq
from typing import Any

from .fields import MISSING, canonical, get_path
from .io import Row

__all__ = [
    "Cluster",
    "DedupeResult",
    "ExactDeduper",
    "LSHIndex",
    "MinHasher",
    "NearDeduper",
    "dedupe_rows",
    "jaccard",
    "key_text",
    "normalize_text",
    "optimal_bands",
    "shingles",
]

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_LANE_BITS = 128
_MASK64 = (1 << 64) - 1
_PREVIEW = 200


def normalize_text(text: str) -> str:
    """Lower-case and collapse whitespace."""
    return " ".join(text.lower().split())


def key_text(data: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    """The text used for near-duplicate comparison, or ``None`` if a key is missing.

    String values are used as-is; other values are rendered as canonical JSON.
    With no keys, the whole row (as canonical JSON) is used.
    """
    if not keys:
        return canonical(data)
    parts = []
    for key in keys:
        value = get_path(data, key)
        if value is MISSING:
            return None
        parts.append(value if isinstance(value, str) else canonical(value))
    return "\n".join(parts)


def shingles(text: str, size: int) -> set[str]:
    """Word ``size``-grams of ``text`` (lower-cased). Short texts give one shingle."""
    words = _WORD_RE.findall(text.lower())
    if not words:
        return set()
    if len(words) <= size:
        return {" ".join(words)}
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    """Exact Jaccard similarity of two sets (1.0 for two empty sets)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


class MinHasher:
    """Computes MinHash signatures of ``num_perm`` 32-bit values."""

    def __init__(self, num_perm: int = 128, shingle_size: int = 3, seed: int = 1) -> None:
        if num_perm < 2:
            raise ValueError("num_perm must be at least 2")
        if shingle_size < 1:
            raise ValueError("shingle_size must be at least 1")
        self.num_perm = num_perm
        self.shingle_size = shingle_size
        rng = random.Random(seed)
        # a_i < 2**63 and x < 2**64 keep a_i * x + b_i below 2**128, so lanes never carry.
        self._a = [rng.getrandbits(63) | 1 for _ in range(num_perm)]
        self._b = [rng.getrandbits(64) for _ in range(num_perm)]
        self._packed_a = sum(a << (i * _LANE_BITS) for i, a in enumerate(self._a))
        self._packed_b = sum(b << (i * _LANE_BITS) for i, b in enumerate(self._b))
        self._nbytes = num_perm * _LANE_BITS // 8 + 16
        self._empty = array("I", [0xFFFFFFFF]) * num_perm

    def signature(self, text: str) -> array[int]:
        """MinHash signature of the shingles of ``text``."""
        return self.signature_of(shingles(text, self.shingle_size))

    def signature_of(self, items: Iterable[str]) -> array[int]:
        hashes = {_hash64(s) for s in items}
        if not hashes:
            return array("I", self._empty)
        pa, pb, nbytes, k = self._packed_a, self._packed_b, self._nbytes, self.num_perm
        # Each column holds the low 64 bits of every lane, i.e. (a_i * x + b_i) mod 2**64.
        columns = [
            memoryview((pa * x + pb).to_bytes(nbytes, "little")).cast("Q")[: 2 * k : 2]
            for x in hashes
        ]
        if len(columns) == 1:
            mins: Iterable[int] = columns[0].tolist()
        else:
            mins = map(min, *columns)
        return array("I", [m >> 32 for m in mins])

    def reference_signature(self, items: Iterable[str]) -> list[int]:
        """Slow, obviously-correct signature used to test the packed implementation."""
        hashes = {_hash64(s) for s in items}
        if not hashes:
            return list(self._empty)
        return [
            min(((a * x + b) & _MASK64) for x in hashes) >> 32
            for a, b in zip(self._a, self._b, strict=True)
        ]


def _false_positive_area(threshold: float, bands: int, rows: int, steps: int = 200) -> float:
    def prob(s: float) -> float:
        return 1.0 - (1.0 - s**rows) ** bands

    return _integrate(prob, 0.0, threshold, steps)


def _false_negative_area(threshold: float, bands: int, rows: int, steps: int = 200) -> float:
    def prob(s: float) -> float:
        return (1.0 - s**rows) ** bands

    return _integrate(prob, threshold, 1.0, steps)


def _integrate(f: Callable[[float], float], lo: float, hi: float, steps: int) -> float:
    if hi <= lo:
        return 0.0
    width = (hi - lo) / steps
    total = 0.5 * (f(lo) + f(hi))
    for i in range(1, steps):
        total += f(lo + i * width)
    return total * width


@lru_cache(maxsize=64)
def optimal_bands(
    threshold: float, num_perm: int, fp_weight: float = 0.1, fn_weight: float = 0.9
) -> tuple[int, int]:
    """Choose ``(bands, rows)`` with ``bands * rows <= num_perm`` for ``threshold``.

    Minimises the weighted area under the LSH S-curve on the wrong side of the
    threshold (false-positive area below it, false-negative area above it).
    Recall is weighted 9:1 over precision by default because every candidate
    is verified against the full signature afterwards: an LSH false positive
    costs a comparison, an LSH false negative is a missed duplicate.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    best: tuple[float, int, int] | None = None
    for bands in range(1, num_perm + 1):
        for rows in range(1, num_perm // bands + 1):
            fp = _false_positive_area(threshold, bands, rows)
            fn = _false_negative_area(threshold, bands, rows)
            err = fp_weight * fp + fn_weight * fn
            if best is None or err < best[0] - 1e-12:
                best = (err, bands, rows)
    assert best is not None
    return best[1], best[2]


class LSHIndex:
    """Banded LSH index over MinHash signatures, storing signatures compactly."""

    def __init__(self, num_perm: int, bands: int, rows: int) -> None:
        if bands * rows > num_perm:
            raise ValueError("bands * rows must not exceed num_perm")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = rows
        self._tables: list[dict[int, int | list[int]]] = [{} for _ in range(bands)]
        self._signatures = array("I")
        self.size = 0

    def _band_keys(self, sig: Sequence[int]) -> Iterator[int]:
        r = self.rows
        for band in range(self.bands):
            yield hash(tuple(sig[band * r : (band + 1) * r]))

    def add(self, sig: array[int]) -> int:
        """Index ``sig`` and return its id."""
        ident = self.size
        self._signatures.extend(sig)
        self.size += 1
        for table, key in zip(self._tables, self._band_keys(sig), strict=False):
            existing = table.get(key)
            if existing is None:
                table[key] = ident
            elif isinstance(existing, int):
                table[key] = [existing, ident]
            else:
                existing.append(ident)
        return ident

    def candidates(self, sig: array[int]) -> set[int]:
        found: set[int] = set()
        for table, key in zip(self._tables, self._band_keys(sig), strict=False):
            hit = table.get(key)
            if hit is None:
                continue
            if isinstance(hit, int):
                found.add(hit)
            else:
                found.update(hit)
        return found

    def similarity(self, ident: int, sig: array[int]) -> float:
        """Estimated Jaccard similarity between stored signature ``ident`` and ``sig``."""
        k = self.num_perm
        stored = self._signatures[ident * k : (ident + 1) * k]
        matches: int = sum(map(eq, stored, sig))
        return matches / k

    def best_match(self, sig: array[int], threshold: float) -> tuple[int, float] | None:
        """The most similar indexed signature at or above ``threshold``, if any."""
        best: tuple[int, float] | None = None
        for ident in sorted(self.candidates(sig)):
            sim = self.similarity(ident, sig)
            if sim >= threshold and (best is None or sim > best[1]):
                best = (ident, sim)
        return best


class ExactDeduper:
    """Remembers 16-byte digests of keys seen so far."""

    def __init__(self, keys: Sequence[str] = (), *, normalize: bool = False) -> None:
        self.keys = list(keys)
        self.normalize = normalize
        self._seen: dict[bytes, int] = {}

    def digest(self, data: Mapping[str, Any]) -> bytes | None:
        if self.keys:
            values = []
            for key in self.keys:
                value = get_path(data, key)
                if value is MISSING:
                    return None
                if self.normalize and isinstance(value, str):
                    value = normalize_text(value)
                values.append(value)
            text = canonical(values)
        else:
            text = canonical(data)
        return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()

    def check(self, digest: bytes, ident: int) -> int | None:
        """Return the id of the earlier row with ``digest``, or remember this one."""
        earlier = self._seen.get(digest)
        if earlier is None:
            self._seen[digest] = ident
        return earlier

    def __len__(self) -> int:
        return len(self._seen)


class NearDeduper:
    """Streaming near-duplicate detector (MinHash + LSH)."""

    def __init__(
        self,
        *,
        threshold: float = 0.9,
        num_perm: int = 128,
        shingle_size: int = 3,
        seed: int = 1,
        bands: int | None = None,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.hasher = MinHasher(num_perm=num_perm, shingle_size=shingle_size, seed=seed)
        if bands is None:
            bands, rows = optimal_bands(threshold, num_perm)
        else:
            if not 1 <= bands <= num_perm:
                raise ValueError("bands must be between 1 and num_perm")
            rows = num_perm // bands
        self.index = LSHIndex(num_perm, bands, rows)
        self._exact: dict[int, int] = {}

    def check(self, text: str) -> tuple[int, float] | None:
        """Return ``(kept_id, similarity)`` if ``text`` duplicates a kept text, else index it.

        Kept ids are assigned 0, 1, 2, ... in the order texts are kept.
        """
        normalized = " ".join(_WORD_RE.findall(text.lower()))
        exact_key = _hash64(normalized)
        earlier = self._exact.get(exact_key)
        if earlier is not None:
            return earlier, 1.0
        sig = self.hasher.signature(normalized)
        match = self.index.best_match(sig, self.threshold)
        if match is not None:
            return match
        ident = self.index.add(sig)
        self._exact[exact_key] = ident
        return None


@dataclass
class Cluster:
    kept_line: int
    kept_preview: str | None
    duplicates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        kept: dict[str, Any] = {"line": self.kept_line}
        if self.kept_preview is not None:
            kept["text"] = self.kept_preview
        return {"kept": kept, "size": 1 + len(self.duplicates), "duplicates": self.duplicates}


@dataclass
class DedupeResult:
    """Counters and (optionally) clusters filled in while :func:`dedupe_rows` runs."""

    rows_in: int = 0
    kept: int = 0
    duplicates: int = 0
    missing_key: int = 0
    clusters: dict[int, Cluster] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def report(self) -> dict[str, Any]:
        clusters = sorted(self.clusters.values(), key=lambda c: c.kept_line)
        return {
            **self.params,
            "rows_in": self.rows_in,
            "kept": self.kept,
            "duplicates": self.duplicates,
            "clusters": [c.to_dict() for c in clusters if c.duplicates],
        }


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW else text[: _PREVIEW - 1] + "…"


def dedupe_rows(
    rows: Iterable[Row],
    *,
    keys: Sequence[str] = (),
    near: float | None = None,
    num_perm: int = 128,
    shingle_size: int = 3,
    seed: int = 1,
    normalize: bool = False,
    collect_clusters: bool = False,
    result: DedupeResult | None = None,
) -> Iterator[Row]:
    """Yield the first row of every duplicate cluster, in input order.

    ``near=None`` is exact mode; otherwise ``near`` is the Jaccard threshold.
    Rows missing a key field are always kept and counted in ``missing_key``.
    With ``collect_clusters`` the result records which lines were dropped as
    duplicates of which kept line (this stores a short preview per kept row).
    """
    res = result if result is not None else DedupeResult()
    kept_lines = array("Q")
    previews: list[str] = []
    if near is None:
        exact = ExactDeduper(keys, normalize=normalize)
        res.params = {"mode": "exact", "keys": list(keys), "normalize": normalize}
        for row in rows:
            res.rows_in += 1
            digest = exact.digest(row.data)
            if digest is None:
                res.missing_key += 1
                res.kept += 1
                yield row
                continue
            earlier = exact.check(digest, len(kept_lines))
            if earlier is None:
                kept_lines.append(row.line_no)
                if collect_clusters:
                    previews.append(_preview(key_text(row.data, keys) or ""))
                res.kept += 1
                yield row
                continue
            res.duplicates += 1
            if collect_clusters:
                _add_to_cluster(res, earlier, kept_lines, previews, row, keys, 1.0)
        return

    deduper = NearDeduper(threshold=near, num_perm=num_perm, shingle_size=shingle_size, seed=seed)
    res.params = {
        "mode": "near",
        "keys": list(keys),
        "threshold": near,
        "num_perm": num_perm,
        "shingle_size": shingle_size,
        "bands": deduper.index.bands,
        "rows_per_band": deduper.index.rows,
        "seed": seed,
    }
    for row in rows:
        res.rows_in += 1
        text = key_text(row.data, keys)
        if text is None:
            res.missing_key += 1
            res.kept += 1
            yield row
            continue
        match = deduper.check(text)
        if match is None:
            kept_lines.append(row.line_no)
            if collect_clusters:
                previews.append(_preview(text))
            res.kept += 1
            yield row
            continue
        res.duplicates += 1
        if collect_clusters:
            _add_to_cluster(res, match[0], kept_lines, previews, row, keys, match[1])


def _add_to_cluster(
    res: DedupeResult,
    kept_id: int,
    kept_lines: array[int],
    previews: list[str],
    row: Row,
    keys: Sequence[str],
    similarity: float,
) -> None:
    cluster = res.clusters.get(kept_id)
    if cluster is None:
        cluster = res.clusters[kept_id] = Cluster(kept_lines[kept_id], previews[kept_id])
    cluster.duplicates.append(
        {
            "line": row.line_no,
            "similarity": round(similarity, 4),
            "text": _preview(key_text(row.data, keys) or ""),
        }
    )
