"""Train/test contamination control.

1. Identifier overlap (PMCID / PMID / subject_id) between training corpora and
   any evaluation split, so the same patient or article is never in both.
2. Near-duplicate text: character 8-gram shingles + MinHash-style signatures
   with LSH banding; candidate pairs are confirmed by Jaccard >= threshold.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

from clinblueprint.data.records import CaseRecord


def ids_of(records: Iterable[CaseRecord], keys: Sequence[str] = ("pmcid", "pmid")) -> Set[str]:
    out: Set[str] = set()
    for r in records:
        for k in keys:
            v = r.meta.get(k)
            if v:
                out.add(str(v).upper().replace("PMC", ""))
        if r.patient_id:
            out.add(f"pt:{r.patient_id}")
    return out


def drop_overlap(train: Iterable[CaseRecord], eval_ids: Set[str], keys: Sequence[str] = ("pmcid", "pmid")) -> List[CaseRecord]:
    kept = []
    for r in train:
        rid = {str(r.meta.get(k)).upper().replace("PMC", "") for k in keys if r.meta.get(k)}
        if r.patient_id:
            rid.add(f"pt:{r.patient_id}")
        if not (rid & eval_ids):
            kept.append(r)
    return kept


def _shingles(text: str, k: int = 8) -> Set[str]:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


_PERM_CACHE: Dict[int, Tuple[Any, Any]] = {}


def _perms(n: int):
    import numpy as np

    if n not in _PERM_CACHE:
        rng = np.random.default_rng(20240511)
        a = rng.integers(1, 2**63 - 1, size=n, dtype=np.uint64) | np.uint64(1)  # odd multipliers
        b = rng.integers(0, 2**63 - 1, size=n, dtype=np.uint64)
        _PERM_CACHE[n] = (a, b)
    return _PERM_CACHE[n]


def _sig(sh: Set[str], n: int = 64) -> Tuple[int, ...]:
    """MinHash signature: one 64-bit hash per shingle, n multiply-add permutations (vectorised).

    Wrap-around uint64 arithmetic gives a standard multiply-shift hash family; signatures are
    deterministic across runs. ~1000x faster than hashing every shingle n times in Python.
    """
    import numpy as np

    if not sh:
        return tuple([0] * n)
    h = np.fromiter((int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "big") for x in sh),
                    dtype=np.uint64, count=len(sh))
    a, b = _perms(n)
    with np.errstate(over="ignore"):
        hv = h[:, None] * a[None, :] + b[None, :]
    return tuple(int(v) for v in (hv >> np.uint64(16)).min(axis=0))


def near_duplicates(a: Sequence[CaseRecord], b: Sequence[CaseRecord], threshold: float = 0.8,
                    n_perm: int = 64, bands: int = 16) -> List[Tuple[str, str, float]]:
    rows = n_perm // bands
    sh_a = {r.case_id: _shingles(r.note) for r in a}
    sh_b = {r.case_id: _shingles(r.note) for r in b}
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = {}
    for cid, sh in sh_b.items():
        s = _sig(sh, n_perm)
        for band in range(bands):
            buckets.setdefault((band, s[band * rows:(band + 1) * rows]), []).append(cid)
    out = []
    for cid, sh in sh_a.items():
        s = _sig(sh, n_perm)
        cands = set()
        for band in range(bands):
            cands.update(buckets.get((band, s[band * rows:(band + 1) * rows]), []))
        for c in cands:
            j = len(sh & sh_b[c]) / max(1, len(sh | sh_b[c]))
            if j >= threshold:
                out.append((cid, c, j))
    return out
