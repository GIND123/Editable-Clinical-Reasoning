"""Agreement statistics for clinician validation of the LLM judges (F17) and the other review packets."""
from __future__ import annotations

import random
from typing import Dict, Hashable, List, Optional, Sequence, Tuple


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable], labels: Optional[Sequence[Hashable]] = None,
                weights: Optional[str] = None) -> float:
    """Cohen's kappa between two raters. `weights` is None (nominal), "linear" or "quadratic"; weighted kappa
    needs `labels` in their natural order. Returns nan when chance agreement is perfect (one label only)."""
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    if not a:
        return float("nan")
    labels = list(labels) if labels is not None else sorted(set(a) | set(b), key=str)
    idx = {lab: i for i, lab in enumerate(labels)}
    k, n = len(labels), len(a)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1.0 / n
    pa = [sum(row) for row in obs]
    pb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    if weights is None:
        w = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    else:
        span = max(k - 1, 1)
        p = 1 if weights == "linear" else 2
        if weights not in ("linear", "quadratic"):
            raise ValueError(f"unknown weights {weights!r}")
        w = [[(abs(i - j) / span) ** p for j in range(k)] for i in range(k)]
    d_obs = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    d_exp = sum(w[i][j] * pa[i] * pb[j] for i in range(k) for j in range(k))
    if d_exp == 0:
        return float("nan")
    return 1.0 - d_obs / d_exp


def kappa_ci(a: Sequence[Hashable], b: Sequence[Hashable], labels=None, weights=None, n_boot: int = 2000,
             seed: int = 0) -> Tuple[float, float, float]:
    """Point estimate and percentile 95% CI over items (resampled with replacement)."""
    est = cohen_kappa(a, b, labels, weights)
    rng = random.Random(seed)
    n = len(a)
    boots = []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        v = cohen_kappa([a[i] for i in ix], [b[i] for i in ix], labels, weights)
        if v == v:  # not nan
            boots.append(v)
    if not boots:
        return est, float("nan"), float("nan")
    boots.sort()
    return est, boots[int(0.025 * (len(boots) - 1))], boots[int(0.975 * (len(boots) - 1))]


def agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan")


def stratified_rate(strata: Dict[Hashable, Tuple[int, List[bool]]]) -> float:
    """Population rate from a stratified sample: strata maps a stratum to (population size, sampled outcomes).
    Strata without any rated item are skipped and the weights renormalised over the rest."""
    tot = sum(N for N, ys in strata.values() if ys)
    if not tot:
        return float("nan")
    return sum(N / tot * (sum(ys) / len(ys)) for N, ys in strata.values() if ys)
