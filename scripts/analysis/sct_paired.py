"""Paired comparison of two SCT systems on the same test items (Claim A).

Each system's rows file (``<name>.sct_rows.jsonl`` from ``clinblueprint evaluate-sct``) is re-scored with
the same dev/test split as the run (graph systems: Likert thresholds fitted on the dev groups). The
difference A − B in direction accuracy, exact match and mean DxUpdate κ is bootstrapped over test
groups (patients for ER-Reason, stems for SCT-Bench), so both systems are resampled together.

    python scripts/analysis/sct_paired.py A.sct_rows.jsonl B.sct_rows.jsonl [--dev-frac 0.3 --seed 0]

Prints aggregate numbers only (safe for credentialed sets).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from clinblueprint.eval.sct import dxupdate_kappa  # noqa: E402
from clinblueprint.eval.sct_runner import _split, score, score_direct  # noqa: E402
from clinblueprint.utils.io import read_jsonl  # noqa: E402


def test_predictions(path: str, dev_frac: float, seed: int) -> dict:
    rows = list(read_jsonl(path))
    if "delta_logit" in rows[0]:
        score(rows, dev_frac, seed, n_boot=10)
        key = "pred_update"
    else:
        score_direct(rows, dev_frac, seed, n_boot=10)
        key = "pred_scored"
    _, _, te, g = _split(rows, dev_frac, seed)
    return {r["item_id"]: (g(r), r["timestep"], r["gold_update"], r[key]) for r in te}


def metrics(items: list) -> dict:
    gold = np.array([x[2] for x in items])
    pred = np.array([x[3] for x in items])
    k = dxupdate_kappa([(x[1], x[2], x[3]) for x in items])
    return {"direction": float(np.mean(np.sign(pred) == np.sign(gold))), "exact": float(np.mean(pred == gold)),
            "kappa": float(k["mean_kappa"])}


def paired(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    ids = sorted(set(a) & set(b))
    groups = sorted({a[i][0] for i in ids})
    by_group = {g: [i for i in ids if a[i][0] == g] for g in groups}
    ma, mb = metrics([a[i] for i in ids]), metrics([b[i] for i in ids])
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in ma}
    for _ in range(n_boot):
        pick = [i for g in rng.choice(groups, size=len(groups), replace=True) for i in by_group[g]]
        xa, xb = metrics([a[i] for i in pick]), metrics([b[i] for i in pick])
        for k in diffs:
            diffs[k].append(xa[k] - xb[k])
    return {"n_items": len(ids), "n_groups": len(groups), "A": ma, "B": mb,
            "diff_A_minus_B": {k: [ma[k] - mb[k], float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                               for k, v in diffs.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--dev-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = paired(test_predictions(args.a, args.dev_frac, args.seed), test_predictions(args.b, args.dev_frac, args.seed),
                 args.n_boot)
    out.update({"A_file": args.a, "B_file": args.b})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
