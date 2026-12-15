"""Paired comparison of two SCT systems on the same test items (Claim A).

Each system's rows file (``<name>.sct_rows.jsonl`` from ``clinblueprint evaluate-sct``) is re-scored with
the same dev/test split as the run (graph systems: Likert thresholds fitted on the dev groups). The
difference A − B in direction accuracy, exact match, mean DxUpdate κ and, where every test item has an
expert panel (SCT-Bench), aggregate SCT credit is bootstrapped over test groups (patients for ER-Reason,
stems for SCT-Bench), so both systems are resampled together.

``--a-thresholds-from`` / ``--b-thresholds-from`` fit a graph system's thresholds on the dev split of another rows
file instead (the same system on ER-Reason): the pre-registered mapping for SCT-Bench
(``docs/PREREG_SCT_HELDOUT.md`` §4).

    python scripts/analysis/sct_paired.py A.sct_rows.jsonl B.sct_rows.jsonl [--dev-frac 0.3 --seed 0]
        [--a-thresholds-from A_ON_ER_REASON.sct_rows.jsonl] [--b-thresholds-from ...]

Prints aggregate numbers only (safe for credentialed sets).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from clinblueprint.eval.sct import aggregate_credit, delta_to_likert, dxupdate_kappa, fit_likert_thresholds  # noqa: E402
from clinblueprint.eval.sct_runner import _split, score, score_direct  # noqa: E402
from clinblueprint.utils.io import read_jsonl  # noqa: E402


def test_predictions(path: str, dev_frac: float, seed: int, thresholds_from: str | None = None) -> dict:
    rows = list(read_jsonl(path))
    if "delta_logit" in rows[0]:
        score(rows, dev_frac, seed, n_boot=10)
        key = "pred_update"
        if thresholds_from:  # refit on another set's dev split and re-map this system's Δ
            _, odv, _, _ = _split(list(read_jsonl(thresholds_from)), dev_frac, seed)
            t1, t2 = fit_likert_thresholds([r["delta_logit"] for r in odv], [r["gold_update"] for r in odv])
            for r in rows:
                r[key] = delta_to_likert(r["delta_logit"], t1, t2)
    else:
        score_direct(rows, dev_frac, seed, n_boot=10)
        key = "pred_scored"
    _, _, te, g = _split(rows, dev_frac, seed)

    def credit(r: dict):
        return aggregate_credit(r[key], {int(k): float(v) for k, v in r["panel"].items()}) if r.get("panel") else None

    return {r["item_id"]: (g(r), r["timestep"], r["gold_update"], r[key], credit(r)) for r in te}


def metrics(items: list) -> dict:
    gold = np.array([x[2] for x in items])
    pred = np.array([x[3] for x in items])
    k = dxupdate_kappa([(x[1], x[2], x[3]) for x in items])
    out = {"direction": float(np.mean(np.sign(pred) == np.sign(gold))), "exact": float(np.mean(pred == gold)),
           "kappa": float(k["mean_kappa"])}
    if all(x[4] is not None for x in items):
        out["credit"] = float(np.mean([x[4] for x in items]))
    return out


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
    ap.add_argument("--a-thresholds-from", help="rows file whose dev split fits A's Δ → Likert thresholds")
    ap.add_argument("--b-thresholds-from", help="rows file whose dev split fits B's Δ → Likert thresholds")
    args = ap.parse_args()
    out = paired(test_predictions(args.a, args.dev_frac, args.seed, args.a_thresholds_from),
                 test_predictions(args.b, args.dev_frac, args.seed, args.b_thresholds_from), args.n_boot)
    out.update({"A_file": args.a, "B_file": args.b, "A_thresholds_from": args.a_thresholds_from,
                "B_thresholds_from": args.b_thresholds_from})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
