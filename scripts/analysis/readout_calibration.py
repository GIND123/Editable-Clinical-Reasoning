"""F4 (audit A6): temperature scaling of the hard readout's probabilities, which are overconfident.

The readout is p = softmax(score / T). Temperature never changes the ranking, so it is a pure calibration fix.
T is fitted to the top-1 probability and its correctness (binary log-loss, grid search). Temperature alone cannot
calibrate these graphs: the published diagnosis is absent from most differentials, so even a uniform distribution
over the listed diagnoses is overconfident (T reaches the grid's upper end). The second variant adds an
"unlisted diagnosis" pseudo-candidate with a fitted score b to the softmax:
    p(listed L) = exp(s_L / T) / (sum_i exp(s_i / T) + exp(b))
which keeps the ranking of the listed diagnoses and states how likely the answer is outside the graph.
Both variants are evaluated out of sample in two ways:
  - cross-fitted: two folds by case, T fitted on one and scored on the other;
  - transfer: T fitted on MedCaseReasoning test and applied unchanged to the PMC-CR temporal set.
Correctness of the top-1 label uses the release judge (string match, else the cached LLM verdict), as in the
public evaluation report. CPU only; uses the stored scored rows.

    python scripts/analysis/readout_calibration.py [--systems clinblueprint base_graph]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.eval.accuracy import string_judge  # noqa: E402
from clinblueprint.eval.calibration import ece  # noqa: E402
from clinblueprint.readout.hard import HardReadout  # noqa: E402
from clinblueprint.schema.graph import ReasoningGraph, normalize_label, split_dx_key  # noqa: E402

EVAL = ROOT / "outputs" / "eval" / "public_v0_1"
SETS = ("mcr_test", "pmc_cr_temporal")
GRID = np.exp(np.linspace(np.log(0.5), np.log(400.0), 300))


def load(system: str, tset: str, cache: dict, sj):
    ro = HardReadout(None)
    out = []
    for line in (EVAL / f"{system}.{tset}.scored.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if not r.get("parsed") or not r.get("graph"):
            continue
        G = ReasoningGraph.from_dict(r["graph"])
        if not G.diagnoses:
            continue
        d = ro(G)
        if not len(d):
            continue
        top = split_dx_key(d.top(1)[0][0])[1]
        gold = r["gold"]
        ok = bool(top and gold and (sj(top, gold) or cache.get((normalize_label(top), normalize_label(gold)))))
        out.append({"case_id": r["case_id"], "scores": np.asarray(d.scores, float), "correct": ok})
    return out


def conf(rows, T: float, b: float | None = None) -> np.ndarray:
    c = []
    for r in rows:
        z = r["scores"] / T
        m = max(z.max(), b) if b is not None else z.max()
        den = np.exp(z - m).sum() + (np.exp(b - m) if b is not None else 0.0)
        c.append(np.exp(z.max() - m) / den)
    return np.asarray(c)


def logloss(c: np.ndarray, y: np.ndarray) -> float:
    c = np.clip(c, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(c) + (1 - y) * np.log(1 - c)))


def fit_T(rows) -> float:
    y = np.asarray([r["correct"] for r in rows], float)
    losses = [logloss(conf(rows, T), y) for T in GRID]
    return float(GRID[int(np.argmin(losses))])


B_GRID = np.linspace(-4.0, 12.0, 81)
T_GRID_2 = np.exp(np.linspace(np.log(0.25), np.log(50.0), 60))


def fit_Tb(rows):
    y = np.asarray([r["correct"] for r in rows], float)
    best = min(((logloss(conf(rows, T, b), y), T, b) for T in T_GRID_2 for b in B_GRID))
    return float(best[1]), float(best[2])


def metrics(rows, T: float, b: float | None = None) -> dict:
    c = conf(rows, T, b)
    y = np.asarray([r["correct"] for r in rows], float)
    return {"mean_conf": round(float(c.mean()), 3), "accuracy": round(float(y.mean()), 3),
            "ece": round(float(ece(c, y.astype(bool))), 3), "brier_top1": round(float(np.mean((c - y) ** 2)), 3),
            "n": len(rows)}


def fold(cid: str) -> int:
    return int(hashlib.sha256(cid.encode()).hexdigest(), 16) % 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="*", default=["clinblueprint", "base_graph"])
    ap.add_argument("--out", default="outputs/analysis/readout_calibration.json")
    args = ap.parse_args()
    cache = {}
    for line in (EVAL / "judge_cache.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        cache[(r["a"], r["b"])] = r["same"]
    sj = string_judge(0.6)
    report = {}
    for system in args.systems:
        data = {t: load(system, t, cache, sj) for t in SETS}
        res = {}
        for t, rows in data.items():
            parts = [[r for r in rows if fold(r["case_id"]) == k] for k in (0, 1)]
            Ts = [fit_T(parts[1 - k]) for k in (0, 1)]  # fit on the other fold
            cf_rows, cf_conf = [], []
            for k in (0, 1):
                cf_rows += parts[k]
                cf_conf += list(conf(parts[k], Ts[k]))
            y = np.asarray([r["correct"] for r in cf_rows], float)
            c = np.asarray(cf_conf)
            TBs = [fit_Tb(parts[1 - k]) for k in (0, 1)]
            c2 = np.asarray([x for k in (0, 1) for x in conf(parts[k], *TBs[k])])
            res[t] = {"uncalibrated": metrics(rows, 1.0), "cross_fitted_T": [round(x, 2) for x in Ts],
                      "cross_fitted": {"mean_conf": round(float(c.mean()), 3), "accuracy": round(float(y.mean()), 3),
                                       "ece": round(float(ece(c, y.astype(bool))), 3),
                                       "brier_top1": round(float(np.mean((c - y) ** 2)), 3), "n": len(y)},
                      "cross_fitted_T_b": [[round(T, 2), round(b, 2)] for T, b in TBs],
                      "cross_fitted_unlisted": {"mean_conf": round(float(c2.mean()), 3),
                                                "accuracy": round(float(y.mean()), 3),
                                                "ece": round(float(ece(c2, y.astype(bool))), 3),
                                                "brier_top1": round(float(np.mean((c2 - y) ** 2)), 3), "n": len(y)}}
        T_mcr = fit_T(data["mcr_test"])
        res["transfer_mcr_to_temporal"] = {"T": round(T_mcr, 2), **metrics(data["pmc_cr_temporal"], T_mcr)}
        T2, b2 = fit_Tb(data["mcr_test"])
        res["transfer_mcr_to_temporal_unlisted"] = {"T": round(T2, 2), "b": round(b2, 2),
                                                    **metrics(data["pmc_cr_temporal"], T2, b2)}
        report[system] = res
        print(system, json.dumps(res, indent=1))
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
