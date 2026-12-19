"""F22: where graph-mediated SCT answers go wrong.

For each graph system's ``*.sct_rows.jsonl`` (test split only, same grouped split as the runner):

* **Error decomposition.** Every test item falls into exactly one class:
  - ``unlinked``: the new finding was not linked to the asked hypothesis, or its links cancel out (Δ = 0; answer 0);
  - ``linked_wrong_sign``: linked, and the sign of Δ disagrees with the gold update (gold ≠ 0);
  - ``linked_right_sign``: linked, sign agrees (gold ≠ 0); split into exact and wrong-magnitude;
  - ``gold_zero``: the gold answer is 0 (no sign to agree with).
* **Mapping sensitivity.** The Δ → Likert thresholds are fitted on a small dev split (SCT-Bench public: a few
  stems). SCT credit and κ are recomputed with (a) the dev thresholds (the reported protocol), (b) thresholds
  transferred from another set (``--transfer-rows``, e.g. the same system on ER-Reason), and (c) thresholds fitted
  on the test items themselves: an optimistic upper bound for the mapping, never a result.
* **Free-text reference on the same items** (``--direct``): its sign agreement on the items the graph linked, so the
  two are compared on identical items.

Only aggregate numbers are printed. Usage:
  python scripts/analysis/sct_error_decomposition.py ROWS.jsonl [ROWS2.jsonl ...] \
      [--direct DIRECT_ROWS.jsonl] [--transfer-rows OTHER_SET_ROWS.jsonl] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from clinblueprint.eval.sct import aggregate_credit, delta_to_likert, fit_likert_thresholds, weighted_kappa
from clinblueprint.eval.sct_runner import _split


def _load(path: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in open(path) if line.strip()]


def _panel(r: Dict[str, Any]) -> Optional[Dict[int, float]]:
    return {int(k): float(v) for k, v in r["panel"].items()} if r.get("panel") else None


def _metrics(te: List[Dict[str, Any]], t1: float, t2: float) -> Dict[str, Any]:
    pred = [delta_to_likert(r["delta_logit"], t1, t2) for r in te]
    gold = [r["gold_update"] for r in te]
    out: Dict[str, Any] = {"thresholds": [round(t1, 4), round(t2, 4)],
                           "kappa": round(weighted_kappa(pred, gold), 3),
                           "direction": round(float(np.mean([np.sign(p) == np.sign(g) for p, g in zip(pred, gold)])), 3),
                           "exact": round(float(np.mean([p == g for p, g in zip(pred, gold)])), 3)}
    cr = [aggregate_credit(p, _panel(r)) for p, r in zip(pred, te) if _panel(r)]
    if cr:
        out["sct_credit"] = round(float(np.mean(cr)), 3)
    return out


def decompose(rows: List[Dict[str, Any]], dev_frac: float, seed: int,
              transfer: Optional[List[Dict[str, Any]]] = None,
              direct: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    _, dv, te, _ = _split(rows, dev_frac, seed)
    t_dev = fit_likert_thresholds([r["delta_logit"] for r in dv], [r["gold_update"] for r in dv]) if dv else (0.25, 1.0)
    preds = {r["item_id"]: delta_to_likert(r["delta_logit"], *t_dev) for r in te}
    n = len(te)
    cls = {"unlinked": 0, "gold_zero": 0, "linked_wrong_sign": 0, "linked_right_sign_exact": 0,
           "linked_right_sign_wrong_magnitude": 0}
    unlinked_gold = {g: 0 for g in (-2, -1, 0, 1, 2)}
    linked_sign_items = []
    for r in te:
        g, linked, d = r["gold_update"], bool(r.get("linked_hypothesis")), r["delta_logit"]
        if not linked or d == 0:
            cls["unlinked"] += 1
            unlinked_gold[g] += 1
            continue
        if g == 0:
            cls["gold_zero"] += 1
            continue
        linked_sign_items.append(r["item_id"])
        if np.sign(d) != np.sign(g):
            cls["linked_wrong_sign"] += 1
        elif preds[r["item_id"]] == g:
            cls["linked_right_sign_exact"] += 1
        else:
            cls["linked_right_sign_wrong_magnitude"] += 1
    rep: Dict[str, Any] = {
        "n_test_items": n, "n_dev_items": len(dv),
        "classes": {k: {"n": v, "share": round(v / n, 3) if n else None} for k, v in cls.items()},
        "unlinked_gold_distribution": unlinked_gold,
        "unlinked_but_gold_nonzero_share_of_all": round((cls["unlinked"] - unlinked_gold[0]) / n, 3) if n else None,
        "linked_sign_agreement": (round(1 - cls["linked_wrong_sign"] / len(linked_sign_items), 3)
                                  if linked_sign_items else None),
        "n_linked_with_gold_sign": len(linked_sign_items),
        "mapping": {"dev_thresholds": _metrics(te, *t_dev)},
    }
    if transfer:
        _, tdv, tte, _ = _split(transfer, dev_frac, seed)
        tt = fit_likert_thresholds([r["delta_logit"] for r in tdv], [r["gold_update"] for r in tdv])
        rep["mapping"]["transferred_thresholds"] = _metrics(te, *tt)
    t_or = fit_likert_thresholds([r["delta_logit"] for r in te], [r["gold_update"] for r in te])
    rep["mapping"]["test_fitted_upper_bound"] = _metrics(te, *t_or)
    if direct:
        dmap = {r["item_id"]: r for r in direct}
        same = [dmap[i] for i in linked_sign_items if i in dmap]
        if same:
            pa = [(r["pred_update"] if r["pred_update"] is not None else 0) for r in same]
            rep["free_text_sign_agreement_on_same_items"] = round(
                float(np.mean([np.sign(p) == np.sign(r["gold_update"]) for p, r in zip(pa, same)])), 3)
            allte = [dmap[r["item_id"]] for r in te if r["item_id"] in dmap]
            pa = [(r["pred_update"] if r["pred_update"] is not None else 0) for r in allte]
            rep["free_text_answer_zero_share"] = round(float(np.mean([p == 0 for p in pa])), 3)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--direct", help="free-text comparator rows on the same items")
    ap.add_argument("--transfer-rows", nargs="*", default=[],
                    help="rows of the same systems on another set (same order as ROWS) to transfer thresholds")
    ap.add_argument("--dev-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    direct = _load(a.direct) if a.direct else None
    rep = {}
    for i, p in enumerate(a.rows):
        tr = _load(a.transfer_rows[i]) if i < len(a.transfer_rows) and a.transfer_rows[i] else None
        rep[Path(p).name.replace(".sct_rows.jsonl", "")] = decompose(_load(p), a.dev_frac, a.seed, tr, direct)
    txt = json.dumps(rep, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
