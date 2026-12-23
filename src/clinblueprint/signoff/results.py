"""Results of the review packets: clinician-vs-judge agreement (F17), inter-rater agreement, field summaries.

Blinding: comparisons with the judge or with another rater are returned only once the rater has rated every
item of the packet (and, for inter-rater agreement, once the other rater has too).
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from .stats import agreement, kappa_ci, stratified_rate
from .store import Store


def _r(x: float, nd: int = 3):
    return None if x != x else round(x, nd)


def _filled(v: Any) -> bool:
    return v not in ("", None)


def field_summary(pk: Dict[str, Any], rv: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for f in pk["fields"]:
        if f["type"] != "choice":
            continue
        vals = [r.get(f["name"], "") for r in rv.values() if _filled(r.get(f["name"], ""))]
        c = Counter(vals)
        s = {"n": len(vals), "counts": {o["value"]: c.get(o["value"], 0) for o in f["options"]}}
        if vals and all(o["value"].isdigit() for o in f["options"]):
            s["mean"] = _r(sum(int(v) for v in vals) / len(vals), 2)
        out[f["name"]] = s
    return out


def judge_agreement(pk: Dict[str, Any], keys: Dict[str, Any], rv: Dict[str, Any]) -> Dict[str, Any]:
    """Clinician (rv) against the judge answers in `keys`, as specified by the packet's `compare` block."""
    cmp = pk.get("compare")
    if not cmp:
        return {}
    field = cmp["field"]
    kitems = keys.get("items", {})
    ids: List[str] = [i for i in rv if i in kitems and _filled(rv[i].get(field)) and _filled(kitems[i].get("judge"))]
    out: Dict[str, Any] = {"field": field, "n": len(ids)}
    if not ids:
        return out
    clin = [rv[i][field] for i in ids]
    jdg = [kitems[i]["judge"] for i in ids]
    if cmp.get("labels"):
        k, lo, hi = kappa_ci(clin, jdg, cmp["labels"], cmp.get("weights"))
        out["kappa"] = {"weights": cmp.get("weights") or "none", "value": _r(k), "ci": [_r(lo), _r(hi)],
                        "agreement": _r(agreement(clin, jdg))}
    if cmp.get("binary"):
        pos = set(cmp["binary"]["positive"])
        cb = [c in pos for c in clin]
        jb = [j in pos for j in jdg]
        k, lo, hi = kappa_ci(cb, jb, [False, True])
        tp = sum(c and j for c, j in zip(cb, jb))
        fn = sum(c and not j for c, j in zip(cb, jb))
        tn = sum((not c) and (not j) for c, j in zip(cb, jb))
        fp = sum((not c) and j for c, j in zip(cb, jb))
        out["binary"] = {
            "name": cmp["binary"]["name"], "kappa": _r(k), "ci": [_r(lo), _r(hi)], "agreement": _r(agreement(cb, jb)),
            "judge_positive_when_clinician_positive": _r(tp / (tp + fn)) if tp + fn else None,
            "judge_negative_when_clinician_negative": _r(tn / (tn + fp)) if tn + fp else None,
            "table": {"both_positive": tp, "clinician_only": fn, "judge_only": fp, "both_negative": tn},
        }
        pop = keys.get("population")
        if pop:
            # The sample is stratified by (source, judge positive?); reweight to the full judged population so the
            # clinician-corrected rate is comparable with the judge's rate on all judged items.
            est = {}
            for src, by_j in pop.items():
                strata = {}
                for jflag, n_pop in by_j.items():
                    ys = [c for i, c in zip(ids, cb) if kitems[i].get("source") == src
                          and str(kitems[i]["judge"] in pos).lower() == jflag]
                    strata[jflag] = (n_pop, ys)
                est[src] = {"clinician_rate": _r(stratified_rate(strata)),
                            "judge_rate": _r(by_j.get("true", 0) / max(1, sum(by_j.values()))),
                            "rated": sum(len(ys) for _, ys in strata.values())}
            out["population_estimate"] = est
    return out


def packet_results(store: Store, pid: str, rater: str, blinded: bool = True) -> Dict[str, Any]:
    pk = store.packet(pid)
    rv = store.reviews(pid, rater)
    total = len(pk["items"])
    res: Dict[str, Any] = {"packet": pid, "rater": rater, "rated": len(rv), "total": total,
                           "fields": field_summary(pk, rv)}
    complete = len(rv) >= total
    if pk.get("compare"):
        if blinded and not complete:
            res["judge"] = {"locked": f"shown after all {total} items are rated (blinding)"}
        else:
            res["judge"] = judge_agreement(pk, store.keys(pid), rv)
    main = pk.get("main_field") or (pk.get("compare") or {}).get("field")
    inter = {}
    for other in store.raters(pid):
        if other == rater or not main:
            continue
        orv = store.reviews(pid, other)
        if blinded and (not complete or len(orv) < total):
            inter[other] = {"locked": "shown after both raters finish"}
            continue
        ids = [i for i in rv if i in orv and _filled(rv[i].get(main)) and _filled(orv[i].get(main))]
        a, b = [rv[i][main] for i in ids], [orv[i][main] for i in ids]
        f = next(f for f in pk["fields"] if f["name"] == main)
        cmp = pk.get("compare") or {}
        weights = cmp.get("weights") if cmp.get("field") == main else None
        k, lo, hi = kappa_ci(a, b, [o["value"] for o in f["options"]], weights)
        inter[other] = {"n": len(ids), "kappa": _r(k), "ci": [_r(lo), _r(hi)], "agreement": _r(agreement(a, b))}
    if inter:
        res["inter_rater"] = inter
    return res


def decision_state(store: Store) -> Dict[str, Any]:
    """Latest entry per decision and overall counts."""
    reg = store.registry()
    dec = store.decisions()
    latest = {d["id"]: (dec.get(d["id"]) or [None])[-1] for d in reg.get("decisions", [])}
    counts = Counter((e or {}).get("choice", "pending") for e in latest.values())
    return {"latest": latest, "counts": dict(counts), "total": len(latest)}
