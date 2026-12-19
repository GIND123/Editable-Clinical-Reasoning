"""Exploratory readout diagnostics on the released v0.1 held-out graphs (no model calls).

Checks clinical-logic properties of the hard readout on the drafted graphs and re-ranks them
under pre-specified, clinically motivated variants. Correctness = string judge (0.6) or the cached
LLM judge, exactly as in eval/public_eval.phase_report; labels without a cached judgment are counted
as unknown (reported) and scored as wrong (conservative).

Variants (all fixed a priori, none tuned on these data):
  released     : HardReadout defaults (sum of strength * validity per diagnosis node, summed over
                 nodes with the same label, softmax T = 1)
  dedup_labels : nodes with the same label share evidence once (max over duplicate nodes, not sum)
  obs_once     : within one diagnosis, an observation contributes only through its strongest
                 rationale (no double counting of the same finding)
  lr_scale     : strength bins mapped to log-likelihood-ratio magnitudes (Jaeschke et al., JAMA 1994:
                 LR >= 10 conclusive, 5-10 moderate, 1-2 small): 0.9 -> ln 10, 0.6 -> ln 5, 0.3 -> ln 1.5
  combined     : dedup_labels + obs_once + lr_scale
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from clinblueprint.eval.accuracy import string_judge
from clinblueprint.readout.hard import HardReadout
from clinblueprint.schema.graph import ReasoningGraph, Relation, normalize_label

OUT = Path("outputs/eval/public_v0_1")
SETS = ["mcr_test", "pmc_cr_temporal"]
SYSTEMS = sys.argv[1:] or ["clinblueprint"]

cache = {}
for line in (OUT / "judge_cache.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        cache[(r["a"], r["b"])] = r["same"]
sj = string_judge(0.6)


def match(pred: str, gold: str):
    """True/False, or None when no judgment exists (string judge rejected and no cached LLM verdict)."""
    if not pred or not gold:
        return False
    if sj(pred, gold):
        return True
    return cache.get((normalize_label(pred), normalize_label(gold)))


def lr_map(s: float) -> float:
    # nearest bin of the prompt's scale (0.3 / 0.6 / 0.9); values in between are interpolated
    pts = [(0.0, 0.0), (0.3, math.log(1.5)), (0.6, math.log(5)), (0.9, math.log(10)), (1.0, math.log(10))]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if s <= x1:
            return y0 + (y1 - y0) * (s - x0) / (x1 - x0)
    return pts[-1][1]


def label_scores(G: ReasoningGraph, ro: HardReadout, dedup: bool, obs_once: bool, lr: bool):
    """Score per normalized drafted label (open cases: candidates = drafted terminal diagnoses)."""
    terminals = G.terminal_diagnoses()  # natural id order, as the released candidate list
    per_node = {}
    for d in G.diagnoses:
        best_by_obs = {}  # observation id -> strongest contribution (obs_once)
        sup, ref = [], []
        for r in G.rationales.values():
            if r.target != d:
                continue
            v = r.strength * ro.rationale_factor(G, r.id)
            if v <= 0:
                continue
            v = lr_map(v) if lr else v
            sign = 1.0 if r.relation == Relation.SUPPORTS else -1.0
            if obs_once:
                obs = [p for p in r.premises if p in G.observations] or [r.id]
                key = (sign, tuple(sorted(obs)))
                # a rationale's contribution is attributed to its premise set; the same premise set
                # (or a single shared finding) targeting the same diagnosis counts once, at its max
                for o in obs:
                    k = (sign, o)
                    best_by_obs[k] = max(best_by_obs.get(k, 0.0), v / len(obs))
            else:
                (sup if sign > 0 else ref).append(v)
        if obs_once:
            e = sum(v for (sg, _), v in best_by_obs.items() if sg > 0) - sum(v for (sg, _), v in best_by_obs.items() if sg < 0)
        else:
            e = sum(sup) - sum(ref)
        per_node[d] = e
    by_label = defaultdict(list)
    for d in terminals:
        by_label[normalize_label(G.diagnoses[d].leaf)].append((d, per_node.get(d, 0.0)))
    out = {}
    for lab, items in by_label.items():
        vals = [v for _, v in items]
        # refines-parents contribute with decay 0.5 as in the released readout
        parent_e = 0.0
        for d, _ in items:
            for k, a in enumerate(G.dx_ancestors(d)[:3], start=1):
                parent_e += (0.5 ** k) * per_node.get(a, 0.0)
        if dedup:
            out[lab] = max(vals) + (parent_e / len(items))
        else:
            out[lab] = sum(vals) + parent_e
    return out, by_label


def softmax(scores):
    if not scores:
        return {}
    m = max(scores.values())
    ex = {k: math.exp(v - m) for k, v in scores.items()}
    z = sum(ex.values())
    return {k: v / z for k, v in ex.items()}


def boot_diff(a, b, n=2000, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(a)))
    diffs = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        diffs.append(sum(a[i] - b[i] for i in s) / len(s))
    diffs.sort()
    return sum(x - y for x, y in zip(a, b)) / len(a), diffs[int(0.025 * n)], diffs[int(0.975 * n)]


ro = HardReadout(None)
VARIANTS = {"released": (False, False, False), "dedup_labels": (True, False, False),
            "obs_once": (False, True, False), "lr_scale": (False, False, True), "combined": (True, True, True)}

for system in SYSTEMS:
    for tset in SETS:
        path = OUT / f"{system}.{tset}.scored.jsonl"
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("parsed") and r.get("graph")]
        stats = defaultdict(int)
        top = {v: {"top1": [], "top3": [], "unknown": 0} for v in VARIANTS}
        calib = []  # (p_top1, correct) for released
        for r in rows:
            G = ReasoningGraph.from_dict(r["graph"])
            gold = r["gold"]
            labs = [normalize_label(G.diagnoses[d].leaf) for d in G.terminal_diagnoses()]
            stats["graphs"] += 1
            if len(labs) != len(set(labs)):
                stats["dup_label_graphs"] += 1
            # same observation supporting the same diagnosis via >1 rationale
            seen = defaultdict(int)
            for rr in G.rationales.values():
                if rr.relation == Relation.SUPPORTS:
                    for p in rr.premises:
                        if p in G.observations:
                            seen[(rr.target, p)] += 1
            if any(c > 1 for c in seen.values()):
                stats["obs_reused_same_dx_graphs"] += 1
            for v, (dd, oo, ll) in VARIANTS.items():
                sc, by_label = label_scores(G, ro, dd, oo, ll)
                ranked = sorted(sc.items(), key=lambda kv: -kv[1])
                if v == "released":
                    stored = [normalize_label(x) for x in (r.get("preds") or []) if x]
                    if stored and ranked:
                        stats["repro_checked"] += 1
                        stats["repro_top1_same"] += int(ranked[0][0] == stored[0])
                    if len(ranked) > 1 and abs(ranked[0][1] - ranked[1][1]) < 1e-9:
                        stats["top1_tied"] += 1
                    if ranked and len(by_label[ranked[0][0]]) > 1:
                        stats["top1_is_duplicated_label"] += 1
                # map normalized label back to a raw leaf for judging
                raw = {normalize_label(G.diagnoses[d].leaf): G.diagnoses[d].leaf for d in G.terminal_diagnoses()}
                m = [match(raw[k], gold) for k, _ in ranked[:3]]
                top[v]["unknown"] += sum(x is None for x in m)
                mm = [bool(x) for x in m]
                top[v]["top1"].append(float(bool(mm[:1] and mm[0])))
                top[v]["top3"].append(float(any(mm)))
                if v == "released":
                    p = softmax(sc)
                    if ranked:
                        calib.append((p[ranked[0][0]], mm[0] if mm else False))
        n = stats["graphs"]
        print(f"\n## {system} / {tset}: {n} parsed graphs")
        print(f"  reproduction of stored top-1: {stats['repro_top1_same']}/{stats['repro_checked']}")
        for k in ("dup_label_graphs", "top1_is_duplicated_label", "top1_tied", "obs_reused_same_dx_graphs"):
            print(f"  {k}: {stats[k]} ({stats[k] / n:.1%})")
        base1, base3 = top["released"]["top1"], top["released"]["top3"]
        for v in VARIANTS:
            t1, t3 = top[v]["top1"], top[v]["top3"]
            line = f"  {v:13s} top-1 {sum(t1) / n:.3f}  top-3 {sum(t3) / n:.3f}  unjudged top-3 labels {top[v]['unknown']}"
            if v != "released":
                d1 = boot_diff(t1, base1)
                d3 = boot_diff(t3, base3)
                line += f"  | vs released: top-1 {d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}], top-3 {d3[0]:+.3f} [{d3[1]:+.3f}, {d3[2]:+.3f}]"
            print(line)
        # calibration of the released readout's top-1 probability (10 equal-width bins)
        bins = defaultdict(list)
        for p, c in calib:
            bins[min(9, int(p * 10))].append((p, c))
        ece = sum(len(b) / len(calib) * abs(sum(p for p, _ in b) / len(b) - sum(c for _, c in b) / len(b))
                  for b in bins.values())
        mean_p = sum(p for p, _ in calib) / len(calib)
        acc = sum(c for _, c in calib) / len(calib)
        brier = sum((p - c) ** 2 for p, c in calib) / len(calib)
        print(f"  calibration (released): mean p(top-1) {mean_p:.3f} vs top-1 accuracy {acc:.3f}; ECE {ece:.3f}; Brier {brier:.3f}")
