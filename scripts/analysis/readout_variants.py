"""F3 and F6 (audit A6), exploratory: re-read the stored public-evaluation graphs with opt-in readout options.

    python scripts/analysis/readout_variants.py [--systems clinblueprint base_graph clinblueprint_v0_2_link]

Variants (ReadoutConfig): default (v0.1), F3 (a finding counts once per diagnosis and direction, via its strongest
link), F6 (strength read as a log likelihood ratio on Jaeschke et al.'s bands), and F3+F6. The graphs are those
after the hard checks, as scored by ``evaluate-public``; nothing is redrafted. Correctness uses the string judge
and the teacher judge's cache; predictions with no cached verdict are counted (``unjudged``), not guessed. The
default variant must reproduce the report's top-1 exactly (checked). Every variant is reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.eval.bootstrap import cluster_bootstrap, paired_cluster_bootstrap  # noqa: E402
from clinblueprint.eval.judged import JudgedMatcher  # noqa: E402
from clinblueprint.readout.hard import HardReadout, ReadoutConfig  # noqa: E402
from clinblueprint.schema.graph import ReasoningGraph, split_dx_key  # noqa: E402

VARIANTS = {"default": {}, "F3": {"dedup_findings": True}, "F6": {"strength_scale": "llr"},
            "F3+F6": {"dedup_findings": True, "strength_scale": "llr"}}
SETS = ("mcr_test", "pmc_cr_temporal")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default="outputs/eval/public_v0_1")
    ap.add_argument("--systems", nargs="+", default=["clinblueprint", "base_graph", "clinblueprint_v0_2_link"])
    a = ap.parse_args()
    ev = ROOT / a.eval_dir
    jm = JudgedMatcher(ev)
    test_ids = {t: {json.loads(line)["case_id"] for line in open(p, encoding="utf-8")}
                for t, p in (("mcr_test", ROOT / "data/processed/available/medcasereasoning.test.records.jsonl"),
                             ("pmc_cr_temporal", ROOT / "data/processed/public/pmc_cr.temporal_test.records.jsonl"))}
    ros = {v: HardReadout(None, ReadoutConfig(**kw)) for v, kw in VARIANTS.items()}
    res = {}
    for sysname in a.systems:
        for t in SETS:
            path = ev / f"{sysname}.{t}.scored.jsonl"
            if not path.exists():
                continue
            rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["case_id"] in test_ids[t]]
            per = {v: [] for v in VARIANTS}
            changed = {v: 0 for v in VARIANTS}
            unj = {v: 0 for v in VARIANTS}
            ids = []
            for r in rows:
                ids.append(r["case_id"])
                G = ReasoningGraph.from_dict(r["graph"]) if r.get("graph") else None
                for v, ro in ros.items():
                    if G is None or not G.diagnoses:
                        preds = []
                    else:
                        preds = [split_dx_key(k)[1] for k, _ in ro(G).top(3)]
                    per[v].append((jm.correct(preds, r["gold"], 1), jm.correct(preds, r["gold"], 3)))
                    changed[v] += bool(preds[:1] != (r.get("preds") or [])[:1])
                    unj[v] += jm.unjudged(preds, r["gold"])
            out = {}
            for v in VARIANTS:
                t1 = [x[0] for x in per[v]]
                t3 = [x[1] for x in per[v]]
                e1 = cluster_bootstrap(t1, ids, n_boot=1000)
                out[v] = {"n": len(ids), "top1": round(e1[0], 4), "top1_ci": [round(e1[1], 4), round(e1[2], 4)],
                          "top3": round(sum(t3) / max(1, len(t3)), 4), "top1_label_changed": changed[v],
                          "unjudged_pairs": unj[v]}
                if v != "default":
                    d = paired_cluster_bootstrap(t1, [x[0] for x in per["default"]], ids, n_boot=1000)
                    out[v]["top1_diff_vs_default"] = [round(x, 4) for x in d]
            assert out["default"]["top1_label_changed"] == 0, "default readout must reproduce the stored top-1"
            res.setdefault(sysname, {})[t] = out
            print(f"{sysname:24s} {t:16s} " + " | ".join(
                f"{v} {o['top1']:.3f} (Δ {o.get('top1_diff_vs_default', [0])[0]:+.3f}, changed {o['top1_label_changed']}, "
                f"unjudged {o['unjudged_pairs']})" for v, o in out.items()), flush=True)
    (ROOT / "outputs/analysis").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/analysis/readout_variants.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
