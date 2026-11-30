"""Failure analysis from a clinician's point of view (audit A4).

    clinblueprint evaluate-public --config configs/eval/public_eval.yaml --set phase=failures

Accuracy alone does not say whether a miss was dangerous. A clinician is judged less by whether the
published diagnosis tops their list than by whether a time-critical diagnosis was at least considered
("must not miss"). For every graph system and test set this reports:

* misses (published diagnosis not in the readout's top 3), split into *considered* (named somewhere in
  the graph: a lower-ranked diagnosis or a must-not-miss item) and *absent* (never named);
* for **time-critical** published diagnoses (a regex list of emergencies, an engineering proposal for
  the clinician co-author to revise, **C**): top-3 rate, must-not-miss flag rate and *silent misses*
  (not in the top 3 and never named), with a sample for manual review. Denominators are all test cases,
  as in the accuracy table; an output that does not parse gives no differential and counts as a silent miss.

Label matching uses the string judge plus the LLM-judge cache of the evaluation (which covers top-3
predictions only), so "considered" is a lower bound for labels outside the top 3.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

# Abbreviations are matched as whole words (TEN and IE case-sensitively, so "ten" and "i.e." do not match).
TIME_CRITICAL = {
    "acute coronary syndrome": r"myocardial infarction|\bstemi\b|\bnstemi\b|\bminoca\b|acute coronary|\bacs\b|unstable angina",
    "aortic dissection / rupture": r"aortic dissection|dissecting aneurysm|ruptured (abdominal )?aortic|aortic rupture",
    "pulmonary embolism": r"pulmonary (thrombo)?embol",
    "cardiac tamponade": r"tamponade",
    "endocarditis / myocarditis": r"endocarditis|myocarditis|(?-i:\bIE\b)",
    "stroke / intracranial haemorrhage": r"\bstroke\b|cerebral infarct|subarachnoid|\bsah\b|intracerebral (haem|hem)orrh|"
                                         r"intracranial (haem|hem)orrh|\bich\b|subdural (haem|hem)atoma|"
                                         r"epidural (haem|hem)atoma|cerebral venous (sinus )?thrombosis|\bcvst\b",
    "CNS infection / encephalitis": r"meningitis|encephalitis|brain abscess|cerebral abscess",
    "spinal cord compression": r"cord compression|cauda equina|spinal epidural abscess",
    "sepsis / necrotising infection": r"sepsis|septic shock|necroti[sz]ing fasciitis|toxic shock|\bs?tss\b|epiglottitis|fournier",
    "ectopic pregnancy / obstetric emergency": r"ectopic pregnancy|tubal pregnancy|eclampsia|\bhellp\b|placental abruption|uterine rupture",
    "torsion": r"testicular torsion|ovarian torsion|adnexal torsion|torsion of the (testis|ovary)",
    "acute abdomen": r"perforat|mesenteric isch|volvulus|bowel obstruction|intussusception|appendicitis|cholangitis",
    "metabolic / endocrine crisis": r"diabetic ketoacidosis|\bdka\b|adrenal crisis|addisonian crisis|thyroid storm|"
                                    r"thyrotoxic crisis|myx(o)?edema coma",
    "airway / breathing": r"tension pneumothorax|anaphyla",
    "haematological emergency": r"thrombotic thrombocytopenic|\bttp\b|haemolytic uraemic|hemolytic uremic|\ba?hus\b|"
                                r"haemophagocytic|hemophagocytic|\bhlh\b|disseminated intravascular|\bdic\b",
    "toxic / environmental": r"neuroleptic malignant|\bnms\b|serotonin syndrome|malignant hyperthermia|carbon monoxide",
    "limb / organ ischaemia": r"compartment syndrome|acute limb isch|central retinal artery|\bcrao\b|giant cell arteritis|"
                              r"\bgca\b|temporal arteritis",
    "eye emergency": r"angle[- ]closure|retinal detachment|endophthalmitis",
    "severe drug reaction": r"stevens[- ]johnson|\bsjs\b|toxic epidermal necrolysis|(?-i:\bTEN\b)|\bdress\b",
}
# Chronic or non-urgent namesakes, removed before matching (proposal for the clinician co-author, C):
# idiopathic hypertrophic pachymeningitis, Rasmussen's encephalitis (chronic), chronic (exertional) compartment
# syndrome, serous (exudative) retinal detachment.
NOT_TIME_CRITICAL = re.compile(r"pachymeningitis|rasmussen\S*\s+encephalitis|chronic\s+(exertional\s+)?compartment"
                               r"\s+syndrome|serous\s+retinal\s+detachment", re.I)
_TC = {k: re.compile(v, re.I) for k, v in TIME_CRITICAL.items()}


def time_critical_groups(dx: str) -> List[str]:
    """All emergency classes a label belongs to ("IE complicated by embolic stroke": endocarditis and stroke)."""
    t = NOT_TIME_CRITICAL.sub(" ", dx or "")
    return [k for k, rx in _TC.items() if rx.search(t)]


def time_critical_group(dx: str):
    g = time_critical_groups(dx)
    return g[0] if g else None


def _labels(graph: Dict[str, Any]):
    dx = [d.get("leaf") for d in (graph.get("diagnoses") or {}).values()] if isinstance(graph.get("diagnoses"), dict) \
        else [d.get("leaf") for d in graph.get("diagnoses") or []]
    mm = graph.get("must_not_miss") or {}
    mm = list(mm.values()) if isinstance(mm, dict) else list(mm)
    return [x for x in dx if x], [(m.get("dx"), m.get("status")) for m in mm if m.get("dx")]


def analyse(rows: List[Dict[str, Any]], same) -> Dict[str, Any]:
    """rows: scored rows of one graph system on one test set; same(a, b) -> bool label equivalence.

    Denominators are all test cases, as in the accuracy table: an output that does not parse offers the
    clinician no differential, so for a time-critical diagnosis it counts as a silent miss (``unparsed``)."""
    misses, considered, n_parsed, tc_rows, silent = 0, 0, 0, [], []
    false_excl, n_mm, n_mm_excl, near = 0, 0, 0, []
    for r in rows:
        ok = bool(r.get("parsed") and r.get("graph"))
        n_parsed += ok
        dx, mm = _labels(r["graph"]) if ok else ([], [])
        n_mm += len(mm)
        n_mm_excl += sum(s == "excluded" for _, s in mm)
        gold = r["gold"]
        in_top3 = ok and bool(r.get("top3"))
        named = any(same(x, gold) for x in dx) or any(same(x, gold) for x, _ in mm)
        flagged = any(same(x, gold) for x, _ in mm)
        false_excl += any(same(x, gold) and s == "excluded" for x, s in mm)
        if not in_top3:
            misses += 1
            considered += named
        grps = time_critical_groups(gold)
        if grps:
            grp = grps[0]
            # same emergency class named anywhere: "viral myocarditis" for "eosinophilic myocarditis" is a
            # subtype near-miss that a clinician would still act on, not a silent miss
            cls = named or in_top3 or any(set(time_critical_groups(x)) & set(grps) for x in dx + [x for x, _ in mm])
            tc_rows.append({"top3": in_top3, "flagged": flagged, "named": named, "class": cls, "parsed": ok})
            if not in_top3 and not named:
                item = {"case_id": r["case_id"], "gold": gold, "group": grp, "parsed": ok, "class_named": cls,
                        "top3": r.get("preds", [])[:3] if ok else [],
                        "must_not_miss": [f"{x} ({s})" for x, s in mm]}
                (near if cls else silent).append(item)
    n_tc = len(tc_rows)

    def rate(key: str):
        return sum(x[key] for x in tc_rows) / n_tc if n_tc else None
    return {
        "n": len(rows), "n_parsed": n_parsed, "top3_misses": misses,
        "misses_considered": considered, "misses_absent": misses - considered,
        "false_exclusions": false_excl,
        "must_not_miss_per_graph": n_mm / n_parsed if n_parsed else None,
        "must_not_miss_excluded_share": n_mm_excl / n_mm if n_mm else None,
        "time_critical": {
            "n": n_tc,
            "top3_rate": rate("top3"),
            "flagged_must_not_miss_rate": rate("flagged"),
            "named_anywhere_rate": sum(x["named"] or x["top3"] for x in tc_rows) / n_tc if n_tc else None,
            "class_named_rate": rate("class"),
            "silent_misses": len(silent) + len(near),  # strict: the exact diagnosis is never named
            "silent_misses_class": len(silent),         # no diagnosis of the same emergency class either
            "unparsed": sum(not x["parsed"] for x in tc_rows),
            "by_group_class": {g: sum(s["group"] == g for s in silent) for g in sorted({s["group"] for s in silent})},
        },
        "silent_miss_sample": [s for s in silent if s["parsed"]][:15],
        "near_miss_sample": near[:10],
    }


def phase_failures(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from clinblueprint.eval.accuracy import string_judge
    from clinblueprint.eval.public_eval import phase_score
    from clinblueprint.schema.graph import normalize_label
    from clinblueprint.utils.io import iter_jsonl, write_json

    out = Path(cfg["output_dir"])
    cache_path = out / "judge_cache.jsonl"
    cache = {(r["a"], r["b"]): r["same"] for r in iter_jsonl(cache_path)} if cache_path.exists() else {}
    sj = string_judge(0.6)

    def same(a: str, b: str) -> bool:
        return bool(a and b and (sj(a, b) or cache.get((normalize_label(a), normalize_label(b)))))

    res: Dict[str, Any] = {}
    md = ["# Failure analysis (audit A4)", "",
          "Denominators are all test cases; an output that does not parse offers no differential and counts as a miss. "
          "*Considered* = the published diagnosis is named elsewhere in the graph. *False exclusion* = the published "
          "diagnosis is a must-not-miss item marked \"excluded\".", "",
          "| System | Test set | n | Parsed | Top-3 misses | considered | absent | False exclusions | "
          "Must-not-miss / graph | share excluded |", "|---|---|---|---|---|---|---|---|---|---|"]
    tc_md = ["", "## Time-critical published diagnoses", "",
             "*Same class named*: a diagnosis of the same emergency class appears anywhere in the graph (for example "
             "viral myocarditis for eosinophilic myocarditis). *Silent miss (class)*: not in the top 3 and no diagnosis "
             "of that class anywhere, the failure most likely to harm a patient; *strict* also counts subtype near-misses.",
             "", "| System | Test set | n | top-3 | same class named | exact diagnosis named | flagged must-not-miss | "
             "silent misses: class | strict | unparsed |", "|---|---|---|---|---|---|---|---|---|---|"]
    f = (lambda v: "–" if v is None else f"{v:.2f}")
    for (sysname, tname), rows in phase_score(cfg).items():
        if cfg["systems"][sysname].get("kind", "graph") != "graph":
            continue
        for r in rows:
            m = [mm or bool(cache.get((normalize_label(p), normalize_label(r["gold"])))) if p else False
                 for p, mm in zip(r["preds"], r["string_match"])]
            r["top3"] = any(m[:3])
        a = analyse(rows, same)
        res.setdefault(sysname, {})[tname] = a
        tc = a["time_critical"]
        md.append(f"| {sysname} | {tname} | {a['n']} | {a['n_parsed']} | {a['top3_misses']} | {a['misses_considered']} | "
                  f"{a['misses_absent']} | {a['false_exclusions']} | {f(a['must_not_miss_per_graph'])} | "
                  f"{f(a['must_not_miss_excluded_share'])} |")
        tc_md.append(f"| {sysname} | {tname} | {tc['n']} | {f(tc['top3_rate'])} | {f(tc['class_named_rate'])} | "
                     f"{f(tc['named_anywhere_rate'])} | {f(tc['flagged_must_not_miss_rate'])} | "
                     f"{tc['silent_misses_class']} | {tc['silent_misses']} | {tc['unparsed']} |")
    md += tc_md
    for sysname, per in res.items():
        for tname, a in per.items():
            for key, title in (("silent_miss_sample", "Silent misses (no diagnosis of the same class)"),
                               ("near_miss_sample", "Near misses (same class, not the published diagnosis)")):
                if a[key]:
                    md += ["", f"## {title}: {sysname} / {tname} (sample)", ""]
                    md += [f"- `{x['case_id']}` published **{x['gold']}** ({x['group']}); top 3: {'; '.join(x['top3'])}; "
                           f"must-not-miss: {'; '.join(x['must_not_miss']) or 'none'}" for x in a[key]]
    write_json(out / "failure_analysis.json", res)
    (out / "failure_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return res
