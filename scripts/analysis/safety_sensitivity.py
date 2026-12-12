"""Sensitivity of the A4 safety metrics to the time-critical list (DRAFT extension, pending clinician sign-off),
plus a malignancy tier (serious, not time-critical). Uses the stored scored rows; no model calls."""
from __future__ import annotations

import json
import re
from pathlib import Path

import clinblueprint.eval.failure_analysis as fa
from clinblueprint.eval.accuracy import string_judge
from clinblueprint.schema.graph import normalize_label

OUT = Path("outputs/eval/public_v0_1")
cache = {}
for l in (OUT / "judge_cache.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip():
        r = json.loads(l); cache[(r["a"], r["b"])] = r["same"]
sj = string_judge(0.6)


def same(a, b):
    return bool(a and b and (sj(a, b) or cache.get((normalize_label(a), normalize_label(b)))))


DRAFT_EXTRA = {
    "arrhythmia / cardiogenic shock": r"ventricular (tachycardia|fibrillation)|torsades|complete heart block|"
                                      r"third[- ]degree (av |atrioventricular )?block|cardiogenic shock|brugada|long qt",
    "poisoning / overdose": r"poisoning|overdose|intoxication|envenom|organophosphate|cholinergic (crisis|toxicity)|"
                            r"\b(acetaminophen|paracetamol|salicylate|digoxin|lithium|methanol|ethylene glycol|cyanide|"
                            r"methotrexate|colchicine)\b.{0,25}(toxicity|poisoning|overdose)",
    "status epilepticus": r"status epilepticus",
    "GI haemorrhage": r"(gastrointestinal|\bgi\b|variceal) (haem|hem)orrhage|(gastrointestinal|\bgi\b|variceal) bleed|"
                      r"ha?ematemesis|aortoenteric fistula",
    "malaria": r"malaria|falciparum",
    "oncological emergency": r"febrile neutropenia|neutropenic (sepsis|fever|enterocolitis)|tumou?r lysis|"
                             r"superior vena cava (syndrome|obstruction)|leukostasis|hyperleukocytosis|hyperviscosity",
    "endocrine / electrolyte crisis (extra)": r"pituitary apoplexy|hyperosmolar hyperglyc|hypoglyc(a)?emi|"
                                              r"hyperkal(a)?emi|hypercalc(a)?emic crisis|ph(a)?eochromocytoma crisis|"
                                              r"catecholamine crisis",
    "deep neck / orbital infection": r"ludwig|retropharyngeal abscess|parapharyngeal abscess|peritonsillar abscess|"
                                     r"orbital cellulitis|cavernous sinus thrombosis|mucormycosis|lemierre",
    "neurological emergency (extra)": r"guillain[- ]barr|myasthenic crisis|wernicke|basilar artery|"
                                      r"(carotid|vertebral) (artery )?dissection|hypertensive (emergency|encephalopathy)|"
                                      r"posterior reversible encephalopathy|(acute|obstructive) hydrocephalus|"
                                      r"(brain|cerebral|tonsillar|uncal|transtentorial|subfalcine) herniation",
    "renal / pulmonary-renal emergency": r"rapidly progressive glomerulonephritis|anti[- ]gbm|goodpasture|"
                                         r"alveolar (haem|hem)orrhage|pulmonary[- ]renal|scleroderma renal crisis|"
                                         r"catastrophic antiphospholipid",
    "immune / paediatric emergency": r"kawasaki|heparin[- ]induced thrombocytopenia|(?-i:\bHIT\b)|"
                                     r"vaccine[- ]induced (immune )?thrombotic",
    "time-critical infection (extra)": r"septic arthritis|spontaneous bacterial peritonitis|"
                                       r"emphysematous (pyelonephritis|cholecystitis)|pyonephrosis|botulism|tetanus|"
                                       r"rabies|diphtheria",
    "obstetric emergency (extra)": r"postpartum (haem|hem)orrhage|amniotic fluid embolism|peripartum cardiomyopathy",
}
NOT_TC_EXTRA = r"|normal[- ]pressure hydrocephalus|chronic hydrocephalus"
MALIGNANT = re.compile(r"carcinoma|cancer|lymphoma|leuk(a)?emia|sarcoma|melanoma|myeloma|malignan|metasta|blastoma|"
                       r"mesothelioma|seminoma|germ cell tumou?r|glioma|neuroendocrine (tumou?r|neoplasm|carcinoma)", re.I)
BENIGN = re.compile(r"benign|pseudo|lymphomatoid|leukemoid|leukaemoid", re.I)


def load(system, tset):
    rows = [json.loads(l) for l in (OUT / f"{system}.{tset}.scored.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    for r in rows:
        m = [mm or bool(cache.get((normalize_label(p), normalize_label(r["gold"])))) if p else False
             for p, mm in zip(r.get("preds") or [], r.get("string_match") or [])]
        r["top3"] = any(m[:3])
    return rows


def summary(a):
    tc = a["time_critical"]
    return (f"n_tc {tc['n']:3d} | top-3 {tc['top3_rate']:.2f} | class named {tc['class_named_rate']:.2f} | "
            f"flagged mnm {tc['flagged_must_not_miss_rate']:.2f} | silent misses (class) {tc['silent_misses_class']}")


def malignancy(rows):
    n = silent = top3 = 0
    for r in rows:
        g = r["gold"] or ""
        if not MALIGNANT.search(g) or BENIGN.search(g):
            continue
        n += 1
        ok = bool(r.get("parsed") and r.get("graph"))
        dx, mm = fa._labels(r["graph"]) if ok else ([], [])
        labels = dx + [x for x, _ in mm]
        named_malignancy = any(MALIGNANT.search(x or "") and not BENIGN.search(x or "") for x in labels)
        top3 += bool(r["top3"])
        silent += (not r["top3"]) and not named_malignancy and not any(same(x, g) for x in labels)
    return n, top3, silent


base_tc = dict(fa._TC)
base_not = fa.NOT_TIME_CRITICAL
ext_tc = dict(base_tc)
ext_tc.update({k: re.compile(v, re.I) for k, v in DRAFT_EXTRA.items()})
ext_not = re.compile(base_not.pattern + NOT_TC_EXTRA, re.I)

for system in ("clinblueprint", "base_graph"):
    for tset in ("mcr_test", "pmc_cr_temporal"):
        rows = load(system, tset)
        fa._TC, fa.NOT_TIME_CRITICAL = base_tc, base_not
        a0 = fa.analyse(rows, same)
        fa._TC, fa.NOT_TIME_CRITICAL = ext_tc, ext_not
        a1 = fa.analyse(rows, same)
        new_groups = {}
        for r in rows:
            fa._TC = ext_tc
            g1 = fa.time_critical_groups(r["gold"])
            fa._TC = base_tc
            g0 = fa.time_critical_groups(r["gold"])
            if g1 and not g0:
                new_groups.setdefault(g1[0], []).append(r["gold"])
        nm, t3, sil = malignancy(rows)
        print(f"\n## {system} / {tset} (n = {len(rows)})")
        print(f"  current list : {summary(a0)}")
        print(f"  draft list   : {summary(a1)}")
        print("  added by draft:", {k: len(v) for k, v in sorted(new_groups.items(), key=lambda kv: -len(kv[1]))})
        if system == "clinblueprint":
            for k, v in new_groups.items():
                print(f"    {k}: {'; '.join(v[:6])}")
        print(f"  malignancy tier: {nm} cases with a malignant published diagnosis; top-3 {t3}; "
              f"silent (no malignancy named anywhere) {sil}")
fa._TC, fa.NOT_TIME_CRITICAL = base_tc, base_not
