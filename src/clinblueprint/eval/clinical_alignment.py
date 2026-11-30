"""Clinical-alignment scorecard: does a reasoning graph look like a clinician's work-up?

    clinblueprint audit-clinical --config configs/eval/clinical_audit.yaml

Engineering metrics (parse rate, accuracy, mediation) can all pass while the
reasoning is clinically poor: a single finding anchoring the answer, no
alternatives weighed, no pertinent negatives, dangerous diagnoses "excluded"
without evidence. This module scores those behaviours on any JSONL of
``{"record": CaseRecord, "graph": ReasoningGraph}`` rows (silver graphs or
model drafts), so the audit in docs/CLINICAL_ALIGNMENT_AUDIT.md can be re-run
at every gate. Indicator definitions and their clinical rationale:

C1  grounding            share of note-sourced observations found verbatim in the note
                         (no invented findings; a safety property)
C2  context anchoring    graph states the patient's age or sex (problem representation
                         starts from who the patient is)
C3  pertinent negatives  an ABSENT finding is used as a premise
C4  differential         >= 2 terminal diagnoses (guards premature closure, the most
                         common cognitive cause of diagnostic error; Graber 2005)
C5  disconfirmation      >= 1 refuting rationale (guards confirmation bias; Croskerry 2003)
C6  MNM justified        every must-not-miss item marked "excluded" cites evidence
C7  modality breadth     distinct evidence types (history, symptom, exam, lab, imaging,
                         pathology/microbiology, physiology) behind the leading diagnosis
C8  multi-feature support leading diagnosis supported by >= 2 distinct findings
C9  premature closure    every rationale targets one diagnosis (no alternative weighed)
C10 leakage              final-diagnosis string appears in the input (must be 0)
C11 agreement            readout top-1 / top-3 contains the reference diagnosis
C12 author fidelity      share of the authors' reasoning statements echoed by rationale
                         claims (silver graphs of published cases only)
C13 discriminating finding  the leading diagnosis has a supporting finding that supports no
                         alternative ("what distinguishes it?", compare-and-contrast of illness scripts)
C14 evidence utilisation share of stated findings used as premises (data gathered but not integrated)

Targets are engineering proposals pending clinician review; they are reported,
not enforced, except C1 and C10 which gate releases.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from clinblueprint.checks.hard_checks import ground_observation
from clinblueprint.data.records import CaseRecord
from clinblueprint.eval.accuracy import reasoning_recall, split_reasoning_statements, string_judge
from clinblueprint.readout.hard import HardReadout
from clinblueprint.schema.graph import (
    EvidenceSource,
    MNMStatus,
    Polarity,
    ReasoningGraph,
    Relation,
    normalize_label,
    split_dx_key,
)

_AGE = re.compile(r"\b\d{1,3}(?:\.\d)?\s*[- ]?(?:year|yr|month|week|day)s?[- ]?old\b|\baged?\s+\d{1,3}\b|"
                  r"\b\d{1,3}\s*(?:yo|y/o|y\.o\.)\b|\b(?:in (?:his|her|their) (?:teens|twenties|thirties|forties|"
                  r"fifties|sixties|seventies|eighties|nineties))\b|\b(?:newborn|neonate|infant|toddler)\b", re.I)
_SEX = re.compile(r"\b(?:man|woman|male|female|boy|girl|gentleman|lady|men|women|mother|father|pregnant|"
                  r"primigravida|multigravida|his|her)\b", re.I)
MODALITIES: Dict[str, re.Pattern] = {
    "pathology_micro": re.compile(r"biops|histolog|histopath|cytolog|patholog|immunohisto|stain|culture|pcr\b|"
                                  r"sequenc|gene|mutation|serolog|antibod|antigen|smear|aspirat|frozen section|"
                                  r"karyotyp|flow cytometr", re.I),
    "imaging": re.compile(r"\bct\b|computed tomograph|\bmri\b|magnetic resonance|x-ray|radiograph|ultraso|"
                          r"sonograph|echocardiog|\bpet\b|scan|angiogra|imaging|doppler|fluorosc|mammogra|"
                          r"endoscop|colonoscop|bronchoscop", re.I),
    "physiology": re.compile(r"\becg\b|\bekg\b|electrocardiog|\beeg\b|\bemg\b|nerve conduction|spirometr|"
                             r"holter|telemetry|evoked potential", re.I),
    "lab": re.compile(r"\d\s*(?:mg|g|mmol|µmol|umol|mmhg|iu|u|ng|pg|µg|ug|mEq|meq|cells|/µl|/ul|/mm3|%|x\s*10)|"
                      r"\blevel|\bcount\b|serum|plasma|urine|urinalysis|blood test|laborator|hemoglobin|"
                      r"creatinine|glucose|troponin|crp\b|esr\b|wbc|platelet|sodium|potassium|lactate|"
                      r"ferritin|tsh\b|cortisol|bilirubin|albumin|enzyme", re.I),
    "exam": re.compile(r"examination|on exam|palpat|ausculta|tender|murmur|rales|crackles|wheez|reflex|"
                       r"vital signs|blood pressure|heart rate|temperature of|febrile|afebrile|erythema|"
                       r"swelling|oedema|edema|rash|lesion|nodule|mass\b|pallor|jaundice|icter|"
                       r"hepatomegaly|splenomegaly|lymphadenopath|weakness|gait", re.I),
    "history": re.compile(r"history|years? ago|previous|prior|known|diagnosed with|underwent|surgery|"
                          r"medication|taking|smok|alcohol|travel|exposure|occupation|family|vaccin|"
                          r"denied|denies|reported|complain", re.I),
}
DEFAULT_TARGETS = {
    "C1_grounding": (">=", 0.95), "C2_context_anchoring": (">=", 0.90), "C3_pertinent_negatives": (">=", 0.40),
    "C4_differential": (">=", 0.80), "C5_disconfirmation": (">=", 0.60), "C6_mnm_excluded_justified": (">=", 0.70),
    "C7_modality_breadth_mean": (">=", 2.0), "C8_multi_feature_support": (">=", 0.70),
    "C9_premature_closure": ("<=", 0.10), "C10_leakage": ("<=", 0.0), "C11_top1": (">=", None),
    "C13_discriminating_finding": (">=", 0.60), "C14_evidence_utilisation": (">=", 0.60),
}


_NEG_CUE = re.compile(r"\b(?:no|not|without|denied|denies|negative for|ruled out|excluded|absence of|"
                      r"free of|unlikely)\b[^.;]{0,60}$", re.I)
_HIST_CUE = re.compile(r"\b(?:histor(?:y|ies)|known|previously|prior|treated|diagnosed with|recurren|remission|"
                       r"years? (?:ago|earlier)|status post|s/p)\b[^.;]{0,120}$", re.I)
_HIST_POST = re.compile(r"^[^.;]{0,50}\b(?:treated|resected|excised|in remission|years? (?:ago|earlier)|"
                        r"diagnosed \d|previously)\b", re.I)
_SUSPECT_CUE = re.compile(r"\b(?:suspect|suspicion|considered|concern(?:ing)? for|suggestive of|consistent with|"
                          r"likely|possible|probable|presumed|presumptive|working diagnosis|differential|"
                          r"compatible with|raised the possibility|indicative of|impression)\b", re.I)


def leak_type(dx: str, note: str) -> Optional[str]:
    """Classify a final-diagnosis mention in the model input (None if absent).

    ``suspected``: the input states the working diagnosis or lists it as a candidate, which
    gives the answer away and, if trained on, teaches diagnostic momentum (copying a prior
    label). ``history``: a known prior or recurrent condition (a realistic case, not leakage).
    ``negated``: mentioned only as absent. ``stated``: any other mention (treated as a leak).
    """
    nd = normalize_label(dx)
    if not nd:
        return None
    text = note or ""
    hits = [m.start() for m in re.finditer(re.escape(nd), normalize_label(text))]
    if not hits:
        return None
    kinds = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        ns = normalize_label(sent)
        i = ns.find(nd)
        if i < 0:
            continue
        pre, post = ns[:i], ns[i + len(nd):]
        if _NEG_CUE.search(pre):
            kinds.add("negated")
        elif _HIST_CUE.search(pre) or _HIST_POST.search(post):
            kinds.add("history")
        elif _SUSPECT_CUE.search(ns):
            kinds.add("suspected")
        else:
            kinds.add("stated")
    for k in ("suspected", "stated", "history", "negated"):
        if k in kinds:
            return k
    return "stated"


def is_answer_leak(dx: str, note: str) -> bool:
    return leak_type(dx, note) in ("suspected", "stated")


def modality(text: str) -> str:
    for name, rx in MODALITIES.items():
        if rx.search(text or ""):
            return name
    return "symptom"


def graph_indicators(rec: CaseRecord, G: ReasoningGraph, readout: Optional[HardReadout] = None,
                     judge=None) -> Dict[str, Any]:
    judge = judge or string_judge(0.6)
    ro = readout or HardReadout(None)
    note_obs = [o for o in G.observations.values() if o.source == EvidenceSource.NOTE]
    grounded = sum(ground_observation(o, rec.note) is not None for o in note_obs)
    premise_ids = {p for r in G.rationales.values() for p in r.premises}
    terminals = G.terminal_diagnoses()
    targets = {r.target for r in G.rationales.values()}
    ddx = ro(G) if G.diagnoses else None
    top = ddx.top(3) if ddx is not None else []
    top1 = split_dx_key(top[0][0])[1] if top else None
    gold = split_dx_key(rec.final_dx)[1] if rec.final_dx else None
    lead_dx_ids = [d.id for d in G.diagnoses.values() if top1 and normalize_label(d.leaf) == normalize_label(top1)]
    lead_obs = {p for d in lead_dx_ids for r in G.rationales_for(d, Relation.SUPPORTS) for p in r.premises
                if p in G.observations}
    excluded = [m for m in G.must_not_miss.values() if m.status == MNMStatus.EXCLUDED]
    out: Dict[str, Any] = {
        "case_id": rec.case_id,
        "n_obs": len(G.observations), "n_rat": len(G.rationales), "n_dx": len(G.diagnoses),
        "n_mnm": len(G.must_not_miss),
        "C1_grounding": grounded / len(note_obs) if note_obs else None,
        "C2_context_anchoring": any(_AGE.search(o.text) or _SEX.search(o.text) for o in G.observations.values()),
        "C3_pertinent_negatives": any(o.polarity == Polarity.ABSENT and o.id in premise_ids
                                      for o in G.observations.values()),
        "C4_differential": len(terminals) >= 2,
        "C5_disconfirmation": any(r.relation == Relation.REFUTES for r in G.rationales.values()),
        "C6_mnm_excluded_justified": (all(bool(m.evidence) for m in excluded) if excluded else None),
        "C7_modality_breadth": len({modality(G.observations[p].text) for p in lead_obs}),
        "C8_multi_feature_support": len(lead_obs) >= 2,
        "C9_premature_closure": len(targets) <= 1,
        "C10_leakage": bool(gold) and is_answer_leak(gold, rec.note),
        "leak_type": leak_type(gold, rec.note) if gold else None,
        "C11_top1": (judge(top1, gold) if (top1 and gold) else (False if gold else None)),
        "C11_top3": (any(judge(split_dx_key(k)[1], gold) for k, _ in top) if gold else None),
        "modalities_all": dict(Counter(modality(o.text) for o in G.observations.values())),
        "strength_by_modality": {},
    }
    by_mod: Dict[str, List[float]] = {}
    for r in G.rationales.values():
        if r.relation != Relation.SUPPORTS:
            continue
        for p in r.premises:
            if p in G.observations:
                by_mod.setdefault(modality(G.observations[p].text), []).append(r.strength)
    out["strength_by_modality"] = {k: sum(v) / len(v) for k, v in by_mod.items()}
    # C13: a finding that supports the leading diagnosis and no alternative (compare-and-contrast)
    other_support = {p for d in G.diagnoses if d not in lead_dx_ids
                     for r in G.rationales_for(d, Relation.SUPPORTS) for p in r.premises}
    out["C13_discriminating_finding"] = (bool(lead_obs - other_support) if lead_obs and len(G.diagnoses) > 1 else None)
    # C14: share of stated findings that the reasoning actually uses
    out["C14_evidence_utilisation"] = (len([o for o in G.observations if o in premise_ids]) / len(G.observations)
                                       if G.observations else None)
    if rec.rationale:
        stmts = split_reasoning_statements(rec.rationale)
        claims = "\n".join(r.claim for r in G.rationales.values())
        out["C12_author_fidelity"] = reasoning_recall(stmts, claims) if stmts and claims else 0.0
    return out


def _rate(vals: Iterable[Any]) -> Optional[float]:
    v = [x for x in vals if x is not None]
    return (sum(float(x) for x in v) / len(v)) if v else None


def aggregate(rows: Sequence[Dict[str, Any]], targets: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    targets = targets or DEFAULT_TARGETS
    keys = ["C1_grounding", "C2_context_anchoring", "C3_pertinent_negatives", "C4_differential",
            "C5_disconfirmation", "C6_mnm_excluded_justified", "C8_multi_feature_support", "C9_premature_closure",
            "C10_leakage", "C11_top1", "C11_top3", "C12_author_fidelity", "C13_discriminating_finding",
            "C14_evidence_utilisation"]
    agg: Dict[str, Any] = {"n_graphs": len(rows)}
    for k in keys:
        agg[k] = _rate(r.get(k) for r in rows)
    agg["C7_modality_breadth_mean"] = _rate(r.get("C7_modality_breadth") for r in rows)
    agg["leak_types"] = dict(Counter(r["leak_type"] for r in rows if r.get("leak_type")))
    for k in ("n_obs", "n_rat", "n_dx", "n_mnm"):
        vals = [r[k] for r in rows if k in r]
        agg[f"median_{k}"] = statistics.median(vals) if vals else None
    sbm: Dict[str, List[float]] = {}
    for r in rows:
        for m, v in (r.get("strength_by_modality") or {}).items():
            sbm.setdefault(m, []).append(v)
    agg["mean_support_strength_by_modality"] = {m: round(sum(v) / len(v), 3) for m, v in sorted(sbm.items())}
    mods: Counter = Counter()
    for r in rows:
        mods.update(r.get("modalities_all") or {})
    agg["observation_modalities"] = dict(mods.most_common())
    checks = {}
    for k, (op, thr) in targets.items():
        v = agg.get(k)
        if thr is None or v is None:
            continue
        checks[k] = {"value": round(v, 4), "target": f"{op} {thr}", "pass": (v >= thr) if op == ">=" else (v <= thr)}
    agg["targets"] = checks
    return agg


def to_markdown(name: str, agg: Dict[str, Any]) -> str:
    lines = [f"### {name} (n = {agg['n_graphs']})", "", "| Indicator | Value | Target | Status |", "|---|---|---|---|"]
    for k, c in agg["targets"].items():
        lines.append(f"| {k} | {c['value']:.3f} | {c['target']} | {'pass' if c['pass'] else '**below target**'} |")
    for k in ("C11_top1", "C11_top3", "C12_author_fidelity"):
        if agg.get(k) is not None:
            lines.append(f"| {k} | {agg[k]:.3f} | (reported) | |")
    if agg.get("leak_types"):
        lines.append(f"| final-dx mentions in input by type | {agg['leak_types']} | | |")
    lines += ["", f"Median nodes: obs {agg['median_n_obs']}, rationales {agg['median_n_rat']}, "
                  f"diagnoses {agg['median_n_dx']}, must-not-miss {agg['median_n_mnm']}.",
              f"Mean supporting strength by evidence type: {agg['mean_support_strength_by_modality']}.",
              f"Observation types: {agg['observation_modalities']}."]
    return "\n".join(lines)


def main(cfg: Dict[str, Any]) -> None:
    import json

    from clinblueprint.kg import DiagnosticKG
    from clinblueprint.utils.io import ensure_dir, iter_jsonl, write_json, write_jsonl

    kg = DiagnosticKG.from_dir(cfg["kg_dir"]) if cfg.get("kg_dir") else None
    ro = HardReadout(kg)
    out_dir = ensure_dir(cfg.get("output_dir", "outputs/audit/clinical"))
    md, summary = [], {}
    for name, path in cfg["inputs"].items():
        if not Path(path).exists():
            print(f"[audit-clinical] skip {name}: {path} missing")
            continue
        rows = []
        for row in iter_jsonl(path):
            if not row.get("graph"):
                continue
            rec, G = CaseRecord(**row["record"]), ReasoningGraph.from_dict(row["graph"])
            rows.append(graph_indicators(rec, G, ro))
            if cfg.get("limit") and len(rows) >= cfg["limit"]:
                break
        agg = aggregate(rows)
        summary[name] = agg
        write_jsonl(Path(out_dir) / f"{name}.indicators.jsonl", rows)
        md.append(to_markdown(name, agg))
    write_json(Path(out_dir) / "clinical_alignment.summary.json", summary)
    (Path(out_dir) / "clinical_alignment.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
    print("\n\n".join(md))
    print(json.dumps({k: v["targets"] for k, v in summary.items()}, indent=1)[:4000])
