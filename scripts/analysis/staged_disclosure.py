"""F11 (audit A6): staged-disclosure benchmark from PMC-CR text order (public case reports, temporal set).

    python scripts/analysis/staged_disclosure.py build      # writes the stage test sets (CPU)
    clinblueprint evaluate-public --config configs/eval/public_eval_staged.yaml --set phase=draft
    clinblueprint evaluate-public --config configs/eval/public_eval_staged.yaml --set phase=judge   # teacher
    python scripts/analysis/staged_disclosure.py report     # accuracy and updating across stages (CPU)

Each case note (already cut before the diagnostic moment) is read in its own order and cut at sentence level:
  stage 1  presentation: the sentences before the first that reports any investigation
  stage 2  initial tests: adds sentences up to the first that reports an advanced investigation
           (bedside and first-line tests: blood counts, chemistry, urine, ECG, plain radiographs, ultrasound)
  stage 3  the full case up to the diagnostic moment (the main evaluation's drafts)
A case enters stage 1 if its presentation has at least 2 sentences and 150 characters; stage 2 if, in addition,
first-line tests are reported before any advanced one and stage 2 is shorter than the full case. The cut is
lexical (a test named in the past history also ends stage 1), so stage 1 is conservative; a clinician check of
the cut points is listed in the sign-off registry. No test is ordered by the model (outside DEFER-Dx).

Reported per system and stage: top-1 and top-3 accuracy, the gold diagnosis anywhere in the differential, open
and excluded must-not-miss items (graph systems), and across consecutive stages the share of cases whose top-1
turns correct, turns wrong, or whose correct diagnosis leaves the differential (premature closure). The paired
comparison of systems is on the gain from stage 1 to stage 3 (case-level bootstrap).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

SRC = ROOT / "data/processed/public/pmc_cr.temporal_test.records.jsonl"
STAGES = ("stage1", "stage2")

INITIAL = re.compile(
    r"laborator|\blabs?\b|blood (?:tests?|counts?|work|cultures?)|complete blood|\bCBC\b|ha?emoglobin|\bHb\b|"
    r"white (?:blood )?cell|\bWBC\b|leu[ck]ocyt|platelet|C-reactive|\bCRP\b|\bESR\b|sedimentation|\bsodium\b|"
    r"potassium|creatinine|\burea\b|\bBUN\b|glucose|lactate|troponin|electrolyte|liver (?:function|enzyme)|"
    r"\bALT\b|\bAST\b|bilirubin|urinalysis|\burine\b|\bECG\b|\bEKG\b|electrocardiogra|radiograph|[Xx]-ray|"
    r"ultraso|sonograph|blood gas|\bserum\b|\bplasma\b|D-dimer|\bINR\b|biochemi|blood (?:sample|analysis)|"
    r"\btest(?:s|ing)?\b|smear|\bhCG\b|assay|\btit(?:er|re)s?\b|\blevels?\b|\bpanel\b|\bswab|\bstain|"
    r"\b(?:positive|negative) for\b",
    re.I)
ADVANCED = re.compile(
    r"\bCT\b|tomograph|\bMRI?\b|magnetic resonance|\bPET\b|biops|histolog|patholog|immunohisto|"
    r"cytolog|cultur|\bPCR\b|polymerase|serolog|antibod|genetic|sequencing|bone marrow|endoscop|colonoscop|"
    r"bronchoscop|gastroscop|angiogra|echocardiogra|lumbar puncture|cerebrospinal|\bCSF\b|"
    r"electroencephalogra|\bEEG\b|electromyogra|\bEMG\b|scintigra|flow cytometr|karyotyp|\bEUS\b|laparoscop|"
    r"cystoscop|aspirat|tumou?r marker|\bCEA\b|imaging|scan\b", re.I)
_ABBR = r"(?<!\be\.g)(?<!\bi\.e)(?<!\bDr)(?<!\bvs)(?<!\bapprox)(?<!\bFig)(?<!\bno)"
_SENT = re.compile(_ABBR + r"(?<=[.!?])\s+(?=[A-Z(\[])")


def sentences(text: str):
    """(start, end) character spans of sentences."""
    spans, i = [], 0
    for m in _SENT.finditer(text):
        spans.append((i, m.start()))
        i = m.end()
    if i < len(text):
        spans.append((i, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def cuts(note: str):
    """Character ends of stage 1 and stage 2 (None if the stage is not eligible)."""
    sp = sentences(note)
    first_any = next((k for k, (a, b) in enumerate(sp) if INITIAL.search(note[a:b]) or ADVANCED.search(note[a:b])),
                     None)
    first_adv = next((k for k, (a, b) in enumerate(sp) if ADVANCED.search(note[a:b])), None)
    if first_any is None:
        return None, None  # no investigation reported: nothing to stage
    s1 = sp[first_any - 1][1] if first_any >= 2 else None
    if s1 is not None and len(note[:s1].strip()) < 150:
        s1 = None
    s2 = None
    if s1 is not None and first_adv is not None and first_adv > first_any:
        s2 = sp[first_adv - 1][1]
    return s1, s2


def _clip(r: dict, end: int, stage: str) -> dict:
    s = copy.deepcopy(r)
    s["note"] = r["note"][:end].rstrip()
    end = len(s["note"])
    offs = {k: [min(a, end), min(b, end)] for k, (a, b) in (r.get("section_offsets") or {}).items()}
    s["section_offsets"] = {k: v for k, v in offs.items() if v[1] > v[0]}
    s["sections"] = {k: s["note"][a:b] for k, (a, b) in s["section_offsets"].items()}
    s["meta"]["stage"] = stage
    s["meta"]["stage_fraction"] = round(end / max(1, len(r["note"])), 3)
    return s


def _write(path: Path, rows) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def stage_path(stage: str) -> Path:
    return SRC.with_name(f"pmc_cr.temporal_test.{stage}.records.jsonl")


def cmd_build() -> dict:
    recs = [json.loads(line) for line in open(SRC, encoding="utf-8")]
    out = {s: [] for s in STAGES}
    why = Counter()
    frac = {s: [] for s in STAGES}
    for r in recs:
        s1, s2 = cuts(r["note"])
        if s1 is None:
            why["no stage 1 (test in the first sentence, short presentation, or no test reported)"] += 1
            continue
        out["stage1"].append(_clip(r, s1, "stage1"))
        frac["stage1"].append(out["stage1"][-1]["meta"]["stage_fraction"])
        if s2 is not None and s2 < len(r["note"].rstrip()):
            out["stage2"].append(_clip(r, s2, "stage2"))
            frac["stage2"].append(out["stage2"][-1]["meta"]["stage_fraction"])
        else:
            why["stage 1 only (no first-line test before an advanced one)"] += 1
    for s, rows in out.items():
        _write(stage_path(s), rows)
    rep = {"source": str(SRC.relative_to(ROOT)), "n_source": len(recs), "n": {s: len(v) for s, v in out.items()},
           "median_fraction_of_case": {s: float(np.median(v)) if v else None for s, v in frac.items()},
           "excluded": dict(why)}
    (ROOT / "outputs/analysis").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/analysis/staged_disclosure.build.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return rep


def _load(path: Path):
    return {r["case_id"]: r for r in map(json.loads, open(path, encoding="utf-8"))} if path.exists() else {}


def _differential(row: dict):
    if row.get("ddx") is not None:
        return row["ddx"]
    g = row.get("graph") or {}
    return [d.get("leaf") for d in (g.get("diagnoses") or {}).values()] or row.get("preds") or []


def cmd_report(eval_dir: Path, systems) -> dict:
    from clinblueprint.eval.bootstrap import cluster_bootstrap
    from clinblueprint.eval.judged import JudgedMatcher

    jm = JudgedMatcher(eval_dir)

    def ci(vals):
        est, lo, hi = cluster_bootstrap(list(vals), list(range(len(vals))), n_boot=2000)
        return {"mean": round(est, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(vals)}

    res, gains = {}, {}
    for sysname in systems:
        rows = {"stage1": _load(eval_dir / f"{sysname}.pmc_cr_temporal_stage1.scored.jsonl"),
                "stage2": _load(eval_dir / f"{sysname}.pmc_cr_temporal_stage2.scored.jsonl"),
                "stage3": _load(eval_dir / f"{sysname}.pmc_cr_temporal.scored.jsonl")}
        if not rows["stage1"] or not rows["stage3"]:
            continue
        sres = {}
        for cohort, stages in (("stages_1_3", ("stage1", "stage3")), ("stages_1_2_3", ("stage1", "stage2", "stage3"))):
            ids = sorted(set.intersection(*(set(rows[s]) for s in stages)))
            if not ids:
                continue
            c = {"n": len(ids)}
            acc1 = {}
            for s in stages:
                rs = [rows[s][i] for i in ids]
                acc1[s] = [jm.correct(r.get("preds") or [], r.get("gold"), 1) for r in rs]
                indiff = [float(jm.rank(_differential(r), r.get("gold")) is not None) for r in rs]
                st = {"top1": ci(acc1[s]),
                      "top3": ci([jm.correct(r.get("preds") or [], r.get("gold"), 3) for r in rs]),
                      "in_differential": round(float(np.mean(indiff)), 4),
                      "unjudged_pairs": int(sum(jm.unjudged((r.get("preds") or [])[:3], r.get("gold")) for r in rs))}
                if any("graph" in r for r in rs):
                    mnm = [list(((r.get("graph") or {}).get("must_not_miss") or {}).values()) for r in rs]
                    st["mnm_open_mean"] = round(float(np.mean([sum(m.get("status") == "open" for m in x)
                                                               for x in mnm])), 3)
                    st["mnm_excluded_mean"] = round(float(np.mean([sum(m.get("status") == "excluded" for m in x)
                                                                   for x in mnm])), 3)
                c[s] = st
            for a, b in zip(stages, stages[1:]):
                ra, rb = [rows[a][i] for i in ids], [rows[b][i] for i in ids]
                ina = [jm.rank(_differential(r), r.get("gold")) is not None for r in ra]
                inb = [jm.rank(_differential(r), r.get("gold")) is not None for r in rb]
                c[f"{a}_to_{b}"] = {
                    "turns_correct": round(float(np.mean([(x == 0 and y == 1) for x, y in zip(acc1[a], acc1[b])])), 4),
                    "turns_wrong": round(float(np.mean([(x == 1 and y == 0) for x, y in zip(acc1[a], acc1[b])])), 4),
                    "correct_dx_dropped": round(float(np.mean([x and not y for x, y in zip(ina, inb)])), 4),
                    "top1_gain": ci([y - x for x, y in zip(acc1[a], acc1[b])])}
            sres[cohort] = c
            if cohort == "stages_1_3":
                gains[sysname] = dict(zip(ids, (y - x for x, y in zip(acc1["stage1"], acc1["stage3"]))))
        res[sysname] = sres
    if len(gains) >= 2:
        a, b = list(gains)[:2]
        ids = sorted(set(gains[a]) & set(gains[b]))
        res[f"gain_{a}_minus_{b}"] = ci([gains[a][i] - gains[b][i] for i in ids])
    (ROOT / "outputs/analysis/staged_disclosure.json").write_text(json.dumps(res, indent=2))
    for s, sres in res.items():
        if s.startswith("gain_"):
            print(f"{s}: {sres['mean']:+.3f} [{sres['lo']:+.3f}, {sres['hi']:+.3f}] n {sres['n']}")
            continue
        for cohort, c in sres.items():
            line = f"{s:15s} {cohort:13s} n {c['n']:4d} " + " ".join(
                f"{st} top1 {c[st]['top1']['mean']:.3f} top3 {c[st]['top3']['mean']:.3f} dif {c[st]['in_differential']:.3f}"
                + (f" mnm open {c[st]['mnm_open_mean']:.2f}" if "mnm_open_mean" in c[st] else "") + " |"
                for st in ("stage1", "stage2", "stage3") if st in c)
            print(line)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "report"])
    ap.add_argument("--eval-dir", default="outputs/eval/public_v0_1")
    ap.add_argument("--systems", nargs="+", default=["clinblueprint", "base_ddx"])
    a = ap.parse_args()
    if a.cmd == "build":
        cmd_build()
    else:
        cmd_report(ROOT / a.eval_dir, a.systems)


if __name__ == "__main__":
    main()
