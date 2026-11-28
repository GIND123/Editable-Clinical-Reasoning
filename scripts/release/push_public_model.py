"""Publish a ClinBlueprint LoRA adapter trained ONLY on public data to the Hugging Face Hub.

    python scripts/release/push_public_model.py \
        --run-dir outputs/sft/public_qwen3_4b_v0_1 \
        --eval-report outputs/eval/public_v0_1/public_eval.report.json \
        --repo-id <user>/ClinBlueprint-4B-PMC-v0.1 [--public] [--dry-run]

Refuses to upload unless (docs/COMPLIANCE.md, docs/CLINICAL_ALIGNMENT_AUDIT.md gate A5):
  * the run was trained with ``release: public`` and carries the guard's provenance summary;
  * every case in the attribution manifest comes from an allow-listed public dataset / licence;
  * the evaluation meets minimum gates (graph parse rate, raw grounding of model observations).
The model card is generated from the run summary and the evaluation report, never typed by hand.
The token is read from $HF_TOKEN (or the ``hf`` entry of .env) and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.compliance.guard import PUBLIC_RELEASE_DATASETS, PUBLIC_RELEASE_LICENSES  # noqa: E402

GATES = {"parse_rate": 0.90, "raw_grounding": 0.90}


def _token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if not tok and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() in ("hf", "HF_TOKEN") and v.strip():
                tok = v.strip()
    if not tok:
        raise SystemExit("no Hugging Face token (set HF_TOKEN)")
    return tok


def check_release(run_dir: Path, report: dict) -> dict:
    summ = json.loads((run_dir / "sft_summary.json").read_text())
    pub = (summ.get("data_report") or {}).get("public_release")
    if summ.get("cfg", {}).get("release") != "public" or not pub:
        raise SystemExit("refusing: run was not trained with `release: public` (no provenance guard record)")
    if not pub.get("article_licence_required"):
        raise SystemExit("refusing: run did not require an article licence per case (audit A5: dataset cards "
                         "do not license the articles they redistribute)")
    man = [json.loads(x) for x in (run_dir / "training_manifest.jsonl").read_text().splitlines() if x.strip()]
    if len(man) != pub.get("n_records"):
        raise SystemExit(f"refusing: manifest has {len(man)} rows but the guard saw {pub.get('n_records')} records")
    bad = [m for m in man if m["dataset"] not in PUBLIC_RELEASE_DATASETS or
           not m.get("license") or m["license"].lower() not in PUBLIC_RELEASE_LICENSES]
    if bad:
        raise SystemExit(f"refusing: {len(bad)} manifest rows are not public/allow-listed, e.g. {bad[:2]}")
    problems = []
    for tname, res in report["systems"].get("clinblueprint", {}).items():
        if res["parse_rate"] < GATES["parse_rate"]:
            problems.append(f"{tname}: parse rate {res['parse_rate']:.3f} < {GATES['parse_rate']}")
        g = (res.get("clinical") or {}).get("C1_grounding")
        if g is not None and g < GATES["raw_grounding"]:
            problems.append(f"{tname}: raw grounding {g:.3f} < {GATES['raw_grounding']}")
    if problems:
        raise SystemExit("refusing: release gates failed: " + "; ".join(problems))
    return {"summary": summ, "manifest": man}


INFERENCE_EXAMPLE = '''"""Draft a ClinBlueprint reasoning graph for one case (standalone: torch, transformers, accelerate, peft, huggingface_hub).

    python inference_example.py case.txt > graph.json

Research use only; not for the care of real patients. The graph lists findings quoted from the case, rationales
(supports / refutes, with a strength), diagnoses and must-not-miss items. Before reading a differential from it, run
the grounding checks and the readout from the ClinBlueprint code (clinblueprint.checks.check_graph,
clinblueprint.readout.HardReadout); they drop any finding that cannot be found in the case text.
"""
import json
import sys

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "__REPO__"
tpl = json.load(open(hf_hub_download(REPO, "prompt_template.json"), encoding="utf-8"))
case = open(sys.argv[1], encoding="utf-8").read().strip()
tok = AutoTokenizer.from_pretrained(REPO)
base = AutoModelForCausalLM.from_pretrained(tpl["base_model"], revision=tpl["base_revision"], dtype=torch.bfloat16,
                                            device_map="auto")
model = PeftModel.from_pretrained(base, REPO).eval()
messages = [{"role": "system", "content": tpl["system"]},
            {"role": "user", "content": tpl["user_template"].replace("{note}", case)}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=tpl["generation"]["max_new_tokens"], do_sample=False)
text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
try:
    graph = json.loads(text[text.index("{"): text.rindex("}") + 1])
except ValueError:  # no braces, or invalid JSON
    sys.exit("The output is not a complete graph (for example a repetition loop that reached the token limit). "
             "JSON-schema-guided decoding avoids this; see the model card.")
print(json.dumps(graph, indent=1, ensure_ascii=False))
'''


def prompt_files(stage: Path, repo_id: str, base_model: str, base_rev: str) -> None:
    """The exact drafter prompt used in training and evaluation, the graph JSON schema, and a standalone example."""
    from clinblueprint.eval.public_eval import OPEN_KG_TEXT
    from clinblueprint.models import prompts as P
    from clinblueprint.schema.serialize import DRAFTER_JSON_SCHEMA

    msgs = P.drafter_messages("{note}", OPEN_KG_TEXT)
    tpl = {"prompt_version": P.PROMPT_VERSION, "base_model": base_model, "base_revision": base_rev,
           "system": msgs[0]["content"], "user_template": msgs[1]["content"],
           "user_template_note": "replace the literal {note} with the case text (str.replace, not str.format)",
           "chat_template_kwargs": {"enable_thinking": False},
           "generation": {"temperature": 0.0, "max_new_tokens": 4096},
           "json_schema": DRAFTER_JSON_SCHEMA}
    (stage / "prompt_template.json").write_text(json.dumps(tpl, indent=1, ensure_ascii=False), encoding="utf-8")
    (stage / "inference_example.py").write_text(INFERENCE_EXAMPLE.replace("__REPO__", repo_id), encoding="utf-8")


def _fmt_ci(x: dict) -> str:
    return f"{x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]"


def training_composition(summ: dict, man: list) -> dict:
    """Who the training patients are (patient perspective, audit A5): sex, age band, specialty, journals.

    Sex and age band use the same rule as the evaluation's subgroup results (eval.public_eval.demographics)."""
    from collections import Counter

    from clinblueprint.data.records import CaseRecord
    from clinblueprint.eval.public_eval import demographics
    from clinblueprint.utils.io import iter_jsonl

    ids = {m["case_id"] for m in man}
    recs: dict = {}
    for p in summ["cfg"]["train_files"]:
        for row in iter_jsonl(ROOT / p):
            r = row.get("record", row)
            if r.get("case_id") in ids:
                recs[r["case_id"]] = CaseRecord(**r)
    if len(recs) != len(ids):
        raise SystemExit(f"[release] composition: found {len(recs)} of {len(ids)} training records")
    dem = [demographics(r) for r in recs.values()]
    journals = Counter(m.get("journal") or "unknown" for m in man)
    pmc = [r for r in recs.values() if r.dataset == "pmc_cr"]
    return {"n": len(recs),
            "sex": Counter(d["sex"] or "not stated" for d in dem),
            "age": Counter(d["age_band"] or "not stated" for d in dem),
            "specialty": Counter(r.meta.get("specialty") for r in pmc if r.meta.get("specialty")),
            "n_pmc_cr": len(pmc), "n_journals": len(journals),
            "top_journal_share": max(journals.values()) / len(man)}


ATTRIBUTION_FIELDS = ("authors", "doi", "pmid")


def enrich_manifest(man: list, path: Path) -> tuple[list, dict]:
    """Fill blank authors / DOI / PMID from the Europe PMC attribution cache (scripts/data/fetch_article_attribution.py).

    Only blanks are filled; dataset, licence and identifiers already present are never changed."""
    meta = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                meta[str(r["pmcid"]).upper()] = r
    out = []
    for m in man:
        m = dict(m)
        a = meta.get(str(m.get("pmcid") or "").upper()) or {}
        for k in ATTRIBUTION_FIELDS:
            if not m.get(k) and a.get(k):
                m[k] = a[k]
        out.append(m)
    return out, {k: sum(not m.get(k) for m in out) for k in ATTRIBUTION_FIELDS}


def composition_md(comp: dict) -> str:
    n = comp["n"]
    order = {"sex": ["female", "male", "other", "not stated"],
             "age": ["child (<18)", "adult (18-64)", "older (65+)", "not stated"]}
    def pct(v: int) -> str:
        return "<1%" if v / n < 0.005 else f"{v / n:.0%}"
    rows = [f"| {label}: {k} | {comp[key][k]:,} | {pct(comp[key][k])} |"
            for key, label in (("sex", "Sex"), ("age", "Age")) for k in order[key] if comp[key].get(k)]
    spec = ", ".join(f"{k} {v}" for k, v in comp["specialty"].most_common(10))
    return ("| Group | Cases | Share |\n|---|---|---|\n" + "\n".join(rows) +
            f"\n\nSex and age band are read from the case text (the same rule as the subgroup results below). "
            f"Specialties of the {comp['n_pmc_cr']:,} PMC-CR cases (top 10 of {len(comp['specialty'])}): {spec}. "
            f"The cases come from {comp['n_journals']:,} journals; the largest contributes "
            f"{comp['top_journal_share']:.1%} of cases. Country and ethnicity are not reliably stated in case reports "
            f"and are not reported.")


def failure_md(failures: dict, names: dict, tnames: dict) -> str:
    rows = []
    for sysname in ("clinblueprint", "base_graph"):
        for tname, a in (failures.get(sysname) or {}).items():
            tc = a["time_critical"]
            if not tc["n"]:
                continue
            rows.append(f"| {names.get(sysname, sysname)} | {tnames.get(tname, tname)} | {tc['n']} | "
                        f"{tc['top3_rate']:.2f} | {tc['class_named_rate']:.2f} | "
                        f"{tc['silent_misses_class']} ({tc['silent_misses_class'] / tc['n']:.0%}) | "
                        f"{a['false_exclusions']} of {a['n']} | {a['must_not_miss_per_graph']:.1f} "
                        f"({a['must_not_miss_excluded_share']:.0%} excluded) |")
    if not rows:
        return ""
    return ("### Dangerous misses (patient safety)\n\n"
            "*Time-critical cases*: held-out cases whose published diagnosis is an emergency (for example myocardial "
            "infarction, aortic dissection, pulmonary embolism, meningitis or encephalitis, sepsis, ectopic pregnancy, "
            "torsion, TTP, serotonin syndrome; the list is in `clinblueprint/eval/failure_analysis.py` and awaits "
            "clinician review). *Same class named*: a diagnosis of the same emergency class appears anywhere in the graph. "
            "*Silent miss*: the diagnosis is not in the top 3 and nothing of its class appears anywhere in the graph, the "
            "failure most likely to harm a patient. *Published diagnosis marked excluded*: the model listed the true "
            "diagnosis as a must-not-miss item and ruled it out (all test cases). Must-not-miss columns are after the "
            "must-not-miss check described under *How to use*, applied to both systems. An output that cannot be read "
            "as a graph counts as a miss.\n\n"
            "| System | Test set | Time-critical cases | Top-3 | Same class named | Silent misses | "
            "Published diagnosis marked excluded | Must-not-miss items per graph |\n"
            "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


def model_card(repo_id: str, info: dict, report: dict, base_model: str, base_rev: str,
               comp: dict | None = None, failures: dict | None = None, missing: dict | None = None,
               usability: dict | None = None) -> str:
    summ, man = info["summary"], info["manifest"]
    by_ds = summ["data_report"]["public_release"]["by_dataset"]
    lic: dict = {}
    for m in man:
        d = lic.setdefault(m["dataset"], {})
        d[m["license"].upper()] = d.get(m["license"].upper(), 0) + 1
    dropped = summ["data_report"].get("dropped_licence") or {}

    def lic_text(ds: str) -> str:
        return ", ".join(f"{k} ({v:,})" for k, v in sorted(lic.get(ds, {}).items()))
    names = {"clinblueprint": "ClinBlueprint-4B (this model)", "base_graph": "Qwen3-4B, same graph prompt (untuned)",
             "base_cot": "Qwen3-4B, chain-of-thought answer (untuned)"}
    tnames = {"mcr_test": "MedCaseReasoning test", "pmc_cr_temporal": "PMC-CR temporal hold-out (published ≥ 1 Jul 2025)"}
    rows = []
    for sysname, per in report["systems"].items():
        for tname, res in per.items():
            rows.append(f"| {names.get(sysname, sysname)} | {tnames.get(tname, tname)} | {res['n']} | "
                        f"{_fmt_ci(res['top1'])} | {_fmt_ci(res['top3']) if sysname != 'base_cot' else 'n/a'} | "
                        f"{res['leak_free']['top1']['mean']:.3f} | {res['parse_rate']:.3f} |")
    clin_rows = []
    for tname, res in report["systems"].get("clinblueprint", {}).items():
        c = res.get("clinical") or {}
        if c:
            clin_rows.append(
                f"| {tnames.get(tname, tname)} | {c['C1_grounding']:.2f} | {c['C2_context_anchoring']:.2f} | "
                f"{c['C3_pertinent_negatives']:.2f} | {c['C4_differential']:.2f} | {c['C5_disconfirmation']:.2f} | "
                f"{(c.get('C6_mnm_excluded_justified') or 0):.2f} | {c['C8_multi_feature_support']:.2f} | "
                f"{c['C9_premature_closure']:.2f} | {(c.get('C13_discriminating_finding') or 0):.2f} | "
                f"{(c.get('C14_evidence_utilisation') or 0):.2f} |")
    sub_rows = []
    for tname, res in report["systems"].get("clinblueprint", {}).items():
        for key, label in (("top1_by_sex", "Sex"), ("top1_by_age_band", "Age")):
            for grp, v in (res.get(key) or {}).items():
                sub_rows.append(f"| {tnames.get(tname, tname)} | {label}: {grp} | {v['n']} | {v['top1']:.3f} |")
    paired = []
    for k, per in (report.get("paired") or {}).items():
        for tname, mets in per.items():
            t1 = mets["top1"]
            sa, _, sb = k.partition("-vs-")
            paired.append(f"- {names.get(sa, sa)} minus {names.get(sb, sb)}, {tnames.get(tname, tname)}: top-1 "
                          f"{t1['diff']:+.3f} (95% CI {t1['lo']:+.3f} to {t1['hi']:+.3f}, n = {t1['n']})")
    n_train = summ["n_graphs"]
    mx = summ["data_report"].get("mnm_exclusions") or {}
    mnm_ex, mnm_open = mx.get("excluded_before", 0), mx.get("set_open", 0)
    cb = report["systems"].get("clinblueprint", {})
    plain = ""
    if cb:
        parts = [f"on {tnames.get(t, t)} the published diagnosis was among the model's top three in "
                 f"{res['top3']['mean']:.0%} of cases and ranked first in {res['top1']['mean']:.0%}" for t, res in cb.items()]
        best = max(res["top3"]["mean"] for res in cb.values())
        verdict = ("The model usually does **not** reach the published diagnosis." if best < 0.5 else
                   "The model often misses the published diagnosis." if best < 0.8 else
                   "Even so, a missing diagnosis is not ruled out.")
        plain = ("**In plain terms:** these are hard, published diagnostic puzzles. " + "; ".join(parts)[0].upper()
                 + "; ".join(parts)[1:] + f". {verdict} Its value is a transparent, editable differential for research, "
                 "not diagnostic accuracy.")
    comp_text = f"### Who the training patients are\n\n{composition_md(comp)}\n" if comp else ""
    fx = (failures or {}).get("clinblueprint") or {}
    n_fx, n_all = sum(a["false_exclusions"] for a in fx.values()), sum(a["n"] for a in fx.values())
    overconf = ("- **Over-confident refutations.** The model sometimes grades a test of low sensitivity as decisive "
                "against a diagnosis (for example negative acid-fast staining and an interferon-gamma release assay "
                "\"excluding\" tuberculous peritonitis in a case of peritoneal tuberculosis)."
                + (f" Even after the must-not-miss check it marked the published diagnosis \"excluded\" in {n_fx} of "
                   f"{n_all:,} held-out cases." if fx else "")
                + " An \"excluded\" status is the model's claim; check it against the finding it cites.\n")
    missing = missing if missing is not None else {k: sum(not m.get(k) for m in man) for k in ATTRIBUTION_FIELDS}
    gaps = [f"{v:,} without {'an author list' if k == 'authors' else k.upper()}" for k, v in missing.items() if v]
    man_text = ("`training_manifest.jsonl` in this repository lists every case for attribution: PMCID, title, journal, "
                "publication date, licence, a link to the article and, where Europe PMC records them, authors, PMID "
                f"and DOI ({'; '.join(gaps) if gaps else 'none missing'}; the article link gives the full citation).")
    fail_text = failure_md(failures, names, tnames) if failures else ""
    use_text = ""
    ug = next(iter((usability or {}).values()), None)
    if ug:
        short = {"mcr_test": "MedCaseReasoning test", "pmc_cr_temporal": "PMC-CR temporal"}
        vals = list(ug.items())
        fails = " and ".join(f"{v['n'] - v['parsed']} of the first {v['n']} {short.get(t, t)} cases "
                             f"({1 - v['parse_rate']:.0%})" for t, v in vals)
        lims = " and ".join(str(v["hit_token_limit"]) for _, v in vals)
        use_text = (f" With plain greedy decoding and no schema, as in `inference_example.py`, {fails} gave no readable "
                    f"graph: {lims} reached the {vals[0][1]['max_tokens']:,}-token limit, mostly in a repetition loop, "
                    "and the rest were JSON syntax slips. JSON-schema-guided decoding (vLLM with `json_schema` from "
                    "`prompt_template.json`, as in the evaluation above) rules out syntax slips and bounds every list, so "
                    "a loop ends in a readable graph; its parse rates are in the results table.")
    return f"""---
license: apache-2.0
base_model: {base_model}
library_name: peft
language: [en]
pipeline_tag: text-generation
tags: [medical, clinical-reasoning, diagnosis, interpretability, lora, research]
datasets: [zou-lab/MedCaseReasoning]
---

# ClinBlueprint-4B (PMC case reports, v0.1)

**Research model. Not for clinical use.** A LoRA adapter for [{base_model}](https://huggingface.co/{base_model}) (revision `{base_rev[:12]}`) that reads a clinical case and writes its diagnostic reasoning as an **editable reasoning graph**: findings quoted from the case (with pertinent negatives), rationales linking findings to diagnoses (supports / refutes, with a strength), a differential diagnosis, and must-not-miss diagnoses with their status. In the ClinBlueprint pipeline the diagnosis is then *computed from the graph* by a transparent readout, so a clinician can correct the graph and see the diagnosis change. Code, readout and editing tools: <https://github.com/GIND123/Editable-Clinical-Reasoning>.

## Intended use

- Research on faithful, editable and non-sycophantic clinical reasoning.
- Building and testing clinician-in-the-loop interfaces in which a clinician inspects and corrects the reasoning.

**Out of scope:** diagnosis or treatment of real patients, triage, patient-facing use, or any use as a medical device. Outputs are a hypothesis-generating differential for an expert to check, not a verdict.

## Training data: real published cases only

All {sum(by_ds.values()):,} cases ({n_train:,} for training, the rest a development split) are real patients described in journal case reports archived in PubMed Central. Journals generally require patient consent and de-identification for case reports. No synthetic cases and no MIMIC, PhysioNet or other credentialed data were used. The training code refuses any non-public record, and any case without an allow-listed **article** licence, when building public weights.

| Source | Cases | Article licences |
|---|---|---|
| MedCaseReasoning train (PMC Open Access case reports; zou-lab) | {by_ds.get('medcasereasoning', 0):,} | {lic_text('medcasereasoning')}. The dataset card says MIT, but its articles carry their own licences, so each was looked up and only CC BY / CC0 articles were kept ({sum(dropped.values()):,} CC BY-NC / -ND / -SA or unknown excluded). |
| PMC-CR train (new): CC BY / CC0 PMC case reports first published Jan 2015 – Jun 2025, harvested via Europe PMC, one patient per report | {by_ds.get('pmc_cr', 0):,} | {lic_text('pmc_cr')} |

{comp_text}
{man_text} Licence terms: <https://creativecommons.org/licenses/by/4.0/> (the version for each article is stated in the article). Changes: for PMC-CR the case text was cut before the diagnosis was established; for MedCaseReasoning the dataset authors' condensed case presentation was used. Both were turned into reasoning graphs by a teacher model. Case texts are not redistributed here; the audit document quotes a few short phrases from case reports as examples, and the evaluation files contain only diagnosis labels.

**How the training targets were made.** A local teacher model (Qwen3.8-27B, Apache-2.0) received the case presentation, the authors' own diagnostic reasoning and the published final diagnosis, and wrote a reasoning graph. Findings that could not be found in the case text (exact or near-exact match) were removed, and a graph was kept only if at least 80% of the teacher's findings were found, at least two remained, the published diagnosis was supported by at least one valid evidence path, and at least 70% of the teacher's rationales survived the consistency checks. Inputs that already stated the working diagnosis were removed, so the model is not trained to copy a label. For PMC-CR, case text is the authors' own words cut immediately before the sentence that establishes the diagnosis, and reasoning statements were kept only if their quote is found in the article. The graph follows a clinician's work-up: findings first, then the differential, then the evidence for and against each listed diagnosis, then must-not-miss diagnoses. Because the teacher knew the final diagnosis, it tended to rule out dangerous alternatives with hindsight; a must-not-miss item was therefore kept as \"excluded\" only if a finding graded confirmatory argued against it more strongly than any finding supported it, and was otherwise set to \"open\" ({mnm_open:,} of {mnm_ex:,} exclusions). Graphs are machine-derived (\"silver\"), not physician-authored. A 100-graph clinician audit is pending.

## Evaluation (held-out, no training overlap)

Top-k accuracy: the published final diagnosis is among the model's k highest-ranked diagnoses after the graph readout. Equivalence was decided by string match or by a local LLM judge. Intervals are 95% case-level bootstrap. "Leak-free" excludes test cases whose input already names or establishes the diagnosis (string checks and an LLM judge).

Many case-report diagnoses are defined by a biopsy, culture or genetic test that the input deliberately withholds. A clinician at that point would hold a differential, not a single answer, so **top-3 is the clinically meaningful measure**. Top-1 against the published diagnosis understates appropriate reasoning.

{plain}

| System | Test set | n | Top-1 | Top-3 | Top-1 leak-free | Parse rate |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Paired differences (same cases):

{chr(10).join(paired)}

The temporal hold-out contains only reports first published after the backbone's release (29 Apr 2025), so it cannot be in the backbone's pre-training data.

### Clinical-alignment scorecard (model-drafted graphs on held-out cases)

Share of graphs showing each behaviour of a clinician's work-up. Definitions, targets and the audit log are in `CLINICAL_ALIGNMENT_AUDIT.md` in this repository.

| Test set | Grounded findings | Patient context | Pertinent negatives used | Differential (≥ 2) | Counter-evidence | Must-not-miss exclusions justified | ≥ 2 findings support lead diagnosis | Premature closure | Discriminating finding for lead diagnosis | Share of stated findings used |
|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(clin_rows)}

{fail_text}
### Results by patient group (top-1, ClinBlueprint; groups with ≥ 10 cases)

| Test set | Group | n | Top-1 |
|---|---|---|---|
{chr(10).join(sub_rows)}

Sex and age band come from the case text. Differences between groups are descriptive only: the study was not powered for subgroup comparisons.

## For clinicians and patients

- **What it does.** It lays out, finding by finding, why each diagnosis in a differential is supported or argued against, using only findings quoted from the case. A clinician can check every step and correct a finding or a link, and the differential is then recomputed from the corrected graph.
- **What it does not do.** It does not examine patients, order or interpret tests, see images, or know local prevalence, and it has not been validated prospectively. It must not be used to make or rule out a diagnosis for a real patient, and it is not for patients to use for self-diagnosis.
- **Support values are relative.** The numbers shown with each diagnosis summarise the evidence in the graph. They are not calibrated probabilities.

## Limitations

- **Low accuracy on hard cases; short must-not-miss lists.** See the evaluation and the dangerous-miss table. Do not read an absent diagnosis as ruled out.
{overconf}- **Case-report bias.** Case reports over-represent unusual presentations and rare diagnoses. The model may over-call rare diagnoses and is not calibrated to real-world prevalence.
- **Silver training targets.** Graphs were produced by a teacher model from published reasoning, not written by physicians. Rationale strengths are only roughly graded and are not calibrated likelihood ratios.
- **Incomplete use of the evidence.** Training graphs use only about half of the findings they list as premises (scorecard "share of stated findings used"). The model inherits this, so a finding the clinician considers decisive may be listed without being linked to any diagnosis.
- **Labels.** PMC-CR diagnoses and cut points were extracted by a local LLM, with code-level leakage checks; some errors remain.
- **Scope.** English only. No timeline or temporal reasoning node, no test-ordering or management advice, no imaging or waveforms (text only).
- **Representativeness.** Published cases skew by journal, country and specialty.
- **Evaluation.** Accuracy partly relies on an LLM equivalence judge. Hospital-note evaluation (DiReCT/MIMIC) is credentialed and is not reported for this public model.

## How to use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("{repo_id}")
base = AutoModelForCausalLM.from_pretrained("{base_model}", revision="{base_rev}", dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(base, "{repo_id}")
```

The exact training-time prompt, the JSON schema of the graph and the generation settings are in `prompt_template.json`. `inference_example.py` drafts a graph for a case text and needs only torch, transformers, accelerate, peft and huggingface_hub (`python inference_example.py case.txt`). Use the prompt exactly as given, with `enable_thinking=False` and greedy decoding.{use_text} The grounding checks and the readout that turns the graph into a differential are in the code repository (`clinblueprint.checks.check_graph`, `clinblueprint.readout.HardReadout`). Run them before reading the differential: they remove any finding that cannot be found in the case text. Then run the must-not-miss check, `clinblueprint.checks.hard_checks.calibrate_mnm_exclusions(graph, 0.9, readout=HardReadout(None))`: an item stays "excluded" only if a finding graded confirmatory argues against it more strongly than any finding supports it, and the evidence in the graph adds up against it; otherwise it is shown as "open". It changes no ranking. The evaluation above applies it to every graph system. The results on this card were computed with the ClinBlueprint code as of 28 Nov 2026 (prompt v3, and premise checks that keep rationales built on absent findings); older versions of the code prune those rationales and rank differently.

## Citation and licence

Adapter weights: Apache-2.0 (same as the base model). Training-case attribution: `training_manifest.jsonl`. Please also cite MedCaseReasoning (Wu et al., arXiv:2505.11733) and the original case reports. The clinical-alignment audit (`CLINICAL_ALIGNMENT_AUDIT.md`) records how each stage was checked against how clinicians reason.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--eval-report", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--public", action="store_true", help="create the repository as public")
    ap.add_argument("--dry-run", action="store_true", help="build the release folder but do not upload")
    ap.add_argument("--extra", nargs="*", default=[], help="extra files to include (e.g. audit markdown)")
    ap.add_argument("--usability", default=None,
                    help="unguided decoding check (default: <eval dir>/unguided/usability.limit300.json)")
    ap.add_argument("--attribution", default=str(ROOT / "data/interim/licence/attribution.jsonl"),
                    help="Europe PMC authors / DOI / PMID cache (scripts/data/fetch_article_attribution.py)")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    report = json.loads(Path(args.eval_report).read_text())
    info = check_release(run_dir, report)
    cfg = info["summary"]["cfg"]
    base_model, base_rev = cfg["model"]["name_or_path"], cfg["model"].get("revision") or "main"
    stage = Path(tempfile.mkdtemp(prefix="clinblueprint_release_"))
    for f in (run_dir / "adapter").iterdir():
        if f.is_file():
            shutil.copy2(f, stage / f.name)
    ac = stage / "adapter_config.json"
    acfg = json.loads(ac.read_text())
    if acfg.get("base_model_name_or_path") != base_model:
        sys.exit(f"[release] adapter base {acfg.get('base_model_name_or_path')} != training base {base_model}")
    if base_rev != "main":  # pin the base the adapter was trained on: AutoPeftModelForCausalLM loads this revision
        acfg["revision"] = base_rev
        ac.write_text(json.dumps(acfg, indent=2))
    man_pub, missing = enrich_manifest(info["manifest"], Path(args.attribution))
    (stage / "training_manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in man_pub),
                                                    encoding="utf-8")
    print(f"[release] attribution: {len(man_pub)} cases; still missing {missing}")
    shutil.copy2(Path(args.eval_report), stage / "eval_report.json")
    md = Path(args.eval_report).with_suffix(".md")
    if md.exists():
        shutil.copy2(md, stage / "eval_report.md")
    (stage / "training_config.json").write_text(json.dumps(cfg, indent=2))
    for x in args.extra:
        shutil.copy2(x, stage / Path(x).name)
    fa = Path(args.eval_report).parent / "failure_analysis.json"
    failures = json.loads(fa.read_text()) if fa.exists() else None
    if failures:
        shutil.copy2(fa, stage / "failure_analysis.json")
        if fa.with_suffix(".md").exists():
            shutil.copy2(fa.with_suffix(".md"), stage / "failure_analysis.md")
    else:
        print("[release] WARNING: no failure_analysis.json next to the eval report (run phase=failures)")
    up = Path(args.usability) if args.usability else Path(args.eval_report).parent / "unguided" / "usability.limit300.json"
    usability = json.loads(up.read_text()) if up.exists() else None
    if usability:
        shutil.copy2(up, stage / "usability_unguided.json")
    else:
        print(f"[release] WARNING: no unguided usability check at {up}")
    comp = training_composition(info["summary"], info["manifest"])
    prompt_files(stage, args.repo_id, base_model, base_rev)
    (stage / "README.md").write_text(model_card(args.repo_id, info, report, base_model, base_rev, comp, failures,
                                                missing, usability), encoding="utf-8")
    print(f"[release] staged {sorted(p.name for p in stage.iterdir())} in {stage}")
    if args.dry_run:
        return
    from huggingface_hub import HfApi

    api = HfApi(token=_token())
    api.create_repo(args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    if args.public and api.model_info(args.repo_id).private:  # exist_ok keeps an existing repo's visibility
        api.update_repo_settings(args.repo_id, private=False)
    api.upload_folder(repo_id=args.repo_id, folder_path=str(stage), repo_type="model",
                      commit_message="ClinBlueprint public release (adapter, model card, attribution manifest)")
    info_ = api.model_info(args.repo_id)
    print(f"[release] uploaded to https://huggingface.co/{args.repo_id} (private={info_.private})")


if __name__ == "__main__":
    main()
