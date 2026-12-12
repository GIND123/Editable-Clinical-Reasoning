# Datasets: access, formats, roles, leakage controls

The summary table with links is in the [README](../README.md#datasets). This file records **verified formats**, how each loader maps them, and the controls that keep evaluation clean. Formats marked *verified* were checked against the official repositories during this build. Anything marked **VERIFY** must be confirmed on first access.

## Directory layout (all git-ignored)
```
data/raw/direct_kg/                     DiReCT KG json (public, from GitHub)
data/raw/physionet/<project>/           credentialed downloads
data/raw/MedDistractQA/, ccsr/, multicare/, sct_bench/
data/processed/                         unified JSONL (clinblueprint prepare-data)
data/silver/                            teacher graphs (clinblueprint build-silver)
data/drafts/                            model-drafted graphs (clinblueprint draft-graphs)
data/benchmark/clinedit_faith/          cases + edits (clinblueprint build-benchmark)
```

## Core datasets

### MIMIC-IV-Ext-DiReCT: gold reasoning graphs (PhysioNet, doi:10.13026/yf96-kc87)
- **Format** (*verified*, github.com/wbw520/DiReCT):
  - Files are laid out as `<Disease Category>/<PDD>/<note>.json` (some notes sit directly under the category).
  - Keys `input1..input6` hold Chief Complaint, HPI, PMH, Family History, Physical Exam and Pertinent Results.
  - One nested tree has keys `"<content>$<Type>"`. `Intermedia_k` is a diagnosis: the top-level node is the final, most specific one, and nested children are more general. `Cause_k` is a rationale. `InputN` is an observation from section N.
  - Observation strings can be truncated fragments (e.g. "ltiple organisms consistent with …"), so grounding uses substring and fuzzy matching.
- **KG** (*verified*): one JSON per category, `{"diagnostic": nested tree with [] leaves, "knowledge": {node: premise str | {Risk Factors, Symptoms}}}`. There are 25 categories.
- **Loader**: `data/direct.py` → CaseRecord + ReasoningGraph (Intermedia → Diagnosis with specific-`refines`-general; Cause → Rationale; Input → Observation).
- **Splits**: 5-fold, patient-level, category-stratified (`data/splits.py`). **VERIFY** whether file names are MIMIC note_ids (`<subject_id>-DS-<n>`). If not, run `scripts/data/link_direct_subjects.py` against MIMIC-IV-Note.
- **Role**: SFT gold, oracle-graph regime, edit gold (key observations on the gold path), DiReCT metrics.

### MedCaseReasoning (public; dataset card licence: MIT)
- **Format** (*verified*): HF `zou-lab/MedCaseReasoning` (13,092 train / 500 val / 897 test), with fields `pmcid`, `case_prompt`, `diagnostic_reasoning` (numbered statements), `final_diagnosis`, `text` (full article) and publication metadata. Articles are from the PMC Open Access subset, published 2005 to April 2025. The dataset card states MIT; earlier versions of this repository said CC-BY 4.0.
- **Validity note** (*audited*, docs/CLINICAL_ALIGNMENT_AUDIT.md): `case_prompt` is a condensed narrative written by the dataset's pipeline, not the authors' verbatim text, and about 5% of prompts mention the final diagnosis (stated working diagnosis, listed candidate, recurrence or negated exposure). `eval/clinical_alignment.leak_type` classifies these; *suspected* and *stated* leaks are excluded from public training and reported separately at test.
- **Role**:
  - train → silver graphs (teacher sees case + reasoning + final dx);
  - test → external accuracy + reasoning recall;
  - test silver graphs → reference graphs for the *public* benchmark portion (never trained on).
- **Licences** (*audited*, A5): the MIT card covers the dataset, not the articles. Per-article licences of the 2,345 training cases with silver graphs: CC BY 47.6%, CC BY-NC-ND 25.9%, CC BY-NC 18.3%, CC BY-NC-SA 7.9%, CC BY-ND 0.2%. Look them up with `scripts/data/check_article_licences.py` (Europe PMC, then the NCBI PMC OA service). Public weights train only on CC BY / CC0 articles (`licence_files`, `require_article_licence`), and derived graphs may be redistributed only for those articles.

### PMC-CR: openly licensed PMC case reports (new; public, CC BY / CC0 per article)
- **Why**: real published cases beyond one dataset's curation, with **verbatim** author text, and a **temporally held-out** test set (first published on or after 1 Jul 2025, after the Qwen3 backbones were released on 29 Apr 2025).
- **Harvest** (`clinblueprint harvest-pmc`, `configs/data/pmc_harvest.yaml`): Europe PMC search for `PUB_TYPE:"Case Reports"`, open access, full text, English, `LICENSE:"cc by"` or `"cc0"`, per calendar month (2015-01 to 2025-06 for the training pool; 2025-07 to 2026-10 for the test pool), round-robin across journals so no journal dominates. Letters are skipped; MedCaseReasoning PMCIDs (all splits) are excluded. Full text is JATS from NCBI E-utilities in batches (Europe PMC as fallback). Only single-patient reports with one case section and a discussion are kept.
- **Case building** (`clinblueprint build-pmc-cases`, `configs/data/pmc_cases.yaml`): a local LLM marks whether the report is about establishing a diagnosis, the final diagnosis, the first sentence that establishes it, the authors' differential and key reasoning (each with a quote), age, sex, specialty and ICD-10 chapter. Code then builds the input as the authors' text **cut before the diagnostic sentence**, drops cases whose input names the diagnosis (string check plus an LLM leak judge), keeps only reasoning statements whose quote is found in the article, and removes training cases that near-duplicate any evaluation case (MinHash).
- **Files**: `data/processed/public/pmc_cr.{train,temporal_test}.records.jsonl` (`dataset = "pmc_cr"`, `provenance = "public"`, per-article licence, DOI and author string in `meta` for attribution).

### ER-Reason (UCSF; PhysioNet, Contributor Review licence)
- **Files, PhysioNet release 1.1.0** (*verified* 8 Dec 2026; the loader also reads the older GitHub names):
  - `er_reason.csv`: per encounter, notes, `One_Sentence_Extracted`, `primaryeddiagnosisname`, acuity, disposition, year keys.
  - `icd10_codes.csv` (GitHub: `icd_10_codes.csv`).
  - `sct_test.csv`: `differential_1..5`, `evidence_1..5` for the 194 SCT encounters (GitHub: `annotated_sct.csv` plus the key list `sct-annotations.csv`).
  - `sct_reasoning.csv`: one row per (encounter, differential) with `evidence`, `dxupdate` −2..+2, physician `rationale` and `dxtrajectory` (rank dict, 1 = most likely; GitHub: `gt_clean.csv` plus `sct_cleaned_annotations.csv`).
  - All 787 items align with physician gold; `group_id` (patient key) drives the dev/test split.
- **Input modes** (`er_reason_input_mode`): the history-note columns include same-admission notes, so the default `one_liner_plus_prior_years` keeps only notes from calendar years before the visit. Label string in input: 13.0% (default), 10.6% one-liner only, 20.6% all history, 35.0% truncated ED note.
- **Metrics reproduced**:
  - DxUpdate: linear-weighted κ per timestep, averaged; exact and direction agreement.
  - DxTrajectory: Spearman ρ.
  - FinalDx: top-1 / top-3 accuracy and ρ.
- **Leakage**: the current ED provider note contains the assessment. The default input is the one-liner + notes from earlier years; `meta.label_in_input` counts residual label strings, most of which are symptom-level ED diagnoses repeating the chief complaint. Match `final_diagnosis.py` before reporting accuracy.
- **Role**: second site; SCT is the primary ER-Reason endpoint (Claim A).

### SCT-Bench / concor.dance (public items + DUA held-out)
- The format is known only after access. Convert with `scripts/data/convert_sct_bench.py` to `SCTItem` (vignette, hypothesis, new information, panel counts −2..+2).
- **Scoring**: aggregate credit (n_panel(answer)/n_panel(modal)). The model's Likert answer comes from Δ log-odds via thresholds fitted on a *dev* split.

### MIMIC-IV-Ext-CDM (PhysioNet; 2,400 abdominal cases)
- **Files** (*verified*, ConvertPhysionet.py):
  - `history_of_present_illness.csv` (hpi), `physical_examination.csv` (pe)
  - `laboratory_tests.csv`, `microbiology.csv`, `radiology_reports.csv`
  - `discharge_diagnosis.csv`, `icd_diagnosis.csv`, `lab_test_mapping.csv`
  - `pathology_ids.json` (appendicitis, cholecystitis, diverticulitis, pancreatitis)
- **Role**: static full-information transfer only. No interactive test ordering (DEFER-Dx territory).

### MIMIC-IV-Note (PhysioNet)
- `note/discharge.csv.gz` (note_id, subject_id, hadm_id, text).
- `data/mimic_note.py` keeps the six DiReCT input sections. Discharge Diagnosis is the label only, and Brief Hospital Course is **teacher-only** context, never model input. DiReCT subjects are excluded.

## Additional datasets (PubMed / medRxiv search)
| Dataset | Use | Notes |
|---|---|---|
| MedDistractQA | Seeds for irrelevant edits | Bystander / non-literal distractors; the clinician vets context-dependence |
| MedNLI (PhysioNet) | Validator pre-training | MIMIC-III-derived; local only |
| MultiCaRe, PMC-Patients | Extra public silver data | **PMCID / PMID de-duplication against MedCaseReasoning test** (`data/dedup.py`), plus a near-duplicate MinHash audit |
| n2c2 2010 assertions | Optional polarity / hypothetical classifier | DUA |
| DDXPlus | Optional synthetic counterfactual pre-training (exact gold) | Synthetic; never used for headline claims |
| AHRQ CCSR | ER-Reason category-level match | Public |

## Contamination and leakage controls (all reported in the paper)
1. Patient-level folds; DiReCT subjects excluded from MIMIC silver data.
2. PMCID/PMID overlap removal between every training corpus and every evaluation split, plus a near-duplicate audit (`data/dedup.py`).
3. No label-bearing sections in model inputs (MIMIC-IV-Note, ER-Reason).
4. Teacher reasoning inputs (Brief Hospital Course, clinician rationales) are never model inputs.
5. Thresholds (SCT Likert mapping, validator τ, LTT τ) are fitted on dev folds only.
6. Same fixed candidate pool for every system.
