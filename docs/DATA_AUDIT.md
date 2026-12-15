# Data audit and available-data validation

The 27 November 2026 audit used GitHub base commit `fe4e6ab` and the changes accompanying this report. The available-data profile prepares cases, builds a patient-held-out DiReCT benchmark, runs the hard-readout oracle, and trains and reloads graph and free-text baselines. These runs verify the engineering path for the planned Nature Machine Intelligence study.

**Refreshed 9 December 2026** after the uploads of ER-Reason 1.1.0, MIMIC-IV 2.2, MIMIC-IV 3.1 and the complete MIMIC-IV-Note 2.2 release. Every archive was checked against its release SHA-256 list. Archives were extracted into separate directories under `data/raw/physionet/`, and the source zips were left in place. Credentialed data were profiled locally, and only aggregate counts appear here. Credentialed counts below 10 are suppressed.

## Inventory and source schemas

| Source | Local verification and structure |
|---|---|
| DiReCT 1.0.0 | 511 case JSONs verified against the archive manifest. Layout is `Finished/<category>[/<subtype>]/<note>.json`. Six note sections and the typed tree map to observations, rationales, and diagnoses. All 507 retained cases carry a MIMIC note ID, so every retained case has a subject ID. Twelve discharge notes are annotated twice (see overlap). |
| Diagnostic KG | 24 category JSONs. The `diagnostic` field stores the hierarchy, and `knowledge` stores supporting criteria. The retained DiReCT cases span 25 source categories, so reconcile the category and leaf vocabulary before definitive scoring. |
| MIMIC-IV 2.2 (new) | All 34 files verified and extracted to `raw/physionet/mimiciv-2.2/` (hosp and icu modules). 431,231 admissions, 299,282 of them with an ED registration time. 118.2M lab results, 28.4% flagged abnormal. 3.2M microbiology events. 4.76M diagnosis codes, 41.8% ICD-10. MIMIC-IV-Note 2.2 and CDM were built on this release: every discharge-note admission and every CDM admission is present. **Primary version for joins.** |
| MIMIC-IV 3.1 (new) | All 33 checksummed files verified. Not extracted, because the `admissions` and `diagnoses_icd` tables already in `raw/physionet/mimiciv/hosp/` are byte-identical to this release. It adds 2020–2022 stays (546,028 admissions) and mortality after ED discharge, but MIMIC-IV-Note has no notes for those years. 187 admissions in 2.2 are absent from 3.1; none of them are DiReCT or CDM admissions. Not needed by the current plan. |
| MIMIC-IV-Note 2.2 | All five release files verified. Discharge has 331,793 notes (`note_id`, `subject_id`, `hadm_id`, `text`). New on disk: `radiology.csv.gz` (2,321,355 reports, 49.3% linked to an admission), `radiology_detail` and `discharge_detail`. The loader keeps presentation sections in the input and stores the discharge diagnosis and hospital course in label and teacher context fields. Silver training is disabled in the available profile. |
| MIMIC-IV-Ext-CDM 1.1 | Archive checks passed. All 2,400 cases loaded, from 2,383 subjects, and all labeled admissions joined to MIMIC-IV. History, exams, labs, microbiology, and radiology join by admission. `pathology_ids.json` supplies four labels. The lab mapping includes missing item IDs, which the loader now skips. |
| MedCaseReasoning | 13,092 train, 500 validation and 897 test records. `pmcid` is the grouping key, `case_prompt` is the input, and `diagnostic_reasoning` and `final_diagnosis` are reference fields. No PMCID is shared between any two splits. Silver graphs exist for 2,345 training cases. |
| PMC-CR | 2,303 training and 733 temporal-test cases, all CC BY. All test cases were first published on or after 1 July 2025 and all training cases before it. No PMCID overlap with each other or with any MedCaseReasoning split. |
| MedDistractQA | 2,546 rows load offline. Use these as edit seeds after checking source-question overlap with the QA suites. |
| MedQA, MedMCQA, PubMedQA, MedXpertQA | Configured evaluation splits loaded 1,273, 4,183, 1,000, and 2,450 items. Every normalized answer key was present in its option set. No model QA scores were computed. |
| SCT-Bench public | 174 items on 75 stems (Adelaide SCT 102, Open Medical SCT 72; MIT). Scores come on two scales: Adelaide gives aggregate credit (maximum 1), and Open Medical gives counts from a 10–11 member panel. Credit = score / maximum covers both, so `SCTItem.panel` now holds floats. `scripts/data/convert_sct_bench_public.py` classifies 64 items (29 stems) as diagnostic, 50 as investigation and 60 as management, and groups items by stem. The private set uses the organizer's evaluation process. |
| ER-Reason 1.1.0 (new) | All 6 release files verified and extracted to `raw/physionet/er-reason/`. `er_reason.csv`: 3,984 encounters (unique `encounterkey`) from 3,437 patients, 46 columns, 1,554 distinct ED diagnosis labels, acuity and disposition. `Rule_Out`, `Decision_Factors` and `Treatment_Plan` are filled for 72 encounters, 54 of them in the SCT set. `sct_test.csv`: 194 encounters, 2–5 differentials each, one evidence item per differential. `sct_reasoning.csv`: 787 rows, one per (encounter, differential), each with `dxupdate` (−2 to +2), a physician rationale and a `dxtrajectory` rank dictionary (all parse). `icd10_codes.csv`: 4,134 ICD-10-CM codes for 3,964 encounters. Since 9 December the loader reads this layout: all 787 items align with physician gold and carry the patient key (`configs/data/prepare_er_reason.yaml`). |
| AHRQ CCSR | **Missing.** The AHRQ site timed out from this host again on 8 December. Download it in a browser to `data/raw/ccsr/`. ER-Reason category-level scoring and grouping of MIMIC ICD-10 codes need it. |
| MedNLI | Optional, absent. Needed only if the link validator is pre-trained on NLI. |
| Models | Qwen3-4B (pinned revision), the teacher Qwen3.8-27B-FP8, the released v0.1 adapter and Qwen3-8B (revision `b968826d9c46dd6066d109eabc6255188de91218`, 9 Dec) are cached. **MedGemma 2 4B** (`google/medgemma-2-E4B-it`, Gemma 4, HAI-DEF terms; revision `394ee9f08c07a240872abc64a7b63e0bb8cbc13b`, 14 Dec, 16.0 GB) is cached and is the second model family. Its card lists MedCaseReasoning, PMC-OA and MIMIC-IV-Note 2.2 as training data, so MedCaseReasoning test, the PMC-CR temporal test and DiReCT are contaminated for it; ER-Reason and SCT-Bench are its clean tests. MedGemma 1 (`google/medgemma-4b-it`) is still not accepted and is no longer needed. |

## Processed schemas and overlap

- `CaseRecord` separates source and provenance, patient or article grouping keys, input note and section offsets, diagnoses, rationale, and metadata. Downstream consumers should explicitly select input fields to keep labels and teacher context out of model inputs.
- DiReCT JSONL records contain `record`, `graph`, and `check`. Graph IDs matched record IDs, and all populated spans matched their note slices. Mean case-level grounding was **97.71%** at the current matcher threshold. Checks counted 86 ungrounded observations and fewer than 10 each of missing-premise and invalid-KG-node violations. A populated fuzzy span still requires semantic review.
- Five folds retain **507 cases from 468 subjects**. Fold sizes are 102, 101, 102, 101, and 101. Fold 0 is the benchmark split, and training excludes folds 0 and 1. Re-checked on 9 December with subject IDs parsed from every note ID: no subject crosses folds and no case ID is duplicated. The archive files without a note ID stay excluded.
- **DiReCT linkage.** All 507 retained cases have a subject ID. 493 records, covering 481 distinct notes, match MIMIC-IV-Note 2.2 with zero subject disagreements. The other 14 carry note IDs absent from the Note release, but their subject IDs come from the ID itself. The gate that blocked Note silver candidates (complete DiReCT subject IDs) is therefore met. Excluding DiReCT and CDM subjects leaves **322,133 discharge notes from 143,074 subjects**. An earlier audit-only sample of 1,000 parsed Note records found the primary diagnosis string in 289 model inputs. Inspect timing and context to distinguish legitimate prior diagnoses from answer leakage before building silver data.
- **Doubly annotated DiReCT notes (new).** 12 discharge notes appear as two records each. Both copies share the category, but 11 of the 12 pairs give different final diagnoses, and the input text differs between copies. Each pair stays within one fold, so nothing leaks across folds. Fewer than 10 pairs sit in fold 0. Decide before definitive scoring whether to merge each pair into one case with two acceptable diagnoses or keep both and report it. A patient with two primary diagnoses in one category is clinically plausible.
- **CDM.** Joined through MIMIC-IV 2.2, 10 CDM subjects are also DiReCT subjects, fewer than 10 of them in fold 0. No admission appears in both. Exclude these subjects from any same-site transfer analysis.
- **Public corpora and the released model.** The v0.1 training manifest lists 3,144 cases: 984 MedCaseReasoning and 2,160 PMC-CR, all CC BY. None of their PMCIDs appears in the MedCaseReasoning validation or test splits or in the PMC-CR temporal test. No credentialed record is in the manifest. The manifest has no `provenance` column; its `dataset` column suffices, but adding provenance would make the audit self-contained.

### ER-Reason 1.1.0 findings (new)

1. **File layout (fixed 9 Dec).** The release renames `icd_10_codes.csv` to `icd10_codes.csv` and `annotated_sct.csv` to `sct_test.csv`. It drops `sct-annotations.csv`, since the 194 keys in `sct_test.csv` serve instead, and merges `gt_clean.csv` and `sct_cleaned_annotations.csv` into `sct_reasoning.csv`. The loader and `scripts/check_access.py` now read both layouts.
2. **Item pairing (fixed 9 Dec).** Gold is matched to each slot by normalised name, then identical evidence text, then closest spelling. With `TYPO_FIXES` and normalisation, all 787 match by name and every trajectory name maps onto the slot differential. Rankings are permutations with 1 = most likely. The `dxupdate` distribution is +1: 231, −2: 173, +2: 156, −1: 149, 0: 78.
3. **Possible answer leakage in the default input (controlled 9 Dec).** The loader labels the history notes "Prior …", but their years cannot confirm they precede the visit. Depending on note type, 41–93% are from the same calendar year as the ED visit. The ED diagnosis string appears in the history notes for 684 encounters (17%), in the one-liner for 358 (9%), and in the ED provider note for 1,716 (43%). A discharge summary from the same admission would give the answer away. The default is now `one_liner_plus_prior_years`, which keeps only history notes from calendar years before the visit. The label string then appears in the input for 13.0% of encounters, against 10.6% for the one-liner alone, 20.6% with all history, and 35.0% for the truncated ED note. The one-liner floor is mostly symptom-level ED diagnoses that repeat the chief complaint. Still confirm against the dataset paper's protocol before reporting final-diagnosis accuracy.
4. **Year fields.** `ArrivalYearKey` is offset by 52–54 years from every other year field. `DepartureYearKeyValue` agrees with the ED note year and is the usable anchor.
5. **Grouping (fixed 9 Dec).** There are more encounters than patients, and fewer than 10 patients contribute two SCT encounters. `SCTItem.group_id` carries the patient key, and the SCT runner now fits thresholds and clusters bootstrap intervals by patient.
6. **Annotation count.** The README cites 2,555 annotations, but the released file has 787 update rows, so the count definitions differ. Report the counts as released.

## Hospital cases linked to time-stamped data (MIMIC-IV 2.2)

Linkage for building staged-disclosure cases (F11) from real chart order, in the sequence presentation → first labs → imaging → microbiology:

| Cohort | Admissions | Via ED | With labs | With radiology reports | With microbiology | ICD-10 coded |
|---|---|---|---|---|---|---|
| DiReCT (retained, matched) | 481 | 374 | 459 | 355 | 142 | 156 |
| CDM | 2,400 | — | 1,948 | 2,179 | — | — |

Most DiReCT admissions predate ICD-10, so CCSR grouping covers only the ICD-10-coded third. Discharge-note presentation sections are written retrospectively; use admission-time sections and time-stamped results only.

## Coverage against the study plan (9 December 2026)

| Plan item | Data | Status |
|---|---|---|
| Claim A: belief updating | SCT-Bench public; ER-Reason SCT; staged PMC-CR (F11); staged hospital cases | SCT-Bench public and ER-Reason SCT prepared and run with v0.1 (9 Dec). PMC-CR and MIMIC-IV 2.2 data are ready for F11. SCT-Bench held-out needs a DUA. |
| Hospital-note accuracy (DiReCT, local) | DiReCT, all 507 (fold 0 reported separately) | Run with v0.1 on 9 Dec (`configs/eval/direct_eval_v0_1.yaml`); results in docs/NMI_GAP_ANALYSIS.md §8.3. |
| Second-site final diagnosis | ER-Reason | Data ready after the leakage check. CCSR is missing for category-level scoring. |
| Public training and temporal test | MedCaseReasoning, PMC-CR | Ready and audited. |
| Local credentialed track (Note silver) | MIMIC-IV-Note 2.2 minus DiReCT and CDM subjects | Unblocked. Leakage review of inputs is still pending. |
| Phase 2 generalisation | Qwen3-8B, MedGemma 2 4B | Both cached. MedGemma 2 evaluated untuned, after F18 training (14 Dec, NMI_GAP_ANALYSIS §9.2 and §9.6) and after F18 v2 training (15 Dec, §9.8), on ER-Reason and SCT-Bench. Its clean tests are ER-Reason and SCT-Bench only. Both trained adapters (public case reports only) stay local: the HAI-DEF terms must be checked before any release. Qwen3-8B not yet trained. |
| Validator pre-training | MedNLI | Optional, absent. |
| Triage and presentation stage | MIMIC-IV-ED 2.2 (optional) | Not downloaded. |
| Clinician-labelled items (F16, F17, lists, thresholds) | Clinician tasks | Pending. This is the binding constraint. |

## Completed runs

| Run | Result |
|---|---|
| Package and tests | The Python wheel built and 38 tests passed. Regression tests cover the archive layout, empty diagnoses, and edits whose targets were pruned. |
| CPU preparation | 507 DiReCT graphs, 13,989 MedCaseReasoning records, and 2,400 CDM records. |
| CPU gold-graph oracle | 102 fold-0 cases and 918 generated edits. Scored 904 edits with 98.5% coverage. Exact top-1 was 91.2%, counterfactual mediation was 85.7%, and irrelevant-edit invariance was 100%. |
| GPU training | Qwen3-4B BF16 LoRA on an RTX PRO 5000 Blackwell 48 GB. Graph SFT and the CoT comparator used the same deterministic sample of eligible cases. Both completed three optimizer steps with finite loss and saved adapters. |
| GPU inference | Both adapters reloaded onto CUDA and ran frozen edits on a bounded held-out sample. Peak allocated memory was 8.54 GiB for graph inference and 25.63 GiB for CoT inference in this smoke profile. Some graph edits could not be aligned. |

The oracle reads physician-authored graphs, uses gold-category-enriched candidate pools, and evaluates program-generated edit labels. Its metrics are engineering diagnostics. The current benchmark covers counterfactual, irrelevant, and invalid edits. Valid corrections and new clinical findings still require independent reference directions and clinician adjudication. The paired GPU runs verify execution and checkpoint compatibility. They do not estimate comparative clinical performance.

The tested environment used Python 3.12.14, PyTorch 2.15.0 with CUDA 13.2, Transformers 5.24.1, PEFT 0.22.0, and Datasets 5.2.0. The smoke configs pin Qwen3-4B to revision `1cfa9a7208912126459214e8b04321603b3df60c`. Logs, raw data, row-level outputs, and adapters stay in git-ignored directories in the approved environment. The aggregate audit suppresses credentialed counts below 10.

## Reproduce locally

Use the project root with the public cache, the required local raw files, and the development and training extras installed.

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
clinblueprint prepare-data --config configs/data/prepare_available.yaml
python scripts/data/audit_available.py --qa --raw-physionet data/raw/physionet
clinblueprint build-benchmark --config configs/eval/clinedit_available.yaml
clinblueprint evaluate --config configs/eval/evaluate_available.yaml
clinblueprint train-sft --config configs/train/sft_available_smoke.yaml
clinblueprint train-cot-sft --config configs/train/cot_available_smoke.yaml
python scripts/data/smoke_gpu_available.py
pytest
```

## Scale-up gates

1. Freeze the cohort manifests, dataset hashes, runtime, prompts, and patient-level folds. DiReCT subject IDs are complete for the retained cases; decide how to score the 12 doubly annotated notes. Enforce CDM subject-level separation, and test near-duplicates across all sources.
2. Run matched graph and CoT experiments across folds. Before increasing budgets, audit token truncation, graph parse and alignment coverage, memory, and throughput. Add a label-blind candidate pool control and use patient-clustered paired uncertainty estimates.
3. Keep the MedCaseReasoning and PMC-CR test cases out of training (verified for v0.1). Integrate Note silver only after the input-leakage review, as a local credentialed track that never enters public weights. Integrate ER-Reason once the loader reads the 1.1.0 layout, the leakage check passes, and the dev split groups by patient.
4. Obtain independently adjudicated correction and new-finding labels. Report coverage and rater agreement. Complete the graph-swap and bypass controls and secure clinician approval for the draft safety lists and bystander items before formal evaluation. External-site and clinician-study claims require their own evidence.
