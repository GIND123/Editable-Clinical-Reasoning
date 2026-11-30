# Data audit and available-data validation

The 27 November 2026 audit used GitHub base commit `fe4e6ab` and the changes accompanying this report. The available-data profile prepares cases, builds a patient-held-out DiReCT benchmark, runs the hard-readout oracle, and trains and reloads graph and free-text baselines. These runs verify the engineering path for the planned Nature Machine Intelligence study.

## Inventory and source schemas

| Source | Local verification and structure |
|---|---|
| DiReCT 1.0.0 | 511 case JSONs verified against the archive manifest. Layout is `Finished/<category>[/<subtype>]/<note>.json`. Six note sections and the typed tree map to observations, rationales, and diagnoses. Matching note-ID patterns supply subject IDs. |
| Diagnostic KG | 24 category JSONs. The `diagnostic` field stores the hierarchy, and `knowledge` stores supporting criteria. The retained DiReCT cases span 25 source categories, so reconcile the category and leaf vocabulary before definitive scoring. |
| MIMIC-IV 3.1 | Gzip checks passed for admissions and ICD diagnoses. The admissions table has 546,028 rows. Join clinical tables on `hadm_id` and group by `subject_id`. Keep `icd_version` alongside `icd_code` to distinguish ICD-9 and ICD-10. |
| MIMIC-IV-Note 2.2 | The discharge file passed gzip and release SHA-256 checks. Its 331,793 rows include `note_id`, `subject_id`, `hadm_id`, and `text`. The loader keeps presentation sections in the input and stores the discharge diagnosis and hospital course in label and teacher context fields. Silver training is disabled in this profile. |
| MIMIC-IV-Ext-CDM 1.1 | Archive checks passed. All 2,400 cases loaded and all 2,400 labeled admissions joined to MIMIC-IV. History, exams, labs, microbiology, and radiology join by admission. `pathology_ids.json` supplies four labels. The lab mapping includes missing item IDs, which the loader now skips. |
| MedCaseReasoning | 13,092 train and 897 test records loaded. The provider's 500-row validation split is cached. `pmcid` is the grouping key, `case_prompt` is the input, and `diagnostic_reasoning` and `final_diagnosis` are reference fields. No duplicate PMCIDs within the loaded splits and no train/test PMCID overlap. Silver graphs are pending. |
| MedDistractQA | 2,546 rows load offline. Use these as edit seeds after checking source-question overlap with the QA suites. |
| MedQA, MedMCQA, PubMedQA, MedXpertQA | Configured evaluation splits loaded 1,273, 4,183, 1,000, and 2,450 items. Every normalized answer key was present in its option set. No model QA scores were computed. |
| SCT-Bench public | Original CSV holds 174 unique items. It exposes fractional expert scores. The current `SCTItem.panel` contract holds integer expert counts. Preserve the original scores until the evaluator explicitly supports weighted scores. The private set uses the organizer's evaluation process. |
| ER-Reason 1.1.0 | Local directory remains empty after HTTP 403. The release documents `er_reason.csv`, `sct_test.csv`, `sct_reasoning.csv`, and `icd10_codes.csv`. The current loader expects older names and assumptions. Verify headers, unique keys, and timestep order after contributor approval. |
| AHRQ CCSR and MedNLI | CCSR download timed out. It supplies ICD-10-CM groupings for ER-Reason. Optional MedNLI is absent. |

## Processed schemas and overlap

- `CaseRecord` separates source and provenance, patient or article grouping keys, input note and section offsets, diagnoses, rationale, and metadata. Downstream consumers should explicitly select input fields to keep labels and teacher context out of model inputs.
- DiReCT JSONL records contain `record`, `graph`, and `check`. Graph IDs matched record IDs, and all populated spans matched their note slices. Mean case-level grounding was **97.71%** at the current matcher threshold. Checks counted 86 ungrounded observations and fewer than 10 each of missing-premise and invalid-KG-node violations. A populated fuzzy span still requires semantic review.
- Five folds retain **507 cases from 468 subjects**. Fold sizes are 102, 101, 102, 101, and 101. No known subjects crossed folds and no case IDs were duplicated. Fold 0 is the benchmark split. Training excludes folds 0 and 1. The local HPI linkage pass found no unique matches for the filename-unlinked DiReCT cases, which the available profile excludes.
- Of the configured note IDs, 481 matched exactly in MIMIC-IV-Note 2.2 with zero subject disagreements. The full preparation path requires complete DiReCT subject IDs before producing Note silver candidates. An audit-only sample of 1,000 parsed Note records had zero known DiReCT overlap and zero empty primary labels after the parser fix. The primary diagnosis string appeared in 289 model inputs. Inspect timing and context to distinguish legitimate prior diagnoses from answer leakage.
- The MIMIC-IV admissions join found **10 CDM patients also present among known DiReCT subjects**. An admission-only overlap check found zero among the exact matched note IDs. CDM was prepared for schema validation and excluded from scoring. Use the subject-level join before evaluating same-site transfer.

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

1. Freeze the cohort manifests, dataset hashes, runtime, prompts, and patient-level folds. Resolve or document DiReCT exclusions, enforce CDM subject-level separation, and test near-duplicates across all sources.
2. Run matched graph and CoT experiments across folds. Before increasing budgets, audit token truncation, graph parse and alignment coverage, memory, and throughput. Add a label-blind candidate pool control and use patient-clustered paired uncertainty estimates.
3. Generate MedCaseReasoning silver graphs with a pinned local teacher and keep the test cases out of training. Integrate Note silver after resolving overlap and reviewing label leakage. Integrate ER-Reason after access and v1.1.0 schema verification.
4. Obtain independently adjudicated correction and new-finding labels. Report coverage and rater agreement. Complete the graph-swap and bypass controls and secure clinician approval for the draft safety lists and bystander items before formal evaluation. External-site and clinician-study claims require their own evidence.
