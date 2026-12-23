# TRIPOD-LLM checklist

Reporting checklist for the ClinBlueprint manuscript, against TRIPOD-LLM (Gallifant et al., *Nat Med* 2025;31:60–69, doi:10.1038/s41591-024-03425-5; 19 main items, 50 subitems). Applicable research designs: **M** (LLM methods), **D** (de novo development: fine-tuning), **E** (evaluation), **H** (evaluation in healthcare settings). The LLM task is closest to "classification" and "long-form question answering": a ranked differential diagnosis with a structured reasoning graph.

Status, as of 23 December 2026:
- **Ready**: the information exists in this repository and only needs to be transcribed.
- **Partial**: some information is missing (stated in the item).
- **Author**: only the authors can supply it.

The manuscript does not exist yet. "Where" points to the source.

| Item | Requirement (short) | Status | Where / what is missing |
|---|---|---|---|
| 1 Title | Develops and evaluates an LLM; task, population, outcome | Author | Draft: "Editable clinical reasoning graphs from a fine-tuned language model: development and evaluation on published case reports and emergency department records" |
| 2 Abstract | TRIPOD-LLM for Abstracts | Author | After the results freeze |
| 3a Background | Use case and rationale, existing approaches | Ready | `docs/IDEA.md`, `docs/NMI_GAP_ANALYSIS.md` §2 (the clinical procedure step by step), `docs/LITERATURE_SEARCH_LOG.md` |
| 3b Target population, intended use | Users and place in the care pathway | Partial | Intended use is decision support for clinicians reviewing a differential, not autonomous diagnosis (README, model card). Write the care-pathway placement: post-presentation review in the emergency department and wards; triage-time reasoning is not tested (§2, F11) |
| 4 Objectives | Development, fine-tuning, validation stages | Ready | Claims A–C in `docs/NMI_GAP_ANALYSIS.md` §5; pre-registered Claim A replication `docs/PREREG_CLAIM_A.md` |
| 5a Data sources | Training, tuning and evaluation data separately, with rationale | Ready | `docs/DATASETS.md`; training: 3,144 openly licensed case reports (MedCaseReasoning 984, PMC-CR 2,160); evaluation: MedCaseReasoning test (897), PMC-CR temporal test (699 human cases), ER-Reason SCT (credentialed, local), SCT-Bench public (46 diagnostic items), DiReCT fold 0 (credentialed, local) |
| 5b Data description | Distribution, source, language, countries | Partial | Specialty, sex and age bands are reported per test set (`public_eval.report.json`). Add the country of origin of case reports (from author affiliations) and a specialty table for the training set |
| 5c Dates | Oldest and newest text in training and evaluation | Ready | PMC-CR training pool 2015-01 to 2025-06; PMC-CR temporal test 2025-07 to 2026-10 (after the backbone's release, 2025-04-29, with a 2-month gap); MedCaseReasoning 2005 to 2025-04 (`configs/data/pmc_harvest.yaml`). ER-Reason and DiReCT: MIMIC-IV dates are shifted; report as such |
| 5d Pre-processing, quality checks | Including across groups | Ready | Licence filter (1,229 removed), answer-leak filters (64 string, 68 LLM-judged), diagnostic-moment cut, near-duplicate check (`docs/TRAINING.md`, `docs/DATA_AUDIT.md`). **Veterinary case reports**: Europe PMC's "Case Reports" type includes them; 61 of the 3,144 training cases (1.9%) were animal patients, and they are removed from all evaluation (`configs/data/non_human_cases.json`, §11 of the gap analysis) |
| 5e Missing and imbalanced data | Handling, omissions | Partial | Omissions are counted at each build step (`pmc_cr.build_report.json`). State that no imputation is done and that cases without a single final diagnosis are excluded |
| 6a LLM name, version, training date | | Ready | Student: Qwen3-4B, revision `1cfa9a7208912126459214e8b04321603b3df60c`. Teacher: Qwen3.8-27B-FP8, revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`. Second family: MedGemma 2 E4B. Held-out model for Claim A: Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`. The adapter was trained on 28 Nov 2026 |
| 6b Development process | Architecture, fine-tuning, alignment | Ready | LoRA r 32, α 64, all linear projections; lr 1e-4 cosine, 2 epochs, effective batch 16 (`docs/TRAINING.md`). Teacher-written silver graphs; no RL or preference alignment in v0.1 |
| 6c Text generation | Prompts, inference settings | Ready | Prompts in `src/clinblueprint/models/prompts.py`. Greedy decoding (temperature 0, top-p 1), guided JSON for graphs, max 4,096 tokens (graphs) and 2,048 (free text), thinking disabled (`configs/eval/*.yaml`) |
| 6d Raw and post-processed output | | Ready | Raw output: JSON graph. Post-processing: hard checks (grounding, duplicate merging, must-not-miss calibration), then a deterministic readout (`docs/ARCHITECTURE.md`) |
| 6e Classification, probabilities, thresholds | | Ready | Readout: softmax over evidence sums. Temperature plus an "unlisted diagnosis" mass, cross-fitted, give ECE 0.01–0.03 (F4, §11). SCT Likert thresholds are fitted on a patient-grouped development split (`docs/PREREG_CLAIM_A.md`) |
| 7a Output-quality metrics | Accuracy, errors against gold | Ready | Exact top-1 and top-3 (teacher judge validated against clinicians in F17, pending), Bond graded scale, clinical-alignment indicators, ClinEdit-Faith mediation and sycophancy |
| 7b Relevance to deployment; correlation with human evaluation | | Partial | Pending clinician κ for the judges (F17 packets in the sign-off app) |
| 7c Outcome definition and computation | | Ready | `src/clinblueprint/eval/` code; all models are local (no closed-source API), so no inference date is needed |
| 7d Subjective assessment: assessors, agreement | | Partial | Clinical supervisor appointed (20 Dec 2026). A second rater is needed for κ (sign-off packets F16, F17, Task 2) |
| 7e Comparison to other LLMs, humans, benchmarks | | Partial | Untuned backbone (graph, chain of thought, ranked differential), MedGemma 2, Qwen3-8B. Missing: the matched chain-of-thought SFT baseline and a clinician comparison (crossover study protocol in `clinician/study/`) |
| 8a–c Annotation | Guidelines, annotators, agreement, background | Partial | Silver graphs are teacher-written (8c: model characteristics in 6a). Clinician audit of 100 silver graphs (Task 2) not yet done |
| 9a–b Prompting | Prompt design process; data used | Ready | Prompt versions v2 to v4 and the audits that motivated them (`docs/CLINICAL_ALIGNMENT_AUDIT.md`); prompts were developed on training and development cases only, never on test sets |
| 10 Summarisation | | N/A | Not a summarisation task |
| 11 Instruction tuning / alignment | | N/A | Supervised fine-tuning on graphs only; no alignment stage in v0.1 |
| 12 Compute | | Ready | One RTX PRO 5000 (48 GB). SFT 1 h 42 min (516 steps). Teacher 0.42 graphs/s. Evaluation runs are logged in `outputs/logs/`; totals to be summed for the paper |
| 13 Ethics approval | IRB, consent or waiver | Author | Public case reports need no approval. Credentialed data are used under PhysioNet DUAs (each user credentialed). The clinician study needs an IRB or exempt determination (`docs/COMPLIANCE.md`) |
| 14a Funding | | Author | |
| 14b Conflicts of interest | | Author | |
| 14c Protocol | | Ready | `docs/PREREG_CLAIM_A.md` (frozen by tag `prereg-claim-a-v1`); the earlier SCT protocol is superseded (SCT-Bench held-out data unavailable) |
| 14d Registration | | Partial | Frozen in git (tag and commit). Consider an external registration (OSF) before the clinician study |
| 14e Data availability | | Ready | Public: PMC-CR record files (rebuildable), MedCaseReasoning (released). Credentialed: ER-Reason, DiReCT and MIMIC via PhysioNet only |
| 14f Code availability | | Ready | GitHub repository; released adapter on Hugging Face (v0.1) |
| 15 Public involvement | | Author | State none, or describe |
| 16a Data flow | | Ready | Build reports (`pmc_cr.build_report.json`: articles to records with reasons). Add a flow diagram |
| 16b Characteristics by split | | Partial | Specialty, sex and age by test set exist; tabulate them for training versus test |
| 16c Distribution shift, development versus evaluation | | Partial | Temporal split by publication date; add a specialty and ICD chapter comparison (ICD chapter is unreliable, audit A2) |
| 16d Participants and events per analysis | | Ready | Every result carries n; credentialed counts below 10 are suppressed |
| 17 Performance | Pre-specified metrics | Partial | Public and SCT results are reported; the pre-registered Qwen3-8B replication is running |
| 18 LLM updating | | Ready | v0.1 → v0.2 link step, F18 v2, each with before and after results (§9 of the gap analysis) |
| 19a Interpretation, fairness | | Partial | F15 demographic swaps are running; results are stratified by sex and age band |
| 19b Limitations | | Ready | Gap analysis §1, §4 (evaluation validity), the veterinary cases in training, the case-report population (published, unusual cases) |
| 19c Data challenges | Representation, missingness, bias | Partial | Case reports over-represent rare and unusual diagnoses; English only; countries not yet tabulated |
| 19d Intended use, autonomy | | Ready | Clinician-in-the-loop: the clinician edits the graph and the readout recomputes; no autonomous use |
| 19e Poor-quality input | | Partial | The hard checks flag ungrounded findings; behaviour on truncated or noisy notes is not tested beyond F11 staged input |
| 19f User interaction and expertise | | Ready | Edits by qualified clinicians; the validator flags invalid edits (Axis 2) |
| 19g Next steps | | Ready | §6 of the gap analysis (Phases 2 and 3) |
