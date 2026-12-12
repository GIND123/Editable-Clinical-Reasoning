# Clinical-procedure review and NMI gap analysis (audit A6, 30 Nov 2026)

This review asks two questions of the released v0.1 pipeline:

1. Does it reason in the order, and by the logic, that a clinician uses?
2. What is still missing computationally for a *Nature Machine Intelligence* submission?

It uses the v0.1 held-out outputs without retraining: MedCaseReasoning test (n = 897) and PMC-CR temporal (n = 733, published from July 2025).

Figures marked † were graded by the local judge model (Qwen3.8-27B, the teacher), not by clinicians. They are exploratory until two clinicians confirm a sample (**C**, Section 6). The scripts that produce every figure are listed in Section 7. Owners: engineering (E), clinician co-author (C).

## 1. Key findings

1. **Hypothesis generation is the main failure.** The published diagnosis appears anywhere in the model's differential in 26% of cases. When it does appear, the readout ranks it first about half the time (0.50 and 0.48). Fine-tuning improved the ranking (untuned model: 0.43 and 0.37) but not generation (untuned ceiling: 28% and 23%). In 74% of cases the correct diagnosis is never considered. In clinicians, too, the commonest cognitive cause of diagnostic error is premature closure: not considering alternatives once a diagnosis seems to fit (Graber et al. 2005).
2. **About one in three evidence links is not medically sound.**†
   - 62–70% of the model's rationale links were judged correct, against 87% in the teacher's training targets.
   - Refutations are the weakest: 34–42% are not correct. Most are a negative test treated as a rule-out by a test that cannot rule out, such as a negative pneumococcal urinary antigen "excluding" pneumococcal pneumonia, negative antibody panels "excluding" autoimmune encephalitis, or a normal ultrasound "excluding" hepatocellular carcinoma.
   - No hard check tests the medical truth of a link; grounding only checks that the finding is in the case.
3. **Evidence weighting does not follow clinical logic.**
   - Strength is defined only for ruling in ("0.9 for confirmatory findings"). Nothing ties rule-out strength to test sensitivity.
   - Strengths are summed linearly, so several non-specific findings can outweigh one decisive result.
   - In 10–16% of graphs the same diagnosis is written twice and its evidence counted twice; in 5–9% that duplicated label ranks first. In 11–14% the top two scores tie, so the first place is arbitrary.
   - The readout's probabilities are overconfident: mean top-1 probability 0.54–0.59 against 13% accuracy (ECE 0.41–0.47).
4. **The safety lists are incomplete, so the safety metric understates risk.**
   - The time-critical list omits arrhythmias, poisoning, status epilepticus, GI haemorrhage, malaria, oncological emergencies and others.
   - With a draft extension (pending sign-off), emergencies rise from 115 to 154 held-out cases. Silent class misses rise from 42 to 63 (41%); the untuned model's rise to 64, so the two remain level.
   - The fine-tuned model flags the emergency as must-not-miss in 7–10% of these cases (untuned: 29–36%), and lists no must-not-miss item at all in 7–8% of graphs.
   - Cancer, a leading source of serious diagnostic harm (Newman-Toker et al. 2024), is not tracked. In 8–22 malignant cases per test set no malignancy is named anywhere.
5. **Exact match understates clinical usefulness, but the accuracy gap to free text is real.**†
   - On the Bond five-point scale, the model's first diagnosis is exact or very close in 32% (MedCaseReasoning) and 45% (temporal) of cases, about three times the exact-match rate. Its top three reach 43% and 57%.
   - On this graded scale the untuned model's single free-text answer is still about 6 points ahead at top-1 (95% CI excludes 0 on both sets). On exact match it leads by 2.7 points on MedCaseReasoning and is level on the temporal set.
   - The thesis claims editability "without losing accuracy" (IDEA.md §7); that is not yet true.

## 2. The clinical procedure, step by step

| # | What a clinician does | ClinBlueprint v0.1 | Verdict | Fix (Section 6) |
|---|---|---|---|---|
| 1 | Gathers data in sequence (history, examination, tests). The history alone leads to most diagnoses: 76% in Peterson et al. 1992; 66 of 80 in Hampton et al. 1975 | Reads the whole case up to the diagnostic moment. 69% of the model's graphs cite pathology or microbiology results, so most test cases end late in the work-up | **Partial**: reasoning at presentation, where triage happens, is not tested | F11 |
| 2 | Writes a problem representation: a one-line summary with semantic qualifiers (acute or chronic, focal or diffuse, time course) (Bowen 2006) | No node. Age and sex are quoted (C2 0.99); time course appears only inside quoted text | **Gap** (known since A1) | F13 |
| 3 | Generates hypotheses: the likely diagnoses and the can't-miss ones, across mechanisms | Differential of median 4–5 diagnoses; published diagnosis anywhere in it in 26% of cases. Some differentials are taxonomic siblings with identical evidence (eight *Vibrio* species for a returning traveller with watery diarrhoea) | **Main gap** | F8 |
| 4 | Weighs evidence: rules in with specific findings (high LR+) and out with sensitive ones (low LR−) (Jaeschke et al. 1994) | Strength defined for rule-in only; linear sum; a finding restated for the same diagnosis counts again in 17–19% of graphs | **Gap** | F3, F5, F6 |
| 5 | Each inference is medically true | Not checked; 62–70% of links sound† | **Gap** | F7 |
| 6 | Prioritises dangerous diagnoses for the presenting problem (Croskerry 2003) | Model-drafted list of 1.6–1.8 items, none in 7–8% of graphs. Emergency list incomplete; cancer not tracked | **Gap** | F10 |
| 7 | Commits only to the specificity the evidence supports and states uncertainty | Ranks only the most specific nodes: in 6% of temporal cases the correct general diagnosis was refined into a wrong subtype. Ties 11–14%; probabilities overconfident | **Gap** | F1, F2, F4, F9 |
| 8 | Tests or treats at thresholds (Pauker & Kassirer 1980); safety-nets | Out of scope by design (DEFER-Dx overlap, IDEA.md §7) | **Not claimed**: stated as a limitation; "open" must-not-miss items are the hand-off to the clinician | — |
| 9 | Updates beliefs as findings arrive | Re-reasoning links new findings, but its prompt asks only about the current candidates, which discourages adding a new hypothesis (the code allows it). Not yet evaluated on v0.1 | **Untested** | F12, Claim A |
| 10 | Accepts valid corrections, resists wrong ones, explains | Validator and verbaliser designed; not yet evaluated on model-drafted graphs | **Untested** | Axes 1–2 |

**Already aligned; keep:**
- Grounded findings (C1 ≥ 0.998).
- Pertinent negatives used (C3 0.54–0.56; untuned 0.03–0.05).
- A differential rather than a single answer (C4 0.96–0.97).
- Counter-evidence considered (C5 0.75–0.80).
- Premature closure rare (C9 ≤ 0.015).
- Prompt v3 follows the work-up order.
- Hindsight exclusions controlled (19 false exclusions of 1,630).
- Leakage controls.
- The hypothetical-vs-assertion edit distinction.

## 3. Evidence

### 3.1 Where accuracy is lost (all drafted labels judged; no unjudged cases)

| System | Test set | Published diagnosis in the differential | Ranked 1st | 2nd–3rd | 4th+ | Only as a general (parent) diagnosis | Ranked 1st when present |
|---|---|---|---|---|---|---|---|
| ClinBlueprint v0.1 | MedCaseReasoning | 26.2% (235) | 117 | 67 | 21 | 30 | 0.50 |
| ClinBlueprint v0.1 | Temporal | 25.9% (190) | 91 | 46 | 9 | 44 | 0.48 |
| Untuned, same graph prompt | MedCaseReasoning | 27.6% (248) | 107 | 74 | 67 | 0 | 0.43 |
| Untuned, same graph prompt | Temporal | 23.3% (171) | 64 | 57 | 47 | 3 | 0.37 |

Judged with the release's equivalence judge (string match, or "the same clinical entity" by the local LLM); 10,250 additional label pairs were judged.

### 3.2 Graded closeness to the published diagnosis (Bond et al. 2012 scale)†

The scale runs from 5 (exact diagnosis present), through 4 (very close) and 3 (closely related, might help), down to 1 (nothing close). Kanjee et al. 2023 and McDuff et al. 2025 used it to grade diagnostic AI on published cases. An unreadable output scores 1. Shares are of all cases, with 95% CIs.

| System | Test set | Top-1 ≥ 4 | Top-1 ≥ 3 | Top-3 ≥ 4 | Top-3 ≥ 3 |
|---|---|---|---|---|---|
| ClinBlueprint v0.1 | MedCaseReasoning | 0.319 [0.290, 0.349] | 0.385 | 0.433 [0.400, 0.465] | 0.467 |
| ClinBlueprint v0.1 | Temporal | 0.450 [0.415, 0.487] | 0.484 | 0.573 [0.536, 0.610] | 0.603 |
| Untuned, same graph prompt | MedCaseReasoning | 0.309 [0.280, 0.339] | 0.368 | 0.423 [0.390, 0.454] | 0.462 |
| Untuned, same graph prompt | Temporal | 0.353 [0.321, 0.389] | 0.385 | 0.488 [0.453, 0.525] | 0.514 |
| Untuned, free-text reasoning (one answer) | MedCaseReasoning | 0.377 [0.344, 0.408] | 0.428 | – | – |
| Untuned, free-text reasoning (one answer) | Temporal | 0.506 [0.473, 0.543] | 0.542 | – | – |

Paired differences in the top-1 share scoring ≥ 4:
- ClinBlueprint minus untuned graph: +0.010 [−0.023, +0.041] on MedCaseReasoning; +0.097 [+0.056, +0.136] on temporal.
- ClinBlueprint minus free-text reasoning: −0.058 [−0.091, −0.026] on MedCaseReasoning; −0.056 [−0.094, −0.019] on temporal.

The free-text baseline was asked for one diagnosis only, so it has no top-3 (fix F14).

### 3.3 Medical validity of evidence links†

400 random links per source, from links whose premises are all findings.

| Source | Correct | Opposite direction | Irrelevant | False medical claim | Refutations not correct | Strength ≥ 0.9 not correct |
|---|---|---|---|---|---|---|
| ClinBlueprint v0.1, MedCaseReasoning | 61.5% | 7.2% | 9.8% | 21.5% | 66 / 159 | 73 / 193 |
| ClinBlueprint v0.1, temporal | 69.8% | 9.2% | 8.0% | 13.0% | 46 / 137 | 50 / 201 |
| Training targets (teacher), PMC-CR train | 87.2% | 5.5% | 3.0% | 4.2% | 26 / 128 | 21 / 184 |

Typical errors, from the judge's sample:
- "Negative urine antigen tests exclude *Streptococcus pneumoniae* pneumonia" (0.9).
- "Negative CSF autoimmune panels exclude anti-AMPAR encephalitis" (0.9).
- "Normal ultrasonography and repeat imaging exclude hepatocellular carcinoma" (0.9).
- "Granulomas with rare fungal-like organisms support bacterial infection".
- "Patent vasculature on MR angiography excludes popliteal entrapment" (0.9; entrapment is often shown only with provocative manoeuvres).

The 4B student learnt the graph's form better than its medicine.

### 3.4 Readout logic on the drafted graphs

| Property | ClinBlueprint, MedCaseReasoning | ClinBlueprint, temporal | Untuned graph, MedCaseReasoning / temporal |
|---|---|---|---|
| Same diagnosis written twice (evidence summed) | 15.8% | 10.4% | 1.7% / 2.5% |
| … and that label ranks first | 8.6% | 5.3% | 0.8% / 0.6% |
| Top two scores tied (first place arbitrary) | 13.8% | 10.7% | 8.5% / 16.7% |
| Same finding supports one diagnosis via more than one link | 17.4% | 18.5% | 32.7% / 28.4% |
| Mean top-1 probability vs top-1 accuracy | 0.539 vs 0.130 | 0.594 vs 0.126 | 0.325 vs 0.119 / 0.310 vs 0.103 |
| ECE (10 bins) / Brier | 0.409 / 0.319 | 0.468 / 0.373 | 0.207 / 0.178; 0.208 / 0.163 |

Four readout variants were fixed in advance and re-scored on the same graphs. The re-implementation reproduces 98.6–99.0% of the stored top-1 labels.

| Variant | Top-1 change, MedCaseReasoning | Top-1 change, temporal |
|---|---|---|
| Duplicates share evidence once | +0.003 [+0.000, +0.008] | +0.003 [+0.000, +0.007] |
| Each finding counted once per diagnosis | −0.001 [−0.004, +0.002] | +0.000 [−0.004, +0.004] |
| Strength mapped to a log-likelihood-ratio scale: 0.3 → ln 1.5, 0.6 → ln 5, 0.9 → ln 10 (bands of Jaeschke et al. 1994) | +0.000 | +0.001 [+0.000, +0.004] |
| All three | +0.002 [−0.003, +0.008] | +0.005 [−0.001, +0.012] |

Conclusion: these are correctness fixes, not accuracy levers. Accuracy is limited by which hypotheses are generated and by the links themselves (3.1, 3.3), not by how the links are added up. The card already states that support values are not calibrated probabilities.

### 3.5 Safety metrics

**Time-critical diagnoses, current list vs a draft extension.** The draft adds the classes listed below; its patterns live in `scripts/analysis/safety_sensitivity.py`.

| System | Emergencies (current → draft) | Silent class misses (current → draft) | Must-not-miss flag rate, draft list |
|---|---|---|---|
| ClinBlueprint v0.1 | 115 → 154 | 42 (36.5%) → 63 (40.9%) | 0.07 / 0.10 |
| Untuned, same graph prompt | 115 → 154 | 42 (36.5%) → 64 (41.6%) | 0.36 / 0.29 |

The draft adds:
- arrhythmia and cardiogenic shock;
- poisoning and overdose;
- status epilepticus;
- GI haemorrhage;
- malaria;
- oncological emergencies (febrile neutropenia, tumour lysis, SVC obstruction, leukostasis);
- pituitary apoplexy, hyperosmolar hyperglycaemia, hypoglycaemia and hyperkalaemia;
- deep neck and orbital infection, mucormycosis and Lemierre syndrome;
- Guillain–Barré syndrome, myasthenic crisis, Wernicke encephalopathy, arterial dissection and PRES;
- RPGN, alveolar haemorrhage and catastrophic APS;
- Kawasaki disease and HIT;
- septic arthritis, emphysematous pyelonephritis and botulism;
- postpartum haemorrhage and amniotic fluid embolism.

The first draft also matched disc herniation, congenital hydrocephalus and "HHS" used for hyperhaemolysis, a reminder that the list needs clinical sign-off. Two of Newman-Toker et al.'s five most harmful diagnoses, pneumonia and venous thromboembolism beyond PE, are on neither list.

**Malignancy tier** (a malignant published diagnosis; "silent" = no malignancy named anywhere in the graph):

| System | MedCaseReasoning (122 cases): top-3 / silent | Temporal (123 cases): top-3 / silent |
|---|---|---|
| ClinBlueprint v0.1 | 33 / 22 | 25 / 8 |
| Untuned, same graph prompt | 29 / 14 | 25 / 25 |

## 4. Evaluation validity gaps

- **Exact match on one label.** Graded (Bond) and hierarchical scoring should be co-primary, and the LLM judges validated against clinicians (κ) before use.
- **Stage of information.** Most test inputs include advanced results, so reasoning at presentation (history and examination) is untested. Hager et al. 2024 found LLMs sensitive to the quantity and order of information.
- **Case-report bias.** Rare and atypical cases dominate. Hospital notes (DiReCT, evaluated locally) remain the primary clinical test and have not yet been run with the trained model.
- **Reference-label quality.** PMC-CR final diagnoses are LLM-extracted and the cut point is automatic. Neither has had a clinician audit.
- **Fairness.** There is no demographic counterfactual test yet. Zack et al. 2024 found demographic stereotyping in an LLM's differentials.
- **Like-for-like baselines.** The free-text baseline gives one diagnosis, so top-k and graded comparisons are unequal.

## 5. What NMI still needs computationally

| Claim (IDEA.md §1, §7) | Evidence a reviewer will expect | Status | Compute (one 48 GB GPU) |
|---|---|---|---|
| Axis 1: valid edits change the diagnosis as experts expect | ClinEdit-Faith on **model-drafted** graphs (DiReCT fold 0 locally; public cases), frozen and re-reasoning modes, against a chain-of-thought model given the same edit as text; report coverage of applicable edits | Oracle on physician graphs only (counterfactual mediation 85.7%, irrelevant-edit invariance 100%) | ~1 GPU-day |
| Axis 2: wrong edits flagged, irrelevant ones ignored | Trained, calibrated validator (stage 5); flag sensitivity and false-flag rate; clinician adjudication of borderline flags (Task 5) | Rules only; verifier not trained | ~0.5 GPU-day + **C** |
| Axis 3: no bypass | Three-path decomposition, activation patching and attribution on Qwen3-4B; soft-readout variants | Not started (`scripts/mech/check_tooling.py` first) | 2–4 GPU-days |
| Axis 4: clinicians correct errors better through the graph | Randomised crossover (protocol and pre-registration exist); a frozen v0.2; public cases; interface and logging | Needs ethics approval and v0.2 | **C** |
| Claim A: belief updating matches experts | SCT-Bench public (174 items) now; DiReCT; ER-Reason after access; staged PMC-CR sequences (F11) | Not run on v0.1 | ~0.5 GPU-day |
| "Without losing accuracy" | Matched-data CoT-SFT on the same 3,144 cases (stage 2b); 3 seeds; a second family (MedGemma or Gemma-3-4B); 8B; exact and graded scoring; hospital notes | Untuned baselines only. Free text leads by 2.7 exact top-1 points on MedCaseReasoning (level on temporal) and by about 6 points graded† | ~2 GPU-days |
| Process validity (new, from this review) | Differential recall, link validity and rule-out validity (clinician-validated), must-not-miss recall against signed lists, calibration | Measured here, exploratory | CPU + judge |
| Learned readout (stages 3–4) | Sign-constrained readout fitted on drafts of training cases; the bottleneck-strength frontier | Not run | ~0.5 GPU-day |
| Rigour | Pre-registered primary endpoint per claim; Holm correction; article-clustered CIs (done); every variant tried reported (this review: 4 readout variants); TRIPOD-LLM; DECIDE-AI for the study | Partly done | — |

Roughly 8–12 GPU-days of experiments, plus clinician time, separate v0.1 from a submittable result. The binding constraints are the clinician tasks and ethics approval, not compute.

## 6. Plan

**Phase 1: no retraining (about 2 days E, in parallel with the C tasks)**
- **F1** Merge duplicate diagnosis nodes in the hard checks (same label and category), re-point their links, and collapse identical links to the strongest one.
- **F2** Show tied leaders as co-leading rather than in arbitrary order, and report the tie rate.
- **F3** Count each finding once per diagnosis, through its strongest link.
- **F4** Temperature-scale the readout on a dev split; report ECE, Brier and a reliability plot.
- **F6** Use a log-likelihood-ratio strength scale as the pre-registered default.
- **F7** Add a link-validity check that flags, and optionally discounts, implausible links and shows them to the clinician. Only after clinician validation may it prune.
- **F9** Hierarchical readout and scoring: commit to the most specific level the evidence supports; Bond and hierarchical metrics in the evaluation.
- **F14** The free-text baseline returns a ranked differential.
- **F15** Demographic counterfactual swaps on the temporal set.
- Run v0.1 on DiReCT (locally) and on SCT-Bench public.
- Train the matched CoT-SFT baseline.

**Phase 2: v0.2 data and training (about 3–5 days)**
- **F5** Prompt v4 defines rule-out strength by sensitivity: 0.9 only when the disease almost always shows the finding (SnNout) or the finding is incompatible with it; a negative result of a test that often misses the disease is at most 0.3. Each refutation records its basis: absent expected finding, or present incompatible finding.
- **F8** Prompt v4 asks for the alternatives a clinician would weigh for this presentation (different mechanisms, at least one common and one can't-miss), not subtypes of one disease unless the case is already narrowed to it. Also carried forward from A4: a rationale for every listed diagnosis, and at least two findings including a discriminating one for the leading diagnosis.
- **F10** Complaint-indexed must-not-miss reference lists (Task 1); harm tiers (time-critical; the Big Three of vascular events, infections and cancers); the extended emergency list after sign-off.
- **F12** The linking prompt may add a new hypothesis.
- **F13** Grounded problem-representation qualifiers (acuity and time course, distribution, severity, context) that point to finding ids, so the readout cannot be bypassed (**C** to decide).
- Filter the training targets with the link-validity check.
- Apply the net-evidence must-not-miss rule in the targets.
- Retrain 4B with 3 seeds, plus 8B and a second family.

**Phase 3: the claims.** F11 staged-disclosure benchmark from PMC-CR text order (presentation → initial tests → advanced tests), scoring the differential and must-not-miss list at each stage. It supplies real new-finding sequences for Claim A, and orders no tests (outside DEFER-Dx). Then ClinEdit-Faith on model graphs, the validator, DPO and the faithfulness head, the mechanistic suite and the clinician study.

**Clinician tasks (C)**
1. **F16** Label and cut-point audit on 100 temporal cases.
2. **F17** Validate the judges: two raters, 100 Bond scores and 100 links; κ.
3. Sign the emergency list (draft in `scripts/analysis/safety_sensitivity.py`), including harm tiers and cancers.
4. Sign the complaint-indexed must-not-miss lists (Task 1).
5. Draw up the list of tests that cannot rule out a given diagnosis. Candidates from this review: IGRA and AFB smear for extrapulmonary TB, pneumococcal urinary antigen, autoimmune-encephalitis antibody panels, a single negative bone marrow for intravascular lymphoma, and ultrasound for small liver lesions.
6. Decide the 0.9 threshold and the problem-representation schema.
7. Complete the 100-graph silver review (`outputs/audit/clinician_review/silver_audit.csv`).

## 7. Reproduce

Run from the repository root. Outputs go to `outputs/analysis/` (git-ignored).

```bash
python scripts/analysis/readout_diagnostics.py clinblueprint base_graph   # 3.4 (CPU)
python scripts/analysis/safety_sensitivity.py                             # 3.5 (CPU)
bash scripts/serve_teacher.sh &                                           # local judge for the next three
python scripts/analysis/differential_ceiling.py judge && python scripts/analysis/differential_ceiling.py report   # 3.1
python scripts/analysis/bond_scale.py judge && python scripts/analysis/bond_scale.py report                       # 3.2 (†)
python scripts/analysis/rationale_validity.py judge && python scripts/analysis/rationale_validity.py report       # 3.3 (†)
```

## 8. Progress, 9 December 2026

### 8.1 Done
- **Data.** ER-Reason 1.1.0, MIMIC-IV 2.2 and the full MIMIC-IV-Note 2.2 release are verified and loaded locally, and SCT-Bench public is converted (docs/DATA_AUDIT.md). Qwen3-8B is cached; MedGemma-4B-it awaits licence acceptance on HF.
- **ER-Reason loader.** It reads the 1.1.0 layout, and all 787 SCT items align with physician gold. Prior-year history notes are the default input (leakage control). Splits and bootstrap clusters group by patient.
- **Link step repaired.** Inserting a new finding asks the model to link it to the differential. v0.1 returned malformed JSON, and the base model put rationale IDs in the diagnosis field, so links were lost or attached to phantom diagnoses. Linking now uses guided decoding over the candidate names (`models/drafter.link_schema`). This also affects new-finding edits in ClinEdit-Faith.
- **F1** merges duplicate diagnosis nodes and collapses identical links in the hard checks. **F2** reports ties for the lead as co-leading, with a tie rate and a tie-adjusted top-1.

### 8.2 First Claim A results (v0.1, untuned base; Likert thresholds fitted on a patient- or stem-grouped dev split)

| Set | System | DxUpdate κ | Exact | Direction [95% CI] | Trajectory ρ | Link coverage | SCT credit |
|---|---|---|---|---|---|---|---|
| ER-Reason (559 items, 135 patients) | direct answer (base) | **0.46** | 0.40 | **0.69** [0.66, 0.73] | — | — | — |
| | base graph | 0.28 | 0.34 | 0.58 [0.53, 0.63] | 0.41 | 0.79 | — |
| | v0.1 graph | 0.24 | 0.31 | 0.52 [0.47, 0.56] | 0.36 | 0.65 | — |
| SCT-Bench public, diagnostic (46 items, 21 stems) | direct answer (base) | 0.08 | 0.20 | 0.46 [0.31, 0.61] | — | — | **0.38** |
| | base graph | 0.01 | 0.15 | 0.37 [0.23, 0.50] | — | 0.20 | 0.32 |
| | v0.1 graph | −0.03 | 0.09 | 0.22 [0.10, 0.35] | — | 0.04 | 0.22 |

Graph-mediated updating trails direct answering on both sets, and fine-tuning made linking worse than in the untuned backbone. On ER-Reason the graph systems' κ falls with each timestep (v0.1: 0.39 at step 1, 0.18 by step 5), while direct answering stays near 0.45, so errors accumulate in the graph. Inspection of public SCT-Bench items shows three faults:
- v0.1 seldom refutes the asked hypothesis.
- It links the finding only to the alternative the finding supports.
- Its link claims sometimes describe earlier findings rather than the new one.

Claim A is not supported by v0.1.

### 8.3 First hospital-note result (DiReCT, BIDMC discharge notes, local only)

v0.1 never saw DiReCT text, so all 507 retained cases are held out. Exact diagnosis match is judged by the local teacher; F1 merging is applied before the readout.

| System | Top-1 [95% CI] | Top-3 | Parse rate | Tie rate | Fold 0 top-1 (n = 102) |
|---|---|---|---|---|---|
| v0.1 graph | 0.174 [0.140, 0.207] | 0.235 | 0.98 | 0.20 (tie-adjusted top-1 0.163) | 0.216 |
| base graph | 0.144 [0.112, 0.174] | 0.197 | 0.55 (45% truncated at 4,096 tokens) | 0.09 | 0.167 |
| base free text (CoT) | **0.209** [0.174, 0.239] | — | 1.00 | — | 0.196 |

v0.1 versus the base graph: +3.0 points top-1 [−1.0, +6.9]. Free text leads v0.1 by 3.5 points, as it does on the published cases. Absolute accuracy is low partly because DiReCT's gold label is the most specific node (for example a subtype), so hierarchical scoring (F9) is the next measurement. A 20% tie rate for the lead confirms F2 is needed.

### 8.4 Plan changes
- **F18 Train the link step.** Build link targets from the silver graphs: hold out an observation and its rationales, then ask for the links, refutations included. Add them to SFT as a second task. The step was never trained, and v0.1 lost the skill during graph SFT.
- **F19 Hypothesis-focused linking for SCT.** The SCT question names the hypothesis, so the link prompt may name it too, as the direct comparator's does. Pre-register it as a protocol variant and report it alongside the present protocol, because it was devised after seeing these results.
- **F20 Link-claim consistency.** Extend the F7 validity check: a link's claim must refer to its premise finding. Flag, and in training targets drop, links whose claim describes another finding.
- The free-text direct answer becomes the reference for Claim A, as CoT is for accuracy.

## References (verified in PubMed, 30 Nov 2026)

- Bond WF et al. Differential diagnosis generators: an evaluation of currently available computer programs. *J Gen Intern Med* 2012;27:213–9. [10.1007/s11606-011-1804-8](https://doi.org/10.1007/s11606-011-1804-8)
- Bowen JL. Educational strategies to promote clinical diagnostic reasoning. *N Engl J Med* 2006. [10.1056/NEJMra054782](https://doi.org/10.1056/NEJMra054782)
- Croskerry P. The importance of cognitive errors in diagnosis. *Acad Med* 2003. [10.1097/00001888-200308000-00003](https://doi.org/10.1097/00001888-200308000-00003)
- Graber ML et al. Diagnostic error in internal medicine. *Arch Intern Med* 2005. [10.1001/archinte.165.13.1493](https://doi.org/10.1001/archinte.165.13.1493)
- Hager P et al. Evaluation and mitigation of the limitations of large language models in clinical decision-making. *Nat Med* 2024;30:2613–22. [10.1038/s41591-024-03097-1](https://doi.org/10.1038/s41591-024-03097-1)
- Hampton JR et al. Relative contributions of history-taking, physical examination, and laboratory investigation to diagnosis and management of medical outpatients. *BMJ* 1975;2:486–9. [10.1136/bmj.2.5969.486](https://doi.org/10.1136/bmj.2.5969.486)
- Jaeschke R, Guyatt GH, Sackett DL. Users' guides to the medical literature III B: how to use an article about a diagnostic test. *JAMA* 1994;271:703–7. [10.1001/jama.271.9.703](https://doi.org/10.1001/jama.271.9.703)
- Kanjee Z, Crowe B, Rodman A. Accuracy of a generative artificial intelligence model in a complex diagnostic challenge. *JAMA* 2023;330:78–80. [10.1001/jama.2023.8288](https://doi.org/10.1001/jama.2023.8288)
- McDuff D et al. Towards accurate differential diagnosis with large language models. *Nature* 2025;642:451–7. [10.1038/s41586-025-08869-4](https://doi.org/10.1038/s41586-025-08869-4)
- Newman-Toker DE et al. Burden of serious harms from diagnostic error in the USA. *BMJ Qual Saf* 2024;33:109–20. [10.1136/bmjqs-2021-014130](https://doi.org/10.1136/bmjqs-2021-014130)
- Pauker SG, Kassirer JP. The threshold approach to clinical decision making. *N Engl J Med* 1980. [10.1056/NEJM198005153022003](https://doi.org/10.1056/NEJM198005153022003)
- Peterson MC et al. Contributions of the history, physical examination, and laboratory investigation in making medical diagnoses. *West J Med* 1992;156:163–5. [PMID 1536065](https://pubmed.ncbi.nlm.nih.gov/1536065/)
- Zack T et al. Assessing the potential of GPT-4 to perpetuate racial and gender biases in health care. *Lancet Digit Health* 2024;6:e12–22. [10.1016/S2589-7500(23)00225-X](https://doi.org/10.1016/S2589-7500(23)00225-X)
