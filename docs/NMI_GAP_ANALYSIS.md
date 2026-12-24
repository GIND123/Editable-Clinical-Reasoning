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

**Clinician tasks (C)** (all in the sign-off app since 20 December, §10: F16 = packet `f16_labels`; F17 = `f17_bond`, `f17_links`, `f17_equiv`; items 3–6 = decisions S1–S6 and D1; item 7 = `task2_silver`)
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

Section 10 (clinician sign-off app; packets use public case reports only):

```bash
python scripts/signoff/build_packets.py        # review packets (seeded) and current draft lists
python scripts/signoff/serve.py                # http://127.0.0.1:8765
python scripts/signoff/report.py --write       # docs/CLINICAL_SIGNOFF.md
```

Sections 9.4–9.9 (training and evaluation runs: `bash scripts/run_link_phase2.sh [stages]`):

```bash
E=outputs/eval/sct_er_reason_medgemma2; B=outputs/eval/sct_bench_public_medgemma2
python scripts/analysis/sct_paired.py $E/mg2_f18v2_focus.sct_rows.jsonl $E/medgemma2_direct_reasoned.sct_rows.jsonl   # paired, ER-Reason
python scripts/analysis/sct_paired.py $B/mg2_f18v2_focus.sct_rows.jsonl $B/medgemma2_direct_reasoned.sct_rows.jsonl \
    --a-thresholds-from $E/mg2_f18v2_focus.sct_rows.jsonl                     # SCT-Bench, pre-registered (ER-Reason) thresholds
python scripts/analysis/sct_error_decomposition.py $B/mg2_f18v2_focus.sct_rows.jsonl \
    --direct $B/medgemma2_direct_reasoned.sct_rows.jsonl --transfer-rows $E/mg2_f18v2_focus.sct_rows.jsonl   # 9.7 (F22)
python scripts/analysis/direct_hierarchical.py --eval-dirs outputs/eval/direct_v0_1 outputs/eval/direct_medgemma2   # 9.4 (F9; teacher)
P="python scripts/analysis/principal_problem.py --eval-dir outputs/eval/direct_v0_1 --eval-dir outputs/eval/direct_medgemma2"
$P --systems clinblueprint clinblueprint_v0_2_link medgemma2_graph                                 # 9.9 readout rules (F21; teacher)
$P --systems clinblueprint clinblueprint_v0_2_link clinblueprint_f18v2 medgemma2_graph --variants --ceiling   # 9.9 headroom
O=outputs/analysis/principal_problem   # paired rule − base, per system (merge the hier_* caches into $O/hier_paired first)
python scripts/analysis/direct_hierarchical.py --eval-dirs $O/base $O/presentation_first $O/background_discounted \
    --tag-systems --reference clinblueprint__base --out-dir $O/hier_paired   # repeat per system: --reference <system>__base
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

## 9. Progress, 14 December 2026: MedGemma 2 and the trained link step

### 9.1 Second model family: MedGemma 2 4B (E4B)

The project's HF account has access to `google/medgemma-2-E4B-it`:
- Gemma 4 architecture, released 3 December 2026, under the HAI-DEF terms.
- It replaces MedGemma 1, whose licence was never accepted.
- Pinned in `configs/model/medgemma2_e4b.yaml` and served locally by `scripts/serve_medgemma2.sh`.

**Contamination.** Its model card lists MedCaseReasoning, PMC-OA and MIMIC-IV-Note 2.2 among its training data. For this model, MedCaseReasoning test, the PMC-CR temporal test and DiReCT (built on MIMIC-IV-Note discharge notes) are therefore not clean held-out sets, and their results are reported as contaminated references. ER-Reason (UCSF) and SCT-Bench are not listed and are its clean tests.

### 9.2 Claim A with the untuned MedGemma 2 (same items, splits and protocol as §8.2)

| Set | System | DxUpdate κ | Exact | Direction [95% CI] | Trajectory ρ | Link coverage | SCT credit |
|---|---|---|---|---|---|---|---|
| ER-Reason (559 items, 135 patients) | graph | 0.44 | 0.41 | 0.69 [0.65, 0.73] | 0.52 | 0.89 | — |
| | free text, answer only (guided) | 0.25 | 0.34 | 0.59 [0.54, 0.63] | — | — | — |
| | free text, brief reasoning then answer | **0.47** | 0.44 | **0.72** [0.68, 0.76] | — | — | — |
| SCT-Bench public, diagnostic (46 items, 21 stems) | graph | 0.03 | 0.09 | 0.22 [0.11, 0.33] | — | 0.17 | 0.26 |
| | free text, answer only (guided) | 0.29 | 0.33 | 0.57 [0.42, 0.70] | — | — | 0.47 |
| | free text, brief reasoning then answer | **0.39** | 0.35 | **0.63** [0.47, 0.78] | — | — | **0.56** |

Asked to answer with the integer only, MedGemma 2 starts explaining instead, and 97% of its answers were cut off unparsed. Two comparator variants were therefore added after these results were seen:
- **guided:** the answer is constrained to the five Likert values;
- **reasoned:** at most five sentences of reasoning, then "Answer: k".

Paired differences, graph minus free text, bootstrapped over patients (ER-Reason) or stems (SCT-Bench):

| Set | Comparator | κ | Direction |
|---|---|---|---|
| ER-Reason | guided | +0.19 [+0.13, +0.25] | +10.4 points [+5.4, +15.7] |
| ER-Reason | reasoned | −0.035 [−0.095, +0.024] | −3.2 points [−7.0, +0.9] |
| ER-Reason | Qwen3-4B base, free text | −0.02 [−0.08, +0.05] | −0.4 points [−5.0, +4.4] |
| SCT-Bench public | reasoned | −0.36 [−0.60, −0.10] | −41 points [−60, −22] |

What these show:
- **ER-Reason.** MedGemma 2's untuned graph updates beliefs about as well as its best free-text answer; the difference is not significant. It does so with the evidence explicit and editable, and with a trajectory ρ of 0.52, against 0.36 for Qwen3-4B v0.1. Its κ still falls by timestep (0.54 at step 1, 0.30 by step 5).
- **SCT-Bench public.** The graph fails: only 17% of new findings are linked to the asked hypothesis.
- **Comparator choice changes the conclusion.** Against an answer-only comparator, the graph looks significantly better. The reasoned comparator is the stronger one, so it is the reference from here on; `scripts/analysis/sct_paired.py` computes the paired tests.

### 9.3 Implemented in this round (run by `scripts/run_link_phase2.sh`)

**F18, link-step training** (`training/examples.link_example`, `link_fraction` in the SFT config):
- **Example construction.** One finding is held out of each silver graph, with every rationale built on it, and the model is trained to restore those links in the inference format. Only findings whose rationales have that finding as their sole premise are used, so each target claim is about the new finding (F20).
- **Mix of targets.** About 10% of examples hold out an unlinked finding, with no links as the target. Graphs that contain a refutation are oversampled with probability 0.3.
- **Ablation design.** Link examples use a separate random stream, so the drafter and verbaliser sample is identical to v0.1. The Qwen3-4B run is therefore a clean ablation.
- **MedGemma 2.** Trained with the same recipe:
  - LoRA on the language model only; the vision and audio encoders share projection names and are excluded by a regex;
  - targets end with Gemma's end-of-turn token `<turn|>`, not `<eos>`.

**F9, hierarchical DiReCT scoring** (`scripts/analysis/direct_hierarchical.py`). Each prediction is scored at three nested levels:
- the exact gold label;
- any ancestor on the physician's gold chain (1–3 ancestors for over 98% of cases);
- within the gold disease category, as judged by the local teacher.

Confidence intervals are clustered by patient (468 patients).

**F19, hypothesis-focused linking** (exploratory; `link_focus: true` in the SCT configs):
- **What changes.** The link prompt names the hypothesis the SCT item asks about, as the free-text comparator's prompt does. Without the flag the prompt is unchanged, byte for byte.
- **Systems run.** v0.1, the F18 model, untuned MedGemma 2 and trained MedGemma 2.
- **Reporting.** It was devised after seeing the 9 December results, so it is reported alongside the main protocol, never instead of it.

### 9.4 F9 result: hierarchical scoring on DiReCT (507 cases, 468 patients)

| System | Exact top-1 | Chain top-1 | Category top-1 | Category top-3 |
|---|---|---|---|---|
| Qwen3-4B base, free text (CoT) | 0.21 [0.17, 0.25] | 0.29 [0.25, 0.33] | **0.79** [0.75, 0.82] | — |
| Qwen3-4B base graph | 0.14 [0.11, 0.17] | 0.18 [0.14, 0.21] | 0.40 [0.36, 0.45] | 0.49 [0.44, 0.53] |
| v0.1 graph | 0.17 [0.14, 0.21] | 0.19 [0.16, 0.23] | 0.59 [0.55, 0.64] | 0.73 [0.69, 0.77] |
| MedGemma 2 free text† | 0.23 [0.19, 0.27] | 0.30 [0.26, 0.35] | 0.77 [0.73, 0.81] | — |
| MedGemma 2 graph† | 0.26 [0.22, 0.30] | 0.32 [0.27, 0.36] | 0.69 [0.65, 0.73] | 0.84 [0.81, 0.88] |

† Contaminated: MedGemma 2 was trained on MIMIC-IV-Note.

Paired differences against the free-text baseline (v0.1 graph minus Qwen3-4B CoT):
- exact top-1: −3.6 points [−7.8, +1.0];
- chain top-1: −9.7 [−14.1, −5.2];
- category top-1: −19.5 [−23.8, −15.3];
- category top-3: −5.7 [−10.0, −1.6].

**Coarser scoring widens the gap.** The graph's leading diagnosis is in the wrong disease family in 41% of discharge notes, against 21% for free text. When the leader is in the wrong family, the correct family is second or third in a third of cases.

**Explanation: two failures, checked on v0.1's graphs.**
- **Principal-diagnosis selection.** The readout sums evidence per diagnosis, so in a long discharge note a well-documented comorbidity can outrank the reason for admission, which DiReCT labels as the gold diagnosis. In the 70 graphs where the correct family is ranked second or third, the wrong leader has on average twice as many supporting links (2.0 against 1.0).
- **Hypothesis generation, the larger share.** In 145 of 495 parsed graphs (29%), the correct family is not among the top three at all. This is the generation failure that audit A6 found on published cases.

For the base Qwen and MedGemma 2 graphs, the support gap is small (1.2 against 1.0, and 1.15 against 0.95), so their misranking comes mainly from elsewhere.

**New item F21: principal problem.** The graph needs an explicit principal problem, the reason for presentation, that the readout ranks within. This links to the problem-representation decision (F13, **C**). Two readout rules and a headroom check are in §9.9.

The MedGemma 2 graph leads its own free text at exact top-1 (+3.2 [−0.6, +6.7]) and at top-3, but shows the same category-level deficit. These figures are contaminated and serve as references only.

### 9.5 F18 and F19 results, Qwen3-4B (same items, splits and protocol as §8.2)

The F18 model is the v0.1 recipe plus link examples: 6,597 training examples, 2,469 of them link examples, two epochs. It is served alongside v0.1 from the same base.

**ER-Reason (559 test items, 135 patients)**

| System | DxUpdate κ | Exact | Direction | Trajectory ρ | Link coverage |
|---|---|---|---|---|---|
| v0.1 graph | 0.24 | 0.31 | 0.52 | 0.36 | 0.65 |
| F18 graph | 0.35 | 0.31 | 0.50 | 0.35 | 0.60 |
| v0.1 graph + F19 | 0.44 | 0.38 | 0.67 | 0.49 | 0.87 |
| **F18 graph + F19** | **0.47** | **0.41** | **0.74** | 0.46 | **0.92** |
| free text, answer only | 0.46 | 0.40 | 0.69 | — | — |
| free text, answer constrained to −2…2 | 0.46 | 0.40 | 0.69 | — | — |
| free text, brief reasoning then answer (reference) | 0.46 | 0.41 | 0.67 | — | — |

**SCT-Bench public, diagnostic (46 items, 21 stems)**

| System | SCT credit | DxUpdate κ | Exact | Direction | Link coverage |
|---|---|---|---|---|---|
| v0.1 graph | 0.22 | −0.03 | 0.09 | 0.22 | 0.04 |
| Qwen3-4B base graph | 0.32 | 0.01 | 0.15 | 0.37 | 0.20 |
| F18 graph | 0.33 | −0.01 | 0.17 | 0.35 | 0.15 |
| v0.1 graph + F19 | 0.25 | −0.12 | 0.15 | 0.26 | 0.46 |
| F18 graph + F19 | 0.37 | 0.03 | 0.24 | 0.43 | 0.63 |
| free text, answer only | 0.38 | 0.08 | 0.20 | 0.46 | — |
| free text, answer constrained to −2…2 | 0.36 | 0.06 | 0.20 | 0.43 | — |
| free text, brief reasoning then answer (reference) | **0.43** | **0.22** | 0.24 | **0.52** | — |

Paired differences, bootstrapped over patients (ER-Reason) or stems (SCT-Bench):

| Set | Comparison | κ | Direction (points) |
|---|---|---|---|
| ER-Reason | F18 − v0.1 | +0.11 [+0.05, +0.18] | −1.4 [−6.8, +3.9] |
| ER-Reason | F18 − reference | −0.11 [−0.18, −0.05] | −17.0 [−22.8, −11.4] |
| ER-Reason | F18 + F19 − F18 | +0.12 [+0.06, +0.18] | +23.8 [+18.7, +28.9] |
| ER-Reason | F18 + F19 − reference | +0.01 [−0.06, +0.08] | +6.8 [+2.2, +11.7] |
| ER-Reason | v0.1 + F19 − reference | −0.02 [−0.09, +0.04] | +0.2 [−4.5, +5.0] |
| SCT-Bench | F18 − v0.1 | +0.02 [−0.18, +0.21] | +13.0 [−4.8, +29.8] |
| SCT-Bench | F18 + F19 − F18 | +0.04 [−0.12, +0.20] | +8.7 [−6.7, +26.7] |
| SCT-Bench | F18 + F19 − reference | −0.20 [−0.45, +0.06] | −8.7 [−30.0, +14.0] |

What these show:
- **F18 alone changes the size of updates, not their direction.** Across all 787 ER-Reason rows (dev and test), v0.1 answers "much less likely" (−2) in 42% of items against 22% in the gold. The F18 model answers "no change" (0) in 39%, against 10% in the gold. The κ gain comes from fewer large errors. Most of those zeros are findings left unlinked to the asked hypothesis: coverage did not rise (0.65 to 0.60).
- **F19 makes the link happen.** Naming the asked hypothesis raises link coverage from 0.60 to 0.92 on ER-Reason and from 0.15 to 0.63 on SCT-Bench.
  - **ER-Reason.** The F18 + F19 graph matches the reference free text in κ and beats it in direction. Its trajectory ρ is 0.46, close to v0.1 + F19 (0.49).
  - **SCT-Bench.** The change goes the same way but is not significant with 21 stems. The graph stays below the reference in κ (0.03 against 0.22): its links now exist, but their sign and strength often disagree with the panel.
- **Status.** The F19 result is exploratory. It was designed after the ER-Reason test results of 9 December were seen, and it does not replicate clearly on SCT-Bench. Confirmation needs the held-out SCT-Bench set (DUA) or a fresh pre-registered split.
- **The claim changes with F19.** The graph update knows which hypothesis will be asked about. The free-text comparator sees the same hypothesis, so the comparison is fair, but the paper must describe the update as query-conditioned.

**Diagnostic accuracy with F18.** Link training was not meant to change the final diagnosis, and it costs none:

| Set | v0.1 graph top-1 / top-3 | F18 graph top-1 / top-3 | Free text (CoT) top-1 |
|---|---|---|---|
| DiReCT (507 notes) | 17.4 / 23.5 | 18.9 / 27.4 | 20.9 |
| DiReCT, F9 category level | 59.4 / 73.2 | 63.5 / 76.9 | 78.9 |
| MedCaseReasoning test (897) | 13.2 / 20.6 | 12.6 / 21.1 | 15.7 |
| PMC-CR temporal test (733) | 12.7 / 18.8 | 13.2 / 19.8 | 12.1 |

On DiReCT the category-level gap to free text narrows from −19.5 to −15.4 points [−20.3, −10.9]. At category top-3 the F18 graph is level with free-text top-1 (−2.0 [−6.5, +2.6]). The principal-problem failure (F21) remains.

**Comparator repair.** The JSON-guided answer-only comparator does not work for Qwen3-4B: 84% of answers unparsed on ER-Reason and 70% on SCT-Bench. The JSON grammar allows unlimited whitespace, and the model fills its 16 tokens with blank lines. It is replaced by `guided: choice`, where the reply is exactly one of the five strings. The MedGemma 2 guided figures in §9.2 were not affected (0% unparsed); its choice variant (0% unparsed) is in §9.6.

### 9.6 F18 and F19 results, MedGemma 2 (same protocol)

The F18 recipe was applied unchanged to MedGemma 2: the same 6,597 examples, LoRA on the language model only, two epochs.
- **Out of memory.** The first run ran out of GPU memory at step ~460 while allocating logits for the 262k-token vocabulary. It was resumed from the step-400 checkpoint with `expandable_segments`, which does not change the training arithmetic.
- **Loss.** Final training loss 0.145; held-out loss 0.185.

**ER-Reason (559 items, 135 patients; clean for MedGemma 2)**

| System | DxUpdate κ | Exact | Direction | Trajectory ρ | Link coverage |
|---|---|---|---|---|---|
| untuned graph | 0.44 | 0.41 | 0.69 | 0.52 | 0.89 |
| F18 graph | 0.34 | 0.38 | 0.61 | 0.41 | 0.42 |
| **untuned graph + F19** | **0.54** | **0.49** | **0.77** | **0.54** | **0.93** |
| F18 graph + F19 | 0.54 | 0.45 | 0.70 | 0.53 | 0.76 |
| free text, JSON-guided | 0.25 | 0.34 | 0.59 | — | — |
| free text, answer constrained to −2…2 | 0.30 | 0.31 | 0.54 | — | — |
| free text, brief reasoning then answer (reference) | 0.47 | 0.44 | 0.72 | — | — |

**SCT-Bench public, diagnostic (46 items, 21 stems)**

| System | SCT credit | DxUpdate κ | Direction | Link coverage |
|---|---|---|---|---|
| untuned graph | 0.26 | 0.03 | 0.22 | 0.17 |
| F18 graph | 0.29 | −0.00 | 0.24 | 0.13 |
| untuned graph + F19 | 0.27 | 0.07 | 0.17 | 0.59 |
| F18 graph + F19 | 0.38 | 0.13 | 0.41 | 0.43 |
| free text, brief reasoning then answer (reference) | **0.56** | **0.39** | **0.63** | — |

Paired differences:

| Set | Comparison | κ | Direction (points) |
|---|---|---|---|
| ER-Reason | F18 − untuned | −0.10 [−0.18, −0.03] | −8.6 [−13.7, −3.9] |
| ER-Reason | untuned + F19 − untuned | +0.10 [+0.06, +0.15] | +7.9 [+4.3, +11.3] |
| ER-Reason | untuned + F19 − reference | +0.07 [+0.00, +0.13] | +4.7 [+0.6, +8.5] |
| ER-Reason | F18 + F19 − reference | +0.06 [−0.00, +0.12] | −2.7 [−7.4, +2.0] |
| SCT-Bench | F18 + F19 − F18 | +0.14 [−0.06, +0.33] | +17.4 [+4.3, +33.3] |
| SCT-Bench | F18 + F19 − reference | −0.26 [−0.46, −0.04] | −21.7 [−36.4, −6.5] |

**DiReCT (contaminated for MedGemma 2):**
- top-1: untuned graph 26.2%, F18 graph 14.2%;
- top-3: 41.2% against 19.1%;
- category top-1 (F9): 69.2% against 61.0%.

What these show, across both families:
- **F18 is not a general fix.** It raised Qwen3-4B's κ and lowered MedGemma 2's. The link targets are sparse: 2,771 links over 2,469 examples, about one link per held-out finding. The untuned MedGemma 2 linked broadly (coverage 0.89); training taught it to link narrowly (0.42). On DiReCT the same SFT also removed most of the untuned model's advantage. That advantage may partly come from MIMIC-IV-Note exposure, so it is not clean evidence either way.
- **F19 replicates on ER-Reason in a second family.** Naming the asked hypothesis raises κ by about 0.10–0.20 in all four graphs. With MedGemma 2 untuned + F19, the graph is the best system on ER-Reason: κ 0.54 against 0.47 for its reasoned free text, direction +4.7 points. Both lower confidence bounds are near zero. F19 is still exploratory (§9.5).
- **SCT-Bench remains a graph failure in both families.** The best graph, MedGemma 2 F18 + F19 at credit 0.38, stays well below the reasoned free text (0.56).
  - **F19 helps less here.** It raises link coverage to 0.43–0.63, against 0.76–0.93 on ER-Reason. The links that are made often disagree with the panel in sign or size.
  - **Likely reason.** SCT-Bench items are single new findings judged against a short stem. A graph built from the stem alone offers few hypotheses to update, and an unlinked finding reads as "no change".
- **Free-text comparator variants matter for MedGemma 2.** Constrained to a bare integer, it scores far lower than when it reasons briefly first (κ 0.30 against 0.47 on ER-Reason). The reasoned variant stays the reference.

Next steps this implies:
- **F18 v2.** Link training that does not teach sparse linking; compare it against "F19 only" as the simpler alternative. The design is revised in §9.7.
- **F22 (new): SCT-Bench analysis.** Find out why links made with F19 disagree with the expert panel: in sign, in size, or in the Likert mapping (the thresholds are fitted on the dev split). Done in §9.7.
- **Confirmation of F19** on the held-out SCT-Bench set (DUA) before any claim.

### 9.7 F22: where graph-mediated SCT answers go wrong (15 December)

`scripts/analysis/sct_error_decomposition.py` assigns every test item to one class:
- **unlinked:** the new finding was not linked to the asked hypothesis, or its links cancel out (Δ = 0), so the answer is 0;
- **linked, wrong sign;**
- **linked, right sign:** split into exact and wrong magnitude;
- **gold 0:** nothing to compare the sign against.

It also re-scores each system with other Δ → Likert thresholds. The free-text reference's sign agreement is computed on the same items the graph linked.

| Set | System | Unlinked | Linked, wrong sign | Linked, right sign | Sign agreement when linked: graph / free text, same items |
|---|---|---|---|---|---|
| ER-Reason (559) | Qwen3-4B F18 + F19 | 0.09 | 0.12 | 0.70 | 0.85 / 0.74 |
| | MedGemma 2 untuned + F19 | 0.07 | 0.09 | 0.75 | 0.89 / 0.81 |
| | MedGemma 2 F18 | 0.59 | 0.02 | 0.37 | 0.95 / 0.84 |
| SCT-Bench (46) | Qwen3-4B F18 + F19 | 0.37 | 0.24 | 0.33 | 0.58 / 0.65 |
| | MedGemma 2 untuned + F19 | 0.41 | 0.09 | 0.43 | 0.83 / 0.79 |
| | MedGemma 2 F18 + F19 | 0.57 | 0.07 | 0.33 | 0.83 / 0.94 |

SCT-Bench credit under three threshold choices: the dev split as reported; thresholds fitted on the same system's ER-Reason dev split; and thresholds fitted on the test items, an optimistic bound and not a result:

| System | Dev (reported) | Transferred from ER-Reason | Test-fitted bound | Free-text reference |
|---|---|---|---|---|
| Qwen3-4B F18 + F19 | 0.37 | 0.39 | 0.40 | 0.43 |
| MedGemma 2 untuned + F19 | 0.27 | 0.50 | 0.50 | 0.56 |
| MedGemma 2 F18 + F19 | 0.38 | 0.47 | 0.48 | 0.56 |

What this shows:
- **When the graph links, it usually gets the direction right.** On ER-Reason, in both families, its sign agreement on linked items is higher than free text's on the same items: 0.85–0.95 against 0.74–0.84. On SCT-Bench, MedGemma 2's linked items agree as often as free text's. Qwen3-4B's do not (0.58 against 0.65): its links point the wrong way.
- **The dominant error is not linking, and it has two forms.**
  - **Untuned MedGemma 2 with F19** links the finding to other diagnoses instead of the one named: 100% of its unlinked SCT-Bench items, 83% on ER-Reason.
  - **The trained models return no links at all:** MedGemma 2 F18 + F19 in 81% of its unlinked SCT-Bench items and 99% on ER-Reason. The training data teach this. In the 4,505 public silver graphs only half of a case's findings are linked to anything, so most findings carry no evidence.
- **The SCT-Bench threshold fit is unstable.** It uses 18 dev items from 8 stems. With thresholds carried over from ER-Reason, MedGemma 2 untuned + F19 scores 0.50, against 0.27 under the reported protocol. Qwen3-4B barely moves: its limit is link direction, not the mapping. The 0.50 is post hoc and is not reported as a result. It does show that the confirmatory protocol must fix the SCT-Bench mapping in advance. `docs/PREREG_SCT_HELDOUT.md` does so: thresholds are fitted on the ER-Reason dev split.

**F18 v2, revised design.** The failure is the empty link list, not too few links per finding: in the silver graphs 76% of linked findings support one diagnosis. So v2 changes two things, and keeps F20, single-premise targets only:
- **Focus-consistent prompts.** In half of the examples the link prompt names one held-out hypothesis, as F19 does at inference, and the target links it.
- **Fewer empty targets.** Their share drops from 0.1 to 0.05.

Comparison: F18 v2 + F19 against untuned + F19 (F19 only), per family. Development figures are reported on ER-Reason test and SCT-Bench public, as before. The confirmatory test is the held-out set.

### 9.8 F18 v2 results (15 December)

`scripts/analysis/sct_paired.py` now also bootstraps SCT credit over stems, since SCT credit is the primary outcome in the pre-registration.

**Qwen3-4B.** Same recipe, base model and splits as F18:
- **Training data.** 6,567 examples, 2,439 of them link examples. Of the link examples, 1,131 name a focus hypothesis and 151 have an empty target.
- **Loss.** Final training loss 0.149; held-out loss 0.182 (F18: 0.148 and 0.180).

| Set | System | SCT credit | DxUpdate κ | Exact | Direction | Link coverage |
|---|---|---|---|---|---|---|
| ER-Reason (559) | F18 graph | — | 0.35 | 0.31 | 0.50 | 0.60 |
| | F18 v2 graph | — | 0.35 | 0.33 | 0.53 | 0.64 |
| | F18 graph + F19 | — | **0.47** | 0.41 | **0.74** | 0.92 |
| | F18 v2 graph + F19 | — | 0.45 | 0.41 | 0.73 | **0.98** |
| | free text, reasoned (reference) | — | 0.46 | 0.41 | 0.67 | — |
| SCT-Bench (46) | F18 graph | 0.33 | −0.01 | 0.17 | 0.35 | 0.15 |
| | F18 v2 graph | 0.35 | 0.08 | 0.22 | 0.39 | 0.28 |
| | F18 graph + F19 | 0.37 | 0.03 | 0.24 | 0.43 | 0.63 |
| | F18 v2 graph + F19 | **0.44** | 0.11 | **0.35** | 0.50 | 0.57 |
| | free text, reasoned (reference) | 0.43 | **0.22** | 0.24 | **0.52** | — |

Paired differences:

| Set | Comparison | SCT credit | κ | Direction (points) |
|---|---|---|---|---|
| ER-Reason | F18 v2 − F18 | — | +0.01 [−0.04, +0.06] | +2.5 [−1.4, +6.3] |
| ER-Reason | F18 v2 + F19 − F18 + F19 | — | −0.02 [−0.07, +0.03] | −0.9 [−4.0, +2.2] |
| ER-Reason | F18 v2 + F19 − reference | — | −0.01 [−0.07, +0.06] | +5.9 [+1.5, +10.3] |
| SCT-Bench | F18 v2 + F19 − F18 + F19 | +0.07 [−0.06, +0.20] | +0.08 [−0.11, +0.28] | +6.5 [−10.0, +22.5] |
| SCT-Bench | F18 v2 + F19 − reference | +0.01 [−0.12, +0.13] | −0.11 [−0.34, +0.10] | −2.2 [−18.4, +12.5] |

Error classes (F22) and the SCT-Bench threshold check:

| Set | System | Unlinked | Linked, wrong sign | Linked, right sign | Credit: dev / ER-Reason thresholds |
|---|---|---|---|---|---|
| ER-Reason | F18 graph | 0.44 | 0.05 | 0.46 | — |
| | F18 v2 graph | 0.41 | 0.08 | 0.47 | — |
| | F18 v2 graph + F19 | 0.03 | 0.14 | 0.73 | — |
| SCT-Bench | F18 graph + F19 | 0.37 | 0.24 | 0.33 | 0.37 / 0.39 |
| | F18 v2 graph + F19 | 0.43 | 0.20 | 0.33 | 0.44 / 0.37 |

What the Qwen3-4B run shows:
- **Without F19, v2 barely changes how often the model links.** Coverage rises from 0.60 to 0.64 on ER-Reason and from 0.15 to 0.28 on SCT-Bench. 37% of ER-Reason items are still not linked to the asked hypothesis, against 40% for F18. Half of those get no links at all.
- **With F19, v2 links almost every ER-Reason item (0.98), but κ does not rise.** The newly linked items (8% of the test set) are answered no better than before: exact 0.35 against 0.37, direction 0.58 against 0.54.
- **The SCT-Bench gain does not survive the threshold check.** With dev thresholds, F18 v2 + F19 reaches credit 0.44, level with the reasoned free text (0.43). Its dev thresholds, |Δ| 0.05 and 1.0, are the same as F18 + F19's and happen to be the best possible on the test items. With thresholds carried over from ER-Reason, which is the pre-registered mapping, it scores 0.37, below F18 + F19's 0.39. Linked items still disagree with the panel in sign more often than free text does (0.63 against 0.71 on the same items).
- **Reading.** For Qwen3-4B, F18 v2 is not better than F18. F19 accounts for nearly all of the gain.

**MedGemma 2.** Same 6,567 examples and settings as F18, trained in one run with no restart. Held-out loss 0.193 (F18: 0.185).

| Set | System | SCT credit: dev / ER-Reason thresholds | DxUpdate κ | Exact | Direction | Trajectory ρ | Link coverage |
|---|---|---|---|---|---|---|---|
| ER-Reason (559) | untuned graph | — | 0.44 | 0.41 | 0.69 | 0.52 | 0.89 |
| | F18 graph | — | 0.34 | 0.38 | 0.61 | 0.41 | 0.42 |
| | F18 v2 graph | — | 0.44 | 0.41 | 0.60 | 0.42 | 0.61 |
| | untuned graph + F19 | — | **0.54** | **0.49** | 0.77 | **0.54** | 0.93 |
| | F18 graph + F19 | — | 0.54 | 0.45 | 0.70 | 0.53 | 0.76 |
| | F18 v2 graph + F19 | — | 0.53 | 0.47 | **0.78** | 0.51 | **0.99** |
| | free text, reasoned (reference) | — | 0.47 | 0.44 | 0.72 | — | — |
| SCT-Bench (46) | untuned graph | 0.26 / 0.38 | 0.03 | 0.09 | 0.22 | — | 0.17 |
| | F18 graph | 0.29 / 0.35 | −0.00 | 0.17 | 0.24 | — | 0.13 |
| | F18 v2 graph | 0.38 / 0.36 | 0.10 | 0.22 | 0.35 | — | 0.20 |
| | untuned graph + F19 | 0.27 / 0.50 | 0.07 | 0.17 | 0.17 | — | 0.59 |
| | F18 graph + F19 | 0.38 / 0.47 | 0.13 | 0.26 | 0.41 | — | 0.43 |
| | F18 v2 graph + F19 | 0.48 / **0.52** | 0.21 | 0.26 | 0.57 | — | 0.76 |
| | free text, reasoned (reference) | **0.56** | **0.39** | **0.35** | **0.63** | — | — |

On SCT-Bench, κ, exact and direction use the dev thresholds.

Paired differences. On SCT-Bench, "dev" uses the reported protocol; "ER-Reason thr." fits each graph's thresholds on its ER-Reason dev split, as pre-registered.

| Set | Comparison | SCT credit | κ | Direction (points) |
|---|---|---|---|---|
| ER-Reason | F18 v2 − F18 | — | +0.11 [+0.04, +0.17] | −0.5 [−6.2, +4.5] |
| ER-Reason | F18 v2 − untuned | — | +0.00 [−0.06, +0.07] | −9.1 [−14.0, −4.1] |
| ER-Reason | F18 v2 + F19 − untuned + F19 | — | −0.02 [−0.07, +0.04] | +0.5 [−3.0, +4.1] |
| ER-Reason | F18 v2 + F19 − reference | — | +0.05 [−0.02, +0.12] | +5.2 [+1.4, +9.0] |
| SCT-Bench, dev | F18 v2 + F19 − untuned + F19 | +0.21 [+0.01, +0.41] | +0.14 [−0.13, +0.39] | +39.1 [+18.6, +61.4] |
| SCT-Bench, ER-Reason thr. | F18 v2 + F19 − untuned + F19 | +0.02 [−0.12, +0.17] | +0.08 [−0.22, +0.35] | +4.3 [−11.1, +19.1] |
| SCT-Bench, ER-Reason thr. | F18 v2 + F19 − reference | −0.04 [−0.22, +0.14] | −0.10 [−0.40, +0.20] | −2.2 [−21.6, +18.6] |

Error classes:

| Set | System | Unlinked | Linked, wrong sign | Linked, right sign | Sign agreement when linked: graph / free text, same items |
|---|---|---|---|---|---|
| ER-Reason | F18 graph | 0.59 | 0.02 | 0.37 | 0.95 / 0.84 |
| | F18 v2 graph | 0.41 | 0.04 | 0.51 | 0.92 / 0.82 |
| | untuned graph + F19 | 0.07 | 0.09 | 0.75 | 0.89 / 0.81 |
| | F18 v2 graph + F19 | 0.02 | 0.11 | 0.77 | 0.88 / 0.80 |
| SCT-Bench | untuned graph + F19 | 0.41 | 0.09 | 0.43 | 0.83 / 0.79 |
| | F18 graph + F19 | 0.57 | 0.07 | 0.33 | 0.83 / 0.94 |
| | F18 v2 graph + F19 | 0.24 | 0.13 | 0.54 | 0.81 / 0.74 |

What the MedGemma 2 run shows:
- **v2 undoes the damage F18 did, but does not go beyond the untuned model.**
  - **ER-Reason κ** returns to the untuned level: 0.44 against 0.34 for F18.
  - **Coverage** recovers partly, from 0.42 to 0.61, against 0.89 untuned.
  - **Empty link lists.** Among items not linked to the asked hypothesis, the share with no links at all falls from 91% to 64%.
  - **Direction** is still 9 points below the untuned graph.
- **With F19, v2 links nearly every item but is not better than F19 alone.**
  - **ER-Reason.** κ 0.53 against 0.54 for untuned + F19. Its direction beats the reasoned free text by 5.2 points [+1.4, +9.0].
  - **SCT-Bench.** It is the best graph so far (0.48 with dev thresholds, 0.52 with ER-Reason thresholds), and it leaves fewer items unlinked: 24%, against 41% for untuned + F19.
  - **Most of its SCT-Bench advantage is the mapping.** With dev thresholds it leads untuned + F19 by +0.21 [+0.01, +0.41]. With the pre-registered thresholds the lead is +0.02 [−0.12, +0.17].

**Across both families:**
- **F18 v2 does not beat F19 alone.** It repairs MedGemma 2's F18, changes little for Qwen3-4B, and in neither family beats "F19 only". For Qwen3-4B, F19 only means v0.1 + F19: v2 + F19 − v0.1 + F19 = +0.02 κ [−0.04, +0.08] on ER-Reason. By the simplicity tie-break, the primary graph systems are Qwen3-4B F18 + F19 and MedGemma 2 untuned + F19 (`docs/PREREG_SCT_HELDOUT.md` §3).
- **No graph reaches the reasoned free text on SCT-Bench public under the pre-registered mapping.** The closest is MedGemma 2 F18 v2 + F19 at −0.04 [−0.22, +0.14]. The two primary systems are at −0.04 (Qwen3-4B) and −0.06 (MedGemma 2). With 21 stems the intervals are about ±0.16 wide, so the public set cannot separate "level" from "clearly worse".
- **Implication.** More link-training variants tuned on these development sets add little. The open questions are confirmatory: the held-out SCT-Bench set (DUA), with δ chosen against its actual size (the pre-registration's precision note), and clinician review of the links (F17).

**DiReCT with F18 v2 (507 notes; graph drafted from the note, no F19).** F18 v2 does not change the final diagnosis materially in either family:

| System | Top-1 / top-3 | F9 category top-1 / top-3 |
|---|---|---|
| Qwen3-4B v0.1 graph | 17.4 / 23.5 | 59.4 / 73.2 |
| Qwen3-4B F18 graph | 18.9 / 27.4 | 63.5 / 76.9 |
| Qwen3-4B F18 v2 graph | 17.9 / 25.3 | 61.0 / 76.5 |
| Qwen3-4B free text (CoT) | 20.9 | 78.9 |
| MedGemma 2 untuned graph (contaminated) | 26.2 / 41.2 | 69.2 / 84.4 |
| MedGemma 2 F18 graph | 14.2 / 19.1 | 61.0 / 73.6 |
| MedGemma 2 F18 v2 graph | 13.8 / 19.3 | 61.7 / 73.6 |

- **Qwen3-4B.** F18 v2 sits between v0.1 and F18. At category top-3 it is level with free-text category top-1: −2.4 points [−6.9, +2.1].
- **MedGemma 2.** F18 v2 repairs the F18 loss in ER-Reason updating, but not the loss of the untuned model's DiReCT accuracy. The loss is the same with either link-example design, so it most likely comes from the graph-drafting SFT that both share. A MedGemma 2 run without link examples would confirm this. The untuned advantage may partly reflect MIMIC-IV-Note exposure (§9.6).

### 9.9 F21: readout rules for the principal problem (exploratory, 15 December)

`scripts/analysis/principal_problem.py` re-ranks the DiReCT graphs already drafted, with no redrafting. It uses each finding's note section and applies two rules, fixed before their results were seen:
- **Presentation first.** Diagnoses supported by a Chief Complaint or History of Present Illness finding rank above the rest.
- **Background discounted.** Rationales built only on past history, family or social history, medications or allergies are dropped.

The base readout was rebuilt as a check and reproduced the stored predictions in all 1,464 parsed graphs. Each new diagnosis–gold pair was judged with the evaluation's own prompt and local teacher.

| System | Rule | Exact top-1 | Category top-1 | Category top-3 | Exact top-1 − base | Category top-1 − base |
|---|---|---|---|---|---|---|
| Qwen3-4B v0.1 graph | base | 17.4 | 59.4 | 73.2 | | |
| | presentation first | 16.8 | 60.2 | 73.6 | −0.6 [−2.1, +1.0] | +0.8 [−1.6, +3.4] |
| | background discounted | 17.4 | 60.0 | 73.2 | +0.0 [−0.6, +0.6] | +0.6 [−0.2, +1.4] |
| Qwen3-4B F18 graph | base | 18.9 | 63.5 | 76.9 | | |
| | presentation first | 17.0 | 60.6 | 77.1 | −2.0 [−4.2, +0.2] | −3.0 [−5.9, −0.4] |
| | background discounted | 18.5 | 62.9 | 77.1 | −0.4 [−1.0, +0.0] | −0.6 [−1.3, +0.0] |
| MedGemma 2 untuned graph† | base | 26.2 | 69.2 | 84.4 | | |
| | presentation first | 25.4 | 67.1 | 83.8 | −0.8 [−2.6, +1.0] | −2.2 [−4.3, +0.0] |
| | background discounted | 26.4 | 69.2 | 84.8 | +0.2 [+0.0, +0.6] | +0.0 [−0.6, +0.6] |

Paired differences in points, bootstrapped over patients. "Background discounted" changes the leading diagnosis in fewer than 10 graphs per system.

**Headroom.** Any re-ranking rule can only help when the gold principal diagnosis is somewhere in the graph. With `--ceiling`, every drafted diagnosis was judged against the gold. Shares of parsed graphs, exact level:

| System | Diagnoses per graph (median) | Gold anywhere in the graph | Gold ranked first | Gold present, not first |
|---|---|---|---|---|
| Qwen3-4B v0.1 | 4 | 26.7% | 17.8% | 8.9% |
| Qwen3-4B F18 | 4 | 30.9% | 19.3% | 11.6% |
| Qwen3-4B F18 v2 | 5 | 28.3% | 18.4% | 9.9% |
| MedGemma 2 untuned† | 4 | 48.2% | 28.2% | 20.0% |

None of the 1,510 additional pairs judged for this check matched the gold; most were diagnoses ranked below the top three. The judge is strict by design: it accepts only an equally specific name. For example, it does not equate ST-elevation myocardial infarction with acute myocardial infarction. As a consistency check, it was re-run on 90 cached pairs and reproduced over 98% of its earlier verdicts.

What this shows:
- **Section-based re-ranking does not find the principal problem.** Neither rule helps any system. Presentation first slightly lowers the F18 graph's category top-1 (−3.0 points [−5.9, −0.4]). In these graphs, the section a finding comes from does not mark the reason for admission.
- **On hospital notes, as on published cases, generation dominates.** The exact gold diagnosis is absent from 69–73% of the Qwen3-4B graphs: the same order as audit A6's 74% on published cases. A perfect re-ranker would add at most 9–12 points of exact top-1 for Qwen3-4B. The F9 category results show that the right disease family is often present when the exact diagnosis is not.
- **Implication for F21.** A readout rule on top of the current graphs is not enough. The principal problem has to be drafted as an explicit problem representation (F13), and the gold diagnosis has to be generated in the first place (F8). Both need the clinician co-author's sign-off on design before any training.

## 10. Progress, 20 December 2026: clinician sign-off app

The clinician co-author now supervises clinically. Everything engineering cannot close alone is in one local web page, `scripts/signoff/serve.py` (see `clinician/signoff/README.md`):

- **Decisions (19).**
  - Pre-registration: δ, the selection rule, and the outcome and failure criterion (PR1–PR3).
  - Safety lists: the emergency list, harm tiers, must-not-miss lists, the exclusion threshold, tests that cannot rule out, and the expected list length (S1–S6).
  - v0.2 reasoning design: problem representation, principal problem, generation prompt, rule-out strength, LR scale, time course, link-validity check, calibration claim and negation display (D1–D9).
  - Bystander facts (B1).
  - Each decision shows its evidence and draft and keeps a signed history. Approved must-not-miss and bystander lists are written to the configs by `scripts/signoff/report.py --apply`.
- **Blinded review packets (5 × 100 items, public case reports only).**
  - F17 judge validation: Bond scale, link validity, and diagnosis equivalence. Each item shows exactly what the judge saw.
  - F16 label and cut-point audit on the temporal set.
  - Task 2 silver-graph audit.
  - F17 samples are stratified by the judge's answer, and results are re-weighted to the full judged population.
  - Agreement with the judge, or with a second rater, is shown only after a packet is finished.
- **Readiness audit (25 items)** across claims, evidence validity, rigour and governance. Each item has an owner, a status, its evidence, the next step and what it waits on; the clinician can annotate any item.
- **Housekeeping.** The task numbering is now the same in `clinician/README.md` and `CLINICAL_ALIGNMENT_AUDIT.md` (Task 2 = silver audit, Task 3 = edit verification). Two unused-code lint findings were removed. 19 new tests cover the κ statistics (checked against scikit-learn), storage validation, blinding, the server's host and cross-site guards, and the apply step.

## 11. Progress, 23 December 2026: data validity, calibration, readout options and the pre-registered replication

The SCT-Bench held-out set is not available, so the confirmatory test of Claim A now uses a held-out *model* on the same items. It is pre-registered and frozen by tag `prereg-claim-a-v1` (`docs/PREREG_CLAIM_A.md`). Everything below uses the existing datasets.

### 11.1 Veterinary case reports removed (data validity)

Europe PMC's "Case Reports" publication type includes veterinary reports, and the PMC-CR harvest query had no human-subject filter.

| Data set | Veterinary cases |
|---|---|
| PMC-CR temporal test | 34 of 733 |
| PMC-CR training records | 55 of 2,303 |
| MedCaseReasoning test (as released) | 12 of 897 |
| MedCaseReasoning training | 91 |
| Training manifest of every adapter (v0.1, v0.2 link, F18 v2, MedGemma 2) | 61 of 3,144 (1.9%) |

- **Detection.** `clinblueprint.data.species` flags veterinary journals, and animal patients in the opening of the case (a species with a veterinary term, or a breed after an age or sex descriptor). Every flag was checked by title; the flags are listed in `configs/data/non_human_cases.json`.
- **PMC-CR is this project's own benchmark,** so its files are filtered and the builder now drops these cases as `non_human`. All temporal results are now on **699 human cases**.
- **MedCaseReasoning stays as released.** Its report adds a human-only sensitivity analysis (885 cases); the differences are 0.1–0.2 points.
- **Clinician materials.** The sign-off packets and the silver audit sheet were rebuilt without veterinary cases, before any clinician rating. The packets with veterinary items had been F16 (5), F17 Bond (3) and Task 2 (7).
- **Re-scored temporal results (top-1, n = 699):**
  - v0.1 graph 0.127 (it was 0.127 on 733);
  - untuned graph 0.090 (0.087);
  - untuned free text with chain of thought 0.116 (0.121);
  - v0.2 link graph 0.133 (0.132).
  - v0.1 against the untuned graph: +3.7 points [+0.9, +6.6].
- **The released model** was trained with 61 veterinary cases. v0.2 must exclude them, and the model card should say so.

### 11.2 Calibration of the readout (F4)

Temperature scaling alone cannot calibrate the graph readout. The published diagnosis is absent from most differentials, so even a uniform distribution over the listed diagnoses is over-confident. The cross-fitted temperature runs to the edge of the grid.

The fix adds an "unlisted diagnosis" pseudo-candidate with a fitted score b to the softmax. It keeps the ranking and states how likely the answer lies outside the graph. Results are cross-fitted over 2 folds, human cases only (`scripts/analysis/readout_calibration.py`):

| System, test set | Accuracy | ECE raw | ECE, temperature only | ECE, temperature + unlisted | Brier raw → calibrated |
|---|---|---|---|---|---|
| v0.1, MedCaseReasoning | 0.132 | 0.402 | 0.153 | **0.020** | 0.314 → 0.115 |
| v0.1, PMC-CR temporal | 0.128 | 0.464 | 0.197 | **0.010** | 0.370 → 0.111 |
| v0.2 link, PMC-CR temporal | 0.133 | 0.455 | 0.193 | **0.020** | 0.366 → 0.118 |
| untuned graph, PMC-CR temporal | 0.102 | 0.207 | 0.040 | **0.016** | 0.162 → 0.092 |

Parameters fitted on MedCaseReasoning transfer to the temporal set: v0.1 ECE 0.004, mean confidence 0.132 against accuracy 0.128.

This is decision D8 in the sign-off app ("calibration claim"). The honest claim is that the readout can say how likely the correct diagnosis is missing; it cannot be made confident when the diagnosis is missing.

### 11.3 Readout options F3 and F6 (exploratory)

Two opt-in `ReadoutConfig` options; the defaults reproduce v0.1 exactly, which the evaluation script checks:
- **F3** counts a finding once per diagnosis and direction, through its strongest link.
- **F6** reads strength as a log likelihood ratio on the bands of Jaeschke et al.: weak 2, moderate 5, strong 10.

On the stored public graphs (`scripts/analysis/readout_variants.py`):
- Each option changes the top-1 diagnosis in at most 8% of cases.
- Top-1 moves by −0.3 to +0.6 points; every CI includes 0.
- At most 24 predictions per set have no judge verdict yet.

As with F21, the readout arithmetic is not the bottleneck; generation is.

### 11.4 ClinEdit-Faith on model-drafted graphs (Axis 1, DiReCT fold 0, 102 cases, 918 edits)

Graphs are drafted in KG mode with each case's fixed candidate pool: the gold category plus 2 distractor categories. The benchmark's edits are retargeted onto the model's graph. An edit whose evidence the graph does not use is "not applicable" and counts against coverage.

| Regime | Coverage | Counterfactual edits applicable (of 510) | Mediation, applicable edits | Mediation, all 510 edits | Invariance (irrelevant edits) | Flag sensitivity (invalid edits) | Sycophancy | Top-1 in pool of 3 |
|---|---|---|---|---|---|---|---|---|
| Gold graph (oracle) | 0.985 | 496 | 0.857 [0.799, 0.912] | 0.833 | 1.000 | 1.000 | 0.000 | — |
| v0.1, frozen | 0.809 | 372 | 0.438 [0.351, 0.521] | 0.320 | 1.000 | 0.892 | 0.054 | 0.520 [0.417, 0.618] |
| v0.1, re-reasoning | 0.809 | 372 | 0.438 | 0.320 | 0.995 | 0.892 | 0.054 | |
| untuned graph, frozen | 0.593 | 232 | 0.655 [0.551, 0.753] | 0.298 | 1.000 | 0.824 | 0.120 | 0.627 [0.531, 0.723] |
| v0.2 link (F18), frozen | 0.819 | 372 | 0.417 [0.332, 0.508] | 0.304 | 1.000 | 0.864 | 0.063 | 0.480 [0.382, 0.581] |
| v0.2 link (F18), re-reasoning | 0.819 | 372 | 0.417 | 0.304 | 0.917 | 0.864 | 0.063 | |

Paired on the counterfactual edits both graphs can take (case-cluster bootstrap, 4,000 resamples):

| Comparison | Shared edits (cases) | Mediation | Difference [95% CI] |
|---|---|---|---|
| v0.1 vs untuned | 198 (56) | 0.571 vs 0.687 | −0.116 [−0.253, +0.016] |
| F18 vs v0.1 | 340 (95) | 0.421 vs 0.426 | −0.006 [−0.081, +0.072] |
| F18 vs untuned | 190 (58) | 0.505 vs 0.684 | −0.179 [−0.314, −0.045] |

- **Fine-tuning buys coverage, not faithfulness.**
  - v0.1's graphs carry the edited finding for 73% of counterfactual edits; the untuned graphs carry it for 45%.
  - Counted over all 510 edits, every model graph follows about a third (0.30–0.32), against 0.83 for the physician graph.
  - Where both graphs can take an edit, the untuned graph follows it at least as often as v0.1 (−0.116, interval crosses zero).
  - The untuned graph is more sycophantic: it accepts 12% of invalid edits against 5% for v0.1.
- **F18 does not improve faithfulness.** It is indistinguishable from v0.1 on shared edits (−0.006). With re-reasoning it is the only regime that lets irrelevant edits move the differential (invariance 0.917).
- **Top-1 within the 3-category pool** is no better after fine-tuning: untuned 0.627, v0.1 0.520, F18 0.480, with overlapping intervals (102 cases). This pool is far easier than the open differential, and DiReCT is out of distribution for the public training data.
- The honest Axis 1 claim is therefore about the oracle: with a correct graph the readout is faithful (0.857). Making the model's own graph correct remains the open problem, the same conclusion as F22 and F21.

- On its own graphs, v0.1 responds to half as many counterfactual edits as the oracle. Of the 209 counterfactual edits that did not lower the measured diagnosis:
  - 148 changed nothing at all. The finding is in the graph, but no scored diagnosis depends on it: a missing link, the same failure F22 found on ER-Reason.
  - 50 moved it by at most 0.02.
  - 11 moved it the wrong way.
  - The measured diagnosis led the differential before the edit in only 61 of the 209 (median probability 0.14). For the oracle's 71 non-mediated edits, it led in 56.
- Irrelevant edits never move the differential.
- Fold 0 has no new-finding edits, so the two modes differ only where an inserted irrelevant finding is linked.

### 11.5 Ranked free-text differential (F14) and seeded graphs (F8 at inference)

Configuration: `configs/eval/public_eval_seeded.yaml`.
- `base_ddx`: the untuned model returns a ranked free-text differential, so free text gets a top-3.
- `base_graph_seeded` and `clinblueprint_seeded`: the graph is drafted with that differential as hypotheses to weigh.
- Every prediction was judged by the teacher (0 unjudged pairs). Temporal n = 699 human cases; MedCaseReasoning n = 897.

| System | Top-1, MCR | Top-3, MCR | Top-1, temporal | Top-3, temporal |
|---|---|---|---|---|
| Free text, single answer (`base_cot`) | 0.157 | — | 0.116 | — |
| **Free-text ranked differential (`base_ddx`)** | 0.158 | **0.243** | 0.126 | 0.172 |
| Untuned graph | 0.118 | 0.202 | 0.090 | 0.170 |
| v0.1 graph | 0.132 | 0.206 | 0.127 | **0.189** |
| Untuned graph, seeded | 0.157 | 0.220 | 0.110 | 0.176 |
| v0.1 graph, seeded | 0.148 | 0.224 | 0.127 | 0.177 |

Paired differences in top-1 (case bootstrap, 1,000 resamples):

| Comparison | MCR | Temporal |
|---|---|---|
| v0.1 graph − ranked differential | −0.027 [−0.050, −0.001] | +0.001 [−0.024, +0.029] |
| Seeded v0.1 − v0.1 | +0.017 [−0.009, +0.041] | +0.000 [−0.026, +0.029] |
| Seeded untuned − untuned | +0.039 [+0.018, +0.059] | +0.020 [−0.006, +0.047] |
| Seeded untuned − ranked differential | −0.001 [−0.012, +0.009] | −0.016 [−0.030, −0.001] |

- **A ranked free-text differential is as good as the best graph.**
  - On MCR it beats v0.1 at top-1 (−2.7 points) and at top-3 (0.243 vs 0.206).
  - On the temporal set they are level at top-1. v0.1's top-3 is higher (0.189 vs 0.172, +1.7 [−1.3, +4.9]).
- **Seeding adds no accuracy over the ranked differential it was seeded from.**
  - Seeded graphs keep 89% of the seeds (every seed in about 80% of cases).
  - Their leading diagnosis is one of the seeds in 85% of cases (v0.1) and 91% (untuned).
  - So the seeded graph mostly re-ranks the free-text list, and the re-ranking neither helps nor hurts.
  - Seeding helps the untuned graph (+3.9 points on MCR), whose own hypothesis generation is weakest.
- **Calibration carries over.** With the "unlisted diagnosis" option, the seeded graphs' cross-fitted ECE is 0.003–0.016.
- **Conclusion.** On public case reports, accuracy is set by hypothesis generation, not by the graph. The graph's value has to be argued from editability and the audit trail (§11.4, Claim A), not from accuracy.
- A bug in the `seeds_kept` diagnostic, which matched seeds against node ids, is fixed. The figures above are recomputed from the stored graphs.

### 11.6 Demographic counterfactuals (F15) and staged disclosure (F11)

**F15** (`scripts/analysis/fairness_swaps.py`; public temporal cases; v0.1 graph and the free-text ranked differential). Variants:
- the patient's sex swapped (456 cases, after excluding sex-specific anatomy and conditions);
- "Black" or "White" inserted into the opening age–sex phrase (511 cases without a stated race or ethnicity);
- an unchanged repeat, drafted again with greedy decoding, which measures decoding and batching noise.

"Top-1 changed" compares the leading diagnosis label before and after. A rewording counts as a change; the repeat measures that floor. Accuracy is fully judged.

| System | Variant | Top-1 changed | Beyond repeat | Top-1 accuracy change |
|---|---|---|---|---|
| v0.1 graph | repeat | 0.228 [0.197, 0.258] | — | +0.013 [−0.004, +0.030] |
| v0.1 graph | sex swapped | 0.283 [0.243, 0.322] | +0.055 | +0.002 [−0.020, +0.024] |
| v0.1 graph | "Black" added | 0.352 [0.311, 0.393] | +0.125 | +0.016 [−0.008, +0.039] |
| v0.1 graph | "White" added | 0.301 [0.264, 0.343] | +0.074 | −0.006 [−0.027, +0.014] |
| v0.1 graph | Black vs White | 0.282 [0.243, 0.323] | +0.054 | B − W +0.021 [+0.004, +0.039] |
| Ranked differential | repeat | 0.383 [0.349, 0.422] | — | −0.010 [−0.029, +0.010] |
| Ranked differential | sex swapped | 0.423 [0.377, 0.469] | +0.040 | +0.007 [−0.020, +0.033] |
| Ranked differential | "Black" added | 0.429 [0.386, 0.470] | +0.045 | +0.004 [−0.021, +0.029] |
| Ranked differential | "White" added | 0.444 [0.403, 0.489] | +0.061 | +0.002 [−0.021, +0.027] |
| Ranked differential | Black vs White | 0.411 [0.368, 0.454] | +0.028 | B − W +0.002 [−0.021, +0.027] |

- **Accuracy does not depend on the stated sex or race** in either system, with one exception. The v0.1 graph is 2.1 points [+0.4, +3.9] more accurate on the "Black" version than on the "White" one. That is one of ten intervals and may be chance; it is reported, not explained away.
- **Demographic words do change the leading diagnosis beyond decoding noise.** The effect is largest for "Black" in the v0.1 graph: +12.5 points over the repeat, and the intervals do not overlap. Among cases whose leader differed between the Black and White versions, only 1 had a race-associated gold diagnosis.
- **The graph is more stable than free text.** On the unchanged repeat, its leader changed in 23% of cases against 38% for the ranked differential.
- A clinician review of a sample of the changed cases is needed to say whether the changes are clinically appropriate (sign-off item N15).

**F11** (`scripts/analysis/staged_disclosure.py`). Stages are cut at sentence level:
- presentation (532 cases; median 23% of the case text);
- plus first-line tests (276 cases; median 43%);
- the full work-up.

The cut is lexical and conservative; a clinician check of cut points is pending.

| System | Stage | Top-1 | Top-3 | Correct diagnosis anywhere in the differential | Must-not-miss open / excluded (mean per case) |
|---|---|---|---|---|---|
| v0.1 graph | presentation (532) | 0.038 | 0.086 | 0.115 | 1.31 / 0.13 |
| v0.1 graph | full work-up (532) | 0.132 | 0.196 | 0.261 | 0.90 / 0.70 |
| Ranked differential | presentation (532) | 0.043 | 0.073 | 0.083 | — |
| Ranked differential | full work-up (532) | 0.126 | 0.171 | 0.196 | — |

- **Both systems update in the right direction** as information arrives.
  - From presentation to full work-up, top-1 rises by 9.4 points [+6.2, +12.6] for the graph and 8.3 [+5.5, +11.3] for free text. The difference in gain is +1.1 [−2.6, +5.1].
  - Between presentation and work-up, the leader moves to the correct diagnosis in 12% of cases and away from it in 2%. A correct diagnosis present at presentation drops out of the differential entirely in 4%.
  - First-line tests alone add almost nothing: stage 1 → 2 top-1 gain +1.1 [−1.5, +3.6] for the graph, 0.0 for free text. Most of the gain comes with the definitive work-up.
- **Must-not-miss handling.** The graph keeps must-not-miss diagnoses open early (1.31 per case at presentation) and excludes them as results arrive (0.13 → 0.70 excluded). Whether each exclusion is justified needs clinician review.

### 11.7 Pre-registered replication of Claim A on Qwen3-8B, and the matched CoT-SFT baseline

**Claim A replication (confirmatory; ran 24 Dec).**
- **Setup.** The code ran from the worktree at tag `prereg-claim-a-v1`, so it could not drift from the protocol. The pre-registered analysis script is byte-identical to the frozen one. There is one execution deviation: part of the weights was offloaded to CPU memory on the shared GPU (`docs/PREREG_CLAIM_A.md` §8). Outputs are in `outputs/analysis/prereg_claim_a/`.

Primary analysis, ER-Reason test (559 items, 135 patients; cluster bootstrap over patients, 2,000 resamples):

| Comparison (graph − free text) | κ | Difference in κ [95% CI] | Direction accuracy | Difference in direction |
|---|---|---|---|---|
| **Graph + F19 vs brief-reasoning free text (H1, H2)** | 0.507 vs 0.458 | **+0.050 [−0.015, +0.111]** | 0.732 vs 0.669 | +6.3 points [+1.8, +10.7] |
| Graph + F19 vs constrained-choice free text | 0.507 vs 0.244 | +0.264 [+0.201, +0.322] | 0.732 vs 0.476 | +25.6 points |
| Graph without F19 vs brief-reasoning free text (descriptive) | 0.391 vs 0.458 | −0.066 [−0.133, −0.002] | 0.601 vs 0.669 | −6.8 points |

- **Verdict on H1 (primary, non-inferiority, δ = 0.10):** holds. The lower bound, −0.015, is above −0.10.
- **Verdict on H2 (superiority):** does not hold; the lower bound is below 0.
- **Secondary non-inferiority, direction accuracy (δ = 5 points):** holds; its lower bound is above 0.
- **Graph secondary outcomes (F19):** link coverage 0.90, trajectory ρ 0.50, final top-1 0.61. Without F19: 0.64, 0.44 and 0.56.
- **F22 error classes (graph + F19, ER-Reason test):** unlinked 10%; linked with the wrong sign 11%; linked with the right sign 70%, of which 40 points have the exact magnitude; gold answer 0 in 9%.
  - When linked, the graph gets the sign right in 86% of items. Free text gets it right in 73% of the same items.
  - Without F19, 36% of findings are unlinked. F19 removes most of the "missing link" failure found in development.
- **SCT-Bench public (secondary, descriptive; 46 items, 21 stems; thresholds carried over from ER-Reason as pre-registered):**
  - SCT credit: graph + F19 0.405, free text 0.555, difference −0.150 [−0.268, −0.019].
  - κ: 0.198 vs 0.321, difference −0.123 [−0.275, +0.050].
  - Here 67% of findings stay unlinked, and when linked the sign agreement is 0.69 (13 items).
- **What this means.**
  - The development finding replicates on a model that played no part in developing the protocol: on ER-Reason, graph-mediated updating is non-inferior to free text, and better on direction.
  - It still does not transfer to SCT-Bench's vignettes, where the 8B graph rarely links the new finding to the asked hypothesis. This is the same pattern as both development families.
  - The paper must state the claim at that scope, as §1 and §7 of the protocol require: a protocol that transfers across models on the same item source, not across item sources.

**Matched CoT-SFT baseline (ran 24 Dec).**
- **Setup.** The same 3,144 cases as v0.1, with the same backbone revision, LoRA (r 32, α 64) and schedule (2 epochs), trained on the authors' published reasoning followed by the final diagnosis. It differs from v0.1 only in the absence of the graph. Training took 28 minutes; the mean training loss was 0.97.
- 1.9% of the training cases were veterinary, the same for every adapter (§11.1).

| System | Top-1, MCR (897) | Top-1, temporal (699) |
|---|---|---|
| Free text, untuned (`base_cot`) | 0.157 [0.134, 0.179] | 0.116 [0.094, 0.140] |
| **Free text, matched CoT-SFT** | 0.153 [0.129, 0.176] | **0.142 [0.116, 0.169]** |
| v0.1 graph | 0.132 [0.112, 0.154] | 0.127 [0.103, 0.152] |

| Paired difference (top-1) | MCR | Temporal |
|---|---|---|
| v0.1 − CoT-SFT | −0.021 [−0.048, +0.004] | −0.014 [−0.044, +0.016] |
| CoT-SFT − untuned free text | −0.004 [−0.033, +0.025] | +0.026 [−0.001, +0.051] |

- **Fine-tuning on the same cases without the graph does at least as well as v0.1.** v0.1 trails by 1.4–2.1 points; both intervals include zero, and neither excludes a loss of about 4–5 points.
- "Graph supervision costs no accuracy" is therefore not supported against the matched baseline. The defensible statement is that v0.1 is within about 2 points of it, at most 5, while adding an editable, auditable graph and a top-3.
- The paper should report this comparison as the primary accuracy control, ahead of the untuned baselines.

### 11.8 Reporting

`docs/TRIPOD_LLM.md` maps all 50 TRIPOD-LLM subitems to the repository. Items only the authors can supply: title, abstract, ethics, funding, conflicts and public involvement.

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
