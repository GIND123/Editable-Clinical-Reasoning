# Clinical alignment audit

The pipeline has to be valid from the clinician's and the patient's point of view, not only the engineering one. A model can parse, ground and mediate perfectly while reasoning in a way no clinician would accept: anchoring on one finding, never weighing alternatives, "excluding" a dangerous diagnosis without evidence, or copying a working diagnosis that was stated in the note. This document is the standing audit of those risks. It is re-run at every gate (Section 5), and its quantitative part is reproducible:

```bash
clinblueprint audit-clinical --config configs/eval/clinical_audit.yaml   # scorecard C1-C14 on any graphs
clinblueprint evaluate-public --config configs/eval/public_eval.yaml --set phase=failures   # silent misses (A4)
```

Owners: engineering (E) and the clinician co-author (C). Items marked **C** need clinical sign-off and are not closed by engineering alone.

## 1. Reference model: how clinicians reach a diagnosis

| # | Step | What a clinician does | Source |
|---|---|---|---|
| 1 | Information gathering | History (age, sex, comorbidity, medication, exposures), examination, tests; pertinent positives **and negatives** | NASEM, *Improving Diagnosis in Health Care* (2015) |
| 2 | Problem representation | An abstract one-line summary with semantic qualifiers (acute/chronic, focal/diffuse) | Bowen, *NEJM* 2006, [10.1056/NEJMra054782](https://doi.org/10.1056/NEJMra054782) |
| 3 | Hypothesis generation | A differential organised as most likely vs. can't-miss, retrieved via illness scripts | Bowen 2006 |
| 4 | Hypothesis evaluation | Compare findings with each script; weigh discriminating features; update probabilities | Pauker & Kassirer, *NEJM* 1980, [10.1056/NEJM198005153022003](https://doi.org/10.1056/NEJM198005153022003) |
| 5 | Must-not-miss | Explicitly exclude dangerous alternatives, with evidence | Croskerry, *Acad Med* 2003, [10.1097/00001888-200308000-00003](https://doi.org/10.1097/00001888-200308000-00003) |
| 6 | Debiasing | Avoid premature closure (the single most common cognitive cause of diagnostic error), anchoring, confirmation bias, diagnostic momentum | Graber et al., *Arch Intern Med* 2005, [10.1001/archinte.165.13.1493](https://doi.org/10.1001/archinte.165.13.1493); Croskerry 2003 |
| 7 | Uncertainty | Keep a working diagnosis provisional, test or treat at thresholds, safety-net | Pauker & Kassirer 1980; Alam et al., *BMC Fam Pract* 2017, [10.1186/s12875-017-0650-0](https://doi.org/10.1186/s12875-017-0650-0) |
| 8 | Communication | Explain the diagnosis and its uncertainty to the patient | NASEM 2015 |

Reporting frameworks that apply when results are written up: TRIPOD-LLM (Gallifant et al., *Nat Med* 2025, [10.1038/s41591-024-03425-5](https://doi.org/10.1038/s41591-024-03425-5)) and, for the clinician study, DECIDE-AI (Vasey et al., *Nat Med* 2022, [10.1038/s41591-022-01772-9](https://doi.org/10.1038/s41591-022-01772-9)). Case-report sources follow CARE (Gagnier et al. 2013, [10.1111/head.12246](https://doi.org/10.1111/head.12246)), which includes patient consent for publication.

## 2. Architecture mapping (audit A1, 28 Nov 2026)

| Clinical step | ClinBlueprint component | Verdict | Risk if wrong | Action |
|---|---|---|---|---|
| 1 Information gathering | `Observation` nodes: spans located in the note (exact, or near-exact with fuzzy score ≥ 90), polarity, section; ungrounded nodes removed (`checks/hard_checks.py`) | **Aligned.** Grounding forbids invented findings, the most direct patient-safety property in the design | Hallucinated finding drives a diagnosis | Keep C1 as a release gate |
| 1 Pertinent negatives | `polarity = absent`, `Rationale.premise_polarity` | **Was broken, fixed.** Drafted and silver graphs set no premise polarity, so every rationale built on a negative ("no fever argues against infection") was pruned as a polarity mismatch. DiReCT gold graphs encode no negation at all (5,062 of 5,062 observations "present") | Model can never use a negative finding; "negate" edits on negatives do nothing | Fixed in `schema/serialize.py` (`drafted_premise_polarity`) and `hard_checks.py` (only present-vs-absent is a contradiction; *uncertain* is a discounted partial match) |
| 1 Time course | Not represented | **Gap.** Onset, progression and response to treatment are major discriminators | Temporal pattern ignored | **C**: decide whether a `time` attribute is worth a schema change |
| 2 Problem representation | No dedicated node; age/sex appear only if quoted | **Partial.** Prompt v2 requires patient context first; C2 measures it | Diagnosis detached from who the patient is | **C**: decide on a problem-representation field. It would be free text, so it must not feed the readout (bypass risk) |
| 3 Differential | `Diagnosis` nodes; KG expansion for DiReCT categories; open vocabulary for case reports | **Aligned** for KG cases, **partial** for open cases (breadth depends on the drafter) | Premature closure | Prompt v2 asks for the authors' differential; C4 and C9 measure breadth and closure. Prompt v3 writes the differential *before* the evidence, as a clinician does (A4). It broadened the differential (C9 0.01) but spread the same ~6 rationales over more diagnoses, so the leading one is less thoroughly worked up (C8, C13; A4 attempt 3); v0.2 teacher prompt to require a rationale for every listed diagnosis |
| 4 Hypothesis evaluation | Rationales with supports / refutes and a strength; hard readout = log-prior + weighted evidence | **Aligned in form** (log-linear evidence accumulation, like summing log likelihood ratios). **Caveats:** strengths are not calibrated likelihood ratios; correlated findings (fever, leukocytosis, CRP) are counted as independent | Over-confidence from double-counted correlated evidence | Prompt v2 grades strength by discriminating power. Strength is graded within graphs (0.9 / 0.6 / 0.3), but its mean barely differs by evidence type (0.66–0.75; A3, A4). **C**: review strength semantics before the paper |
| 4 Base rates | `log_prior`; uniform for open categories | **Deliberate.** Case reports over-represent the unusual (publication bias; Nissen & Wynn, *BMC Res Notes* 2014, [10.1186/1756-0500-7-264](https://doi.org/10.1186/1756-0500-7-264)) | A model trained on case reports over-calls rare diagnoses (zebra bias) | Keep open priors uniform; never fit priors on case reports; report results by source; DiReCT/MIMIC stay the primary hospital-prevalence evaluation |
| 5 Must-not-miss | `MustNotMiss` nodes; clinician lists per KG category (`configs/schema/must_not_miss.yaml`, **DRAFT**) | **Aligned in design**, **partial in practice**: lists unsigned; open cases rely on the drafter | Dangerous alternative silently skipped, or ruled out in hindsight | C6 measures "excluded" items backed by evidence. Hindsight exclusion found in the silver graphs and the trained model (A4): "excluded" now needs a confirmatory-grade refutation in the training targets (`calibrate_mnm_exclusions`), and after the readout the same check (plus net evidence against the diagnosis) runs on every drafted graph (A4 attempt 3). Over-confident refutations by low-sensitivity tests remain. **C**: sign off the lists (Task 1), the 0.9 threshold and a list of tests that cannot rule out a diagnosis |
| 6 Anchoring / momentum | Leakage controls; `kg_expand` candidate pool | **Was partial, fixed for training.** 5% of MedCaseReasoning prompts state the working diagnosis ("given the clinical suspicion of foreign body aspiration…") or list it among candidates | Training on stated suspicions teaches the model to copy labels (diagnostic momentum); test accuracy is inflated | `eval/clinical_alignment.leak_type` separates *suspected / stated* (leak) from *history* (recurrence) and *negated*. Leaks are dropped from training and reported separately at test |
| 7 Uncertainty | Readout probabilities; must-not-miss `open`; hypothetical "what-if" edits | **Partial.** No "next test" output, by design (CLINICAL.md §10). The hypothetical edit mode matches the clinician's "what if" | Overconfident single answer | Report top-3 as well as top-1; model card says outputs are a differential, not a verdict |
| 7 Belief updating | SCT-style `new_finding` edits with re-reasoning | **Aligned**: this is how clinicians' belief updating is assessed | — | — |
| Corrections | Validator flags assertions contradicted by the record; a flag is not a refusal; overrides logged | **Aligned** with clinical accountability: the clinician keeps authority and the record is not infallible | Sycophancy to a wrong correction | Unchanged |
| 8 Communication | Verbaliser explains the graph to clinicians | **Out of scope for patients** | Patient-facing use of an unvalidated tool | Model card: research use; not for patient care or patient-facing use |

## 3. Patient perspective

| Concern | Status | Evidence / control |
|---|---|---|
| Invented findings | Controlled | Every finding must be located in the case text, exactly or near-exactly (C1 = 1.00 on silver graphs) |
| Dangerous diagnosis missed | Partly controlled | Must-not-miss nodes; C6; failure analysis on held-out cases (A4, `eval/failure_analysis.py`): class-level *silent misses* of time-critical diagnoses, and *false exclusions* (the true diagnosis marked "excluded"), both reported on the model card. A must-not-miss check after the readout keeps an item "excluded" only with decisive evidence (false exclusions 32 → 19 of 1,630, A4 attempt 3); clinician lists still DRAFT |
| Wrong correction accepted | Controlled by design | Validator + logged overrides; measured by ClinEdit-Faith non-sycophancy |
| Privacy and consent | Controlled | Public weights are trained **only** on published case reports whose *article* licence is CC BY / CC0 (checked per article, A5). Journals generally require case reports to be de-identified and published with patient consent (CARE). No MIMIC, DiReCT or ER-Reason text reaches public weights: enforced in code (`compliance.guard.assert_public_release`) |
| Representativeness | Monitored | Case reports skew by journal, country, specialty and toward the unusual. Age, sex and specialty are extracted for every PMC case (ICD-10 chapter too, but it proved unreliable and is not reported, A2); journal round-robin sampling caps any one journal's share; held-out results are reported by sex and age band |
| Over-diagnosis (zebras) | Mitigated, not solved | Uniform open priors; stratified reporting; hospital-note evaluation remains the primary clinical test |
| Over-trust | Mitigated | Outputs are a differential with evidence; model card states limitations and intended use |

## 4. What is real and what is synthetic

The user requirement was explicit: do not rely on synthetic data. Every training example is anchored to a real published patient.

| Component | Source | Kind | Control |
|---|---|---|---|
| Case text (input) | MedCaseReasoning `case_prompt` | Real case, condensed by the dataset authors | Leak classification; PMCID-level de-duplication; public training uses only CC BY articles (A5) |
| Case text (input) | **PMC-CR** (new): CC BY / CC0 PMC case reports via Europe PMC | Real, **verbatim** author text cut before the diagnostic moment | String and LLM leakage checks (`data/pmc_cases_build.py`) |
| Final diagnosis | Published article | Real (LLM-extracted for PMC-CR) | Must not appear in the input |
| Clinician reasoning | Authors' discussion | Real, extracted | PMC-CR keeps only statements whose quote is found verbatim in the article |
| Reasoning graph (training target) | Local teacher (Qwen3.8-27B) from case + authors' reasoning + final diagnosis | **Derived ("silver")**, not physician-authored | Grounding, premise checks, final diagnosis must match and be supported; scorecard C1–C12; clinician audit of 100 (Task 2, **C**) |
| Temporal test set | PMC-CR first published ≥ 1 Jul 2025 | Real; after the backbone's release (29 Apr 2025) | Contamination-free by construction for the student backbone |
| Benchmark edits | Program-generated from graphs | Synthetic by construction | Clinician verification sample (Task 3, **C**) |
| Verbaliser targets | Template renderings of the graph | Synthetic by design (faithful by construction) | — |
| Toy fixtures | `tests/fixtures` | Synthetic | Never used for training |

## 5. Audit schedule

| Gate | When | Checks |
|---|---|---|
| A1 Architecture | Before data build | Section 2 mapping |
| A2 Data | After harvest and case extraction | Licences, leakage, journal concentration, demographics, specialty and ICD-10 mix |
| A3 Silver graphs | After the teacher run | Scorecard on silver graphs; manual review of a sample; clinician Task 2 (**C**) |
| A4 Trained model | After each training run | Scorecard on model-drafted graphs for held-out cases; failure analysis of dangerous misses |
| A5 Release | Before any public upload | Model-card claims checked against evidence; C1 and C10 gates; public-data guard |
| A6 Procedure review | After each released model | Step-by-step comparison with the clinical procedure; where accuracy is lost; medical validity of links; readout logic; safety-list coverage ([NMI_GAP_ANALYSIS.md](NMI_GAP_ANALYSIS.md)) |

## 6. Scorecard indicators

Definitions are in `src/clinblueprint/eval/clinical_alignment.py`. The targets are engineering proposals for the clinician co-author to revise (**C**).

| Id | Indicator | Clinical meaning | Target |
|---|---|---|---|
| C1 | Grounding | No invented findings | ≥ 0.95 (gate) |
| C2 | Context anchoring | Age or sex stated | ≥ 0.90 |
| C3 | Pertinent negatives used | Absent findings carry weight | ≥ 0.40 |
| C4 | Differential (≥ 2 terminal diagnoses) | Alternatives weighed | ≥ 0.80 |
| C5 | Disconfirmation (≥ 1 refuting rationale) | Counter-evidence considered | ≥ 0.60 |
| C6 | Must-not-miss "excluded" items cite evidence | No unjustified exclusion | ≥ 0.70 |
| C7 | Evidence types behind the leading diagnosis | Integration of history, exam, tests | ≥ 2.0 |
| C8 | Leading diagnosis has ≥ 2 supporting findings | Not anchored on one feature | ≥ 0.70 |
| C9 | Premature closure (rationales target one diagnosis only) | Should be rare | ≤ 0.10 |
| C10 | Answer leak in input (*suspected* or *stated*) | Must be absent from evaluation inputs | 0 (gate) |
| C11 | Readout top-1 / top-3 agreement with the reference | Reported | — |
| C12 | Authors' reasoning statements echoed by rationale claims | Fidelity to clinician reasoning | Reported |
| C13 | The leading diagnosis has a supporting finding that supports no alternative | Compare-and-contrast: what distinguishes the leading diagnosis | ≥ 0.60 |
| C14 | Share of stated findings used as premises | Data gathered and actually integrated | ≥ 0.60 |

## 7. Audit log

### A1: architecture (28 Nov 2026)

Findings and actions taken in this change:

1. **Pertinent negatives were unusable** in drafted and silver graphs (missing `premise_polarity`, strict equality in the premise check). Fixed in the parser and the premise check. Negating a pertinent negative now removes the rationale that relied on it, and confirming a hedged finding restores its full weight.
2. **The teacher prompt did not ask for clinical structure.** Prompt v2 (`models/prompts.py`, `PROMPT_VERSION = "v2"`) asks for patient context first, pertinent negatives, the authors' full differential, refuting evidence for every excluded alternative, strength graded by how discriminating a finding is, and must-not-miss items with evidence. The drafter prompt was updated to match.
3. **Post-diagnostic results were leaking into training targets.** The authors' reasoning often quotes the biopsy or culture that settled the case, which is absent from the pre-diagnostic text. The grounding check already removes such observations (it works as a leakage firewall). Prompt v2 rule 5 now tells the teacher that later results were not yet available, so alternatives excluded only by them stay open. Silver keep rate rose from 60% to 96% (pilot, n = 120) without relaxing grounding.
4. **The silver filter rejected a graph for a single paraphrased observation** even when grounding was ≥ 0.8. Grounding is now judged only by its rate, plus a new rationale-survival rule (≥ 70% of the teacher's rationales must survive the checks).
5. **Public-release guard.** Training with `release: public` refuses any record whose provenance is not public or whose dataset or licence is outside the allow-list.

### A2/A3 preview: pilot silver graphs (28 Nov 2026, n = 115 kept of 120)

| C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | Top-3 | C12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 1.00 | 0.50 | 1.00 | 0.83 | 0.95 | 2.05 | 0.89 | 0.01 | 0.05 → handled | 0.98 | 0.66 |

* **Leakage in the source dataset.** Six of 115 MedCaseReasoning prompts mention the final diagnosis. On review: two state the working diagnosis or list it among candidates (true leaks); one is an imaging impression ("lesions suggestive of hemangiomas"); two are recurrences of a known disease; one is a negated exposure ("no known tuberculosis exposure"). Leak types are now classified, *suspected* and *stated* leaks are dropped from training, and test metrics are reported with and without them.
* **Strength is nearly uniform across evidence types** (mean 0.63–0.68 for symptoms, exam, labs, imaging and pathology). The readout therefore behaves close to a count of findings. This is acceptable for mediation experiments but not a calibrated probability. **C**: decide whether to supervise strength (for example from published likelihood ratios) before claiming calibrated probabilities.
* Graphs are compact (median 12 observations, 6 rationales, 5 diagnoses, 2 must-not-miss), which keeps the clinician-facing view readable.

### A3 (partial): MedCaseReasoning silver graphs, n = 544, and manual review (28 Nov 2026)

| C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C13 | C14 | Top-1 | Top-3 | C12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 1.00 | 0.50 | 1.00 | 0.82 | 0.92 | 2.12 | 0.87 | 0.004 | 0.84 | **0.48** | 0.83 | 0.97 | 0.64 |

Manual review of random graphs, read as a clinician would:

* **Honest pre-diagnostic uncertainty (good).** A 49-year-old man with painless haematuria, atypical urothelial cells and a bladder-wall mass: the graph ranks urothelial carcinoma first (0.40) and the published diagnosis, bladder amyloidosis, second (0.29), and flags systemic AL amyloidosis as *not addressed*. That is the correct reasoning *before* the biopsy. Many case-report diagnoses are defined by histology that the input deliberately withholds. **Top-3 is therefore the clinically meaningful accuracy; top-1 against the published diagnosis understates appropriate reasoning.** The model card states this.
* **Flat differential (weak).** A 28-year-old woman with ascites and peritoneal nodules: seven diagnoses, all supported by the same two imaging findings at strength 0.3. The graph does not use the findings a clinician would (a young woman with raised CA-125 points toward an ovarian origin; a negative AFP argues against a germ-cell tumour). New indicators C13 and C14 measure this: most graphs do contain a discriminating finding (C13 = 0.84), but only about half of the listed findings are used (C14 = 0.48).
* **Presentation risk.** Negated spans carry polarity *absent* in NegEx style ("non-smoker" [absent] means "smoking: absent"). A clinician reading "non-smoker (absent)" could misread a double negative. **C**: the clinician view should render the normalised meaning ("smoking: absent").
* **Answer leaks.** 27 of 544 inputs (5%) state or list the published diagnosis (16 *suspected*, 11 *stated*). These are removed from public training by `drop_answer_leaks`.

Actions: report top-3 alongside top-1 everywhere; C14 is a known v0.1 limitation, and teacher prompt v3 will require every listed finding to be used or omitted; the double-negative rendering is fixed in the verbaliser template (`training/examples.finding_text`), which also now reports readout values as "relative support", not percentages, with a note that they are not calibrated probabilities; the interactive clinician view remains on the backlog.

### A2: PMC-CR harvest (28 Nov 2026)

| Pool | Published | Searched | Kept (one patient, one case section, discussion) | Journals | Largest journal share | Licence |
|---|---|---|---|---|---|---|
| Training pool | Jan 2015 – Jun 2025 | 10,080 | 6,788 | 778 | 1.7% (Cureus) | CC BY (all) |
| Temporal test pool | Jul 2025 – Oct 2026 | 2,400 | 1,738 | 343 | 2.5% | CC BY (all) |

* All 14,489 MedCaseReasoning PMCIDs were excluded at search time.
* Rejections are structural: no recognisable case section (2,390 + 468), case series or several patients (462 + 128), no discussion (382 + 34). Excluding multi-patient reports keeps one patient per record, so grouping keys and leakage controls stay valid.
* Journal round-robin sampling worked: in unrestricted PMC case-report searches a few high-volume journals dominate, but here no journal exceeds 2.5%.
* **Licence cross-check against PubMed** (6 random training articles, PubMed copyright records): the 3 with PMC licence metadata are CC BY 4.0 ([10.1016/j.bjorl.2015.06.002](https://doi.org/10.1016/j.bjorl.2015.06.002), [10.1186/s12902-019-0335-x](https://doi.org/10.1186/s12902-019-0335-x), [10.1016/j.ajoc.2023.101980](https://doi.org/10.1016/j.ajoc.2023.101980)); the other 3 have no PubMed licence field but carry a CC BY 4.0 licence URL in the article XML or are in a CC BY-only journal ([10.1186/s13005-021-00300-3](https://doi.org/10.1186/s13005-021-00300-3), [10.15586/jkcvhl.v10i4.299](https://doi.org/10.15586/jkcvhl.v10i4.299), [10.3389/fnut.2024.1404842](https://doi.org/10.3389/fnut.2024.1404842)). No contradiction found.
* Pilot extraction (8 articles): correct exclusion of an anaesthesia-technique report (diagnosis known), a two-patient report, and a case whose early text names the diagnosis; cut points fall immediately before the decisive test (EMG, blood culture identification, operative finding); 100% of reasoning quotes verified. One pre-operative note ("…possible fallopian tube detorsion") hints at the answer without naming it, which is why the LLM leak judge runs as a second layer. Specialty labels are approximate (tube torsion was labelled gastroenterology) and are used only for stratified reporting.

### A2 (continued): PMC-CR case building, first 1,465 training articles (28 Nov 2026)

| Outcome | Share |
|---|---|
| Kept before the LLM leak judge | 56.9% |
| Not a diagnostic case (treatment, technique or outcome report) | 27.1% |
| More than one patient | 7.5% |
| Diagnosis visible in the input (string checks) | 4.6% |
| No identifiable diagnostic moment / too little before it | 3.8% |

* Kept inputs are verbatim author text (median 2,262 characters). The median share of reasoning quotes verified in the article is 100%. Sex is balanced (male 435, female 394).
* **Unreliable extracted field: ICD-10 chapter.** Spot-checking the most frequent chapter ("Mental and behavioural disorders", 118 of 833) showed that most were cancers (breast, tonsillar, gastric, neuroblastoma) that should be "Neoplasms". The error is systematic, probably a constrained-decoding artefact with long enumeration strings. The field is excluded from all reporting. Specialty labels, checked in the same sample, are plausible and kept for stratified reporting only.
* **"Not a diagnostic case" exclusions checked** (14 random): all are reports about treatment, technique, anaesthetic management or complications of a known condition (e.g. "Rituximab followed by belimumab controls severe lupus nephritis…", "Management of a parturient with mast cell activation syndrome…"). Excluding them keeps training on cases where reaching the diagnosis was the clinical problem.
* **Operational incident.** The teacher server stopped once with a CUDA launch timeout: the GPU also drives the desktop, and the display watchdog killed a long kernel. The server now runs under a supervisor that restarts it, with smaller per-step batches. Clients retry for about 5 minutes and never cache server errors as results, so no case was lost or silently marked as failed.

### A2 (final): PMC-CR splits (28 Nov 2026)

| Split | Cases | Journals | Published | Female / male | Child / adult / 65+ (unstated) | Median input |
|---|---|---|---|---|---|---|
| Train | 2,303 (of 5,000 extracted) | 472 | 2015–2025 (about 150–250 per year) | 1,038 / 1,254 | 295 / 1,305 / 434 (269) | 2,177 characters |
| Temporal test | 733 (of 1,738) | 212 | Jul 2025 – Oct 2026 | 332 / 392 | 123 / 381 / 167 (62) | 2,640 characters |

* **The LLM leak judge removes about a fifth of string-passing cases** (602 train, 229 test). A random sample of 12 judged leaks were all genuine: abbreviations the string checks cannot match ("ALL" for B-ALL, "EMAP"), decisive results left before the cut (a positive monospot test, diagnostic "fried-egg" histology, a pathogenic variant), and stated suspicions ("suggestive of metastatic choriocarcinoma"). Because string checks alone are not enough, the same judge now also screens MedCaseReasoning test (for the leak-free evaluation subset) and the MedCaseReasoning training cases (`leak_verdicts` in the training config).
* **No near-duplicates** between PMC-CR train and any evaluation case, or between the temporal test and any training case (MinHash, Jaccard ≥ 0.6, against all 13,092 MedCaseReasoning training cases too).
* Males are slightly over-represented in train (54%). Children are 13% of train and 17% of test. Evaluation reports results by sex and age band.
* **MedCaseReasoning test leaks, LLM-judged:** 80 of 897 (8.9%), against 29 found by the string checks alone. Examples: "A Brucella Coombs test on serum returned positive at >1/1280" (diagnosis brucellosis), "a provisional diagnosis of a radicular cyst … was made", "ectopic germinoma" listed in the differential. Accuracy on the full test set therefore includes about 9% of cases where the input gives the answer away. Published MedCaseReasoning numbers include these. Our reports give the leak-free subset (n = 817) alongside the full set.

### A3 (partial): PMC-CR silver graphs, n = 815 kept of 869 (keep rate 94%) (28 Nov 2026)

| Source | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C13 | C14 | Top-1 | Top-3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PMC-CR (verbatim input) | 1.00 | 0.99 | 0.56 | 0.95 | 0.84 | 0.97 | 2.44 | 0.90 | 0.04 | **0.00** | 0.92 | 0.54 | 0.90 | 1.00 |
| MedCaseReasoning (condensed input) | 1.00 | 1.00 | 0.50 | 1.00 | 0.82 | 0.92 | 2.12 | 0.87 | 0.004 | 0.05 | 0.84 | 0.48 | 0.83 | 0.97 |

* Verbatim author text gives the teacher more to work with: more evidence types behind the leading diagnosis (2.44 vs 2.12), more pertinent negatives, more often a discriminating finding, and zero answer leaks (the PMC-CR build's string and LLM leak controls).
* Supporting strengths differentiate a little more by evidence type (pathology/microbiology 0.75, labs 0.73, history 0.66), still a narrow range.
* PMC-CR differentials are smaller (median 3 diagnoses, 1 must-not-miss item), because they follow the authors' quote-verified alternatives rather than MedCaseReasoning's longer lists.


### A3 (final): silver graphs used for training (28 Nov 2026)

| Source | Graphs kept | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C13 | C14 | Top-1 | Top-3 | C12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PMC-CR train | 2,160 of 2,303 (94%) | 1.00 | 0.99 | 0.57 | 0.94 | 0.83 | 0.97 | 2.45 | 0.91 | 0.04 | 0.00 | 0.93 | 0.53 | 0.91 | 1.00 | 0.55 |
| MedCaseReasoning train | 2,345 of 2,546 (92%) | 1.00 | 1.00 | 0.51 | 1.00 | 0.85 | 0.94 | 2.18 | 0.87 | 0.005 | 0.06 | 0.85 | 0.49 | 0.85 | 0.98 | 0.65 |

* The training gate (C1 ≥ 0.95, C4 ≥ 0.80, C9 ≤ 0.10 for every source) passed. C14 (share of stated findings used as premises) stays below its 0.60 target in both sources. This is a known v0.1 limitation, listed on the model card.
* PMC-CR rejections were for a final diagnosis that the graph did not support (74), a mismatched final diagnosis (32), too few rationales surviving the checks (66) and low grounding (46). Cases can fail more than one check.
* The LLM leak judge flagged 224 of the 2,345 MedCaseReasoning silver inputs (9.6%). These, and the string-detected *suspected*/*stated* leaks, are excluded from training.
* A 100-graph clinician review sheet (half from each source, with the case text, the authors' reasoning, the graph, the readout and automatic flags) is in `outputs/audit/clinician_review/silver_audit.csv` (**C**, Task 2; packet `task2_silver` in the sign-off app, `clinician/signoff/`).

### A5 (part 1): article licences (28 Nov 2026)

**Finding.** The MedCaseReasoning dataset card states MIT, but that covers the dataset, not the case reports it redistributes. These come from the whole PMC Open Access subset. Looked up per article (Europe PMC, with the NCBI PMC OA service as fallback; `scripts/data/check_article_licences.py`), the 2,345 MedCaseReasoning training articles with silver graphs are:

| Licence | Articles | Share |
|---|---|---|
| CC BY | 1,116 | 47.6% |
| CC BY-NC-ND | 608 | 25.9% |
| CC BY-NC | 428 | 18.3% |
| CC BY-NC-SA | 186 | 7.9% |
| CC BY-ND | 4 | 0.2% |
| Not found | 3 | 0.1% |

Non-commercial, no-derivatives and share-alike terms are not compatible with weights released under Apache-2.0. Whether trained weights are an adaptation of their training text is unsettled in law, so we take the conservative reading.

**Actions.**
1. The first training run, which used MedCaseReasoning at the dataset level, was stopped at step 28 of 696 and discarded. Nothing from it was released.
2. Public training now keeps a case only if its *article* licence is CC BY or CC0 (`licence_files` and `require_article_licence: true` in `configs/train/sft_public_qwen3_4b.yaml`; `training/sft.filter_by_article_licence`). Cases with an unknown licence are dropped. `compliance.guard.assert_public_release(..., require_licence=True)` refuses any record without an allow-listed article licence. The licence is written into the per-case attribution manifest.
3. The public model's training set: **3,144 cases**, 984 MedCaseReasoning (CC BY) and 2,160 PMC-CR (CC BY), after removing 1,229 non-CC-BY articles and 132 answer leaks (64 by string, 68 by the LLM judge).
4. Evaluation on the full MedCaseReasoning test set is unaffected: it reports aggregate metrics and does not redistribute text. The clinician review sheet stays internal.
5. Regression test: `tests/test_public_data_and_alignment.py::test_article_licence_filter_fills_and_drops`.

### A4 (attempt 2, not released): trained model on held-out cases (28 Nov 2026)

Held-out sets: MedCaseReasoning test (n = 897; published up to April 2025, so possibly in the backbone's pre-training data) and the PMC-CR temporal hold-out (n = 733, first published July 2025 to October 2026). Greedy, JSON-schema-guided decoding; 95% case-level bootstrap intervals.

| System | Test set | Parse rate | Top-1 | Top-3 |
|---|---|---|---|---|
| ClinBlueprint (attempt 2) | MedCaseReasoning | 0.740 | 0.113 [0.092, 0.134] | 0.163 [0.138, 0.186] |
| ClinBlueprint (attempt 2) | PMC-CR temporal | 0.844 | 0.147 [0.123, 0.171] | 0.192 [0.165, 0.220] |
| Qwen3-4B, same graph prompt | MedCaseReasoning | 1.000 | 0.110 [0.090, 0.129] | 0.163 [0.139, 0.186] |
| Qwen3-4B, same graph prompt | PMC-CR temporal | 0.940 | 0.079 [0.060, 0.098] | 0.130 [0.105, 0.153] |
| Qwen3-4B, chain of thought | MedCaseReasoning | 1.000 | 0.157 [0.134, 0.179] | – |
| Qwen3-4B, chain of thought | PMC-CR temporal | 1.000 | 0.121 [0.098, 0.146] | – |

Findings, read as a clinician would:

1. **Engineering failure: runaway rationales.** 233 of 897 and 114 of 733 outputs hit the 4,096-token limit; 232 of the 233 were cut inside the rationales. The drafter repeated one rationale with an incrementing target ("Negative serum antibodies for AQP4 and MOG argue against these specific autoimmune etiologies" → D46, D47, D48 …; median 49 rationales with 4 distinct claims), pointing at diagnoses it never listed. Cause: the v2 order put rationales *before* the differential, so nothing bounded the targets, and greedy decoding (which the Qwen3 model card warns can repeat endlessly) did the rest. The first 77 drafts had all parsed only because short outputs finish first: early spot checks are biased, so parse rates are now read only at the end of a run.
2. **The same place was clinically misaligned.** A clinician lists the hypotheses, then tests each against the findings (Section 1, steps 3–4). v2 asked for evidence links to diagnoses not yet named. Its documented reason ("commit to evidence before naming a conclusion") did not hold in practice: the rationale claims already named the diagnosis ("consistent with a craniopharyngioma", target D1). The order does not affect faithfulness, because the ranking is computed from the rationales either way.
3. **Accuracy is low for every system, and answers are lost in hypothesis generation, not in the readout.** Among graphs that parsed, the published diagnosis was outside the top 3 in 518 (MedCaseReasoning) and 478 (temporal) cases, and was named elsewhere in the graph in only 17 and 22 of them. Fine-tuning helped on the contamination-free temporal set (top-1 +6.8 points against the same prompt untuned, 95% CI +4.1 to +9.6) but not on MedCaseReasoning (+0.2, −2.3 to +2.7). For context only (different protocol): the MedCaseReasoning authors report 48–65% for frontier reasoning models with 10 sampled answers (Wu et al., arXiv:2505.11733).
4. **Patient safety: hindsight exclusion.** The fine-tuned model listed 1.4–1.6 must-not-miss items per graph and marked 76–80% of them "excluded"; untuned, 3.0 per graph with 19–20% excluded. It marked the published diagnosis itself "excluded" in 43 of 1,630 cases (untuned: 20). The silver graphs taught this. The teacher knew the final diagnosis, so 60–73% of its must-not-miss items were "excluded", some on weak grounds: "normal procalcitonin argues against bacterial meningitis" (0.8) in a case of cryptococcal meningitis, or "absence of immunocompromise argues against TB uveitis" (0.6). A clinician keeps such diagnoses open, treating empirically where needed, until a decisive result.
5. **Time-critical diagnoses.** In the 115 held-out cases whose published diagnosis is an emergency, the fine-tuned model named a diagnosis of the same emergency class in 46–54% (untuned 57–61%) and silently missed the class in 57 (untuned 47; 54 and 45 with the class matching corrected in attempt 3). A strict entity match overstates the danger: "amoxicillin-induced myocarditis" for nonrheumatic myocarditis, or meningitis variants for HSV encephalitis, are subtype near-misses a clinician would act on. The failure analysis now separates them. Genuine silent misses included serotonin syndrome, neuroleptic malignant syndrome, TTP and HLH.
6. **Structure was good.** C1 0.998–0.999, C3 0.60–0.61, C4 0.92–0.96, C5 0.81–0.86, C9 0.035–0.055, C13 0.87–0.93; C14 0.47 (below target, as in the silver graphs). C10 = 0.051 on MedCaseReasoning test reflects that dataset's known input leaks (the leak-free subset is reported). Strength is graded (0.9 / 0.6 / 0.3; about 5% of graphs use a single value), so the earlier "nearly uniform" finding concerns the mean by evidence type, not strength within a graph.

Actions:
1. **Prompt v3 order**: findings → differential → rationales → must-not-miss, in the JSON schema, the training targets and the drafter prompt. Arrays are bounded above the largest training graph (`GRAPH_BOUNDS`), so a residual loop ends in a parsable graph.
2. **Must-not-miss calibration** of the training targets: "excluded" only with a refuting rationale of strength ≥ 0.9 that outweighs any support, otherwise "open" (1,332 of 3,279 exclusions; targets become 58% open, 41% excluded). The drafter prompt states the same rule, so the untuned comparison receives it too. **C**: confirm the threshold.
3. **Failure analysis** reports class-level silent misses, near misses, false exclusions and must-not-miss behaviour; the release card shows them.
4. Attempt 2 is archived (`outputs/sft/public_qwen3_4b_v0_1.run2_v2order`, `outputs/eval/public_v0_1.run2_v2order`) and was not released; the release gate refused it on parse rate.
5. Attempt 3 retrains with the same data and hyperparameters.

### A4 (attempt 3, released as v0.1): trained model on held-out cases (28 Nov 2026)

Same test sets and protocol as attempt 2. Drafter prompt v3 for both graph systems. Must-not-miss figures are after the must-not-miss check (finding 5) unless marked "drafted".

| System | Test set | Parse rate | Top-1 | Top-3 |
|---|---|---|---|---|
| ClinBlueprint (attempt 3) | MedCaseReasoning | 1.000 | 0.130 [0.110, 0.152] | 0.205 [0.178, 0.231] |
| ClinBlueprint (attempt 3) | PMC-CR temporal | 0.995 | 0.124 [0.101, 0.147] | 0.187 [0.160, 0.216] |
| Qwen3-4B, same graph prompt | MedCaseReasoning | 0.992 | 0.119 [0.099, 0.141] | 0.202 [0.175, 0.227] |
| Qwen3-4B, same graph prompt | PMC-CR temporal | 0.865 | 0.087 [0.068, 0.109] | 0.165 [0.139, 0.191] |
| Qwen3-4B, chain of thought | MedCaseReasoning | 1.000 | 0.157 [0.134, 0.179] | – |
| Qwen3-4B, chain of thought | PMC-CR temporal | 1.000 | 0.121 [0.098, 0.146] | – |

Findings:

1. **The loop is gone.** With schema-guided decoding, 0 of 897 and 4 of 733 outputs reached the token limit (attempt 2: 233 and 114). With plain greedy decoding and no schema (the model card's transformers example; first 300 cases of each set), 14 and 9 reached the limit and 4 more had JSON syntax slips (`"text">"`), so 94% and 97% parsed (`configs/eval/public_eval_unguided.yaml`, phase `usability`). The student writes the v3 order unguided, and the transformers example reproduced the vLLM greedy output exactly on a test case. Against the untuned model with the same prompt, top-1 rose by 1.1 points on MedCaseReasoning (95% CI −1.2 to +3.3) and 3.7 on the temporal set (+0.8 to +6.4). The untuned chain-of-thought answer is still higher on MedCaseReasoning top-1 (0.157); that set may be in the backbone's pre-training data.
2. **The clinician's order broadened the differential but thinned the work-up.** On the cases parsed in both attempts (664 and 617):
   - Premature closure (C9) fell from 0.03–0.06 to 0.01.
   - The same number of rationales (median 6) now covers more diagnoses (median 4 → 5 and 3 → 4).
   - As a result, the leading diagnosis less often had two supporting findings (C8 0.88–0.92 → 0.76–0.79), a discriminating finding (C13 0.87–0.92 → 0.72–0.77) or two evidence types (C7 2.3 → 1.8–2.0, below target).
   - Accuracy on these cases fell: top-1 −1.5 points on MedCaseReasoning (−4.4 to +1.4) and −3.7 on the temporal set (−6.8 to −0.3). The overall gain on MedCaseReasoning comes from the 233 cases attempt 2 could not parse.

   A clinician tests every listed hypothesis, the leading one most thoroughly. The silver graphs, written evidence-first by the teacher, do not.
3. **Hindsight exclusion reduced; the rule was learnt.** As drafted, 49–54% of must-not-miss items were "excluded" (attempt 2: 76–80%). 90–92% of the drafted exclusions meet the training targets' decisive-refutation rule, against 1–3% for the untuned model.
4. **"Excluded" yet ranked first.** Of the drafted exclusions that met the rule, 587 of 1,319 named a diagnosis in the readout's top 3, 45 of them ranked first. For example, neuroleptic malignant syndrome was ranked first and marked excluded. Membership of the top 3 is not a sound test, because in a short differential a refuted diagnosis can still come third. The check therefore uses the readout's own arithmetic.
5. **Must-not-miss check after the readout** (new; `checks.hard_checks.calibrate_mnm_exclusions(G, 0.9, readout=...)`). An item is "excluded" only if a refutation of strength ≥ 0.9 outweighs any support and the summed evidence argues against the diagnosis. Otherwise it is "open".
   - Applied to every graph system in the evaluation and described on the model card.
   - It set 14–15% of the fine-tuned model's exclusions and 97–99% of the untuned model's to "open". After the check, 41–47% of the fine-tuned model's items remain excluded (untuned: under 1%).
   - False exclusions of the published diagnosis fell from 32 to 19 of 1,630 (untuned: 74 to 0).
   - It changes no ranking.
6. **What the check cannot catch: over-confident refutations.** The remaining false exclusions grade tests of low sensitivity as decisive:
   - "Anergic tuberculin and negative QuantiFERON … exclude tuberculous peritonitis" (published diagnosis: peritoneal tuberculosis).
   - "Hypercellular marrow without abnormal cells argues against lymphoma" (intravascular large B-cell lymphoma).
   - "The presence of lepromatous bacilli argues against Lucio phenomenon" (factually wrong).

   Strength is the model's own claim. **C**: a list of tests that cannot rule out a given diagnosis would let a check discount such refutations.
7. **Time-critical diagnoses** (n = 54 + 61). The class matching was corrected before scoring: abbreviations such as HLH and IE are recognised, a label may belong to several classes ("IE complicated by embolic stroke"), and chronic namesakes such as pachymeningitis are removed. All figures here, including attempt 2's, use the corrected matching.
   - Silent class misses: 42 of 115 (attempt 2: 54; untuned with the same prompt: 42).
   - The fine-tuned model lists 1.6–1.8 must-not-miss items per graph (untuned: 6.5, many of them symptoms such as "abdominal pain").
   - It flagged the published emergency as a must-not-miss item in 7–11% of time-critical cases (untuned: 33–37%).
8. **Structure.**
   - C1 0.998–0.999.
   - C3 0.54–0.56 (untuned 0.03–0.05: the untuned model barely uses pertinent negatives).
   - C4 0.96–0.97.
   - C5 0.75–0.80.
   - C9 0.007–0.015.
   - C14 0.43 (below target).

Actions:
1. Release attempt 3 as v0.1. The gates pass (parse 1.000 and 0.995; raw grounding 0.999 and 0.998) and the card's claims were checked (A5 part 2).
2. v0.2, teacher prompt v3, written in v3 order:
   - Every listed diagnosis gets at least one rationale for or against it.
   - The leading diagnosis gets at least two independent findings, including a discriminating one.
   - Every listed finding is used or left out (C7, C8, C13, C14).
3. v0.2 training targets: apply the net-evidence rule as well, as at inference.
4. **C**: confirm the time-critical list and the namesake removals, the low-sensitivity test list and the 0.9 threshold. Set how many must-not-miss items to expect per presenting problem (Task 1). The fine-tuned model's lists are short.

### A5 (part 2): model-card claims checked against evidence (28 Nov 2026)

The card is generated from the run summary, the evaluation report and the failure analysis (`scripts/release/push_public_model.py`). Its fixed text was checked claim by claim:

| Card claim | Evidence | Status |
|---|---|---|
| Real published patients only; no synthetic or credentialed data | `compliance.guard.assert_public_release` on every training record; the release script re-checks the manifest (datasets `medcasereasoning`, `pmc_cr` only) | Verified |
| Every training case has a CC BY / CC0 *article* licence | Per-article lookup (part 1); `require_article_licence: true`; the release script refuses any other licence | Verified: 3,144 of 3,144 CC BY |
| Attribution for every case | The manifest had PMCID, title, journal, date, licence and link for all cases, but no authors, DOI or PMID for the 984 MedCaseReasoning cases. These are now filled from Europe PMC (`scripts/data/fetch_article_attribution.py`, blanks only); 7 author lists, 76 DOIs and 34 PMIDs remain missing, and the card says so | **Fixed** |
| "Findings quoted verbatim" | Grounding accepts exact, case/whitespace-insensitive or near-exact (fuzzy ≥ 90) matches (`checks.hard_checks.ground_observation`) | **Reworded**: "quoted from the case", "cannot be found in the case text" |
| "Kept only if every finding is a verbatim quote" | `data.silver.quality` removes unlocated findings and keeps a graph with ≥ 80% located, ≥ 2 left, the published diagnosis matched and supported, ≥ 70% of rationales surviving | **Reworded** to the actual rule |
| "Peer-reviewed case reports" | Not verifiable per article | **Reworded**: "journal case reports archived in PubMed Central" |
| Change notice (CC BY) | MedCaseReasoning inputs are the dataset authors' condensed presentations; only PMC-CR text was cut by this pipeline | **Reworded** per source |
| Temporal hold-out is after the backbone's release | Harvest window starts 1 Jul 2025; Qwen3 was released 29 Apr 2025 | Verified |
| Leak-free subset | String checks and the LLM leak judge (MedCaseReasoning test: `leak_verdicts`; PMC-CR: leaky cases dropped at build) | Verified |
| Must-not-miss calibration counts | `sft_summary.json` → `data_report.mnm_exclusions` | Verified: 1,332 of 3,279 |
| Base model revision | Pinned in the released `adapter_config.json` (`revision`) and `prompt_template.json` | Verified |
| Code, readout and editing tools at the GitHub link | The pushed repository predated prompt v3 and the pertinent-negative premise fix, so its checks pruned rationales built on absent findings | **Done (E)**: merged into `main` on 30 Nov 2026 (pull request #1, merge commit `a324976`). The card states the code date behind its results |
| Must-not-miss figures and the check described under *How to use* | `calibrate_mnm_exclusions(..., readout=...)` in `public_eval.score_case` for every graph system (`mnm_exclusion_min_strength: 0.9` in `configs/eval/public_eval.yaml`); accuracy identical with and without it (checked) | Verified |
| `inference_example.py` runs as published | Run from the staged release folder (offline, local paths) on a temporal test case: valid graph, output identical to vLLM greedy decoding, grounding 1.0 after the checks | Verified |
| Plain greedy decoding fails on 3–6% of cases | `usability_unguided.json` (first 300 cases of each test set), rendered on the card | Verified |
| Results, scorecard, dangerous misses, subgroups | Rendered from the report files, never typed | Generated |

**Published** 28 Nov 2026 as [GOVINDFROM/ClinBlueprint-4B-PMC-v0.1](https://huggingface.co/GOVINDFROM/ClinBlueprint-4B-PMC-v0.1) (public, first commit `ca92b267ff12`). The uploaded adapter's SHA-256 matches the trained adapter. The published `inference_example.py`, downloaded and run without a token as an anonymous user would, reproduced the local output exactly.

### A6: clinical-procedure review and NMI gap analysis (30 Nov 2026)

The released v0.1 outputs were checked step by step against the clinical procedure (Section 1), without retraining. Full tables, fixes F1–F17 and the plan are in [NMI_GAP_ANALYSIS.md](NMI_GAP_ANALYSIS.md); scripts are in `scripts/analysis/`. Figures marked † were graded by the local judge model and need clinician confirmation (F17, **C**).

1. **Hypothesis generation is the main failure.** The published diagnosis is anywhere in the differential in 26% of cases. When present, the readout ranks it first about half the time (0.50 and 0.48; untuned 0.43 and 0.37). Fine-tuning improved ranking, not generation.
2. **Evidence links:** 62–70% are medically sound†, against 87% in the training targets. Refutations are the weakest (34–42% not correct), mostly negative tests treated as rule-outs. Strength is defined only for ruling in, so no rule ties rule-out strength to test sensitivity. No hard check tests the medical truth of a link.
3. **Readout logic.**
   - A diagnosis is written twice, and its evidence counted twice, in 10–16% of graphs.
   - The top two scores tie in 11–14%.
   - Probabilities are overconfident (ECE 0.41–0.47).
   - Fixing the aggregation changes top-1 by at most 0.5 points, so these are correctness fixes, not accuracy levers.
4. **Safety lists are incomplete.** A draft extension (arrhythmia, poisoning, status epilepticus, GI bleeding, malaria, oncological and other emergencies; pending **C**) raises emergencies from 115 to 154 and silent class misses from 42 to 63 (untuned: 64). The model flags the emergency in 7–10% of these cases (untuned 29–36%) and lists no must-not-miss item in 7–8% of graphs. Cancer is not tracked: in 8–22 malignant cases per set no malignancy is named.
5. **Graded closeness (Bond scale)†.** The top-1 is exact or very close in 32% and 45% of cases, top-3 in 43% and 57%. Free-text reasoning still leads at top-1 by about 6 points (CI excludes 0). The "without losing accuracy" clause of the thesis does not yet hold.

Actions:
- Phase 1 (no retraining): readout and check fixes (F1–F4, F6, F9), a link-validity flag (F7), like-for-like baselines (F14), a fairness swap test (F15), DiReCT and SCT-Bench runs, and the matched CoT-SFT baseline.
- Phase 2 (v0.2), prompt v4:
  - rule-out strength by sensitivity (F5);
  - clinically diverse differentials (F8);
  - complaint-indexed must-not-miss lists and harm tiers (F10, **C**);
  - linking may add hypotheses (F12).
- Then filter the training targets by link validity, and run 3 seeds, 8B and a second family.
- **C**: label and cut-point audit (F16), judge validation (F17), the emergency list and harm tiers, the must-not-miss lists, the list of tests that cannot rule out, and the problem-representation decision (F13).
