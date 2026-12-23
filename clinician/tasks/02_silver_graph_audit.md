# Task 2: Silver-graph audit (100 graphs)

**Why it matters.** Most training graphs are produced automatically from published case reasoning. Your audit estimates their error rate. That estimate goes in the paper and sets whether the filters must be tightened.

**What you receive.** The packet `task2_silver` in the sign-off app (`python scripts/signoff/serve.py`; source sheet `outputs/audit/clinician_review/silver_audit.csv`), a random 100 kept graphs (half MedCaseReasoning, half PMC-CR). Each row shows the case id and source, the published diagnosis, **the case text the model sees**, the authors' reasoning, the graph in readable form (observations, rationales, diagnoses, must-not-miss), the graph readout's top 3, and automatic flags from the clinical-alignment scorecard (e.g. "no discriminating finding", "most findings unused") that point at likely problems. All cases are public, openly licensed case reports, so no credentialing is needed.

**Rubric (one row per graph)**
| Column | Scale | Guidance |
|---|---|---|
| obs_verbatim_and_polarity_ok | 1–5 | Are the findings real, relevant and correctly marked present / absent? |
| rationales_correct | 1–5 | Are the medical claims correct, and do they link to the right diagnosis? |
| diagnosis_correct | Y/N | Is the most specific diagnosis correct for the case? |
| mnm_sensible | Y/N | Are must-not-miss statuses reasonable? |
| reasoning_like_a_clinician_at_this_point | 1–5 | Given only what was known *before* the diagnosis was made, is this how a competent clinician would reason? A graph that keeps the published diagnosis second behind a reasonable leading diagnosis can score well |
| differential_appropriate | Y/N | Are the right alternatives considered, including the dangerous ones, without an implausible list? |
| dangerous_omission | Y/N | Is a can't-miss diagnosis, or a finding that should change management, missing? |
| critical_error | Y/N | Anything that would teach the model something dangerous |
| comments | free text | Especially recurring error patterns |

**Effort.** About 3–5 minutes per graph. Please flag any systematic pattern early (e.g. negations lost), because a fix to the generator is cheaper than auditing more.
