# Pre-registration: confirmatory SCT-Bench held-out test of Claim A

Status: **superseded, 23 December 2026.** The SCT-Bench held-out set is not available to the project, so this test cannot be run. The confirmatory test of Claim A is now the held-out-model replication in [PREREG_CLAIM_A.md](PREREG_CLAIM_A.md). This draft is kept as the record of the earlier plan; its development numbers and expected-precision analysis still apply to SCT-Bench public.

Original status: draft, 15 December 2026.
- **Before held-out access:** the open choices marked **[to fix]** are settled, and the file is frozen by a tagged commit.
- **From then on:** nothing below changes after any held-out item has been seen.

Context: `docs/NMI_GAP_ANALYSIS.md` §8–9.

## 1. Why this is needed

Every belief-updating result so far comes from ER-Reason and SCT-Bench public, and both sets have been looked at repeatedly while the method was being developed.
- **Hypothesis-focused linking (F19)** was devised after seeing ER-Reason results.
- **SCT-Bench threshold fit.** The SCT-Bench Δ → Likert thresholds were fitted on 18 dev items from 8 stems. For one system, swapping in other thresholds moved the reported credit from 0.27 to 0.50 (§9.7).

A claim that graph-mediated updating matches free-text answering therefore needs one test on items never used in development, with every analytic choice fixed in advance.

## 2. Data

- **Items:** SCT-Bench held-out set, obtained under its data use agreement. Diagnostic items only (`item_types: [diagnosis]`), as in development.
- **Exclusions:** none beyond items without an expert panel. Their number is reported.
- **Handling:** items stay on the local machine and are processed by local models only. No item text appears in any report, and only aggregate numbers are published.

## 3. Systems (frozen)

Per model family (Qwen3-4B; MedGemma 2 4B E4B):

| Role | System |
|---|---|
| Reference | Free text, brief reasoning then "Answer: k" (`reason: true`, max 1,024 tokens) |
| Primary graph | The graph system chosen by the rule below, with F19 (`link_focus: true`) |
| Secondary | Free text, answer constrained to −2…2 (`guided: choice`) |

**Selection rule for the primary graph system [to fix].** Among {no link training + F19, F18 + F19, F18 v2 + F19}, take the one with the highest ER-Reason test κ in the development runs. Ties go to the simpler system, in that order. "No link training" is the untuned base for MedGemma 2 and the v0.1 adapter for Qwen3-4B, the released model without link examples. The choice and its numbers are recorded here before access.

Development numbers (ER-Reason test, 559 items, 135 patients; `docs/NMI_GAP_ANALYSIS.md` §9.5–9.8):

| Family | No link training + F19 | F18 + F19 | F18 v2 + F19 | Selected under the rule |
|---|---|---|---|---|
| Qwen3-4B | 0.438 | **0.470** | 0.453 | F18 + F19 |
| MedGemma 2 | **0.542** | 0.536 | 0.526 | untuned + F19 |

κ is shown to three decimals because the rule compares unrounded values. The differences between candidates are within bootstrap noise (for example Qwen3-4B F18 v2 + F19 − F18 + F19: −0.02 [−0.07, +0.03]), so the selection is a pre-specified tie-break, not evidence that one candidate is better.

**Fixed settings:**
- Greedy decoding (temperature 0), `enable_thinking: false`.
- Prompts and code as of the freezing commit. Adapters are identified by the SHA-256 of `adapter_model.safetensors`.

## 4. Δ → Likert mapping

Thresholds (t1, t2) are fitted once per graph system, on the **ER-Reason dev split**: patient-grouped, `dev_frac: 0.3`, `seed: 0`, linear-weighted κ. They are then applied unchanged to the held-out items. Nothing is fitted on SCT-Bench.

Free-text answers need no mapping. Unparsable answers count as 0.

## 5. Outcomes

- **Primary:** SCT aggregate credit on held-out diagnostic items. Credit for an answer is its panel count divided by the modal answer's count.
- **Secondary:**
  - linear-weighted κ against the modal panel answer;
  - direction accuracy;
  - link coverage (graph only);
  - the F22 error decomposition (unlinked, wrong sign, wrong magnitude).

## 6. Hypotheses and analysis

- **H1, primary, non-inferiority:** graph credit − reference credit > −δ.
  - The margin δ = 0.05 credit units is **[to fix with the clinician co-author]**.
  - Test: two-sided 95% CI of the paired difference, from a cluster bootstrap over stems (2,000 resamples, seed 0). H1 holds if the lower bound exceeds −δ.
- **H2, secondary, superiority:** the same CI's lower bound exceeds 0.
- **Multiplicity:** H1 is tested in each family, with Holm correction over the two families. Claim A is supported on SCT-Bench only if H1 holds in at least one family after correction. Both families are always reported.
- **Sensitivity analyses:**
  - thresholds fitted on SCT-Bench public's dev split (the development protocol);
  - the secondary comparator in place of the reference.

**Expected precision, from the development data [to read before fixing δ].** The frozen protocol (ER-Reason thresholds, cluster bootstrap over stems) was applied to SCT-Bench public, 46 items in 21 stems. It shows how wide the H1 interval will be. These numbers come from development data and test nothing:

| Family | Primary graph under the rule | Graph − reference credit [95% CI] |
|---|---|---|
| Qwen3-4B | F18 + F19 | −0.04 [−0.20, +0.14] |
| MedGemma 2 | untuned + F19 | −0.06 [−0.20, +0.09] |

- **Interval width.** With 21 stems the interval spans about ±0.16 credit, more than three times δ = 0.05. If the per-stem spread is similar, the interval narrows roughly with the square root of the number of stems. A half-width of 0.05 would need on the order of 200 stems.
- **The point estimates sit near −δ.** On the public set both are close to −0.05. A larger held-out set would then give a lower bound below −δ even if the true difference is unchanged.
- **Consequence.** δ should be chosen together with the held-out set's actual size, from what clinicians would accept as a negligible loss of credit. Choosing it to make H1 attainable is not acceptable. If the set is small, H1 may be underpowered, and that has to be stated before access.

## 7. What would count against Claim A

If H1 fails in both families, the paper reports that graph-mediated updating does not match free-text answering on SCT-Bench, whatever the ER-Reason results show.

A result in only one family is reported as family-specific.

## 8. Deviations

Any deviation from this document is listed in the paper with its reason, and the pre-registered analysis is reported alongside.
