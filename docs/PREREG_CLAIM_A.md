# Pre-registration: confirmatory replication of Claim A on a held-out model

Status: **frozen, 23 December 2026**, by the tagged commit `prereg-claim-a-v1`. It was pushed before any Qwen3-8B
output existed. Nothing below changes after that; any deviation is listed in §8.

It replaces [PREREG_SCT_HELDOUT.md](PREREG_SCT_HELDOUT.md): the SCT-Bench held-out set is not available to the
project, so no held-out *items* exist for belief updating. What can still be held out is the *model*.

## 1. Question

Does graph-mediated belief updating, with every protocol choice fixed during development, match the same model's
free-text answers on a model that played no part in development?

All Claim A development used Qwen3-4B (v0.1, F18, F18 v2) and MedGemma 2 E4B. In particular, the
hypothesis-focused link prompt (F19) and the Δ → Likert threshold procedure were chosen after seeing their ER-Reason
results (`NMI_GAP_ANALYSIS.md` §8-9). Qwen3-8B has never been run on ER-Reason or SCT-Bench in this project, so
this test checks whether the protocol transfers to a new model, without any tuning.

**What it cannot show.** The ER-Reason items are the ones used in development, so this is not a test on new
items. A protocol tuned to these particular items could still pass. The paper states this limitation.

## 2. Model and systems (frozen)

- **Model:** `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`, bf16, untuned (no adapter).
  Served by vLLM on localhost (`scripts/serve_qwen8b.sh`).
- **Decoding:** greedy (temperature 0), `enable_thinking: false`. Prompts and code are as of the freezing commit.

| Role | System (`configs/eval/sct_er_reason_qwen3_8b.yaml`) |
|---|---|
| Graph (tested) | `q8_graph_focus`: untuned graph, hard readout, F19 (`link_focus: true`) |
| Reference | `q8_direct_reasoned`: free text, brief reasoning then "Answer: k" (`reason: true`, max 1,024 tokens) |
| Secondary comparator | `q8_direct_choice`: free text, answer constrained to −2…2 (`guided: choice`) |
| Descriptive only | `q8_graph`: untuned graph without F19 |

Untuned + F19 is the only candidate here: the selection rule of the earlier draft chooses among link-training
variants, and Qwen3-8B has none. It is also the system the rule selected for MedGemma 2.

## 3. Data

- **Primary: ER-Reason SCT items** (UCSF ED; physician gold). The split is the development one: patient-grouped,
  `dev_frac: 0.3`, `seed: 0`. That gives 559 test items from 135 patients, plus the dev patients, which are used
  only to fit thresholds.
- **Secondary: SCT-Bench public**, diagnostic items (46 items, 21 stems). Reported descriptively.
- **Handling.** Credentialed text stays on this machine and is processed by local models only. Only aggregate
  numbers are reported.

## 4. Δ → Likert mapping

The graph system's thresholds (t1, t2) are fitted on the ER-Reason dev split (linear-weighted κ), exactly as in
development. The same thresholds are applied to ER-Reason test and to SCT-Bench public. Free-text answers need no
mapping. Unparsable answers count as 0.

## 5. Outcomes

- **Primary:** linear-weighted κ between the system's Likert answer and the physician's gold update, on ER-Reason
  test items.
- **Secondary:**
  - direction accuracy;
  - exact agreement;
  - link coverage and trajectory ρ (graph only);
  - the F22 error classes;
  - on SCT-Bench public: aggregate credit, with the ER-Reason thresholds.

## 6. Hypotheses and analysis

- **H1, primary, non-inferiority:** κ(graph) − κ(reference) > −δ, with **δ = 0.10**.
  - Test: two-sided 95% CI of the paired difference, from a cluster bootstrap over patients (2,000 resamples,
    seed 0; `scripts/analysis/sct_paired.py`). H1 holds if the lower bound exceeds −0.10.
- **H2, secondary, superiority:** the same CI's lower bound exceeds 0.
- **Secondary non-inferiority:** direction accuracy, δ = 5 percentage points. It is reported, but only H1 decides.
- There is one model and one primary test, so no multiplicity correction.

**Why δ = 0.10 κ.** It was set before any Qwen3-8B output existed, from the development data alone:
- In development, the paired κ intervals for graph − free text had half-widths of 0.05-0.07 on ER-Reason. A
  margin of 0.10 is therefore testable with this sample, while still being smaller than any between-system
  difference this project has treated as meaningful. Those differences were 0.10-0.20 for F19, and 0.22 between
  MedGemma 2's two free-text comparators.
- The clinician co-author is asked to confirm this margin (sign-off decision PR1). If they choose another value
  after seeing results, the paper reports it as a deviation, alongside this one.

## 7. What would count against Claim A

- If H1 fails, the paper reports that graph-mediated updating did not transfer to a new model at the
  pre-registered margin, whatever the development models showed.
- If H1 holds, the paper reports a protocol that transfers across models on the same items, not across items (§1).

## 8. Deviations

None at freezing. Any later change is listed here with its date and reason, and the pre-registered analysis is
reported alongside it.

1. **Serving memory (24 Dec 2026, execution only; no change to model, data, prompts, decoding or analysis).**
   - The GPU is shared with another user's job, which had grown to about 25 GB, so the bf16 weights plus a KV cache
     no longer fit beside it with safe headroom.
   - The server was started with the frozen `scripts/serve_qwen8b.sh` arguments, plus `--cpu-offload-gb 6`, at
     gpu-memory-utilization 0.33 (`scripts/ops/queue_claim_a_cot_sft.sh`, sized by `scripts/ops/gpu_fit.py`).
   - Offloaded weights stay bf16 and are computed on the GPU, so this changes throughput, not the arithmetic.
   - Server batch size, which the protocol leaves open, was 32; batching can change greedy outputs at the level of
     floating-point noise in vLLM.
   - Code, configuration and prompts ran from the worktree at tag `prereg-claim-a-v1`, so they cannot drift (import path
     checked in `outputs/logs/queue_23dec.log`).
   - A first attempt failed before any item was scored: one missing data link in the worktree. Fixing it changed no
     code.
