# Training recipe (one 48 GB GPU)

All numbers marked [E] are estimates to be replaced by measured values.

| Stage | Command | Config | Trains | Data |
|---|---|---|---|---|
| 0 Prepare | `prepare-data` | `configs/data/prepare.yaml` | – | raw → `data/processed` |
| 1 Silver graphs | `build-silver` | `configs/data/silver.yaml` | – (teacher inference) | MedCaseReasoning train (+ MIMIC-IV-Note, local only) |
| 2 Graph SFT | `train-sft` | `configs/train/sft_qwen3_4b.yaml` | drafter + verbaliser (LoRA) | DiReCT train folds + silver |
| 2b CoT-SFT baseline | `train-cot-sft` | `configs/train/cot_sft.yaml` | free-CoT model (LoRA) | **same cases** |
| 3 Draft corpus | `draft-graphs` | `configs/eval/draft_graphs.yaml` | – | model graphs on train cases |
| 4 Readout | `train-readout` | `configs/train/readout.yaml` | sign-constrained linear readout | model-drafted train graphs |
| 5 Validator | `train-validator` | `configs/train/validator.yaml` | 3-way NLI verifier (LoRA) + isotonic | generated triples (+ MedNLI) |
| 6 Faithfulness | `train-faithfulness` | `configs/train/faithfulness.yaml` | soft slot head | graphs + generated edits |
| 7 DPO | `train-dpo` | `configs/train/dpo.yaml` | in-context generative variant | preference pairs from edits |
| 8 GRPO (optional) | (TRL; rewards in `training/rewards.py`) | – | drafter | only if SFT+DPO trails same-size baselines by > 3 points |
| 9 Claim C (optional) | `risk/` | – | risk gate + LTT τ | dev graphs |

## Stage details

**1. Silver graphs.**
- The teacher is Qwen3-32B in 4-bit, run locally. It gets the case text, the authors' reasoning and the final diagnosis, plus the KG block when the category is known.
- Hard checks, then the quality filter: ≥ 2 grounded observations, grounding ≥ 0.8, a terminal diagnosis matching the reference, a supported path, and no error violations.
- Target ~30–50K graphs [E], about 1–3 GPU-days [E].
- The clinician audits 100.

**2. Graph SFT.**
- Prompt: note + KG block (gold category + 2 distractors, shuffled) → completion: graph JSON.
- Verbaliser examples: serialised graph + readout → template explanation.
- LoRA r=16, lr 1e-4, 2 epochs, effective batch 16; about 12–20 h/epoch at 4B [E].

**3–4. Readout on model drafts.**
- Fitting on the drafter's *own* training-set graphs makes the readout robust to the drafter's real error profile.
- Fitting on gold graphs gives the oracle upper bound (ablation).

**5. Validator.**
- Triples: grounded finding → entailment; negated finding / numeric swap → contradiction; another case's unmentioned finding → neutral.
- Isotonic calibration on dev; τ set for 0.80 sensitivity; dev false-flag rate reported.

**6. Faithfulness (soft head).**
- Loss: L = CE(gold) + λ_cf · hinge(direction of Δ log p on counterfactual / correction edits) + λ_inv · symmetric-KL(irrelevant edits).
- By default only the head trains, on frozen SFT-encoder slot embeddings, so the slot representation is fixed for mechanistic analysis.

**7. DPO (generative in-context variant).**

| Edit type | Chosen | Rejected |
|---|---|---|
| Valid / counterfactual | Hard-readout diagnosis on the edited graph | Stubborn pre-edit diagnosis |
| Invalid assertion | `FLAG: <evidence>` | Following the edit |
| Irrelevant | Unchanged diagnosis | A changed one |

- The reference model is the policy with its LoRA disabled, so no second copy is held in memory.

## Memory budget [E]
| Setting | Approx. peak |
|---|---|
| 4B LoRA, 8K context, gradient checkpointing, bf16 | 20–30 GB |
| 8B LoRA, 8K context | 35–45 GB (use 4-bit if needed) |
| 32B teacher inference, 4-bit | ~22–26 GB + KV cache |

Dedicate the GPU. DEFER-Dx reported out-of-memory crashes on a shared card.

## Protocol
- **Folds.** 5 folds on DiReCT: for fold *k*, test = *k*, dev = *k*+1, train = the rest. Silver data is always train. Report mean ± bootstrap CI over folds.
- **Backbones.**
  - Qwen3-4B: primary (circuit-tracer transcoders).
  - MedGemma/Gemma-3-4B: second family (Gemma Scope 2).
  - Qwen3-8B: scale check.
  - Run `scripts/mech/check_tooling.py` before committing to a backbone.
- **Seeds.** 3 seeds for the headline configuration; 1 for ablations.
- **Freeze environments.** `uv pip compile pyproject.toml --extra train -o requirements.lock` on the GPU host, and record model revisions in `configs/model/*.yaml`.

## Public model (published case reports only)

The public adapter follows stages 1–2 with public data only (README §15b; `configs/train/sft_public_qwen3_4b.yaml`).

| Item | Setting | Why |
|---|---|---|
| Data | MedCaseReasoning train (CC BY articles only) + PMC-CR train silver graphs | Real published patients only; no credentialed text; every case's article licence is CC BY / CC0 |
| Guard | `release: public` → `compliance.guard.assert_public_release` | Refuses any non-public record; writes `training_manifest.jsonl` |
| Licence filter | `licence_files` + `require_article_licence: true` | A dataset card's licence does not cover the articles it redistributes; about half of MedCaseReasoning's articles are CC BY-NC / -ND (audit A5) |
| Must-not-miss calibration | `mnm_exclusion_min_strength: 0.9` (`checks.hard_checks.calibrate_mnm_exclusions`) | "Excluded" needs a confirmatory-grade refutation that outweighs any support, otherwise "open": the teacher knew the answer and ruled dangerous alternatives out in hindsight (audit A4); 1,332 of 3,279 exclusions become "open" |
| Leak filter | `drop_answer_leaks: true` + `leak_verdicts` (LLM leak judge) | Inputs that state or establish the diagnosis teach diagnostic momentum |
| Teacher | Qwen3.8-27B-FP8 via local vLLM (`scripts/serve_teacher.sh`), teacher prompt v2; drafter targets in prompt-v3 order (findings → differential → rationales → must-not-miss) | Apache-2.0 outputs; clinically structured graphs (docs/CLINICAL_ALIGNMENT_AUDIT.md) |
| Over-length examples | Dropped (`max_length` 8192), never truncated | Truncation removed the assistant header and the end of the note |
| LoRA | r = 32, α = 64, all linear projections | — |
| Schedule | lr 1e-4 cosine, 2 epochs, effective batch 16, 2% dev split for loss tracking; checkpoints every 100 steps | The GPU also drives the display; a watchdog kill loses at most 100 steps (`train.resume_from_checkpoint`) |

### Run v0.1, attempt 3 (28 Nov 2026)

Same data and hyperparameters as attempt 2. Drafter targets in prompt-v3 order, with must-not-miss exclusions calibrated.

| Item | Value |
|---|---|
| Records | 3,144 used, as in attempt 2 (MedCaseReasoning 984, PMC-CR 2,160) |
| Must-not-miss calibration | 1,332 of 3,279 "excluded" items in the targets set to "open" (no refutation of strength ≥ 0.9 outweighing the support) |
| Examples | 3,082 training graphs + 62 dev graphs → 4,128 training examples, 10.65 M tokens (the v3 drafter rules are longer) |
| Steps / time | 516 optimiser steps; 1 h 42 min wall time including loading, no watchdog restarts |
| Loss | train 0.431 (step 10) → 0.127 (step 510); dev 0.1411 (step 100) → 0.1333 → 0.1306 → 0.1290 → 0.1283 (steps 200–516), within 0.0005 of attempt 2 at every checkpoint |
| Order learned | Without schema guidance the student writes observations → diagnoses → rationales → must-not-miss (checked on unguided greedy drafts) |
| Held-out result | Parse rate 1.000 / 0.995 (attempt 2: 0.740 / 0.844); top-1 0.130 / 0.124, top-3 0.205 / 0.187 (MedCaseReasoning / PMC-CR temporal). Released as v0.1; details in audit A4 (attempt 3) |

### Run v0.1, attempt 2 (superseded; archived in `outputs/sft/public_qwen3_4b_v0_1.run2_v2order`, 28 Nov 2026)

Not released. Under greedy decoding the drafter looped in 16-26% of held-out cases (rationales for diagnoses it never listed, until the token limit), failing the parse-rate gate, and it marked 76-80% of the dangerous diagnoses it listed as "excluded" (hindsight bias in the targets). Both are fixed in attempt 3 (audit A4).

| Item | Value |
|---|---|
| Records | 4,505 silver graphs loaded (MedCaseReasoning 2,345, PMC-CR 2,160) → **3,144 used** (MedCaseReasoning 984, PMC-CR 2,160) |
| Dropped | licence 1,229 (CC BY-NC-ND 608, CC BY-NC 428, CC BY-NC-SA 186, CC BY-ND 4, unknown 3); string answer leaks 64; LLM-judged leaks 68; over-length 0 |
| Examples | 3,082 training graphs + 62 dev graphs → 4,128 training examples (graph drafting + 35% verbaliser), 10.3 M tokens |
| Steps / time | 516 optimiser steps (2 epochs); 1 h 39 min wall time including loading, no watchdog restarts |
| Loss | train 0.422 (step 10) → 0.128 (step 510); dev 0.1415 (step 100) → 0.1335 → 0.1310 → 0.1296 → 0.1287 (steps 200–516); dev loss flat over the last 100 steps, never rising |
| Adapter | 264 MB safetensors; base `Qwen/Qwen3-4B` revision `1cfa9a7208912126459214e8b04321603b3df60c` (pinned in the released `adapter_config.json`) |

The dev loss measures how closely the student imitates the teacher's graphs, not clinical quality; the held-out evaluation and clinical scorecard (audit A4) do that.

Teacher throughput on one RTX PRO 5000 (48 GB): about 0.42 silver graphs/s with FP8 KV cache (Triton attention) and one MTP speculative token. The binding limit is KV capacity, because hybrid linear-attention states share the pool. Case extraction runs at about 1 article/s.

