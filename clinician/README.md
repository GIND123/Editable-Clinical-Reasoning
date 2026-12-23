# Clinician workspace

Start with [`../CLINICAL.md`](../CLINICAL.md) for the plain-language overview.

**Sign-off app.** Decisions, blinded item reviews and the NMI readiness audit are in a local web page: run `python scripts/signoff/serve.py` and open http://127.0.0.1:8765 (details in [signoff/README.md](signoff/README.md)). Tasks 1, 2 and 4 and the judge validation (F17) and label audit (F16) are done there; the files below stay the reference for each task.

| Task | File | Input you receive | What you return |
|---|---|---|---|
| 1. Must-not-miss lists | [tasks/01_must_not_miss_lists.md](tasks/01_must_not_miss_lists.md) | Sign-off app, decision S3 (`configs/schema/must_not_miss.yaml`, DRAFT) | Edited file marked APPROVED |
| 2. Silver-graph audit | [tasks/02_silver_graph_audit.md](tasks/02_silver_graph_audit.md) | Sign-off app, packet `task2_silver` (source: `outputs/audit/clinician_review/silver_audit.csv`, 100 graphs) | Completed rubric |
| 3. Edit verification | [tasks/03_edit_verification.md](tasks/03_edit_verification.md) | `review/edit_verification.csv` (~500 items; not yet generated, needs Axis 1 runs) | Agree / disagree + your expected effect |
| 4. Bystander facts and edit wording | [tasks/04_bystander_facts.md](tasks/04_bystander_facts.md) | `configs/benchmark/bystander_facts.yaml`, edit templates | Vetted list (APPROVED) |
| 5. Validator adjudication | [tasks/05_validator_adjudication.md](tasks/05_validator_adjudication.md) | Borderline flagged / unflagged cases | Adjudication labels |
| 6. Crossover study | [study/protocol.md](study/protocol.md), [study/preregistration.md](study/preregistration.md), [study/rater_instructions.md](study/rater_instructions.md) | Protocol drafts | IRB submission, recruitment, pilot |

Review sheets derived from credentialed data must be completed **inside the approved environment**, never on personal devices or cloud drives. The `review/` and `study/responses/` folders are for local working copies; responses are not committed to git.
