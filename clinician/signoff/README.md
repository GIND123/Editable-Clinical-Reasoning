# Clinician sign-off app

A local web page where the clinical supervisor signs off decisions, rates review items blind, and audits what is
left for the NMI submission.

```bash
python scripts/signoff/build_packets.py   # builds the review packets from public case reports (once)
python scripts/signoff/serve.py           # then open http://127.0.0.1:8765
```

| Tab | What you do | Stored in |
|---|---|---|
| Overview | Read the NMI readiness audit; add a note or your own status where you disagree | `responses/readiness_notes.json` |
| Decisions | Approve, approve with changes, reject or defer 19 decisions (pre-registration, safety lists, v0.2 design, bystander facts) | `responses/decisions.json` (full history) |
| Reviews | Rate 5 packets of 100 items: F17 judge validation (Bond scale, link validity, diagnosis equivalence), F16 label and cut-point audit, Task 2 silver-graph audit | `responses/reviews/<initials>/<packet>.json` |
| Results | Your answers; agreement with the judge and with other raters once you finish a packet | computed, not stored |

Every save is also appended to `responses/audit_log.jsonl` with a UTC timestamp.

## Rules built into the app

- **Blinding.** For F17 packets the judge's answer stays on the server (`outputs/signoff/keys/`). Agreement with the
  judge is shown only after you rate every item of the packet. Agreement with another rater is shown only after
  both of you finish. Item IDs, which name the system or source, are hidden in blinded packets.
- **Second rater.** A second clinician opens the same page and enters their own initials. Do not discuss items
  until both have finished.
- **Sampling.** F17 packets are stratified by the judge's answer (for example, half correct and half not), so
  they contain more errors than a random sample would. The Results tab re-weights to the full judged population.
  The seed is fixed, so a rebuild gives the same items.
- **Data.** The packets contain only public, openly licensed case reports: MedCaseReasoning and PMC-CR, both CC BY.
  No MIMIC, DiReCT, ER-Reason or SCT-Bench held-out text is used. The server binds to 127.0.0.1, refuses other Host
  headers and cross-site writes, and loads nothing from the internet.

## After sign-off (engineering)

```bash
python scripts/signoff/report.py --write   # docs/CLINICAL_SIGNOFF.md: decisions, progress, κ
python scripts/signoff/report.py --apply   # writes approved S3 (must-not-miss) and B1 (bystander) lists as APPROVED
```

The other approved decisions (emergency list, thresholds, v0.2 design, pre-registration values) are implemented by
hand and reported in the gap analysis. Decisions and ratings are meant to be committed as the sign-off record. Use
initials, not names.

The registry of decisions, packets and readiness items is `registry.yaml`. Engineering edits it when the status changes.
