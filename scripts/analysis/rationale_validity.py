"""Medical validity of rationale edges (finding -> supports/refutes -> diagnosis), which no hard check verifies.

EXPLORATORY: graded by the local LLM judge (the teacher), not by clinicians. Random samples (seed 7) of
rationales whose premises are all observations, from (a) ClinBlueprint v0.1 graphs on the two held-out sets and
(b) the silver training targets (PMC-CR train). Cache: outputs/analysis/rationale_validity.jsonl.

    python rationale_validity.py judge     # needs the teacher server on :8011
    python rationale_validity.py report
"""
from __future__ import annotations

import json
import random
import sys
import threading
from collections import Counter
from pathlib import Path

from clinblueprint.schema.graph import ReasoningGraph, Relation

CACHE = Path("outputs/analysis/rationale_validity.jsonl")
SOURCES = {
    "clinblueprint/mcr_test": ("outputs/eval/public_v0_1/clinblueprint.mcr_test.scored.jsonl", "graph"),
    "clinblueprint/pmc_cr_temporal": ("outputs/eval/public_v0_1/clinblueprint.pmc_cr_temporal.scored.jsonl", "graph"),
    "silver/pmc_cr_train": ("data/silver/public/pmc_cr_train.silver.jsonl", "graph"),
}
N_PER_SOURCE = 400
VERDICTS = ["correct", "wrong_direction", "irrelevant", "false_claim"]
SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": VERDICTS}},
          "required": ["verdict"], "additionalProperties": False}
PROMPT = """A reasoning graph for a patient contains this evidence link.

Finding(s) from the case:
{findings}

Diagnosis: {dx}
Link: the finding(s) {rel} this diagnosis.
Stated reason: "{claim}"

Judge the link as an experienced physician:
- "correct": the finding(s) really do make the diagnosis {direction}, at least modestly, and the stated reason is medically true
- "wrong_direction": the finding(s) actually make the diagnosis {opposite}, or have the opposite effect to the one stated
- "irrelevant": the finding(s) have no real bearing on this diagnosis
- "false_claim": the stated reason contains a false medical statement

Return JSON {{"verdict": "correct"|"wrong_direction"|"irrelevant"|"false_claim"}}."""


def sample():
    out = []
    for name, (path, field) in SOURCES.items():
        pool = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            g = r.get(field)
            if not g or (name.startswith("clinblueprint") and not r.get("parsed")):
                continue
            G = ReasoningGraph.from_dict(g)
            for rat in G.rationales.values():
                if rat.target not in G.diagnoses or not rat.premises:
                    continue
                if not all(p in G.observations for p in rat.premises):
                    continue
                f = [f'- "{G.observations[p].text}" ({rat.expected_polarity(p).value})' for p in rat.premises]
                pool.append({"source": name, "id": f"{r.get('case_id') or g.get('case_id')}:{rat.id}",
                             "findings": "\n".join(f), "dx": G.diagnoses[rat.target].leaf,
                             "relation": rat.relation.value, "strength": rat.strength, "claim": rat.claim})
        random.Random(7).shuffle(pool)
        out += pool[:N_PER_SOURCE]
    return out


def load():
    d = {}
    if CACHE.exists():
        for l in CACHE.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l); d[(r["source"], r["id"])] = r
    return d


def judge():
    from clinblueprint.models.local_server import LocalChatClient, ServerConfig
    from clinblueprint.schema.serialize import extract_json_object
    done = load()
    todo = [x for x in sample() if (x["source"], x["id"]) not in done]
    print(f"{len(todo)} rationales to grade", flush=True)
    client = LocalChatClient(ServerConfig.from_dict({"endpoint": "http://127.0.0.1:8011/v1", "model": "teacher",
                                                     "temperature": 0.0, "max_tokens": 20, "enable_thinking": False,
                                                     "concurrency": 64}), "public")
    lock = threading.Lock()
    with open(CACHE, "a", encoding="utf-8") as fh:
        def work(x):
            sup = x["relation"] == Relation.SUPPORTS.value
            text = PROMPT.format(findings=x["findings"], dx=x["dx"], rel="SUPPORT" if sup else "REFUTE (argue against)",
                                 claim=x["claim"], direction="more likely" if sup else "less likely",
                                 opposite="less likely" if sup else "more likely")
            res = client.chat([{"role": "user", "content": text}], json_schema=SCHEMA, temperature=0.0, max_tokens=20)
            if res.get("finish_reason") == "error":
                return None
            v = (extract_json_object(res["text"]) or {}).get("verdict")
            if v not in VERDICTS:
                return None
            with lock:
                fh.write(json.dumps({**x, "verdict": v}, ensure_ascii=False) + "\n")
                fh.flush()
            return v
        client.map(work, todo, label="rationales", progress_every=400)


def report():
    d = load()
    by = {}
    for (src, _), r in d.items():
        by.setdefault(src, []).append(r)
    for src, rs in sorted(by.items()):
        c = Counter(r["verdict"] for r in rs)
        n = len(rs)
        rel = Counter((r["relation"], r["verdict"]) for r in rs)
        n_ref = sum(v for (rr, _), v in rel.items() if rr == "refutes")
        bad_ref = sum(v for (rr, vv), v in rel.items() if rr == "refutes" and vv != "correct")
        strong = [r for r in rs if r["strength"] >= 0.9]
        bad_strong = sum(r["verdict"] != "correct" for r in strong)
        print(f"{src:30s} n={n}: " + ", ".join(f"{k} {c[k] / n:.1%}" for k in VERDICTS) +
              f" | refutes not correct {bad_ref}/{n_ref} | strength>=0.9 not correct {bad_strong}/{len(strong)}")
    print("\nexamples judged wrong_direction or false_claim:")
    for (src, _), r in list(d.items()):
        if r["verdict"] in ("wrong_direction", "false_claim") and src.startswith("clinblueprint"):
            print(f"  [{r['verdict']}] {r['relation']} {r['dx']} ({r['strength']}): {r['claim'][:150]}")
            print(f"      findings: {r['findings'][:180]!r}")


if __name__ == "__main__":
    {"judge": judge, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
