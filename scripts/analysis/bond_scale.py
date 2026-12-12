"""Graded differential quality (Bond et al., J Gen Intern Med 2012, 5-point scale) on the released v0.1 outputs.

EXPLORATORY: rated by the local LLM judge (the teacher), not by clinicians; needs clinician validation on a
sample before any claim (kappa against two raters). Cache: outputs/analysis/bond_judge.jsonl.

    python bond_scale.py judge     # needs the teacher server on :8011
    python bond_scale.py report
"""
from __future__ import annotations

import json
import random
import sys
import threading
from pathlib import Path

OUT = Path("outputs/eval/public_v0_1")
CACHE = Path("outputs/analysis/bond_judge.jsonl")
SYSTEMS = ("clinblueprint", "base_graph", "base_cot")
SETS = ("mcr_test", "pmc_cr_temporal")
SCHEMA = {"type": "object", "properties": {"score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
          "required": ["score"], "additionalProperties": False}
PROMPT = """You grade a differential diagnosis against the confirmed final diagnosis of a published case report.

Final diagnosis: {gold}

Differential (most likely first):
{ddx}

Score the differential on this five-point scale:
5 = the final diagnosis is in the differential (exact, or an equally specific synonym)
4 = something very close but not exact (for example the same disease at a slightly broader or narrower level)
3 = something closely related that might have been helpful to the clinician
2 = something related but unlikely to be helpful
1 = nothing close to the final diagnosis

Return JSON {{"score": 1|2|3|4|5}}."""


def rows(system, tset):
    return [json.loads(l) for l in (OUT / f"{system}.{tset}.scored.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def items():
    for s in SYSTEMS:
        for t in SETS:
            for r in rows(s, t):
                preds = [p for p in (r.get("preds") or []) if p] if r.get("parsed") else []
                for k in ((1, 3) if s != "base_cot" else (1,)):
                    yield s, t, r["case_id"], k, r["gold"], preds[:k]


def key(gold, ddx):
    return json.dumps([gold, ddx], ensure_ascii=False)


def load():
    out = {}
    if CACHE.exists():
        for l in CACHE.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l); out[r["key"]] = r["score"]
    return out


def judge():
    from clinblueprint.models.local_server import LocalChatClient, ServerConfig
    from clinblueprint.schema.serialize import extract_json_object
    done = load()
    todo = sorted({(g, tuple(d)) for *_, g, d in items() if d and key(g, list(d)) not in done})
    print(f"{len(todo)} differentials to grade", flush=True)
    client = LocalChatClient(ServerConfig.from_dict({"endpoint": "http://127.0.0.1:8011/v1", "model": "teacher",
                                                     "temperature": 0.0, "max_tokens": 20, "enable_thinking": False,
                                                     "concurrency": 64}), "public")
    lock = threading.Lock()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "a", encoding="utf-8") as fh:
        def work(item):
            gold, ddx = item
            text = PROMPT.format(gold=gold, ddx="\n".join(f"{i}. {d}" for i, d in enumerate(ddx, 1)))
            res = client.chat([{"role": "user", "content": text}], json_schema=SCHEMA, temperature=0.0, max_tokens=20)
            if res.get("finish_reason") == "error":
                return None
            score = (extract_json_object(res["text"]) or {}).get("score")
            if score not in (1, 2, 3, 4, 5):
                return None
            with lock:
                fh.write(json.dumps({"key": key(gold, list(ddx)), "score": score}, ensure_ascii=False) + "\n")
                fh.flush()
            return score
        client.map(work, todo, label="bond", progress_every=1000)


def ci(v, n=2000, seed=0):
    rng = random.Random(seed)
    m = [sum(rng.choice(v) for _ in v) / len(v) for _ in range(n)]
    m.sort()
    return sum(v) / len(v), m[int(.025 * n)], m[int(.975 * n)]


def report():
    done = load()
    res = {}
    for s, t, cid, k, gold, ddx in items():
        sc = done.get(key(gold, ddx), 1) if ddx else 1  # no readable output = nothing close
        res.setdefault((s, t, k), {})[cid] = sc
    for (s, t, k), d in sorted(res.items()):
        v = list(d.values())
        ge4 = [float(x >= 4) for x in v]
        ge3 = [float(x >= 3) for x in v]
        e5 = [float(x == 5) for x in v]
        m4, m3, m5 = ci(ge4), ci(ge3), ci(e5)
        print(f"{s:13s} {t:16s} top-{k}: n={len(v)}  score 5 {m5[0]:.3f}  >=4 (very close) {m4[0]:.3f} "
              f"[{m4[1]:.3f}, {m4[2]:.3f}]  >=3 (helpful) {m3[0]:.3f} [{m3[1]:.3f}, {m3[2]:.3f}]  mean {sum(v)/len(v):.2f}")
    # paired: ClinBlueprint vs each baseline at top-1, share >= 4
    for t in SETS:
        a = res[("clinblueprint", t, 1)]
        for b_sys in ("base_graph", "base_cot"):
            b = res[(b_sys, t, 1)]
            ids = sorted(set(a) & set(b))
            diff = [float(a[i] >= 4) - float(b[i] >= 4) for i in ids]
            m = ci(diff)
            print(f"paired top-1 share >=4, clinblueprint minus {b_sys}, {t}: {m[0]:+.3f} [{m[1]:+.3f}, {m[2]:+.3f}]")


if __name__ == "__main__":
    {"judge": judge, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
