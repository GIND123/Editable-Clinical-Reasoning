"""Hypothesis generation vs ranking on the released v0.1 held-out graphs.

Judges every drafted diagnosis label (and must-not-miss label) against the published diagnosis with the
same local LLM judge, prompt and settings as eval/public_eval.phase_judge, into a separate cache
(outputs/analysis/judge_all_dx.jsonl; the release cache is only read). Then reports how often the
published diagnosis is anywhere in the differential, and where the readout ranks it when it is.

    python differential_ceiling.py judge    # needs the teacher server on :8011
    python differential_ceiling.py report
"""
from __future__ import annotations

import json
import sys
import threading
from collections import Counter
from pathlib import Path

from clinblueprint.eval.accuracy import string_judge
from clinblueprint.eval.public_eval import JUDGE_SCHEMA
from clinblueprint.models import prompts as P
from clinblueprint.readout.hard import HardReadout
from clinblueprint.schema.graph import ReasoningGraph, normalize_label, split_dx_key
from clinblueprint.schema.serialize import extract_json_object

OUT = Path("outputs/eval/public_v0_1")
NEW = Path("outputs/analysis/judge_all_dx.jsonl")
SYSTEMS = ("clinblueprint", "base_graph")
SETS = ("mcr_test", "pmc_cr_temporal")
sj = string_judge(0.6)


def load_cache():
    cache = {}
    for path in (OUT / "judge_cache.jsonl", NEW):
        if path.exists():
            for l in path.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    r = json.loads(l); cache[(r["a"], r["b"])] = r["same"]
    return cache


def rows(system, tset):
    return [json.loads(l) for l in (OUT / f"{system}.{tset}.scored.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def labels(G: ReasoningGraph):
    return [d.leaf for d in G.diagnoses.values() if d.leaf], [m.dx for m in G.must_not_miss.values() if m.dx]


def judge():
    from clinblueprint.models.local_server import LocalChatClient, ServerConfig
    cache = load_cache()
    pairs = set()
    for s in SYSTEMS:
        for t in SETS:
            for r in rows(s, t):
                if not (r.get("parsed") and r.get("graph") and r.get("gold")):
                    continue
                dx, mm = labels(ReasoningGraph.from_dict(r["graph"]))
                for p in dx + mm:
                    key = (normalize_label(p), normalize_label(r["gold"]))
                    if key not in cache and not sj(p, r["gold"]):
                        pairs.add((p, r["gold"], key))
    print(f"{len(pairs)} new pairs", flush=True)
    client = LocalChatClient(ServerConfig.from_dict({"endpoint": "http://127.0.0.1:8011/v1", "model": "teacher",
                                                     "temperature": 0.0, "max_tokens": 20, "enable_thinking": False,
                                                     "concurrency": 64}), "public")
    lock = threading.Lock()
    NEW.parent.mkdir(parents=True, exist_ok=True)
    with open(NEW, "a", encoding="utf-8") as fh:
        def work(item):
            a, b, key = item
            res = client.chat([{"role": "user", "content": P.JUDGE_USER.format(a=a, b=b) +
                                "\nReturn JSON {\"same\": true|false}."}], json_schema=JUDGE_SCHEMA,
                              temperature=0.0, max_tokens=20)
            if res.get("finish_reason") == "error":
                return None
            same = bool((extract_json_object(res["text"]) or {}).get("same", False))
            with lock:
                fh.write(json.dumps({"a": key[0], "b": key[1], "same": same, "raw_a": a, "raw_b": b}) + "\n")
                fh.flush()
            return same
        client.map(work, sorted(pairs), label="judge", progress_every=1000)


def report():
    cache = load_cache()

    def match(p, g):
        if not p or not g:
            return False
        if sj(p, g):
            return True
        return cache.get((normalize_label(p), normalize_label(g)))

    ro = HardReadout(None)
    for s in SYSTEMS:
        for t in SETS:
            R = rows(s, t)
            n = len(R)
            any_dx = any_incl_mnm = unknown = 0
            ranks = Counter()
            for r in R:
                if not (r.get("parsed") and r.get("graph")):
                    continue
                G = ReasoningGraph.from_dict(r["graph"])
                dx, mm = labels(G)
                m_dx = [match(x, r["gold"]) for x in dx]
                m_mm = [match(x, r["gold"]) for x in mm]
                unknown += any(x is None for x in m_dx + m_mm)
                hit = any(x is True for x in m_dx)
                any_dx += hit
                any_incl_mnm += hit or any(x is True for x in m_mm)
                if hit:
                    ranked = [split_dx_key(k)[1] for k, _ in ro(G).top(50)]
                    pos = next((i for i, k in enumerate(ranked, 1) if match(k, r["gold"]) is True), None)
                    ranks["1" if pos == 1 else "2-3" if pos and pos <= 3 else "4+" if pos else "non-terminal"] += 1
            print(f"{s:13s} {t:16s} n={n}: published dx anywhere in the differential {any_dx / n:.3f} "
                  f"(incl. must-not-miss {any_incl_mnm / n:.3f}); readout rank when present "
                  f"{dict(ranks)} -> ranked first {ranks['1'] / max(1, any_dx):.2f} of those; unjudged cases {unknown}")


if __name__ == "__main__":
    {"judge": judge, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
