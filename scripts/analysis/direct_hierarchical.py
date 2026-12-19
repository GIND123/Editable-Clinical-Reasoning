"""F9 (audit A6): hierarchical diagnosis scoring on DiReCT.

DiReCT's gold label is the most specific node of a physician's diagnostic chain (for example a subtype),
so exact matching undercounts a model that names the right condition at a coarser level. Each prediction
is scored at three nested levels:

  exact      the gold label (the evaluation's own judgement: string match or the local judge)
  chain      the gold label or one of its ancestors on the gold chain (``refines`` links in the gold graph)
  category   any of the above, or within the gold disease category (DiReCT's 25 categories,
             e.g. "Heart Failure", "Stroke"), as judged by the local teacher

Top-1 and top-3 are reported per system with patient-clustered bootstrap CIs, plus paired differences
against a reference system. PhysioNet credentialed: the judge must be a LOCAL server (assert_local), and
only aggregate numbers are written.

    python scripts/analysis/direct_hierarchical.py --eval-dirs outputs/eval/direct_v0_1 outputs/eval/direct_medgemma2 \
        --reference base_cot [--judge-endpoint http://127.0.0.1:8011/v1]

``--tag-systems`` names each system ``<system>__<eval dir name>``, so the same system scored under different readout
rules (F21: ``outputs/analysis/principal_problem/<rule>/``) can be compared pairwise, e.g.
``--reference clinblueprint__base``.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from clinblueprint.eval.bootstrap import cluster_bootstrap, paired_cluster_bootstrap  # noqa: E402
from clinblueprint.schema.graph import normalize_label  # noqa: E402
from clinblueprint.utils.io import iter_jsonl  # noqa: E402

SAME_USER = """Are these two diagnoses the same clinical entity (synonyms or one being an acceptable, equally specific name for the other)?
A: {a}
B: {b}
Answer yes or no.
Return JSON {{"same": true|false}}."""

WITHIN_USER = """Disease family: {family}
Diagnosis: {dx}
Is this diagnosis the disease family itself or a type, subtype, stage or cause-specific form of it (for example "acute on chronic systolic heart failure" within "Heart Failure")? A different condition that merely accompanies or complicates it does not count.
Return JSON {{"within": true|false}}."""

SAME_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["same"],
               "properties": {"same": {"type": "boolean"}}}
WITHIN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["within"],
                 "properties": {"within": {"type": "boolean"}}}


def gold_chains(records_path: str) -> Dict[str, dict]:
    """case_id -> {"final", "ancestors" (leaf names, most specific first), "category", "patient"}."""
    out = {}
    for r in iter_jsonl(records_path):
        final = (r.get("final_dx") or "").split("::")[-1]
        dx = ((r.get("gold_graph") or {}).get("diagnoses") or {})
        node = next((d for d in dx.values() if normalize_label(d.get("leaf", "")) == normalize_label(final)), None)
        anc: List[str] = []
        seen = set()
        while node is not None and node.get("refines") and node["refines"] not in seen:
            seen.add(node["refines"])
            node = dx.get(node["refines"])
            if node is not None and node.get("leaf"):
                anc.append(node["leaf"])
        out[r["case_id"]] = {"final": final, "ancestors": anc, "category": r.get("category") or "",
                             "patient": str(r.get("patient_id") or r["case_id"])}
    return out


def load_cache(path: Path) -> Dict[Tuple[str, str, str], bool]:
    return {(c["q"], c["a"], c["b"]): c["v"] for c in iter_jsonl(path)} if path.exists() else {}


def run_judge(questions: List[Tuple[str, str, str, str, str]], cache_path: Path, endpoint: str, model: str,
              concurrency: int) -> None:
    from clinblueprint.models.local_server import LocalChatClient, ServerConfig
    from clinblueprint.schema.serialize import extract_json_object

    if not questions:
        return
    client = LocalChatClient(ServerConfig(endpoint=endpoint, model=model, temperature=0.0, max_tokens=20,
                                          enable_thinking=False, concurrency=concurrency), "physionet")
    lock = threading.Lock()
    with open(cache_path, "a", encoding="utf-8") as fh:
        def work(item):
            q, a_key, b_key, a, b = item
            if q == "same":
                msg, schema, field = SAME_USER.format(a=a, b=b), SAME_SCHEMA, "same"
            else:
                msg, schema, field = WITHIN_USER.format(family=b, dx=a), WITHIN_SCHEMA, "within"
            res = client.chat([{"role": "user", "content": msg}], json_schema=schema, temperature=0.0, max_tokens=20)
            if res.get("finish_reason") == "error":
                return None
            v = bool((extract_json_object(res["text"]) or {}).get(field, False))
            with lock:
                fh.write(json.dumps({"q": q, "a": a_key, "b": b_key, "v": v}) + "\n")
                fh.flush()
            return v

        client.map(work, questions, label="hier-judge", progress_every=500)


def system_rows(eval_dir: Path) -> Dict[str, List[dict]]:
    out = {}
    for p in sorted(eval_dir.glob("*.direct_all.scored.jsonl")):
        out[p.name.split(".direct_all")[0]] = list(iter_jsonl(p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--records", default="data/processed/available/direct.all.records.jsonl")
    ap.add_argument("--out-dir", default="outputs/analysis/direct_hierarchical")
    ap.add_argument("--reference", default="base_cot")
    ap.add_argument("--judge-endpoint", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--judge-model", default="teacher")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--no-judge", action="store_true", help="report from the cache only")
    ap.add_argument("--tag-systems", action="store_true", help="name systems <system>__<eval dir name>")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "judge_cache.jsonl"
    gold = gold_chains(args.records)
    systems: Dict[str, Tuple[List[dict], Dict[Tuple[str, str], bool]]] = {}
    for d in args.eval_dirs:
        d = Path(d)
        exact_cache = {(c["a"], c["b"]): c["same"] for c in iter_jsonl(d / "judge_cache.jsonl")} \
            if (d / "judge_cache.jsonl").exists() else {}
        for name, rows in system_rows(d).items():
            systems[f"{name}__{d.name}" if args.tag_systems else name] = (rows, exact_cache)

    cache = load_cache(cache_path)
    todo = {}
    for rows, _ in systems.values():
        for r in rows:
            g = gold.get(r["case_id"])
            if not g:
                continue
            for p in r.get("preds", [])[:3]:
                if not p:
                    continue
                pk = normalize_label(p)
                for anc in g["ancestors"]:
                    key = ("same", pk, normalize_label(anc))
                    if key not in cache:
                        todo[key] = (*key, p, anc)
                if g["category"]:
                    key = ("within", pk, normalize_label(g["category"]))
                    if key not in cache:
                        todo[key] = (*key, p, g["category"])
    print(f"[hier] {len(systems)} systems, {len(todo)} new judge questions", flush=True)
    if todo and not args.no_judge:
        run_judge(sorted(todo.values()), cache_path, args.judge_endpoint, args.judge_model, args.concurrency)
        cache = load_cache(cache_path)

    report: Dict[str, dict] = {"systems": {}, "paired": {}, "levels": ["exact", "chain", "category"]}
    per_case: Dict[str, Dict[str, Dict[str, float]]] = {}
    patient_of = {cid: g["patient"] for cid, g in gold.items()}
    unjudged = 0
    for name, (rows, exact_cache) in systems.items():
        vals: Dict[str, Dict[str, float]] = {}
        for r in rows:
            g = gold.get(r["case_id"])
            if not g:
                continue
            levels = []
            for i, p in enumerate(r.get("preds", [])[:3]):
                if not p:
                    levels.append(0)
                    continue
                pk = normalize_label(p)
                sm = r.get("string_match") or []
                exact = bool(sm[i]) if i < len(sm) else False
                exact = exact or bool(exact_cache.get((pk, normalize_label(r["gold"]))))
                chain = exact or any(cache.get(("same", pk, normalize_label(a)), False) for a in g["ancestors"])
                key = ("within", pk, normalize_label(g["category"]))
                if g["category"] and key not in cache:
                    unjudged += 1
                within = chain or bool(cache.get(key, False))
                levels.append(3 if exact else 2 if chain else 1 if within else 0)
            row = {}
            for lvl, label in ((3, "exact"), (2, "chain"), (1, "category")):
                row[f"top1_{label}"] = float(bool(levels) and levels[0] >= lvl)
                row[f"top3_{label}"] = float(any(x >= lvl for x in levels[:3]))
            vals[r["case_id"]] = row
        ids = sorted(vals)
        clusters = [patient_of.get(c, c) for c in ids]
        res = {"n": len(ids), "n_patients": len(set(clusters))}
        for m in next(iter(vals.values())).keys() if vals else []:
            est, lo, hi = cluster_bootstrap([vals[c][m] for c in ids], clusters, n_boot=1000)
            res[m] = [round(est, 4), round(lo, 4), round(hi, 4)]
        report["systems"][name] = res
        per_case[name] = vals
    ref = args.reference
    if ref in per_case:
        for name, vals in per_case.items():
            if name == ref:
                continue
            common = sorted(set(vals) & set(per_case[ref]))
            clusters = [patient_of.get(c, c) for c in common]
            for m in ("top1_exact", "top1_chain", "top1_category", "top3_category"):
                est, lo, hi = paired_cluster_bootstrap([vals[c][m] for c in common],
                                                       [per_case[ref][c][m] for c in common], clusters, n_boot=1000)
                report["paired"].setdefault(f"{name}-vs-{ref}", {})[m] = [round(est, 4), round(lo, 4), round(hi, 4)]
    report["unjudged_category_questions"] = unjudged
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
