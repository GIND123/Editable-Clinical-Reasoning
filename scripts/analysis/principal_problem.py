"""F21 (exploratory): principal-problem readouts on already-drafted DiReCT graphs, no redrafting.

DiReCT's gold label is the principal diagnosis, the condition that brought the patient in. The hard readout sums
evidence per diagnosis, so a well-documented comorbidity can outrank it (NMI_GAP_ANALYSIS §9.4). Two readout rules,
fixed before looking at their results, re-rank each graph's diagnoses using the note section of each finding:

* ``presentation_first``: diagnoses with at least one supporting rationale built on a presenting finding (Chief
  Complaint or History of Present Illness) rank above the rest; order within each group is the hard readout's.
* ``background_discounted``: rationales whose premise findings all come from background sections (past medical,
  surgical, family or social history; medications; allergies) are dropped before the hard readout.

Each variant is written as an eval directory (``<out>/<variant>/<system>.direct_all.scored.jsonl`` with new ``preds``
and ``string_match``, plus a copy of the exact-match judge cache), so ``direct_hierarchical.py`` scores it unchanged.
Diagnosis pairs that need the exact-match judge are judged with the same prompt as ``evaluate-public`` (local teacher)
unless ``--no-judge``. The base variant is rebuilt too, to check that it reproduces the stored predictions.

``--ceiling`` adds the headroom check: every diagnosis in each graph is judged against the gold principal diagnosis
(``<out>/ceiling/``), giving how often the gold is anywhere in the graph and how often it is there but not ranked
first. Only the second group can be helped by any re-ranking rule.

Credentialed data: run locally only; prints aggregate counts only.
  python scripts/analysis/principal_problem.py --eval-dir outputs/eval/direct_v0_1 --systems clinblueprint ...
"""
from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Dict, List

import numpy as np

from clinblueprint.eval.accuracy import string_judge
from clinblueprint.readout.hard import HardReadout
from clinblueprint.schema.graph import ReasoningGraph, Relation, normalize_label, split_dx_key
from clinblueprint.utils.io import iter_jsonl

PRESENTATION = ("chief complaint", "history of present illness", "hpi", "presenting complaint")
BACKGROUND = ("past medical history", "pmh", "past surgical history", "family history", "social history",
              "medications", "medications on admission", "allergies")


def _section(o) -> str:
    return (o.section or "").strip().lower().rstrip(":")


def is_presentation(o) -> bool:
    s = _section(o)
    return any(s == k or s.startswith(k) for k in PRESENTATION)


def is_background(o) -> bool:
    s = _section(o)
    return any(s == k or s.startswith(k) for k in BACKGROUND)


def ranking(G: ReasoningGraph, ro: HardReadout, variant: str) -> List[str]:
    """Diagnosis leaves, best first, under one readout rule."""
    H = G
    if variant == "background_discounted":
        H = G.copy_deep()
        drop = [r.id for r in H.rationales.values()
                if r.premises and all(p in H.observations and is_background(H.observations[p]) for p in r.premises)]
        for rid in drop:
            H.remove(rid)
        changed = True
        while changed:  # rationales that chained through a dropped one
            dangling = [r.id for r in H.rationales.values()
                        if any(p not in H.observations and p not in H.rationales for p in r.premises)]
            changed = bool(dangling)
            for rid in dangling:
                H.remove(rid)
    if not H.diagnoses:
        return []
    ddx = ro(H)
    order = [k for k, _ in ddx.top(len(ddx))]
    if variant == "presentation_first":
        supported = set()
        for r in G.rationales.values():
            if r.relation == Relation.SUPPORTS and r.target in G.diagnoses and any(
                    p in G.observations and is_presentation(G.observations[p]) for p in r.premises):
                supported.add(G.diagnoses[r.target].key)
        order = [k for k in order if k in supported] + [k for k in order if k not in supported]
    out: List[str] = []
    for k in order:
        leaf = split_dx_key(k)[1]
        if leaf not in out:
            out.append(leaf)
    return out


def judge_pairs(pairs: Dict[tuple, tuple], cache_path: Path, endpoint: str, model: str) -> None:
    from clinblueprint.eval.public_eval import JUDGE_SCHEMA
    from clinblueprint.models import prompts as P
    from clinblueprint.models.local_server import LocalChatClient, ServerConfig
    from clinblueprint.schema.serialize import extract_json_object

    client = LocalChatClient(ServerConfig(endpoint=endpoint, model=model, temperature=0.0, max_tokens=20,
                                          enable_thinking=False, concurrency=64), "physionet")
    lock = threading.Lock()
    with open(cache_path, "a", encoding="utf-8") as fh:
        def work(item):
            key, (a, b) = item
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

        client.map(work, sorted(pairs.items()), label="pp-judge", progress_every=500)


def ceiling(a: argparse.Namespace, ro: HardReadout, sj, out: Path) -> Dict[str, dict]:
    """Is the gold principal diagnosis anywhere among the graph's diagnoses, and at which rank (base readout)?"""
    cdir = out / "ceiling"
    cdir.mkdir(parents=True, exist_ok=True)
    cache_path = cdir / "judge_cache.jsonl"
    cache: Dict[tuple, bool] = {}
    for src in [Path(d) / "judge_cache.jsonl" for d in a.eval_dir] + sorted(out.glob("*/judge_cache.jsonl")):
        if src.exists() and src != cache_path:  # exact-match caches only (the hier_* caches use another format)
            cache.update({(c["a"], c["b"]): c["same"] for c in iter_jsonl(src) if "same" in c})
    if cache_path.exists():
        cache.update({(c["a"], c["b"]): c["same"] for c in iter_jsonl(cache_path)})
    cases: Dict[str, List[tuple]] = {}
    todo: Dict[tuple, tuple] = {}
    for d in a.eval_dir:
        for sysname in a.systems:
            src = Path(d) / f"{sysname}.direct_all.scored.jsonl"
            if not src.exists():
                continue
            for r in iter_jsonl(src):
                if not (r.get("parsed") and r.get("graph") and r.get("gold")):
                    continue
                leaves = ranking(ReasoningGraph.from_dict(r["graph"]), ro, "base")
                cases.setdefault(sysname, []).append((r["gold"], leaves))
                for leaf in leaves:
                    key = (normalize_label(leaf), normalize_label(r["gold"]))
                    if leaf and not sj(leaf, r["gold"]) and key not in cache:
                        todo[key] = (leaf, r["gold"])
    if todo and not a.no_judge:
        judge_pairs(todo, cache_path, a.judge_endpoint, a.judge_model)
        cache.update({(c["a"], c["b"]): c["same"] for c in iter_jsonl(cache_path)})
    rep: Dict[str, dict] = {"unjudged_pairs": sum(1 for k in todo if k not in cache)}
    for sysname, rows in cases.items():
        ranks = []
        for gold, leaves in rows:
            hit = [i for i, leaf in enumerate(leaves) if leaf and (
                sj(leaf, gold) or cache.get((normalize_label(leaf), normalize_label(gold)), False))]
            ranks.append(hit[0] + 1 if hit else None)
        n = len(ranks)
        present = [k for k in ranks if k is not None]
        rep[sysname] = {"n_graphs": n,
                        "median_diagnoses": float(np.median([len(lv) for _, lv in rows])) if rows else None,
                        "gold_anywhere": round(len(present) / n, 3) if n else None,
                        "gold_first": round(sum(k == 1 for k in present) / n, 3) if n else None,
                        "gold_present_not_first": round(sum(k > 1 for k in present) / n, 3) if n else None}
    (cdir / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", action="append", required=True, help="repeatable")
    ap.add_argument("--systems", nargs="+", required=True, help="graph systems to re-rank")
    ap.add_argument("--out", default="outputs/analysis/principal_problem")
    ap.add_argument("--variants", nargs="*", default=["base", "presentation_first", "background_discounted"])
    ap.add_argument("--judge-endpoint", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--judge-model", default="teacher")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--ceiling", action="store_true", help="also judge every graph diagnosis against the gold")
    a = ap.parse_args()

    ro, sj = HardReadout(None), string_judge(0.6)
    out = Path(a.out)
    summary: Dict[str, dict] = {}
    for variant in a.variants:
        vdir = out / variant
        vdir.mkdir(parents=True, exist_ok=True)
        cache_path = vdir / "judge_cache.jsonl"
        cache: Dict[tuple, bool] = {}
        for d in a.eval_dir:  # merge the exact-match caches of the source directories
            src = Path(d) / "judge_cache.jsonl"
            if src.exists():
                for c in iter_jsonl(src):
                    cache[(c["a"], c["b"])] = c["same"]
        if not cache_path.exists():
            with open(cache_path, "w", encoding="utf-8") as fh:
                for (ka, kb), v in cache.items():
                    fh.write(json.dumps({"a": ka, "b": kb, "same": v}) + "\n")
        else:
            cache.update({(c["a"], c["b"]): c["same"] for c in iter_jsonl(cache_path)})
        todo: Dict[tuple, tuple] = {}
        for d in a.eval_dir:
            for sysname in a.systems:
                src = Path(d) / f"{sysname}.direct_all.scored.jsonl"
                if not src.exists():
                    continue
                rows, changed, reproduced, parsed = [], 0, 0, 0
                for r in iter_jsonl(src):
                    r = dict(r)
                    if r.get("parsed") and r.get("graph"):
                        parsed += 1
                        G = ReasoningGraph.from_dict(r["graph"])
                        preds = ranking(G, ro, variant)[:3]
                        reproduced += preds == r["preds"][:3] if variant == "base" else 0
                        changed += bool(preds[:1] != r["preds"][:1])
                        r["preds"] = preds
                        r["string_match"] = [bool(p and r["gold"] and sj(p, r["gold"])) for p in preds]
                        for p, m in zip(preds, r["string_match"]):
                            key = (normalize_label(p), normalize_label(r["gold"]))
                            if p and r["gold"] and not m and key not in cache:
                                todo[key] = (p, r["gold"])
                    rows.append(r)
                with open(vdir / src.name, "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r) + "\n")
                summary[f"{variant}/{sysname}"] = {"parsed": parsed, "top1_changed": changed,
                                                   **({"base_reproduced": reproduced} if variant == "base" else {})}
        summary[f"{variant}/new_judge_pairs"] = len(todo)
        if todo and not a.no_judge:
            judge_pairs(todo, cache_path, a.judge_endpoint, a.judge_model)
    if a.ceiling:
        summary["ceiling"] = ceiling(a, ro, sj, out)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
