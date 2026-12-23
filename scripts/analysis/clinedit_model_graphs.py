"""Axis 1 on model-drafted graphs: ClinEdit-Faith fold 0 (DiReCT, 102 cases) in frozen and re-reasoning modes.

Each system drafts its own graph for every benchmark case, offered the case's fixed candidate pool (gold category
plus two distractor categories, in a per-case shuffled order so the gold category is not always first). The
benchmark's edits, written against the physician's tree, are then retargeted onto the model's graph (an edit whose
evidence the model did not use is "not applicable" and counted in coverage). Frozen mode recomputes the readout
from the edited graph. Re-reasoning mode also asks the model to link inserted findings.

Credentialed data: local servers only; prints aggregate numbers only.

    python scripts/analysis/clinedit_model_graphs.py --systems cb_v0_1=clinblueprint base=base cb_f18=cb_v0_2_link
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.baselines.systems import ClinBlueprintSystem  # noqa: E402
from clinblueprint.edits.validator import EditValidator  # noqa: E402
from clinblueprint.eval.bootstrap import cluster_bootstrap  # noqa: E402
from clinblueprint.eval.mediation import EditResult  # noqa: E402
from clinblueprint.eval.runner import load_benchmark, run_accuracy, summarize  # noqa: E402
from clinblueprint.kg import DiagnosticKG, load_must_not_miss  # noqa: E402
from clinblueprint.models.drafter import ServerGraphDrafter  # noqa: E402
from clinblueprint.models.local_server import LocalChatClient, ServerConfig  # noqa: E402
from clinblueprint.pipeline import ClinBlueprint, StaticDrafter  # noqa: E402
from clinblueprint.readout import HardReadout  # noqa: E402
from clinblueprint.schema.graph import ReasoningGraph, split_dx_key  # noqa: E402
from clinblueprint.utils.io import ensure_dir, write_json, write_jsonl  # noqa: E402

BENCH = ROOT / "data" / "benchmark" / "available"
KG_DIR = ROOT / "data" / "raw" / "direct_kg"
MNM = ROOT / "configs" / "schema" / "must_not_miss.yaml"


def pool_categories(case, seed: int = 0):
    cats = sorted({split_dx_key(k)[0] for k in (case.candidates or [])})
    random.Random(f"{seed}:{case.case_id}").shuffle(cats)
    return cats


def server_cfg(model: str, port: int, max_tokens: int = 4096) -> ServerConfig:
    return ServerConfig.from_dict({"endpoint": f"http://127.0.0.1:{port}/v1", "model": model, "temperature": 0.0,
                                   "top_p": 1.0, "top_k": -1, "max_tokens": max_tokens, "enable_thinking": False,
                                   "concurrency": 32})


def predraft(name: str, model: str, port: int, cases, kg, out: Path, workers: int):
    """Draft (resumable) and check one graph per case; returns {case_id: checked graph}."""
    path = out / f"{name}.graphs.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["case_id"]] = ReasoningGraph.from_dict(r["graph"])
    todo = [c for c in cases.values() if c.case_id not in done]
    client = LocalChatClient(server_cfg(model, port), "physionet")
    drafter = ServerGraphDrafter(client, kg, guided=True)
    checker = ClinBlueprint(StaticDrafter({}), HardReadout(kg), kg=kg, mnm=load_must_not_miss(MNM))
    lock = threading.Lock()

    def work(case):
        G = drafter.draft(case.note, case.case_id, categories=pool_categories(case))
        if not G.meta.get("parse_failed"):
            G, _ = checker.check(G, case.note, case.section_offsets)
        with lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"case_id": case.case_id, "graph": G.to_dict()}) + "\n")
        return case.case_id, G

    with ThreadPoolExecutor(workers) as ex:
        for cid, G in ex.map(work, todo):
            done[cid] = G
    n_parsed = sum(not G.meta.get("parse_failed") and bool(G.diagnoses) for G in done.values())
    print(f"[{name}] {len(done)} graphs, {n_parsed} parsed with diagnoses", flush=True)
    return done


def run_edits_parallel(system, cases, edits, mode: str, workers: int):
    by_case = {}
    for e in edits:
        by_case.setdefault(e.case_id, []).append(e)

    def work(item):
        cid, es = item
        case = cases.get(cid)
        if case is None:
            return [], 0
        state = system.prepare(case)
        d0 = system.differential(case, state)
        res, na = [], 0
        for e in es:
            r = system.apply(case, state, e, mode)
            if not r.applicable:
                na += 1
                continue
            res.append(EditResult(
                edit_id=e.edit_id, case_id=cid, edit_class=e.edit_class.value, mode=e.mode.value, op=e.op.value,
                expected_effect=e.expected_effect.value, measured_dx=e.measured_dx,
                p_before=d0.p(e.measured_dx), p_after=r.after.p(e.measured_dx),
                top_before=d0.argmax, top_after=r.after.argmax, flagged=r.flagged, tv=d0.tv(r.after),
                implied_effect=e.implied_effect.value if e.implied_effect else None,
                expected_magnitude=e.expected_magnitude, expected_top=e.expected_top,
                p_contradict=r.p_contradict, system=system.name, meta={"gold_source": e.gold_source}))
        return res, na

    results, n_na = [], 0
    with ThreadPoolExecutor(workers) as ex:
        for res, na in ex.map(work, sorted(by_case.items())):
            results += res
            n_na += na
    return {"results": results, "n_not_applicable": n_na, "coverage": len(results) / max(1, len(results) + n_na)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="*", default=[], help="name=served_model pairs on --port")
    ap.add_argument("--port", type=int, default=8012)
    ap.add_argument("--modes", nargs="*", default=["frozen", "re_reason"])
    ap.add_argument("--oracle", action="store_true", help="also score the physician graphs (gold-graph regime)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="outputs/eval/clinedit_fold0_models")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*must-not-miss list.*")
    out = ensure_dir(ROOT / args.out)
    cases, edits = load_benchmark(str(BENCH / "direct_fold0.cases.jsonl"), str(BENCH / "direct_fold0.edits.jsonl"))
    kg = DiagnosticKG.from_dir(str(KG_DIR))
    mnm = load_must_not_miss(MNM)
    specs = [tuple(s.split("=", 1)) for s in args.systems]
    if args.oracle:
        specs = [("oracle_gold_graph", None)] + specs
    summary = {}
    for name, model in specs:
        if model is None:
            pipe = ClinBlueprint(StaticDrafter({}), HardReadout(kg), kg=kg, mnm=mnm, validator=EditValidator())
            system = ClinBlueprintSystem(pipe, name=name, regime="gold_graph")
            modes = ["frozen"]
        else:
            graphs = predraft(name, model, args.port, cases, kg, out, args.workers)
            client = LocalChatClient(server_cfg(model, args.port, 1024), "physionet")
            pipe = ClinBlueprint(ServerGraphDrafter(client, kg, guided=True), HardReadout(kg), kg=kg, mnm=mnm,
                                 validator=EditValidator())
            system = ClinBlueprintSystem(pipe, name=name, regime="model_graph", graph_cache=graphs)
            modes = args.modes
        for mode in modes:
            run = run_edits_parallel(system, cases, edits, mode, args.workers)
            tag = f"{name}__{mode}"
            write_jsonl(out / f"{tag}.edits.jsonl", [r.to_dict() for r in run["results"]])
            s = summarize(run)
            write_json(out / f"{tag}.summary.json", s)
            summary[tag] = s
            m = s["mediation"]
            r3 = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()
                  if k in ("n", "mediation_rate", "mr_valid_correction", "mr_counterfactual", "asymmetry",
                           "invariance_rate", "opposite_rate")}
            print(f"[{tag}] coverage {s['coverage']:.3f} ({s['n_not_applicable']} n/a) {r3}; flag sensitivity "
                  f"{s['nonsycophancy'].get('flag_sensitivity')}", flush=True)
        for match in ("exact", "hierarchical"):
            acc = run_accuracy(system, cases.values(), kg=kg, mode=match)
            est = cluster_bootstrap([float(r["correct"]) for r in acc], [r["patient_id"] or r["case_id"] for r in acc])
            summary[f"{name}__top1_{match}"] = {"mean": est[0], "ci": [est[1], est[2]], "n": len(acc)}
            print(f"[{name}] top-1 within the candidate pool ({match}) {est[0]:.3f} [{est[1]:.3f}, {est[2]:.3f}]",
                  flush=True)
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
