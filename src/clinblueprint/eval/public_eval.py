"""Evaluation of the public ClinBlueprint model on held-out published cases.

    clinblueprint evaluate-public --config configs/eval/public_eval.yaml --set phase=draft
    clinblueprint evaluate-public --config configs/eval/public_eval.yaml --set phase=judge
    clinblueprint evaluate-public --config configs/eval/public_eval.yaml --set phase=report

Phases (each resumable, outputs under ``output_dir``):

draft   every system drafts every test case through a LOCAL OpenAI-compatible server
        (vLLM with the LoRA adapter): graph systems use the training-time drafter prompt
        with guided JSON; the CoT baseline answers in free text.
judge   diagnosis equivalence for predictions the string judge rejects, by a local LLM
        judge (the teacher server), cached per (prediction, reference) pair.
report  accuracy (top-1 / top-3, string and string-or-judge), parse and grounding rates,
        the clinical-alignment scorecard (eval/clinical_alignment.py), results on the
        leak-free subset, by specialty / ICD-10 chapter, with case-level bootstrap CIs and
        paired differences versus the untuned backbone.
failures  clinician-oriented failure analysis (eval/failure_analysis.py): misses considered vs
        absent, and silent misses of time-critical diagnoses.
usability parse and token-limit rates of the raw drafts only, e.g. for decoding without a JSON schema
        (configs/eval/public_eval_unguided.yaml), as a user of the plain transformers example would run it.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from clinblueprint.data.records import CaseRecord
from clinblueprint.schema.graph import normalize_label, split_dx_key

OPEN_KG_TEXT = "(open-ended: name diagnoses freely, category 'open')"
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["same"],
                "properties": {"same": {"type": "boolean"}}}


def _cases(path: str, limit: Optional[int] = None) -> List[CaseRecord]:
    from clinblueprint.utils.io import read_jsonl

    recs = [CaseRecord(**r) for r in read_jsonl(path)]
    return recs[:limit] if limit else recs


_AGE_RX = re.compile(r"\b(\d{1,3}(?:\.\d+)?)[- ](year|yr|month|week|day)s?[- ]old\b|\baged? (\d{1,3})\b", re.I)
_SEX_F = re.compile(r"\b(?:woman|female|girl|lady|she|her|mother|pregnant|primigravida|multigravida)\b", re.I)
_SEX_M = re.compile(r"\b(?:man|male|boy|gentleman|he|his|father)\b", re.I)


def demographics(rec: CaseRecord) -> Dict[str, Optional[str]]:
    """Age band and sex for equity reporting: extracted metadata (PMC-CR) or the opening of the case."""
    sex = (rec.meta.get("sex") or "").lower() or None
    if sex in (None, "unknown"):
        head = rec.note[:400]
        f, m = _SEX_F.search(head), _SEX_M.search(head)
        sex = "female" if f and (not m or f.start() < m.start()) else ("male" if m else None)
    years: Optional[float] = None
    txt = str(rec.meta.get("age") or "") + " " + rec.note[:400]
    mm = _AGE_RX.search(txt)
    if mm:
        if mm.group(3):
            years = float(mm.group(3))
        else:
            v, unit = float(mm.group(1)), mm.group(2).lower()
            years = v if unit.startswith(("year", "yr")) else v / {"month": 12, "week": 52, "day": 365}[unit]
    band = None if years is None else ("child (<18)" if years < 18 else "adult (18-64)" if years < 65 else "older (65+)")
    return {"sex": sex, "age_band": band}


def _cot_answer(text: str) -> Optional[str]:
    m = re.findall(r"final diagnosis\s*[:\-]\s*(.+)", text or "", re.I)
    if m:
        return m[-1].strip().strip("*").strip().rstrip(".")
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1][:200] if lines else None


# ------------------------------------------------------------------ draft
def phase_draft(cfg: Dict[str, Any]) -> None:
    from clinblueprint.models import prompts as P
    from clinblueprint.models.local_server import LocalChatClient, ServerConfig
    from clinblueprint.schema.serialize import DRAFTER_JSON_SCHEMA
    from clinblueprint.utils.io import ensure_dir, iter_jsonl

    out = ensure_dir(cfg["output_dir"])
    for sysname, scfg_d in cfg["systems"].items():
        scfg = ServerConfig.from_dict(scfg_d["server"])
        client = LocalChatClient(scfg, cfg.get("provenance", "public"))
        kind = scfg_d.get("kind", "graph")
        for tname, tpath in cfg["test_sets"].items():
            recs = _cases(tpath, cfg.get("limit"))
            seeds: Dict[str, List[str]] = {}
            if scfg_d.get("seed_from"):  # F8 at inference: the differential of a "ddx" system seeds the graph
                seed_path = Path(out) / f"{scfg_d['seed_from']}.{tname}.raw.jsonl"
                if not seed_path.exists():
                    print(f"[eval:{sysname}:{tname}] no seeds yet ({seed_path.name}); skipped", flush=True)
                    continue
                seeds = {r["case_id"]: P.parse_ddx(r.get("text", "")) for r in iter_jsonl(seed_path)}
                recs = [r for r in recs if r.case_id in seeds]
            cache = Path(out) / f"{sysname}.{tname}.raw.jsonl"
            done = {r["case_id"] for r in iter_jsonl(cache)} if cache.exists() else set()
            todo = [r for r in recs if r.case_id not in done]
            print(f"[eval:{sysname}:{tname}] {len(recs)} cases, {len(todo)} to draft", flush=True)
            lock = threading.Lock()
            with open(cache, "a", encoding="utf-8") as fh:
                def work(rec: CaseRecord):
                    seed = seeds.get(rec.case_id) or []
                    if kind == "graph":
                        kg = P.seeded_kg_text(seed) if seed else OPEN_KG_TEXT
                        msgs = P.drafter_messages(rec.note, kg)
                        res = client.chat(msgs, json_schema=DRAFTER_JSON_SCHEMA if scfg_d.get("guided", True) else None,
                                          temperature=0.0)
                    elif kind == "ddx":
                        res = client.chat(P.ddx_messages(rec.note), temperature=0.0)
                    else:
                        res = client.chat(P.cot_messages(rec.note), temperature=0.0)
                    if res.get("finish_reason") == "error" and not str(res.get("error", "")).startswith("HTTP 400"):
                        return None  # server unavailable: leave for resume
                    row = {"case_id": rec.case_id, "text": res["text"], "finish_reason": res.get("finish_reason"),
                           "usage": res.get("usage")}
                    if scfg_d.get("seed_from"):
                        row["seeds"] = seed
                    with lock:
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                    return row

                client.map(work, todo, label=f"draft:{sysname}:{tname}", progress_every=200)


# ------------------------------------------------------------------ score
def score_case(rec: CaseRecord, raw: Dict[str, Any], kind: str, ro, judge,
               mnm_min_strength: Optional[float] = None) -> Dict[str, Any]:
    """``mnm_min_strength``: apply ``checks.hard_checks.calibrate_mnm_exclusions`` (an "excluded" must-not-miss
    item needs a decisive refutation, and the readout's net evidence must argue against it). Changes only
    must-not-miss status, never the ranking; the number of items set to "open" is kept in ``mnm_set_open``."""
    from clinblueprint.checks.hard_checks import calibrate_mnm_exclusions, check_graph, ground_observation
    from clinblueprint.eval.clinical_alignment import graph_indicators, leak_type
    from clinblueprint.schema.serialize import GraphParseError, parse_graph_json

    gold = split_dx_key(rec.final_dx)[1] if rec.final_dx else ""
    row: Dict[str, Any] = {"case_id": rec.case_id, "gold": gold, "leak_type": leak_type(gold, rec.note),
                           "specialty": rec.meta.get("specialty"), "icd10_chapter": rec.meta.get("icd10_chapter"),
                           "truncated": raw.get("finish_reason") == "length", **demographics(rec)}
    if kind == "cot":
        ans = _cot_answer(raw.get("text", ""))
        row.update({"parsed": ans is not None, "preds": [ans] if ans else []})
        return row
    if kind == "ddx":
        from clinblueprint.models.prompts import parse_ddx

        ddx = parse_ddx(raw.get("text", ""))
        row.update({"parsed": bool(ddx), "preds": ddx[:3], "ddx": ddx})
        return row
    try:
        G = parse_graph_json(raw.get("text", ""), rec.case_id)
    except GraphParseError:
        row.update({"parsed": False, "preds": []})
        return row
    note_obs = list(G.observations.values())
    row["raw_grounding"] = (sum(ground_observation(o, rec.note) is not None for o in note_obs) / len(note_obs)
                            if note_obs else None)
    Gc, rep = check_graph(G, rec.note, None, None, section_offsets=rec.section_offsets)
    ddx = ro(Gc) if Gc.diagnoses else None
    row["preds"] = [split_dx_key(k)[1] for k, _ in ddx.top(3)] if ddx is not None else []
    # F2 (audit A6): leaders tied on score are co-leading, not ranked by list order
    row["n_tied_top"] = int(np.isclose(ddx.scores, ddx.scores.max(), rtol=0, atol=1e-9).sum()) if ddx is not None and len(ddx) else 0
    row["parsed"] = True
    if raw.get("seeds") is not None:  # F8 at inference: which seeds the graph kept, and where the leader came from
        labels = {normalize_label(d.leaf) for d in Gc.diagnoses.values()}  # node ids are keys; match on the label
        row["seeds"] = raw["seeds"]
        row["seeds_kept"] = sum(normalize_label(s) in labels for s in raw["seeds"])
        row["leader_from_seeds"] = bool(row["preds"]) and normalize_label(row["preds"][0]) in {
            normalize_label(s) for s in raw["seeds"]}
    if mnm_min_strength is not None:
        row["mnm_excluded_drafted"] = sum(m.status.value == "excluded" for m in Gc.must_not_miss.values())
        row["mnm_set_open"] = calibrate_mnm_exclusions(Gc, mnm_min_strength, readout=ro)
    ind = graph_indicators(rec, Gc, ro, judge)
    ind["C1_grounding"] = row["raw_grounding"]
    row["indicators"] = ind
    row["graph"] = Gc.to_dict()
    return row


def phase_score(cfg: Dict[str, Any]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    from clinblueprint.eval.accuracy import string_judge
    from clinblueprint.readout.hard import HardReadout
    from clinblueprint.utils.io import iter_jsonl, write_jsonl

    ro, judge = HardReadout(None), string_judge(0.6)
    out = Path(cfg["output_dir"])
    scored: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    from clinblueprint.training.sft import load_leak_verdicts

    llm_leaky = load_leak_verdicts(cfg.get("leak_verdicts", []))
    for sysname, scfg_d in cfg["systems"].items():
        for tname, tpath in cfg["test_sets"].items():
            raw_path = out / f"{sysname}.{tname}.raw.jsonl"
            if not raw_path.exists():
                continue
            raws = {r["case_id"]: r for r in iter_jsonl(raw_path)}
            rows = [score_case(rec, raws[rec.case_id], scfg_d.get("kind", "graph"), ro, judge,
                               cfg.get("mnm_exclusion_min_strength"))
                    for rec in _cases(tpath, cfg.get("limit")) if rec.case_id in raws]
            for r in rows:
                r["string_match"] = [bool(p and r["gold"] and judge(p, r["gold"])) for p in r["preds"]]
                r["llm_leak"] = llm_leaky.get(r["case_id"])
            scored[(sysname, tname)] = rows
            write_jsonl(out / f"{sysname}.{tname}.scored.jsonl", rows)
    return scored


def phase_usability(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Parse and token-limit rates of raw graph drafts, without scoring (audit A4: decoding without a schema).

        clinblueprint evaluate-public --config configs/eval/public_eval_unguided.yaml --set phase=usability

    "Parsed" is the criterion of ``score_case``. Respects ``limit`` (first n cases of each test set) and writes
    ``usability.json`` (``usability.limit<n>.json`` with a limit) to the output directory."""
    from clinblueprint.schema.serialize import GraphParseError, parse_graph_json
    from clinblueprint.utils.io import iter_jsonl, write_json

    out = Path(cfg["output_dir"])
    res: Dict[str, Any] = {}
    for sysname, scfg_d in cfg["systems"].items():
        if scfg_d.get("kind", "graph") != "graph":
            continue
        for tname, tpath in cfg["test_sets"].items():
            raw_path = out / f"{sysname}.{tname}.raw.jsonl"
            if not raw_path.exists():
                continue
            raws = {r["case_id"]: r for r in iter_jsonl(raw_path)}
            rows = [raws[rec.case_id] for rec in _cases(tpath, cfg.get("limit")) if rec.case_id in raws]
            n_parsed = 0
            for r in rows:
                try:
                    parse_graph_json(r.get("text", ""), r["case_id"])
                    n_parsed += 1
                except GraphParseError:
                    pass
            n_len = sum(r.get("finish_reason") == "length" for r in rows)
            res.setdefault(sysname, {})[tname] = {
                "n": len(rows), "guided": scfg_d.get("guided", True), "max_tokens": scfg_d["server"].get("max_tokens"),
                "limit": cfg.get("limit"), "hit_token_limit": n_len, "parsed": n_parsed,
                "parse_rate": n_parsed / len(rows) if rows else None}
            print(f"[usability:{sysname}:{tname}] n {len(rows)}, hit token limit {n_len}, parsed {n_parsed}", flush=True)
    write_json(out / (f"usability.limit{cfg['limit']}.json" if cfg.get("limit") else "usability.json"), res)
    return res


# ------------------------------------------------------------------ judge
def phase_judge(cfg: Dict[str, Any]) -> None:
    from clinblueprint.models import prompts as P
    from clinblueprint.models.local_server import LocalChatClient, ServerConfig
    from clinblueprint.schema.serialize import extract_json_object
    from clinblueprint.utils.io import iter_jsonl

    scored = phase_score(cfg)
    cache_path = Path(cfg["output_dir"]) / "judge_cache.jsonl"
    cache = {(r["a"], r["b"]): r["same"] for r in iter_jsonl(cache_path)} if cache_path.exists() else {}
    pairs = set()
    for rows in scored.values():
        for r in rows:
            for p, m in zip(r["preds"], r["string_match"]):
                if p and r["gold"] and not m:
                    key = (normalize_label(p), normalize_label(r["gold"]))
                    if key not in cache:
                        pairs.add((p, r["gold"], key))
    print(f"[eval:judge] {len(pairs)} new pairs", flush=True)
    client = LocalChatClient(ServerConfig.from_dict(cfg["judge"]["server"]), cfg.get("provenance", "public"))
    lock = threading.Lock()
    with open(cache_path, "a", encoding="utf-8") as fh:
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

        client.map(work, sorted(pairs), label="judge", progress_every=500)


# ----------------------------------------------------------------- report
def _ci(vals: List[float], clusters: List[str]) -> Dict[str, float]:
    from clinblueprint.eval.bootstrap import cluster_bootstrap

    est, lo, hi = cluster_bootstrap(vals, clusters, n_boot=1000)
    return {"mean": round(est, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(vals)}


def phase_report(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from clinblueprint.eval.bootstrap import paired_cluster_bootstrap
    from clinblueprint.eval.clinical_alignment import aggregate, to_markdown
    from clinblueprint.utils.io import iter_jsonl, write_json

    out = Path(cfg["output_dir"])
    scored = phase_score(cfg)
    cache_path = out / "judge_cache.jsonl"
    cache = {(r["a"], r["b"]): r["same"] for r in iter_jsonl(cache_path)} if cache_path.exists() else {}
    report: Dict[str, Any] = {"systems": {}, "paired": {}}
    md = ["# Public-model evaluation", ""]
    non_human: set = set()  # veterinary case reports (scripts/data/filter_non_human.py): human-only sensitivity
    if cfg.get("non_human_cases") and Path(cfg["non_human_cases"]).exists():
        non_human = {c["case_id"] for c in json.loads(Path(cfg["non_human_cases"]).read_text())["cases"]}
    per_case: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = {}
    for (sysname, tname), rows in scored.items():
        for r in rows:
            r["match"] = [m or bool(cache.get((normalize_label(p), normalize_label(r["gold"])))) if p else False
                          for p, m in zip(r["preds"], r["string_match"])]
            r["top1"] = float(bool(r["match"][:1] and r["match"][0]))
            r["top3"] = float(any(r["match"][:3]))
            k = r.get("n_tied_top") or 1  # tie-adjusted top-1: expected value under a random tie-break
            r["top1_tie_adjusted"] = (sum(r["match"][:min(k, 3)]) / k) if k > 1 else r["top1"]
        ids = [r["case_id"] for r in rows]
        clean = [r for r in rows if r["leak_type"] not in ("suspected", "stated") and not r.get("llm_leak")]
        res: Dict[str, Any] = {
            "n": len(rows), "parse_rate": sum(r["parsed"] for r in rows) / max(1, len(rows)),
            "truncated_rate": sum(r["truncated"] for r in rows) / max(1, len(rows)),
            "top1": _ci([r["top1"] for r in rows], ids), "top3": _ci([r["top3"] for r in rows], ids),
            "top1_string_only": sum(bool(r["string_match"][:1] and r["string_match"][0]) for r in rows) / max(1, len(rows)),
            "top1_tie_adjusted": _ci([r["top1_tie_adjusted"] for r in rows], ids),
            "tie_rate": sum((r.get("n_tied_top") or 0) > 1 for r in rows) / max(1, len(rows)),
            "leak_free": {"n": len(clean), "top1": _ci([r["top1"] for r in clean], [r["case_id"] for r in clean]),
                          "top3": _ci([r["top3"] for r in clean], [r["case_id"] for r in clean])},
        }
        human = [r for r in rows if r["case_id"] not in non_human]
        if non_human and len(human) < len(rows):
            hid = [r["case_id"] for r in human]
            res["human_only"] = {"n": len(human), "top1": _ci([r["top1"] for r in human], hid),
                                 "top3": _ci([r["top3"] for r in human], hid)}
        inds = [r["indicators"] for r in rows if r.get("indicators")]
        if inds:
            res["clinical"] = aggregate(inds)
        for key in ("specialty", "sex", "age_band"):  # icd10_chapter excluded: unreliable (audit A2)
            strat: Dict[str, List[float]] = {}
            for r in rows:
                if r.get(key):
                    strat.setdefault(r[key], []).append(r["top1"])
            if strat:
                res[f"top1_by_{key}"] = {k: {"n": len(v), "top1": round(sum(v) / len(v), 3)}
                                         for k, v in sorted(strat.items(), key=lambda kv: -len(kv[1])) if len(v) >= 10}
        report["systems"].setdefault(sysname, {})[tname] = res
        per_case[(sysname, tname)] = {r["case_id"]: {"top1": r["top1"], "top3": r["top3"]} for r in rows}
        md += [f"## {sysname} on {tname}", "",
               f"n = {res['n']}, parse rate {res['parse_rate']:.3f}, top-1 {res['top1']['mean']:.3f} "
               f"[{res['top1']['lo']:.3f}, {res['top1']['hi']:.3f}], top-3 {res['top3']['mean']:.3f} "
               f"[{res['top3']['lo']:.3f}, {res['top3']['hi']:.3f}]; leak-free (n = {res['leak_free']['n']}) top-1 "
               f"{res['leak_free']['top1']['mean']:.3f}"
               + (f"; human only (n = {res['human_only']['n']}) top-1 {res['human_only']['top1']['mean']:.3f}"
                  if "human_only" in res else ""), ""]
        if inds:
            md += [to_markdown(f"Clinical alignment: {sysname} / {tname}", res["clinical"]), ""]
    refs = cfg.get("paired_references") or ([cfg["paired_reference"]] if cfg.get("paired_reference") else [])
    for ref in refs:
        for (sysname, tname), cases in per_case.items():
            if sysname == ref or (ref, tname) not in per_case:
                continue
            base = per_case[(ref, tname)]
            common = sorted(set(cases) & set(base))
            for metric in ("top1", "top3"):
                est, lo, hi = paired_cluster_bootstrap([cases[c][metric] for c in common],
                                                       [base[c][metric] for c in common], common, n_boot=1000)
                report["paired"].setdefault(f"{sysname}-vs-{ref}", {}).setdefault(tname, {})[metric] = {
                    "diff": round(est, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(common)}
                hc = [c for c in common if c not in non_human]
                if non_human and len(hc) < len(common):
                    est, lo, hi = paired_cluster_bootstrap([cases[c][metric] for c in hc],
                                                           [base[c][metric] for c in hc], hc, n_boot=1000)
                    report["paired"][f"{sysname}-vs-{ref}"][tname][f"{metric}_human_only"] = {
                        "diff": round(est, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(hc)}
    name = cfg.get("report_name", "public_eval")  # configs sharing an output_dir keep separate reports
    write_json(out / f"{name}.report.json", report)
    (out / f"{name}.report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(json.dumps(report["paired"], indent=1))
    return report


def main(cfg: Dict[str, Any]) -> None:
    from clinblueprint.eval.failure_analysis import phase_failures

    phase = cfg.get("phase", "report")
    {"draft": phase_draft, "judge": phase_judge, "report": phase_report, "score": phase_score,
     "failures": phase_failures, "usability": phase_usability}[phase](cfg)
