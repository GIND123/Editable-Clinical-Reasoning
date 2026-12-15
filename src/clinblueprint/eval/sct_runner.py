"""Sequential SCT evaluation (Claim A): findings accumulate across timesteps.

For each ER-Reason encounter (or SCT-Bench case):
  1. Draft an initial graph from the vignette (one-liner).
  2. For timestep t: insert evidence_t as a NEW_FINDING; the model links it to
     the fixed differential (re_reason); re-check; read out.
  3. Record Δ log-odds of differential_t, and the full ranking after step t.
Δ values are mapped to −2..+2 with thresholds fitted on a DEV split. The split
and the bootstrap clusters are by patient (``SCTItem.group_id``), falling back
to the encounter, so no patient contributes to both threshold fitting and test.
Reports DxUpdate κ (per-timestep mean), direction, exact match, DxTrajectory ρ,
final top-1, with patient-clustered bootstrap CIs, and link coverage (how often
the new finding was linked to the hypothesis being asked about).

System types (configs/eval/sct*.yaml):
  clinblueprint   graph-mediated updating (``server:`` for a local vLLM endpoint, else in-process HF)
  direct_likert   the model answers each SCT item directly (−2..+2) with the same accumulated findings
                  (``guided: true`` constrains the answer to the five values; ``reason: true`` lets the
                  model reason briefly before a final "Answer: k" line)
  clinblueprint with ``link_focus: true``: F19 (exploratory), the link prompt names the asked hypothesis

    clinblueprint evaluate-sct --config configs/eval/sct_er_reason_v0_1.yaml
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from clinblueprint.data.sct import SCTItem
from clinblueprint.edits.ops import apply_edit
from clinblueprint.edits.types import Edit, EditClass, EditMode, EditOp, ExpectedEffect
from clinblueprint.eval.bootstrap import cluster_bootstrap
from clinblueprint.eval.sct import (delta_to_likert, direction_accuracy, dxupdate_kappa, fit_likert_thresholds,
                                    spearman_rankings)
from clinblueprint.schema.graph import ReasoningGraph, dx_key, normalize_label, split_dx_key


def _by_case(items: Sequence[SCTItem]) -> Dict[str, List[SCTItem]]:
    by: Dict[str, List[SCTItem]] = defaultdict(list)
    for it in items:
        by[it.case_id].append(it)
    return {c: sorted(v, key=lambda s: s.timestep or 0) for c, v in by.items()}


def _run_case(pipe, cid: str, steps: List[SCTItem], link_focus: bool = False) -> List[Dict[str, Any]]:
    vignette = steps[0].vignette
    fixed = [dx_key("open", d) for d in steps[0].differential]
    try:
        G = pipe.drafter.draft(vignette, cid)
    except KeyError:
        G = ReasoningGraph(case_id=cid)
    parse_failed = bool(G.meta.get("parse_failed"))
    G, _ = pipe.check(G, vignette)
    if not fixed:
        # no published differential (SCT-Bench): the asked hypotheses plus the model's own drafted diagnoses,
        # so the readout compares the hypothesis against real alternatives (a single candidate never moves)
        seen = {normalize_label(s.hypothesis) for s in steps}
        fixed = list(dict.fromkeys(dx_key("open", s.hypothesis) for s in steps))
        fixed += [d.key for d in G.diagnoses.values() if normalize_label(d.leaf) not in seen]
    rows: List[Dict[str, Any]] = []
    for i, it in enumerate(steps):
        before = pipe.readout(G, fixed)
        e = Edit(edit_id=it.item_id, case_id=cid, op=EditOp.INSERT, mode=EditMode.ASSERTION,
                 edit_class=EditClass.NEW_FINDING, new_text=it.new_info,
                 measured_dx=dx_key("open", it.hypothesis), expected_effect=ExpectedEffect.NO_CHANGE)
        G2 = apply_edit(G, e)
        obs_id = G2.meta.get("last_inserted")
        if hasattr(pipe.drafter, "link_new_observation"):
            kw = {"focus": it.hypothesis} if link_focus else {}  # F19 (exploratory)
            G2 = pipe.drafter.link_new_observation(G2, obs_id, vignette, candidates=fixed, **kw)
        proposed = (G2.meta.get("links_proposed") or {}).get(obs_id) or []
        proposed = proposed if isinstance(proposed, list) else []
        hyp = normalize_label(it.hypothesis)
        G2, _ = pipe.check(G2, vignette)
        after = pipe.readout(G2, fixed)
        G = G2
        rows.append({
            "case_id": cid, "group_id": it.group_id or cid, "item_id": it.item_id, "timestep": it.timestep,
            "hypothesis": it.hypothesis, "gold_update": it.gold_update,
            "delta_logit": after.logit(e.measured_dx) - before.logit(e.measured_dx),
            "ranking": [split_dx_key(k)[1] for k, _ in after.top(len(fixed))],
            "gold_ranking": it.gold_ranking, "is_final": i == len(steps) - 1, "panel": it.panel,
            "item_type": it.item_type, "n_links": len(proposed), "draft_parse_failed": parse_failed,
            "linked_hypothesis": any(isinstance(ln, dict) and normalize_label(str(ln.get("leaf", ""))) == hyp
                                     for ln in proposed),
        })
    return rows


def run_sequential(pipe, items: Sequence[SCTItem], concurrency: int = 1,
                   link_focus: bool = False) -> List[Dict[str, Any]]:
    """Each case runs its timesteps in order; with ``concurrency`` > 1 cases run in parallel threads
    (only for drafters that are thread-safe, e.g. a local inference server)."""
    by = _by_case(items)
    if concurrency <= 1:
        return [r for cid, steps in by.items() for r in _run_case(pipe, cid, steps, link_focus)]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {cid: ex.submit(_run_case, pipe, cid, steps, link_focus) for cid, steps in by.items()}
        return [r for cid in by for r in futs[cid].result()]


_INT_RX = re.compile(r"(?<![\d.])([+-]?\s*[0-2])(?!\d|\.\d)")  # an integer -2..2, not part of 0.5 or 12


def parse_likert(text: str) -> Optional[int]:
    m = _INT_RX.findall((text or "").strip())
    return int(m[-1].replace(" ", "")) if m else None


_ANSWER_RX = re.compile(r"answer\s*[:=]?\s*[*_`]*\s*([+-]?\s*[0-2])(?!\d|\.\d)", re.I)


def parse_likert_reasoned(text: str) -> Optional[int]:
    """The last "Answer: k" in a reasoned reply; else an integer on the last non-empty line; else None
    (an integer inside the reasoning, e.g. "2 days", is not taken as the answer)."""
    m = _ANSWER_RX.findall(text or "")
    if m:
        return int(m[-1].replace(" ", ""))
    lines = [ln for ln in (text or "").strip().splitlines() if ln.strip()]
    return parse_likert(lines[-1]) if lines and len(lines[-1]) <= 20 else None


LIKERT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer"],
                 "properties": {"answer": {"type": "integer", "enum": [-2, -1, 0, 1, 2]}}}


LIKERT_CHOICES = ["-2", "-1", "0", "1", "2"]


def run_direct_likert(client, items: Sequence[SCTItem], concurrency: int = 32,
                      guided: Any = False, reason: bool = False, max_tokens: int = 16) -> List[Dict[str, Any]]:
    """Free-text comparator: the model answers each item directly, seeing the findings of earlier timesteps.

    ``guided`` constrains the answer to the five Likert values (``{"answer": k}``) for models that do not
    follow "answer with the integer only" (MedGemma 2 starts explaining and is cut off at 16 tokens);
    ``guided: choice`` constrains the reply to exactly one of the five strings instead. The JSON form allows
    free whitespace, and Qwen3-4B filled its 16 tokens with blank lines (84% unparsed on ER-Reason, 14 Dec).
    ``reason`` lets the model reason briefly before a final "Answer: k" line (a stronger comparator)."""
    from clinblueprint.models.prompts import sct_likert_messages

    constraint: Dict[str, Any] = {"json_schema": None}
    if guided == "choice" and not reason:
        constraint = {"choice": LIKERT_CHOICES}
    elif guided and not reason:
        constraint = {"json_schema": LIKERT_SCHEMA}

    def work(steps: List[SCTItem]) -> List[Dict[str, Any]]:
        out = []
        for i, it in enumerate(steps):
            res = client.chat(sct_likert_messages(it.vignette, it.hypothesis, it.new_info,
                                                  [s.new_info for s in steps[:i]], reason=reason),
                              temperature=0.0, max_tokens=max_tokens, **constraint)
            parse = parse_likert_reasoned if reason else parse_likert
            out.append({"case_id": it.case_id, "group_id": it.group_id or it.case_id, "item_id": it.item_id,
                        "timestep": it.timestep, "hypothesis": it.hypothesis, "gold_update": it.gold_update,
                        "answer_text": res.get("text", ""), "pred_update": parse(res.get("text", "")),
                        "is_final": i == len(steps) - 1, "panel": it.panel, "item_type": it.item_type})
        return out

    by = _by_case(items)
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {cid: ex.submit(work, steps) for cid, steps in by.items()}
        return [r for cid in by for r in futs[cid].result()]


def _split(rows: List[Dict[str, Any]], dev_frac: float, seed: int):
    groups = sorted({r.get("group_id") or r["case_id"] for r in rows})
    random.Random(seed).shuffle(groups)
    dev = set(groups[: int(len(groups) * dev_frac)])
    g = lambda r: r.get("group_id") or r["case_id"]  # noqa: E731
    dv = [r for r in rows if g(r) in dev and r["gold_update"] is not None]
    te = [r for r in rows if g(r) not in dev and r["gold_update"] is not None]
    return dev, dv, te, g


def score(rows: List[Dict[str, Any]], dev_frac: float = 0.3, seed: int = 0, n_boot: int = 2000) -> Dict[str, Any]:
    dev, dv, te, g = _split(rows, dev_frac, seed)
    t1, t2 = fit_likert_thresholds([r["delta_logit"] for r in dv], [r["gold_update"] for r in dv]) if dv else (0.25, 1.0)
    for r in rows:
        r["pred_update"] = delta_to_likert(r["delta_logit"], t1, t2)
    k = dxupdate_kappa([(r["timestep"], r["gold_update"], r["pred_update"]) for r in te])
    rhos = [spearman_rankings(r["ranking"], r["gold_ranking"]) for r in te if r.get("gold_ranking")]
    rhos = [x for x in rhos if x is not None]
    fin = [r for r in te if r["is_final"] and r.get("gold_ranking")]
    top1 = [float(normalize_label(r["ranking"][0]) == normalize_label(r["gold_ranking"][0])) for r in fin if r["ranking"]]
    direction = [float(np.sign(r["pred_update"]) == np.sign(r["gold_update"])) for r in te]
    return {
        "thresholds": [t1, t2], "n_dev_groups": len(dev), "n_test_items": len(te),
        "n_test_groups": len({g(r) for r in te}), "dxupdate": k,
        "direction_ci95": cluster_bootstrap(direction, [g(r) for r in te], n_boot=n_boot) if te else None,
        "dxtrajectory_rho": float(np.mean(rhos)) if rhos else None, "n_rho": len(rhos),
        "final_top1": float(np.mean(top1)) if top1 else None,
        "zero_delta_rate": float(np.mean([r["delta_logit"] == 0 for r in te])) if te else None,
        "link_coverage": float(np.mean([bool(r.get("linked_hypothesis")) for r in te])) if te else None,
        "draft_parse_failure_cases": len({r["case_id"] for r in rows if r.get("draft_parse_failed")}),
        **_credit(te, "pred_update"),
    }


def _credit(te: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """Official SCT aggregate scoring where panels exist: credit = panel(answer) / panel(modal answer)."""
    from clinblueprint.eval.sct import aggregate_credit

    rows = [r for r in te if r.get("panel")]
    if not rows:
        return {}
    panel = lambda r: {int(k): float(v) for k, v in r["panel"].items()}  # noqa: E731
    return {"sct_credit": float(np.mean([aggregate_credit(r[key], panel(r)) for r in rows])), "n_credit_items": len(rows),
            "sct_credit_modal_answer_baseline": float(np.mean([aggregate_credit(r["gold_update"], panel(r)) for r in rows]))}


def score_direct(rows: List[Dict[str, Any]], dev_frac: float = 0.3, seed: int = 0, n_boot: int = 2000) -> Dict[str, Any]:
    """Same test split as :func:`score` (no thresholds to fit); unparsable answers count as 0."""
    _, _, te, g = _split(rows, dev_frac, seed)
    for r in te:
        r["pred_scored"] = r["pred_update"] if r["pred_update"] is not None else 0
    k = dxupdate_kappa([(r["timestep"], r["gold_update"], r["pred_scored"]) for r in te])
    direction = [float(np.sign(r["pred_scored"]) == np.sign(r["gold_update"])) for r in te]
    return {
        "n_test_items": len(te), "n_test_groups": len({g(r) for r in te}), "dxupdate": k,
        "direction_ci95": cluster_bootstrap(direction, [g(r) for r in te], n_boot=n_boot) if te else None,
        "unparsed_rate": float(np.mean([r["pred_update"] is None for r in te])) if te else None,
        "answer_distribution": {str(a): sum(1 for r in te if r["pred_scored"] == a) for a in (-2, -1, 0, 1, 2)},
        "direction_accuracy": direction_accuracy([r["pred_scored"] for r in te], [r["gold_update"] for r in te]),
        **_credit(te, "pred_scored"),
    }


def main(cfg: Dict[str, Any]) -> None:
    from clinblueprint.eval.system_factory import build_system
    from clinblueprint.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl

    items = [SCTItem(**d) for d in read_jsonl(cfg["sct_items"])]
    if cfg.get("item_types"):
        items = [i for i in items if (i.item_type or "diagnosis") in set(cfg["item_types"])]
    if cfg.get("limit_cases"):
        keep = sorted({i.case_id for i in items})[: int(cfg["limit_cases"])]
        items = [i for i in items if i.case_id in set(keep)]
    out = ensure_dir(cfg["output_dir"])
    dev_frac, seed = cfg.get("dev_frac", 0.3), cfg.get("seed", 0)
    for spec in cfg["systems"]:
        if (Path(out) / f"{spec['name']}.sct_summary.json").exists() and not cfg.get("rerun", False):
            print(spec["name"], "already scored (set rerun=true to repeat)", flush=True)
            continue
        if spec["type"] == "direct_likert":
            from clinblueprint.models.local_server import LocalChatClient, ServerConfig

            client = LocalChatClient(ServerConfig.from_dict(spec["server"]), cfg.get("provenance", "physionet"))
            rows = run_direct_likert(client, items, concurrency=spec["server"].get("concurrency", 32),
                                     guided=spec.get("guided", False), reason=bool(spec.get("reason", False)),
                                     max_tokens=int(spec["server"].get("max_tokens", 16)))
            summary = score_direct(rows, dev_frac, seed)
        else:
            system = build_system(spec, cfg, {})
            rows = run_sequential(system.pipe, items, concurrency=spec.get("server", {}).get("concurrency", 1)
                                  if spec.get("server") else 1, link_focus=bool(spec.get("link_focus", False)))
            summary = score(rows, dev_frac, seed)
        write_jsonl(Path(out) / f"{spec['name']}.sct_rows.jsonl", rows)
        write_json(Path(out) / f"{spec['name']}.sct_summary.json", summary)
        print(spec["name"], {k: summary.get(k) for k in ("n_test_items", "dxupdate", "dxtrajectory_rho", "final_top1",
                                                         "link_coverage", "unparsed_rate", "sct_credit")}, flush=True)
