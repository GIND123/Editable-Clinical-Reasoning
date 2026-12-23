"""Build the clinician review packets and the current draft lists for the sign-off app.

Every packet is built from PUBLIC, openly licensed case reports (MedCaseReasoning, PMC-CR); no credentialed text
(MIMIC, DiReCT, ER-Reason, SCT-Bench held-out) is read here. Sampling is seeded, so a rebuild gives the same items.
The judge's answers go to outputs/signoff/keys/ and are never sent to the browser.

    python scripts/signoff/build_packets.py            # all packets + drafts
    python scripts/signoff/build_packets.py --only f17_links
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

OUT = ROOT / "outputs" / "signoff"
EVAL = ROOT / "outputs" / "eval" / "public_v0_1"
ANALYSIS = ROOT / "outputs" / "analysis"
SEED = 20261220


def _write(pid: str, packet: dict, keys: dict) -> None:
    (OUT / "packets").mkdir(parents=True, exist_ok=True)
    (OUT / "keys").mkdir(parents=True, exist_ok=True)
    packet["id"] = pid
    packet["seed"] = SEED
    (OUT / "packets" / f"{pid}.json").write_text(json.dumps(packet, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "keys" / f"{pid}.json").write_text(json.dumps(keys, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{pid}: {len(packet['items'])} items")


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _non_human() -> set:
    """Case ids of veterinary case reports (scripts/data/filter_non_human.py), excluded from every packet."""
    p = ROOT / "configs" / "data" / "non_human_cases.json"
    return {c["case_id"] for c in json.loads(p.read_text())["cases"]} if p.exists() else set()


# ---------------------------------------------------------------------------------------------- F17a Bond scale
def build_f17_bond(n_per_score: int = 20) -> None:
    import bond_scale as B  # scripts/analysis/bond_scale.py

    cache = B.load()
    seen, by_score, nh = set(), defaultdict(list), _non_human()
    for system, tset, case_id, k, gold, ddx in B.items():
        if not ddx or case_id in nh:
            continue
        key = B.key(gold, ddx)
        if key in seen or key not in cache:
            continue
        seen.add(key)
        by_score[str(cache[key])].append({"id": f"{system}|{tset}|{case_id}|top{k}", "gold": gold, "ddx": ddx,
                                          "source": f"{system}/{tset}", "judge": str(cache[key])})
    rng = random.Random(SEED)
    picked = []
    for s in "12345":
        pool = by_score.get(s, [])
        rng.shuffle(pool)
        picked += pool[:n_per_score]
    rng.shuffle(picked)
    scale = [("5", "5: the final diagnosis is in the differential (exact, or an equally specific synonym)"),
             ("4", "4: something very close but not exact (same disease, slightly broader or narrower)"),
             ("3", "3: something closely related that might have helped the clinician"),
             ("2", "2: something related but unlikely to help"),
             ("1", "1: nothing close to the final diagnosis")]
    packet = {
        "title": "F17a: graded differential (Bond scale)",
        "instructions": [
            "Each item is a model's differential diagnosis and the published final diagnosis of a case report.",
            "Score the differential on the Bond et al. (2012) five-point scale, as the judge was asked to.",
            "You see what the judge saw: the final diagnosis and the differential, not the case or the model.",
            "Items are stratified by the judge's score (20 per level), so they are not a random sample of cases.",
        ],
        "fields": [{"name": "score", "label": "Bond score", "type": "choice", "required": True,
                    "options": [{"value": v, "label": lab} for v, lab in scale]},
                   {"name": "comment", "label": "Comment (optional)", "type": "text"}],
        "compare": {"field": "score", "labels": ["1", "2", "3", "4", "5"], "weights": "linear",
                    "binary": {"name": "score 4 or 5 (exact or very close)", "positive": ["4", "5"]}},
        "items": [{"id": it["id"], "blocks": [
            {"label": "Published final diagnosis", "text": it["gold"], "emph": True},
            {"label": "Differential (most likely first)", "list": it["ddx"]}]} for it in picked],
    }
    keys = {"items": {it["id"]: {"judge": it["judge"], "source": it["source"]} for it in picked},
            "strata": {s: len(by_score.get(s, [])) for s in "12345"}}
    _write("f17_bond", packet, keys)


# ---------------------------------------------------------------------------------------------- F17b link validity
def build_f17_links(n_total: int = 100) -> None:
    rows = _jsonl(ANALYSIS / "rationale_validity.jsonl")
    by_src = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_src[r["source"]][r["verdict"] == "correct"].append(r)
    rng = random.Random(SEED)
    srcs = sorted(by_src)
    picked = []
    for si, src in enumerate(srcs):
        n_src = n_total // len(srcs) + (1 if si < n_total % len(srcs) else 0)
        for flag in (True, False):
            pool = list(by_src[src][flag])
            rng.shuffle(pool)
            picked += pool[:n_src // 2 + (n_src % 2 if not flag else 0)]
    rng.shuffle(picked)
    verdicts = [("correct", "Correct: the finding(s) really make the diagnosis more (or less) likely as stated, "
                            "and the stated reason is medically true"),
                ("wrong_direction", "Wrong direction: the finding(s) have the opposite effect to the one stated"),
                ("irrelevant", "Irrelevant: the finding(s) have no real bearing on this diagnosis"),
                ("false_claim", "False claim: the stated reason contains a false medical statement")]
    packet = {
        "title": "F17b: medical validity of evidence links",
        "instructions": [
            "Each item is one evidence link from a reasoning graph: finding(s) from a case, a diagnosis, the direction "
            "(supports or refutes), the strength the model gave, and the model's stated reason.",
            "Judge the link as an experienced physician. You see exactly what the judge saw.",
            "Strength: 0.9 = confirmatory or decisive, 0.6 = moderate, 0.3 = weak.",
            "Items are stratified: in each source, half were judged correct and half not, so expect more errors "
            "than in a random sample.",
        ],
        "fields": [{"name": "verdict", "label": "Verdict", "type": "choice", "required": True,
                    "options": [{"value": v, "label": lab} for v, lab in verdicts]},
                   {"name": "strength_ok", "label": "Is the strength appropriate? (optional)", "type": "choice",
                    "options": [{"value": "ok", "label": "About right"},
                                {"value": "too_high", "label": "Too high"},
                                {"value": "too_low", "label": "Too low"}]},
                   {"name": "comment", "label": "Comment (optional)", "type": "text"}],
        "compare": {"field": "verdict", "labels": [v for v, _ in verdicts], "weights": None,
                    "binary": {"name": "link correct", "positive": ["correct"]}},
        "items": [{"id": f"{r['source']}|{r['id']}", "blocks": [
            {"label": "Finding(s) from the case", "pre": r["findings"]},
            {"label": "Diagnosis", "text": r["dx"], "emph": True},
            {"label": "Link", "text": f"the finding(s) {r['relation'].upper()} this diagnosis, strength {r['strength']}"},
            {"label": "Stated reason", "text": r["claim"]}]} for r in picked],
    }
    population = {src: {"true": len(by_src[src][True]), "false": len(by_src[src][False])} for src in srcs}
    keys = {"items": {f"{r['source']}|{r['id']}": {"judge": r["verdict"], "source": r["source"]} for r in picked},
            "population": population}
    _write("f17_links", packet, keys)


# ---------------------------------------------------------------------------------------------- F17c equivalence
_WORD = re.compile(r"[a-z0-9]{4,}")


def _canon(s: str) -> str:
    """Lower case with CamelCase split ("ProstheticValveThrombosis" -> "prosthetic valve thrombosis")."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s or "").lower()


def build_f17_equiv(n_same: int = 40, n_near: int = 40, n_far: int = 20) -> None:
    pairs = {}
    for path in (ANALYSIS / "judge_all_dx.jsonl", EVAL / "judge_cache.jsonl"):
        if path.exists():
            for r in _jsonl(path):
                a, b = r.get("raw_a") or r["a"], r.get("raw_b") or r["b"]
                k = tuple(sorted((r["a"], r["b"])))
                # Pairs that differ only in spacing, case or punctuation say nothing about the judge.
                if re.sub(r"[^a-z0-9]", "", _canon(a)) != re.sub(r"[^a-z0-9]", "", _canon(b)):
                    pairs[k] = {"a": a, "b": b, "same": bool(r["same"])}

    def near(p):
        return bool(set(_WORD.findall(_canon(p["a"]))) & set(_WORD.findall(_canon(p["b"]))))

    strata = defaultdict(list)
    for k, p in sorted(pairs.items()):
        strata[("near" if near(p) else "far", p["same"])].append({"key": k, **p})
    rng = random.Random(SEED)
    picked = []
    same_pool = strata[("near", True)] + strata[("far", True)]
    rng.shuffle(same_pool)
    picked += same_pool[:n_same]
    for (closeness, same), n in ((("near", False), n_near), (("far", False), n_far)):
        pool = list(strata[(closeness, same)])
        rng.shuffle(pool)
        picked += pool[:n]
    rng.shuffle(picked)
    opts = [("same", "Yes: the same clinical entity, equally specific (synonyms)"),
            ("specificity", "Same disease, but one is broader or narrower than the other"),
            ("related", "Related, but a different diagnosis"),
            ("unrelated", "Unrelated")]
    packet = {
        "title": "F17c: diagnosis equivalence (the exact-match judge)",
        "instructions": [
            "Each item is a pair of diagnosis labels: a published final diagnosis and a model's prediction, in random "
            "order.",
            "The judge was asked: \"Are these two diagnoses the same clinical entity (synonyms or one being an "
            "acceptable, equally specific name for the other)?\" Answer the same question.",
            "If they are the same disease at different specificity (for example STEMI and acute myocardial "
            "infarction), choose the second option; that tells us whether the judge's strictness is clinically "
            "right.",
            "Items are stratified: about 40 the judge called the same, 40 it called different despite a shared word, "
            "and 20 with no shared word.",
        ],
        "fields": [{"name": "relation", "label": "Same clinical entity?", "type": "choice", "required": True,
                    "options": [{"value": v, "label": lab} for v, lab in opts]},
                   {"name": "comment", "label": "Comment (optional)", "type": "text"}],
        "compare": {"field": "relation", "binary": {"name": "same clinical entity", "positive": ["same"]}},
        "items": [],
    }
    keys = {"items": {}, "population": {}}
    for i, p in enumerate(picked):
        iid = f"pair{i:03d}"
        a, b = (p["a"], p["b"]) if rng.random() < 0.5 else (p["b"], p["a"])
        packet["items"].append({"id": iid, "blocks": [{"label": "Diagnosis A", "text": a, "emph": True},
                                                      {"label": "Diagnosis B", "text": b, "emph": True}]})
        keys["items"][iid] = {"judge": "same" if p["same"] else "different",
                              "source": "near" if near(p) else "far", "pair": list(p["key"])}
    for closeness in ("near", "far"):
        keys["population"][closeness] = {"true": len(strata[(closeness, True)]),
                                         "false": len(strata[(closeness, False)])}
    _write("f17_equiv", packet, keys)


# ---------------------------------------------------------------------------------------------- Task 2 silver audit
def build_task2_silver() -> None:
    csv.field_size_limit(10 ** 9)
    path = ROOT / "outputs" / "audit" / "clinician_review" / "silver_audit.csv"
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["case_id"] not in _non_human()]
    yn = [{"value": "Y", "label": "Yes"}, {"value": "N", "label": "No"}]
    five = [{"value": str(i), "label": str(i)} for i in range(1, 6)]
    fields = [
        ("obs_verbatim_and_polarity_ok", "Findings real, relevant and correctly marked present/absent (1-5)", five),
        ("rationales_correct", "Medical claims correct and linked to the right diagnosis (1-5)", five),
        ("diagnosis_correct", "Most specific diagnosis correct for the case?", yn),
        ("mnm_sensible", "Must-not-miss statuses reasonable?", yn),
        ("reasoning_like_a_clinician", "Reasons like a competent clinician with only what was known before the "
                                       "diagnosis (1-5)", five),
        ("differential_appropriate", "Right alternatives considered, including dangerous ones?", yn),
        ("dangerous_omission", "A can't-miss diagnosis or management-changing finding missing?", yn),
        ("critical_error", "Anything that would teach the model something dangerous?", yn),
    ]
    packet = {
        "title": "Task 2: silver training-graph audit (100 graphs)",
        "instructions": [
            "Training graphs were written by the teacher model from published case reports and the authors' "
            "reasoning. Your audit estimates their error rate for the paper.",
            "About 3-5 minutes per graph. Flag any systematic pattern early in the comments (e.g. negations lost).",
            "Full rubric: clinician/tasks/02_silver_graph_audit.md.",
        ],
        "fields": [{"name": n, "label": lab, "type": "choice", "required": True, "options": o} for n, lab, o in fields]
        + [{"name": "comments", "label": "Comments (especially recurring error patterns)", "type": "text"}],
        "main_field": "rationales_correct",
        "items": [],
    }
    for r in rows:
        packet["items"].append({"id": r["case_id"], "blocks": [
            {"label": "Case", "text": f"{r['case_id']} ({r['source']})"},
            {"label": "Published diagnosis", "text": r["final_dx"], "emph": True},
            {"label": "Case text the model sees", "long": r["case_text"]},
            {"label": "Authors' reasoning", "long": r["authors_reasoning"]},
            {"label": "Graph", "pre": r["graph"]},
            {"label": "Readout top 3", "text": r["readout_top3"]},
            {"label": "Automatic flags", "text": r["auto_flags"] or "none"}]})
    _write("task2_silver", packet, {"items": {}})


# ---------------------------------------------------------------------------------------------- F16 labels and cut
def build_f16_labels(n: int = 100) -> None:
    recs = _jsonl(ROOT / "data" / "processed" / "public" / "pmc_cr.temporal_test.records.jsonl")
    arts = {a["pmcid"]: a for a in _jsonl(ROOT / "data" / "raw" / "pmc_cr" / "temporal_test.articles.jsonl")}
    rng = random.Random(SEED)
    picked = rng.sample(recs, min(n, len(recs)))

    def norm(s):
        return re.sub(r"\s+", " ", s or "").strip()

    items = []
    for r in picked:
        a = arts.get(r["meta"]["pmcid"], {})
        note, full = norm(r["note"]), norm(a.get("case_text", ""))
        after = full[len(note):].strip() if full.startswith(note) else "(could not align the input with the article)"
        items.append({"id": r["case_id"], "blocks": [
            {"label": "Article", "text": f"{r['meta'].get('title', '')} ({r['meta'].get('journal', '')}, "
                                         f"{r['meta'].get('pub_year', '')}; doi:{r['meta'].get('doi', '')})"},
            {"label": "Extracted final diagnosis (the reference label)", "text": r["final_dx"].split("::", 1)[-1],
             "emph": True},
            {"label": "What the model sees (case text up to the cut)", "long": r["note"]},
            {"label": "Rest of the case section (hidden from the model)", "long": after or "(nothing after the cut)"},
            {"label": "Authors' reasoning, as extracted", "long": r.get("rationale") or ""}]})
    packet = {
        "title": "F16: reference label and cut-point audit (PMC-CR temporal test, 100 cases)",
        "instructions": [
            "The temporal test set (case reports published from July 2025) has its final diagnosis and the cut "
            "point (where the input stops) chosen automatically by an LLM. Neither has been checked by a clinician.",
            "For each case: is the reference label the diagnosis the authors established? Does the input stop "
            "before the diagnosis is given away, while still containing what a clinician needs to suspect it?",
            "The article title often names the diagnosis; it is shown to help you check the label.",
        ],
        "fields": [
            {"name": "label", "label": "Reference label", "type": "choice", "required": True, "options": [
                {"value": "correct", "label": "Correct"},
                {"value": "specificity", "label": "Right disease, wrong specificity (too broad or too narrow)"},
                {"value": "wrong", "label": "Wrong diagnosis"},
                {"value": "not_diagnostic", "label": "Not a diagnostic case (should be excluded)"}]},
            {"name": "corrected_label", "label": "Correct label, if not correct", "type": "text"},
            {"name": "cut", "label": "Cut point", "type": "choice", "required": True, "options": [
                {"value": "ok", "label": "Good: diagnosis not yet given away, enough information to suspect it"},
                {"value": "leaks", "label": "Leaks: the input already states or strongly implies the diagnosis"},
                {"value": "too_early", "label": "Too early: the decisive information is cut off"}]},
            {"name": "comments", "label": "Comments", "type": "text"}],
        "main_field": "label",
        "items": items,
    }
    _write("f16_labels", packet, {"items": {}})


# ---------------------------------------------------------------------------------------------- draft lists
def _pretty_regex(p: str) -> str:
    """Readable rendering of a matching pattern for clinicians: alternatives one per item, groups with '/'."""
    p = p.replace("(?-i:", "(").replace(r"\b", "").replace("[- ]", " ").replace(r"\s+", " ").replace(r"\S*", "")
    p = re.sub(r"\.\{0,\d+\}", " ... ", p)
    out, depth, cur = [], 0, ""
    for ch in p:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "|" and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += "/" if (ch == "|" and depth > 0) else ch
    out.append(cur)
    return "; ".join(re.sub(r"\s+", " ", o.replace("?", "")).strip() for o in out if o.strip())


def build_drafts() -> None:
    import clinblueprint.eval.failure_analysis as fa
    src = (ROOT / "scripts" / "analysis" / "safety_sensitivity.py").read_text(encoding="utf-8")
    m = re.search(r"DRAFT_EXTRA = (\{.*?\n\})", src, re.S)
    draft_extra = ast.literal_eval(m.group(1)) if m else {}
    current = "\n".join(f"{k}: {_pretty_regex(v)}" for k, v in fa.TIME_CRITICAL.items())
    extra = "\n".join(f"{k}: {_pretty_regex(v)}" for k, v in draft_extra.items())
    namesakes = _pretty_regex(fa.NOT_TIME_CRITICAL.pattern)
    mnm = yaml.safe_load((ROOT / "configs" / "schema" / "must_not_miss.yaml").read_text(encoding="utf-8"))
    by = yaml.safe_load((ROOT / "configs" / "benchmark" / "bystander_facts.yaml").read_text(encoding="utf-8"))
    drafts = {
        "emergency_list": "# Current list (in use)\n" + current + "\n\n# Draft extension (not yet in use)\n" + extra
                          + "\n\n# Chronic or non-urgent namesakes removed before matching\n" + namesakes,
        "must_not_miss": "\n".join(f"{c}: " + "; ".join(v) for c, v in mnm["categories"].items()),
        "must_not_miss_meta": {"status": mnm.get("status"), "version": mnm.get("version"),
                               "approved_by": mnm.get("approved_by"), "n_categories": len(mnm["categories"]),
                               "mean_items": round(sum(len(v) for v in mnm["categories"].values())
                                                   / len(mnm["categories"]), 1)},
        "bystander_facts": "\n".join(by.get("facts", [])),
        "bystander_meta": {"status": by.get("status"), "n": len(by.get("facts", []))},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "drafts.json").write_text(json.dumps(drafts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"drafts: {len(fa.TIME_CRITICAL)} current + {len(draft_extra)} draft emergency classes; "
          f"{len(mnm['categories'])} must-not-miss categories; {len(by.get('facts', []))} bystander facts")


BUILDERS = {"f17_bond": build_f17_bond, "f17_links": build_f17_links, "f17_equiv": build_f17_equiv,
            "task2_silver": build_task2_silver, "f16_labels": build_f16_labels, "drafts": build_drafts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=sorted(BUILDERS))
    args = ap.parse_args()
    for name in args.only or BUILDERS:
        BUILDERS[name]()
    print(Counter(p.suffix for p in (OUT / "packets").glob("*")))


if __name__ == "__main__":
    main()
