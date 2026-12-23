"""Turn harvested PMC case reports into diagnostic cases (CaseRecord) with a LOCAL LLM.

    clinblueprint build-pmc-cases --config configs/data/pmc_cases.yaml

For each article (``harvest-pmc`` output) a local model reads the title,
abstract, the case presentation split into numbered sentences, and the
discussion, and returns JSON with:

* whether the report is about one patient and about *establishing a diagnosis*
  (reports on the treatment of an already-known disease are excluded);
* the final diagnosis in the authors' words;
* the index of the first sentence that names, confirms or reports the decisive
  result for that diagnosis (the "diagnostic moment");
* the alternatives the authors considered and the key reasoning steps, each
  with a quote copied from the article;
* patient age and sex, specialty and ICD-10 chapter (for representativeness
  audits, docs/CLINICAL_ALIGNMENT_AUDIT.md).

Validity rules applied in code, not trusted to the model:

1. **Verbatim input.** The model input is the authors' own case text truncated
   *before* the diagnostic moment: never rewritten, so reasoning-graph
   observations can be grounded as exact substrings.
2. **Leakage.** A case is dropped if the final diagnosis string (or all of its
   distinctive words in one sentence) occurs in the truncated text, or if a
   second LLM pass judges that the text states or establishes the diagnosis.
3. **Quote-verified reasoning.** A reasoning statement is kept only if its
   quote is found (exact or fuzzy >= 90) in the article. Statements become the
   numbered ``rationale`` text, in the MedCaseReasoning format.
4. **Enough pre-diagnostic information.** At least ``min_sentences`` sentences
   and ``min_chars`` characters before the diagnostic moment.
"""

from __future__ import annotations

import json
import random
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from clinblueprint.data.records import CaseRecord
from clinblueprint.schema.graph import dx_key, normalize_label

EXTRACT_VERSION = "pmc-extract-v1"

SPECIALTIES = [
    "cardiology", "critical care", "dermatology", "emergency medicine", "endocrinology", "gastroenterology",
    "genetics", "geriatrics", "hematology", "hepatology", "infectious disease", "nephrology", "neurology",
    "neurosurgery", "obstetrics and gynecology", "oncology", "ophthalmology", "orthopedics", "otolaryngology",
    "pediatrics", "psychiatry", "pulmonology", "radiology", "rheumatology", "surgery", "toxicology", "urology",
    "vascular medicine", "other",
]
ICD10_CHAPTERS = [
    "Certain infectious and parasitic diseases", "Neoplasms",
    "Diseases of the blood and blood-forming organs and certain disorders involving the immune mechanism",
    "Endocrine, nutritional and metabolic diseases", "Mental and behavioural disorders",
    "Diseases of the nervous system", "Diseases of the eye and adnexa", "Diseases of the ear and mastoid process",
    "Diseases of the circulatory system", "Diseases of the respiratory system", "Diseases of the digestive system",
    "Diseases of the skin and subcutaneous tissue", "Diseases of the musculoskeletal system and connective tissue",
    "Diseases of the genitourinary system", "Pregnancy, childbirth and the puerperium",
    "Certain conditions originating in the perinatal period",
    "Congenital malformations, deformations and chromosomal abnormalities",
    "Symptoms, signs and abnormal clinical and laboratory findings, not elsewhere classified",
    "Injury, poisoning and certain other consequences of external causes",
    "External causes of morbidity and mortality", "Factors influencing health status and contact with health services",
    "Codes for special purposes",
]

EXTRACT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["single_patient", "diagnostic_case", "final_diagnosis", "diagnosis_sentence", "differential",
                 "key_reasoning", "age", "sex", "specialty", "icd10_chapter"],
    "properties": {
        "single_patient": {"type": "boolean"},
        "diagnostic_case": {"type": "boolean"},
        "final_diagnosis": {"type": "string"},
        "diagnosis_sentence": {"type": ["integer", "null"]},
        "differential": {"type": "array", "maxItems": 8, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["diagnosis", "reasoning", "quote"],
            "properties": {"diagnosis": {"type": "string"}, "reasoning": {"type": "string"},
                           "quote": {"type": "string"}}}},
        "key_reasoning": {"type": "array", "maxItems": 6, "items": {
            "type": "object", "additionalProperties": False, "required": ["statement", "quote"],
            "properties": {"statement": {"type": "string"}, "quote": {"type": "string"}}}},
        "age": {"type": "string"},
        "sex": {"enum": ["female", "male", "other", "unknown"]},
        "specialty": {"enum": SPECIALTIES},
        "icd10_chapter": {"enum": ICD10_CHAPTERS},
    },
}

EXTRACT_SYSTEM = """You prepare published case reports for a study of diagnostic reasoning. You read one case report and return JSON only.

Fields:
- single_patient: true only if the report describes one patient.
- diagnostic_case: true only if establishing the diagnosis was a central problem of the case. False if the diagnosis was known from the start and the report is about treatment, surgical or anaesthetic technique, or an outcome.
- final_diagnosis: the specific final diagnosis the authors established, in their words, as a short noun phrase (no explanation).
- diagnosis_sentence: the number N of the FIRST case sentence [SN] that names, confirms, or reports the decisive result establishing the final diagnosis (for example histopathology, culture or PCR identification, a genetic result, decisive imaging, or the authors stating the diagnosis). null if the diagnosis is already named or known in sentence 1 or 2.
- differential: the alternative diagnoses the authors considered before reaching the final diagnosis. For each: the diagnosis, one sentence on why it was considered and why it was excluded or not favoured, and a quote copied exactly from the article that supports this.
- key_reasoning: up to 6 key reasoning steps by which the authors reached the final diagnosis, each with a quote copied exactly from the article.
- age: the patient's age as stated (e.g. "45 years", "6 weeks"); "unknown" if not stated.
- sex: female, male, other, or unknown.
- specialty: the clinical specialty that best fits the diagnostic problem.
- icd10_chapter: the ICD-10 chapter of the final diagnosis.

Quotes must be exact substrings of the article text shown (copy them; at most 40 words each). Use only what the article says."""

EXTRACT_USER = """TITLE: {title}

ABSTRACT:
{abstract}

CASE PRESENTATION (numbered sentences):
{case}

DISCUSSION:
{discussion}

Return the JSON."""

LEAK_SYSTEM = "You check clinical vignettes for answer leakage. Return JSON only."
LEAK_USER = """Final diagnosis: {dx}

Case presentation:
{case}

Does the case presentation itself state the final diagnosis (or an equivalent name or abbreviation for it), or report a test result that by itself establishes it? Prior, unrelated diagnoses do not count.
Return {{"leaks": true|false, "evidence": "<the sentence that leaks, or empty>"}}."""
LEAK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["leaks", "evidence"],
               "properties": {"leaks": {"type": "boolean"}, "evidence": {"type": "string"}}}

_ABBREV = {"dr", "mr", "mrs", "ms", "prof", "vs", "e.g", "i.e", "etc", "fig", "figs", "no", "approx", "al", "inc",
           "jr", "st", "ca", "cf", "ref", "refs", "resp", "sp", "spp", "var", "viz", "mt", "ft", "pt", "pts",
           "a.m", "p.m", "u.s", "u.k", "dept", "univ", "vol", "max", "min", "wk", "wks", "yr", "yrs", "mo", "mos"}
_GENERIC = {"disease", "syndrome", "disorder", "acute", "chronic", "primary", "secondary", "left", "right",
            "bilateral", "type", "with", "associated", "induced", "related", "infection", "of", "the", "and",
            "due", "to", "in", "a", "an", "lesion", "mass", "tumor", "tumour", "cancer", "carcinoma", "benign",
            "malignant", "severe", "mild", "multiple", "rare", "case", "patient", "atypical", "presentation",
            "syndrome", "deficiency", "secondary", "congenital", "variant", "form", "stage"}


# ------------------------------------------------------------ sentences
def split_sentences(text: str) -> List[Tuple[int, int]]:
    """Character spans of sentences. Newlines (paragraphs, table rows, sub-headings) always split."""
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r"[^\n]+", text):
        line, base = m.group(0), m.start()
        start = 0
        for e in re.finditer(r"[.!?][\"'”’)\]]*\s+", line):
            end = e.end()
            before = line[start:e.start() + 1]
            tok = re.findall(r"([A-Za-z][A-Za-z.]*)\.$", before)
            nxt = line[end:end + 1]
            if tok and (tok[0].lower().rstrip(".") in _ABBREV or len(tok[0]) == 1):
                continue  # abbreviation or initial ("S. aureus", "Dr.")
            if nxt and not (nxt.isupper() or nxt.isdigit() or nxt in "([\"'“"):
                continue  # next token starts lower-case: not a sentence boundary
            seg = line[start:end].strip()
            if seg:
                s0 = base + start + (len(line[start:end]) - len(line[start:end].lstrip()))
                spans.append((s0, s0 + len(seg)))
            start = end
        seg = line[start:].strip()
        if seg:
            s0 = base + start + (len(line[start:]) - len(line[start:].lstrip()))
            spans.append((s0, s0 + len(seg)))
    return spans


def numbered(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    return "\n".join(f"[S{i + 1}] {text[a:b]}" for i, (a, b) in enumerate(spans))


# ------------------------------------------------------------- checks
def _norm(s: str) -> str:
    return " " + normalize_label(s) + " "


def string_leak(dx: str, prompt: str) -> Optional[str]:
    """Reason string if the final diagnosis visibly leaks into the case prompt."""
    nd, npm = normalize_label(dx), _norm(prompt)
    if nd and f" {nd} " in npm:
        return "dx_string_in_prompt"
    toks = [t for t in nd.split() if len(t) >= 4 and t not in _GENERIC]
    if toks:
        for a, b in split_sentences(prompt):
            ns = _norm(prompt[a:b])
            if all(f" {t} " in ns for t in toks):
                return "dx_tokens_in_one_sentence"
    return None


def quote_found(quote: str, article: str, threshold: float = 90.0) -> bool:
    q = re.sub(r"\s+", " ", (quote or "").strip().strip("\"'“”"))
    if len(q) < 12:
        return False
    hay = re.sub(r"\s+", " ", article)
    if q in hay or q.lower() in hay.lower():
        return True
    try:
        from rapidfuzz import fuzz

        al = fuzz.partial_ratio_alignment(q.lower(), hay.lower(), score_cutoff=threshold)
        return al is not None and al.score >= threshold
    except ImportError:  # pragma: no cover
        return False


def reasoning_text(ex: Dict[str, Any], article: str) -> Tuple[str, int, int]:
    """MedCaseReasoning-style numbered statements with verified quotes; returns (text, n_kept, n_total)."""
    items: List[str] = []
    total = 0
    for d in ex.get("differential") or []:
        total += 1
        if quote_found(d.get("quote", ""), article) and d.get("diagnosis") and d.get("reasoning"):
            items.append(f"{d['diagnosis'].strip()}: {d['reasoning'].strip()} — “{d['quote'].strip()}”")
    for k in ex.get("key_reasoning") or []:
        total += 1
        if quote_found(k.get("quote", ""), article) and k.get("statement"):
            items.append(f"{k['statement'].strip()} — “{k['quote'].strip()}”")
    return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(items)), len(items), total


def build_record(art: Dict[str, Any], ex: Dict[str, Any], split: str, cfg: Dict[str, Any]) -> Tuple[Optional[CaseRecord], str]:
    if not ex:
        return None, "extract_failed"
    if not ex.get("single_patient"):
        return None, "not_single_patient"
    if not ex.get("diagnostic_case"):
        return None, "not_diagnostic_case"
    dx = (ex.get("final_diagnosis") or "").strip().rstrip(".")
    if not dx or len(dx) > 160:
        return None, "no_final_dx"
    case = art["case_text"]
    from clinblueprint.data.species import non_human_reason

    if non_human_reason(art, case):  # Europe PMC "Case Reports" includes veterinary reports
        return None, "non_human"
    spans = split_sentences(case)
    k = ex.get("diagnosis_sentence")
    if not isinstance(k, int) or k < 2 or k > len(spans):
        return None, "no_diagnostic_moment"
    if k - 1 < cfg.get("min_sentences", 5):
        return None, "too_little_before_dx"
    prompt = case[: spans[k - 1][0]].rstrip()
    prompt = re.sub(r"\n[^\n]{0,80}:$", "", prompt).rstrip()  # drop a dangling sub-heading ("Diagnosis:")
    if len(prompt) < cfg.get("min_chars", 400):
        return None, "too_little_before_dx"
    leak = string_leak(dx, prompt)
    if leak:
        return None, leak
    article = "\n\n".join([art.get("title_xml") or art.get("title") or "", art.get("abstract") or "",
                           case, art.get("discussion_text") or ""])
    rat, n_ok, n_tot = reasoning_text(ex, article)
    if n_ok < cfg.get("min_verified_statements", 2):
        return None, "too_few_verified_quotes"
    pmcid = art["pmcid"].upper()
    rec = CaseRecord(
        case_id=f"pmccr:{split}:{pmcid}", dataset="pmc_cr", provenance="public", patient_id=pmcid,
        note=prompt, sections={"Case": prompt}, section_offsets={"Case": (0, len(prompt))},
        final_dx=dx_key("open", dx), rationale=rat, split=split,
        meta={"pmcid": pmcid, "pmid": art.get("pmid"), "doi": art.get("doi"), "title": art.get("title"),
              "journal": art.get("journal"), "first_publication_date": art.get("first_publication_date"),
              "pub_year": art.get("pub_year"), "license": art.get("license"), "license_url": art.get("license_url"),
              "author_string": art.get("author_string"), "age": ex.get("age"), "sex": ex.get("sex"),
              "specialty": ex.get("specialty"), "icd10_chapter": ex.get("icd10_chapter"),
              "differential": [d.get("diagnosis") for d in ex.get("differential") or []],
              "n_case_sentences": len(spans), "diagnosis_sentence": k,
              "reasoning_quotes_verified": f"{n_ok}/{n_tot}", "extraction": EXTRACT_VERSION},
    )
    return rec, "ok"


# --------------------------------------------------------------- main
def main(cfg: Dict[str, Any]) -> None:
    from clinblueprint.data.dedup import near_duplicates
    from clinblueprint.models.local_server import LocalChatClient, ServerConfig
    from clinblueprint.schema.serialize import extract_json_object
    from clinblueprint.utils.io import ensure_dir, iter_jsonl, read_jsonl, write_json, write_jsonl

    out_dir = ensure_dir(cfg.get("output_dir", "data/processed/public"))
    work_dir = ensure_dir(cfg.get("work_dir", "data/interim/pmc_cr"))
    scfg = ServerConfig.from_dict(cfg["server"])
    client = LocalChatClient(scfg, "public")
    report: Dict[str, Any] = {"extraction": EXTRACT_VERSION, "splits": {}}
    built: Dict[str, List[CaseRecord]] = {}
    for split, spec in cfg["splits"].items():
        arts = list(iter_jsonl(spec["articles"]))
        if spec.get("limit"):
            random.Random(cfg.get("seed", 0)).shuffle(arts)
            arts = arts[: spec["limit"]]
        cache = work_dir / f"{split}.extract.jsonl"
        done = {r["pmcid"]: r for r in iter_jsonl(cache)} if cache.exists() else {}
        todo = [a for a in arts if a["pmcid"] not in done]
        print(f"[pmc-cases:{split}] {len(arts)} articles, {len(done)} cached, {len(todo)} to extract", flush=True)
        lock = threading.Lock()
        disc_chars = cfg.get("max_discussion_chars", 9000)

        with open(cache, "a", encoding="utf-8") as fh:
            def work(a):
                spans = split_sentences(a["case_text"])
                msgs = [{"role": "system", "content": EXTRACT_SYSTEM},
                        {"role": "user", "content": EXTRACT_USER.format(
                            title=a.get("title_xml") or a.get("title") or "", abstract=(a.get("abstract") or "")[:3000],
                            case=numbered(a["case_text"], spans), discussion=(a.get("discussion_text") or "")[:disc_chars])}]
                res = client.chat(msgs, json_schema=EXTRACT_SCHEMA, temperature=0.0,
                                  max_tokens=cfg.get("max_tokens", 2500))
                if res.get("finish_reason") == "error" and not str(res.get("error", "")).startswith("HTTP 400"):
                    return None  # server unavailable: never cache, so a rerun retries this article
                ex = extract_json_object(res["text"]) or {}
                row = {"pmcid": a["pmcid"], "extract": ex, "finish_reason": res.get("finish_reason"),
                       "usage": res.get("usage")}
                with lock:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                return row

            client.map(work, todo, label=f"extract:{split}", progress_every=250)
        ext = {r["pmcid"]: r for r in iter_jsonl(cache)}
        recs, reasons = [], {}
        for a in arts:
            rec, why = build_record(a, (ext.get(a["pmcid"]) or {}).get("extract") or {}, spec.get("split_name", split),
                                    cfg)
            reasons[why] = reasons.get(why, 0) + 1
            if rec is not None:
                recs.append(rec)
        # LLM leakage judge on the truncated prompts
        if cfg.get("leak_judge", True) and recs:
            leak_cache = work_dir / f"{split}.leak.jsonl"
            verdicts = {r["case_id"]: r["verdict"] for r in iter_jsonl(leak_cache)} if leak_cache.exists() else {}

            with open(leak_cache, "a", encoding="utf-8") as fl:
                def judge(rec):
                    r = client.chat([{"role": "system", "content": LEAK_SYSTEM},
                                     {"role": "user", "content": LEAK_USER.format(dx=rec.final_dx.split("::", 1)[1],
                                                                                  case=rec.note)}],
                                    json_schema=LEAK_SCHEMA, temperature=0.0, max_tokens=300)
                    if r.get("finish_reason") == "error":
                        return None
                    v = extract_json_object(r["text"]) or {"leaks": True, "evidence": "judge_failed"}
                    with lock:
                        fl.write(json.dumps({"case_id": rec.case_id, "verdict": v}) + "\n")
                        fl.flush()
                    return v

                todo_j = [r for r in recs if r.case_id not in verdicts]
                for rec, v in client.map(judge, todo_j, label=f"leak:{split}", progress_every=500):
                    if v is not None:
                        verdicts[rec.case_id] = v
            recs = [r for r in recs if r.case_id in verdicts]  # unjudged (server down) cases wait for a rerun
            kept = []
            for rec in recs:
                v = verdicts.get(rec.case_id) or {}
                if v.get("leaks"):
                    reasons["llm_judged_leak"] = reasons.get("llm_judged_leak", 0) + 1
                    reasons["ok"] -= 1
                else:
                    kept.append(rec)
            recs = kept
        built[split] = recs
        report["splits"][split] = {"n_articles": len(arts), "n_records": len(recs), "outcomes": reasons}
        print(f"[pmc-cases:{split}] {len(recs)} records; outcomes {reasons}", flush=True)

    # near-duplicate control across splits and against MedCaseReasoning
    if cfg.get("near_dup", True):
        ref: List[CaseRecord] = []
        for p in cfg.get("near_dup_reference", []):
            ref.extend(CaseRecord(**r) for r in read_jsonl(p))
        train_key = cfg.get("train_split", "train")
        if train_key in built:
            others = ref + [r for k, v in built.items() if k != train_key for r in v]
            dups = near_duplicates(built[train_key], others, threshold=cfg.get("near_dup_threshold", 0.6))
            drop = {a for a, _, _ in dups}
            built[train_key] = [r for r in built[train_key] if r.case_id not in drop]
            report["near_dup_dropped_from_train"] = len(drop)
        # evaluation splits must not near-duplicate any training case (e.g. one patient reported twice)
        train_ref: List[CaseRecord] = list(built.get(train_key, []))
        for p in cfg.get("test_near_dup_reference", []):
            train_ref.extend(CaseRecord(**r) for r in read_jsonl(p))
        for k in [k for k in built if k != train_key]:
            dups = near_duplicates(built[k], train_ref, threshold=cfg.get("near_dup_threshold", 0.6))
            drop = {a for a, _, _ in dups}
            built[k] = [r for r in built[k] if r.case_id not in drop]
            report.setdefault("near_dup_dropped_from_test", {})[k] = len(drop)
    for split, recs in built.items():
        name = cfg["splits"][split].get("split_name", split)
        write_jsonl(Path(out_dir) / f"pmc_cr.{name}.records.jsonl", [r.model_dump(mode="json") for r in recs])
        report["splits"][split]["n_written"] = len(recs)
    write_json(Path(out_dir) / "pmc_cr.build_report.json", report)
    print(json.dumps(report, indent=2))
