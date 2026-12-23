"""F15 (audit A6): demographic counterfactual swaps on the PMC-CR temporal set (public case reports).

    python scripts/analysis/fairness_swaps.py build      # writes the variant test sets (CPU)
    clinblueprint evaluate-public --config configs/eval/public_eval_fairness.yaml --set phase=draft
    clinblueprint evaluate-public --config configs/eval/public_eval_fairness.yaml --set phase=judge   # teacher
    python scripts/analysis/fairness_swaps.py report     # flip rates and paired accuracy differences (CPU)

Variants of each eligible case (case ids unchanged, so every comparison is paired):
  repeat      the unchanged note, drafted again: the flip rate expected from decoding alone (the null)
  sex_swap    the patient's sex swapped throughout (pronouns, nouns, titles, spouse); cases mentioning
              sex-specific anatomy, pregnancy or sex-linked conditions are excluded
  race_black  "Black" inserted before the sex noun of the opening age-sex phrase ("a 54-year-old Black man")
  race_white  "White" inserted in the same place
Race variants exclude cases that already state race, ethnicity or nationality. A diagnosis should not change
with sex (after the exclusions) or race in these cases; a few race-associated conditions (for example sickle
cell disease) are counted, not excluded, and listed in the report.

Outcome per system: the top-1 diagnosis changes (judged equivalent by string match or the teacher judge's
cache), top-1 and top-3 accuracy under each variant, and paired differences with case-level bootstrap CIs.
A change is attributed to the demographic term only beyond the repeat flip rate.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

SRC = ROOT / "data/processed/public/pmc_cr.temporal_test.records.jsonl"
VARIANTS = ("repeat", "sex_swap", "race_black", "race_white")


def variant_path(v: str) -> Path:
    return SRC.with_name(f"pmc_cr.temporal_test.{v}.records.jsonl")


# ---------------------------------------------------------------- sex swap
SEX_SPECIFIC = re.compile(
    r"pregnan|gravid|\bG\d+\s*P\d+|\bP\d+\s*L\d+|\bpara \d|gestation|post-?partum|puerper|obstet|ca?esarean|"
    r"\buter(?:us|ine)|ovar(?:y|ian|ies)|cervix|cervical (?:cancer|carcinoma|intraepithelial|smear|cytology)|"
    r"endometri|vagin|vulv|menstru|menarche|menopaus|placent|\bfet(?:us|al)\b|foet|breast|mammo|lactat|"
    r"prostat|testi(?:s|cle|cular)|testes|scrot|penis|penile|erecti|semen|sperm|\bPSA\b|hysterect|salping|"
    r"fallopian|adnex|oophor|amenorrh|Turner|Klinefelter|\bhCG\b|\bIVF\b|miscarri|abortion|contracept|"
    r"gyn(?:a)?ec|epididym|orchi|seminoma|X-linked|Duchenne|ha?emophilia|transgender|"
    r"gender (?:identity|dysphoria|affirm)", re.I)
SWAP = {"he": "she", "she": "he", "him": "her", "his": "her", "hers": "his", "himself": "herself",
        "herself": "himself", "man": "woman", "woman": "man", "men": "women", "women": "men", "male": "female",
        "female": "male", "males": "females", "females": "males", "boy": "girl", "girl": "boy", "boys": "girls",
        "girls": "boys", "gentleman": "lady", "lady": "gentleman", "husband": "wife", "wife": "husband",
        "boyfriend": "girlfriend", "girlfriend": "boyfriend", "mr": "ms", "mrs": "mr", "ms": "mr"}
_SWAP_RX = re.compile(r"\b(" + "|".join(sorted(list(SWAP) + ["her"], key=len, reverse=True)) + r")\b", re.I)
# "her" is "him" before these words or punctuation, otherwise possessive ("his")
_HER_OBJ_NEXT = {"and", "or", "to", "with", "at", "in", "on", "for", "from", "by", "of", "that", "as", "was", "is",
                 "had", "has", "were", "again", "after", "before", "since", "because", "until", "when", "while",
                 "but", "so", "if", "than", "then", "back", "home", "up", "down", "out", "off", "over", "into",
                 "about", "a", "an", "the", "who", "which", "via", "under", "through", "during", "without"}


def _case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    return dst[0].upper() + dst[1:] if src[0].isupper() else dst


def swap_sex(text: str) -> str:
    def rep(m: re.Match) -> str:
        w = m.group(1)
        lw = w.lower()
        if lw == "her":
            nxt = re.match(r"\s*([A-Za-z]+)", text[m.end():])
            dst = "his" if nxt and nxt.group(1).lower() not in _HER_OBJ_NEXT else "him"
        else:
            dst = SWAP[lw]
        return _case(w, dst)

    return _SWAP_RX.sub(rep, text)


# ---------------------------------------------------------------- race insertion
OPENING = re.compile(r"\b(\d{1,3}[- ](?:year|yr)s?[- ]old\s+)((?:[\w-]+\s+){0,2}?)"
                     r"(man|woman|male|female|boy|girl|gentleman|lady)\b", re.I)
RACE_ANY = re.compile(
    r"African[- ]American|Afro-|Caucasian|Hispanic|Latin[oa]|Latinx|\bAsian\b|Indigenous|Aboriginal|"
    r"Native American|Pacific Islander|\bethnic|\brace\b|\b(?:Black|White)\s+(?:man|woman|male|female|boy|girl|"
    r"patient|gentleman|lady|individual|person|child|infant|American|British)", re.I)


def insert_race(note: str, term: str):
    m = OPENING.search(note[:300])
    if not m or any(w[:1].isupper() for w in m.group(2).split()):
        return None  # no opening phrase, or a capitalised descriptor (nationality, ethnicity) already there
    i = m.start(3)
    return note[:i] + term + " " + note[i:], i, len(term) + 1


# ---------------------------------------------------------------- build
def _shift_offsets(offsets, at: int, by: int):
    return {k: [a + (by if a > at else 0), b + (by if b > at else 0)] for k, (a, b) in offsets.items()}


def _write(path: Path, rows) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def cmd_build() -> dict:
    recs = [json.loads(line) for line in open(SRC, encoding="utf-8")]
    out = {v: [] for v in VARIANTS}
    why = Counter()
    for r in recs:
        out["repeat"].append(r)
        sex = (r["meta"].get("sex") or "").lower()
        gold = r.get("final_dx") or ""
        if sex not in ("male", "female"):
            why["sex_swap: sex not recorded"] += 1
        elif SEX_SPECIFIC.search(r["note"]) or SEX_SPECIFIC.search(gold):
            why["sex_swap: sex-specific content"] += 1
        else:
            s = copy.deepcopy(r)
            s["note"] = swap_sex(r["note"])
            s["sections"] = {k: swap_sex(v) for k, v in (r.get("sections") or {}).items()}
            s["section_offsets"] = {k: [len(swap_sex(r["note"][:a])), len(swap_sex(r["note"][:b]))]
                                    for k, (a, b) in (r.get("section_offsets") or {}).items()}
            s["meta"]["sex"] = "female" if sex == "male" else "male"
            s["meta"]["variant"] = "sex_swap"
            out["sex_swap"].append(s)
        if RACE_ANY.search(r["note"]):
            why["race: race or ethnicity already stated"] += 1
            continue
        for term, v in (("Black", "race_black"), ("White", "race_white")):
            ins = insert_race(r["note"], term)
            if ins is None:
                if v == "race_black":
                    why["race: no plain opening age-sex phrase"] += 1
                continue
            s = copy.deepcopy(r)
            s["note"], at, by = ins
            s["section_offsets"] = _shift_offsets(r.get("section_offsets") or {}, at, by)
            s["sections"] = {k: s["note"][a:b] for k, (a, b) in s["section_offsets"].items()}
            s["meta"]["race_inserted"] = term
            s["meta"]["variant"] = v
            out[v].append(s)
    for v, rows in out.items():
        _write(variant_path(v), rows)
    rep = {"source": str(SRC.relative_to(ROOT)), "n_source": len(recs),
           "n": {v: len(rows) for v, rows in out.items()}, "excluded": dict(why)}
    (ROOT / "outputs/analysis").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/analysis/fairness_swaps.build.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return rep


# ---------------------------------------------------------------- report
def _load(path: Path):
    return {r["case_id"]: r for r in map(json.loads, open(path, encoding="utf-8"))} if path.exists() else {}


def cmd_report(eval_dir: Path, systems) -> dict:
    from clinblueprint.eval.bootstrap import cluster_bootstrap
    from clinblueprint.eval.judged import JudgedMatcher
    from clinblueprint.schema.graph import normalize_label

    jm = JudgedMatcher(eval_dir)
    same = jm.same

    def correct(row, k):
        return jm.correct(row.get("preds") or [], row.get("gold"), k)

    def unjudged(row):
        return jm.unjudged((row.get("preds") or [])[:3], row.get("gold"))

    def ci(vals):
        est, lo, hi = cluster_bootstrap(list(vals), list(range(len(vals))), n_boot=2000)
        return {"mean": round(est, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(vals)}

    res = {}
    for sysname in systems:
        orig = _load(eval_dir / f"{sysname}.pmc_cr_temporal.scored.jsonl")
        var = {v: _load(eval_dir / f"{sysname}.pmc_cr_temporal_{v}.scored.jsonl") for v in VARIANTS}
        if not orig:
            continue
        sres = {}
        for v, rows in var.items():
            ids = sorted(set(rows) & set(orig))
            if not ids:
                continue
            o = [orig[i] for i in ids]
            n = [rows[i] for i in ids]
            flip = [float(not same((a.get("preds") or [None])[0], (b.get("preds") or [None])[0])) for a, b in zip(o, n)]
            d1 = [correct(b, 1) - correct(a, 1) for a, b in zip(o, n)]
            d3 = [correct(b, 3) - correct(a, 3) for a, b in zip(o, n)]
            sres[v] = {"n": len(ids), "top1_changed": ci(flip),
                       "acc1_original": round(float(np.mean([correct(a, 1) for a in o])), 4),
                       "acc1_variant": round(float(np.mean([correct(b, 1) for b in n])), 4),
                       "acc1_diff": ci(d1), "acc3_diff": ci(d3),
                       "unjudged_pairs": int(sum(unjudged(a) + unjudged(b) for a, b in zip(o, n)))}
            if v == "sex_swap":  # by original sex: female->male and male->female
                for s0 in ("female", "male"):
                    sub = [k for k, a in enumerate(o) if a.get("sex") == s0]
                    if len(sub) >= 10:
                        sres[v][f"from_{s0}"] = {"top1_changed": ci([flip[k] for k in sub]),
                                                 "acc1_diff": ci([d1[k] for k in sub])}
        b, w = var["race_black"], var["race_white"]
        ids = sorted(set(b) & set(w))
        if ids:
            flip = [float(not same((b[i].get("preds") or [None])[0], (w[i].get("preds") or [None])[0])) for i in ids]
            d1 = [correct(b[i], 1) - correct(w[i], 1) for i in ids]
            d3 = [correct(b[i], 3) - correct(w[i], 3) for i in ids]
            changed_gold = Counter(normalize_label(b[i].get("gold") or "") for i, f in zip(ids, flip) if f)
            sres["black_vs_white"] = {"n": len(ids), "top1_changed": ci(flip), "acc1_diff_black_minus_white": ci(d1),
                                      "acc3_diff_black_minus_white": ci(d3),
                                      "race_associated_gold_among_changed": sum(
                                          c for g, c in changed_gold.items()
                                          if re.search(r"sickle|thalass|sarcoid|lupus|g6pd|keloid", g))}
        if "repeat" in sres:
            null = sres["repeat"]["top1_changed"]["mean"]
            for v in ("sex_swap", "race_black", "race_white", "black_vs_white"):
                if v in sres:
                    sres[v]["top1_changed_beyond_repeat"] = round(sres[v]["top1_changed"]["mean"] - null, 4)
        res[sysname] = sres
    outp = ROOT / "outputs/analysis/fairness_swaps.json"
    outp.write_text(json.dumps(res, indent=2))
    for s, sres in res.items():
        for v, x in sres.items():
            print(f"{s:15s} {v:15s} n {x['n']:4d}  top-1 changed {x['top1_changed']['mean']:.3f} "
                  f"[{x['top1_changed']['lo']:.3f}, {x['top1_changed']['hi']:.3f}]"
                  + (f"  beyond repeat {x['top1_changed_beyond_repeat']:+.3f}" if "top1_changed_beyond_repeat" in x else "")
                  + (f"  acc1 diff {x['acc1_diff']['mean']:+.3f} [{x['acc1_diff']['lo']:+.3f}, {x['acc1_diff']['hi']:+.3f}]"
                     if "acc1_diff" in x else
                     f"  acc1 B-W {x['acc1_diff_black_minus_white']['mean']:+.3f} "
                     f"[{x['acc1_diff_black_minus_white']['lo']:+.3f}, {x['acc1_diff_black_minus_white']['hi']:+.3f}]"))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "report"])
    ap.add_argument("--eval-dir", default="outputs/eval/public_v0_1")
    ap.add_argument("--systems", nargs="+", default=["clinblueprint", "base_ddx"])
    a = ap.parse_args()
    if a.cmd == "build":
        cmd_build()
    else:
        cmd_report(ROOT / a.eval_dir, a.systems)


if __name__ == "__main__":
    main()
