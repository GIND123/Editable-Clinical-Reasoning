"""Harvest openly licensed case reports from PubMed Central (via Europe PMC).

    clinblueprint harvest-pmc --config configs/data/pmc_harvest.yaml

Why: MedCaseReasoning is real published cases, but one fixed snapshot. Adding
fresh PMC case reports (a) widens the training distribution beyond one
dataset's curation choices and (b) yields a *temporally held-out* test set:
reports first published after the backbone's release cannot be in its
pre-training data.

What is fetched, per article: Europe PMC "core" metadata (PMCID, PMID, DOI,
journal, first publication date, licence, author string for attribution) and
the JATS full text. Only articles whose licence is in ``allowed_licenses``
(default CC BY / CC0, which permit redistribution of derived work with
attribution) are kept. Articles already in MedCaseReasoning (any split) are
excluded by PMCID, so the new pool never duplicates or contaminates it.

Parsing keeps the text verbatim (inline markup is joined without inserted
spaces) so later reasoning-graph observations can be grounded as exact
substrings. Citation / figure / table cross-reference markers are removed.
Figure captions are dropped from the case text because they frequently state
the final diagnosis. Tables are linearised (labs often live in tables).

Requests carry a generic User-Agent and no personal identifiers.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
USER_AGENT = "clinblueprint-research-harvester/0.2 (open-access case reports; research use)"
DEFAULT_LICENSES = ("cc by", "cc0")

_CASE_TITLE = re.compile(
    r"^\s*(?:\d+[.)]?\s*)?(case(?:\s+(?:presentation|report|description|summary|history|details|study|"
    r"discussion)s?)?|presentation\s+of\s+(?:the\s+)?case|patient\s+(?:information|presentation|description)|"
    r"clinical\s+(?:presentation|case|description|history|summary|findings)|report\s+of\s+(?:a\s+)?case)\b",
    re.I)
_MULTI_CASE = re.compile(r"^\s*(?:case|patient)\s*(?:no\.?\s*)?(?:\d+|[ivx]+|one|two|three|[a-d])\b", re.I)
_DISCUSSION = re.compile(r"discussion", re.I)
_CONCLUSION = re.compile(r"conclu", re.I)
_SKIP_XREF = {"bibr", "fig", "table", "supplementary-material", "disp-formula", "app"}


# ----------------------------------------------------------------- HTTP
def _session():
    import requests

    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _get(session, url: str, params: Optional[dict] = None, tries: int = 8, timeout: int = 90):
    """GET with exponential backoff on network errors (incl. transient DNS failures), 429 and 5xx."""
    last: Optional[Exception] = None
    for t in range(tries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
            last = RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001 - network layer
            last = e
        time.sleep(min(60.0, 1.5 * 2 ** t))
    raise RuntimeError(f"GET failed after {tries} tries: {url} ({last})")


# --------------------------------------------------------------- search
def license_clause(licenses: Sequence[str]) -> str:
    return "(" + " OR ".join(f'LICENSE:"{x}"' for x in licenses) + ")"


def case_report_query(start: str, end: str, licenses: Sequence[str] = DEFAULT_LICENSES) -> str:
    return ('(PUB_TYPE:"Case Reports") AND OPEN_ACCESS:y AND HAS_FT:y AND IN_EPMC:y AND LANG:eng AND '
            f"{license_clause(licenses)} AND FIRST_PDATE:[{start} TO {end}]")


def month_windows(start: str, end: str) -> List[Tuple[str, str]]:
    """Calendar-month windows covering [start, end] (ISO dates)."""
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    out, cur = [], date(s.year, s.month, 1)
    while cur <= e:
        nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        lo, hi = max(cur, s), min(date.fromordinal(nxt.toordinal() - 1), e)
        out.append((lo.isoformat(), hi.isoformat()))
        cur = nxt
    return out


def _meta(r: dict) -> Dict[str, Any]:
    ji = r.get("journalInfo") or {}
    return {
        "pmcid": r.get("pmcid"), "pmid": r.get("pmid"), "doi": r.get("doi"),
        "title": r.get("title"), "journal": (ji.get("journal") or {}).get("title"),
        "pub_year": r.get("pubYear"), "first_publication_date": r.get("firstPublicationDate"),
        "license": (r.get("license") or "").lower() or None, "author_string": r.get("authorString"),
        "pub_types": (r.get("pubTypeList") or {}).get("pubType") or [],
    }


def search_window(session, start: str, end: str, max_n: int, licenses: Sequence[str],
                  exclude: Set[str]) -> List[Dict[str, Any]]:
    """Up to ``max_n`` case-report records first published in [start, end]."""
    out: List[Dict[str, Any]] = []
    cursor = "*"
    while len(out) < max_n:
        r = _get(session, f"{EPMC}/search", {
            "query": case_report_query(start, end, licenses), "format": "json", "resultType": "core",
            "pageSize": 100, "cursorMark": cursor})
        if r is None:
            break
        js = r.json()
        res = (js.get("resultList") or {}).get("result") or []
        for x in res:
            m = _meta(x)
            if not m["pmcid"] or m["pmcid"].upper() in exclude or m["license"] not in licenses:
                continue
            if "letter" in [p.lower() for p in m["pub_types"]]:
                continue  # letters rarely contain a structured case presentation
            out.append(m)
            if len(out) >= max_n:
                break
        nxt = js.get("nextCursorMark")
        if not res or not nxt or nxt == cursor:
            break
        cursor = nxt
    return out


def diversify_journals(metas: List[Dict[str, Any]], n: int, seed: str = "0") -> List[Dict[str, Any]]:
    """Pick ``n`` records round-robin across journals (seeded shuffle within each journal).

    A few high-volume journals publish a large share of open-access case reports; round-robin
    selection keeps any one journal's editorial style from dominating the training distribution.
    """
    import random

    rng = random.Random(seed)
    by_j: Dict[str, List[Dict[str, Any]]] = {}
    for m in metas:
        by_j.setdefault(m.get("journal") or "?", []).append(m)
    queues = list(by_j.values())
    for q in queues:
        rng.shuffle(q)
    rng.shuffle(queues)
    out: List[Dict[str, Any]] = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop())
    return out


# --------------------------------------------------------------- JATS
def _parser():
    from lxml import etree

    # untrusted XML: no entity resolution, no network access
    return etree.XMLParser(resolve_entities=False, no_network=True, recover=True, huge_tree=False)


def _clean(s: str) -> str:
    s = s.replace(" ", " ").replace(" ", " ").replace("​", "")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\s*\n\s*", " ", s)
    # remove bracket shells left by deleted citation / figure markers
    for _ in range(2):
        s = re.sub(r"[\[(]\s*(?:[,;–\-]\s*)*[\])]", "", s)
        s = re.sub(r"\(\s*(?:and|see|e\.g\.,?)?\s*\)", "", s)
    s = re.sub(r"\s+([,.;:)\]])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    return re.sub(r" {2,}", " ", s).strip()


def _inline_text(el) -> str:
    """Text of ``el`` with cross-reference markers removed and inline markup joined verbatim."""
    parts: List[str] = []

    def rec(e, is_root: bool = False) -> None:
        tag = e.tag if isinstance(e.tag, str) else ""
        if tag == "xref" and (e.get("ref-type") or "") in _SKIP_XREF:
            pass
        elif tag in ("fig", "table-wrap", "fn", "label"):
            pass
        else:
            if e.text:
                parts.append(e.text)
            for c in e:
                rec(c)
        if not is_root and e.tail:
            parts.append(e.tail)

    rec(el, True)
    return _clean("".join(parts))


def _table_text(tw) -> str:
    rows = []
    cap = tw.find("caption")
    if cap is not None:
        kids = [k for k in cap if isinstance(k.tag, str)]
        c = " ".join(t for t in (_inline_text(k) for k in kids) if t) if kids else _inline_text(cap)
        if c:
            rows.append(c)
    for tr in tw.iter("tr"):
        cells = [_inline_text(td) for td in tr if isinstance(td.tag, str) and td.tag in ("td", "th")]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _block_texts(sec, depth: int = 0) -> List[str]:
    """Ordered paragraph-level blocks of a section; subsection titles become ``Title:`` lines."""
    out: List[str] = []
    for c in sec:
        tag = c.tag if isinstance(c.tag, str) else ""
        if tag == "title":
            continue
        if tag == "sec":
            t = _inline_text(c.find("title")) if c.find("title") is not None else ""
            if t:
                out.append(t.rstrip(":") + ":")
            out.extend(_block_texts(c, depth + 1))
        elif tag in ("p", "disp-quote", "statement"):
            # tables nested inside a paragraph are emitted after its text
            txt = _inline_text(c)
            if txt:
                out.append(txt)
            for tw in c.iter("table-wrap"):
                tt = _table_text(tw)
                if tt:
                    out.append(tt)
        elif tag == "list":
            for li in c.iter("list-item"):
                txt = _inline_text(li)
                if txt:
                    out.append(txt)
        elif tag == "table-wrap":
            tt = _table_text(c)
            if tt:
                out.append(tt)
        # fig, boxed-text with images, etc. are dropped
    return out


def parse_jats(xml: bytes) -> Dict[str, Any]:
    from lxml import etree

    root = etree.fromstring(xml, parser=_parser())
    if root is None:
        raise ValueError("unparseable XML")
    meta = root.find(".//front/article-meta")
    title = _inline_text(meta.find(".//title-group/article-title")) if meta is not None and \
        meta.find(".//title-group/article-title") is not None else ""
    abstract = ""
    if meta is not None:
        abs_el = next((a for a in meta.findall("abstract") if not a.get("abstract-type")), None)
        if abs_el is None:
            abs_el = meta.find("abstract")
        if abs_el is not None:
            abstract = "\n".join(_block_texts(abs_el)) or _inline_text(abs_el)
    kwds = [_inline_text(k) for k in (meta.iter("kwd") if meta is not None else [])]
    lic_el = root.find(".//permissions/license")
    lic_href = None
    if lic_el is not None:
        lic_href = lic_el.get("{http://www.w3.org/1999/xlink}href")
        if not lic_href:
            ext = lic_el.find(".//ext-link")
            lic_href = ext.get("{http://www.w3.org/1999/xlink}href") if ext is not None else None
    body = root.find(".//body")
    sections = []
    if body is not None:
        for s in body.findall("sec"):
            t = _inline_text(s.find("title")) if s.find("title") is not None else ""
            sections.append({"title": t, "blocks": _block_texts(s),
                             "sub_titles": [_inline_text(x.find("title")) for x in s.findall("sec")
                                            if x.find("title") is not None]})
    return {"title": title, "abstract": abstract, "keywords": [k for k in kwds if k],
            "license_url": lic_href, "sections": sections}


def select_sections(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Pick the single case-presentation section and the discussion (+ conclusion).

    Returns ``{"case_text", "case_title", "discussion_text", "reject"}``; ``reject`` is a reason or None.
    Multi-patient reports and case series are rejected: one patient per record keeps grouping keys valid.
    """
    secs = parsed["sections"]
    case_idx = [i for i, s in enumerate(secs) if _CASE_TITLE.search(s["title"] or "")
                and not _DISCUSSION.search(s["title"] or "")]
    multi_top = [i for i in case_idx if _MULTI_CASE.match(secs[i]["title"] or "")]
    res: Dict[str, Any] = {"case_text": "", "case_title": None, "discussion_text": "", "reject": None}
    if not case_idx:
        res["reject"] = "no_case_section"
        return res
    if len(case_idx) > 1 or len(multi_top) > 1:
        res["reject"] = "multiple_case_sections"
        return res
    cs = secs[case_idx[0]]
    if sum(bool(_MULTI_CASE.match(t or "")) for t in cs["sub_titles"]) >= 2:
        res["reject"] = "case_series"
        return res
    res["case_title"] = cs["title"]
    res["case_text"] = "\n\n".join(cs["blocks"])
    disc = [s for s in secs if _DISCUSSION.search(s["title"] or "")]
    concl = [s for s in secs if _CONCLUSION.search(s["title"] or "") and not _DISCUSSION.search(s["title"] or "")]
    res["discussion_text"] = "\n\n".join("\n\n".join(s["blocks"]) for s in disc + concl)
    if not disc:
        res["reject"] = "no_discussion"
    return res


# ------------------------------------------------------------- pipeline
def fetch_fulltext(session, pmcid: str, cache_dir: Path) -> Optional[bytes]:
    fp = cache_dir / f"{pmcid}.xml"
    if fp.exists() and fp.stat().st_size > 0:
        return fp.read_bytes()
    r = _get(session, f"{EPMC}/{pmcid}/fullTextXML")
    if r is None:
        return None
    fp.write_bytes(r.content)
    return r.content


NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _article_pmcid(art) -> Optional[str]:
    ids = {(e.get("pub-id-type") or ""): (e.text or "").strip() for e in art.iter("article-id")}
    v = ids.get("pmcid") or ids.get("pmc") or ids.get("pmcaid")
    if not v:
        return None
    v = v.upper()
    return v if v.startswith("PMC") else f"PMC{v}"


def prefetch_ncbi(session, pmcids: Sequence[str], cache_dir: Path, batch: int = 100, pause: float = 0.4) -> int:
    """Batch-download JATS full text from NCBI E-utilities (db=pmc), ~100 articles per request.

    E-utilities serve the same PMC JATS as Europe PMC; batching is ~100x fewer requests than one
    article per call. No API key or e-mail is sent (generic tool name only); the anonymous limit is
    3 requests/s, kept with ``pause``. Articles NCBI does not return fall back to Europe PMC.
    """
    from lxml import etree

    todo = [p for p in pmcids if not (cache_dir / f"{p}.xml").exists()]
    n = 0
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        r = _get(session, NCBI_EFETCH, {"db": "pmc", "retmode": "xml", "tool": "clinblueprint-harvester",
                                         "id": ",".join(p.upper().replace("PMC", "") for p in chunk)})
        if r is not None:
            root = etree.fromstring(r.content, parser=_parser())
            for art in (root.iter("article") if root is not None else []):
                pmc = _article_pmcid(art)
                if pmc and art.find(".//body") is not None:
                    (cache_dir / f"{pmc}.xml").write_bytes(etree.tostring(art))
                    n += 1
        if (i // batch) % 10 == 0:
            print(f"[harvest:ncbi] {min(i + batch, len(todo))}/{len(todo)} requested, {n} saved", flush=True)
        time.sleep(pause)
    return n


def known_pmcids_medcasereasoning(cache_dir: Optional[str] = None) -> Set[str]:
    """Every PMCID in MedCaseReasoning (train / val / test), upper-case with the PMC prefix."""
    from datasets import load_dataset

    ids: Set[str] = set()
    for split in ("train", "val", "test"):
        try:
            ds = load_dataset("zou-lab/MedCaseReasoning", split=split, cache_dir=cache_dir)
        except Exception:  # noqa: BLE001 - optional split
            continue
        for v in ds["pmcid"]:
            if v:
                v = str(v).upper()
                ids.add(v if v.startswith("PMC") else f"PMC{v}")
    return ids


def harvest(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from clinblueprint.utils.io import ensure_dir, read_jsonl, write_json, write_jsonl

    out_dir = ensure_dir(cfg.get("output_dir", "data/raw/pmc_cr"))
    xml_dir = ensure_dir(out_dir / "xml")
    licenses = tuple(x.lower() for x in cfg.get("allowed_licenses", DEFAULT_LICENSES))
    exclude = known_pmcids_medcasereasoning() if cfg.get("exclude_medcasereasoning", True) else set()
    exclude |= {str(x).upper() for x in cfg.get("exclude_pmcids", [])}
    session = _session()
    report: Dict[str, Any] = {"n_excluded_known": len(exclude), "pools": {}}
    seen: Set[str] = set()
    for pool, spec in cfg["pools"].items():
        meta_path = out_dir / f"{pool}.search.jsonl"
        if meta_path.exists() and not cfg.get("refresh_search", False):
            metas = read_jsonl(meta_path)
        else:
            metas = []
            for lo, hi in month_windows(spec["start"], spec["end"]):
                got = search_window(session, lo, hi, spec.get("search_per_month", 3 * spec["per_month"]),
                                    licenses, exclude | seen)
                got = diversify_journals(got, spec["per_month"], seed=f"{pool}:{lo}")
                metas.extend(got)
                print(f"[harvest:{pool}] {lo}..{hi}: {len(got)}", flush=True)
            write_jsonl(meta_path, metas)
        metas = [m for m in metas if m["pmcid"].upper() not in seen]
        seen |= {m["pmcid"].upper() for m in metas}

        rows, rejects = [], {}
        if cfg.get("ncbi_prefetch", True):
            prefetch_ncbi(session, [m["pmcid"].upper() for m in metas], xml_dir, cfg.get("ncbi_batch", 100))

        def work(m):
            xml = fetch_fulltext(session, m["pmcid"], xml_dir)
            if xml is None:
                return m, None, "no_fulltext"
            try:
                parsed = parse_jats(xml)
            except Exception as e:  # noqa: BLE001 - malformed article
                return m, None, f"parse_error:{type(e).__name__}"
            sel = select_sections(parsed)
            if sel["reject"]:
                return m, None, sel["reject"]
            n = len(sel["case_text"])
            if n < spec.get("min_case_chars", 600):
                return m, None, "case_too_short"
            if n > spec.get("max_case_chars", 16000):
                return m, None, "case_too_long"
            if len(sel["discussion_text"]) < spec.get("min_discussion_chars", 300):
                return m, None, "discussion_too_short"
            return m, {**m, "pool": pool, "title_xml": parsed["title"], "abstract": parsed["abstract"],
                       "keywords": parsed["keywords"], "license_url": parsed["license_url"],
                       "case_title": sel["case_title"], "case_text": sel["case_text"],
                       "discussion_text": sel["discussion_text"]}, None

        with ThreadPoolExecutor(max_workers=cfg.get("workers", 4)) as ex:
            futs = [ex.submit(work, m) for m in metas]
            for i, f in enumerate(as_completed(futs), 1):
                m, row, why = f.result()
                if row is not None:
                    rows.append(row)
                else:
                    rejects[why] = rejects.get(why, 0) + 1
                if i % 250 == 0:
                    print(f"[harvest:{pool}] fetched {i}/{len(metas)} kept {len(rows)}", flush=True)
        rows.sort(key=lambda r: r["pmcid"])
        write_jsonl(out_dir / f"{pool}.articles.jsonl", rows)
        journals = _count(r["journal"] for r in rows)
        report["pools"][pool] = {"n_search": len(metas), "n_kept": len(rows), "rejects": rejects,
                                 "licenses": _count(r["license"] for r in rows), "n_journals": len(journals),
                                 "top_journals": dict(sorted(journals.items(), key=lambda kv: -kv[1])[:15]),
                                 **spec}
        print(f"[harvest:{pool}] kept {len(rows)}/{len(metas)} rejects={rejects}", flush=True)
    write_json(out_dir / "harvest_report.json", report)
    return report


def _count(xs: Iterable[Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


def main(cfg: Dict[str, Any]) -> None:
    print(json.dumps(harvest(cfg), indent=2))


def iter_articles(path: str | Path) -> Iterator[Dict[str, Any]]:
    from clinblueprint.utils.io import iter_jsonl

    yield from iter_jsonl(path)
