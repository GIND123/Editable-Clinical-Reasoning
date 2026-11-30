"""Per-article licence lookup for records that carry a PMCID but no licence (MedCaseReasoning).

    python scripts/data/check_article_licences.py --input data/silver/public/medcasereasoning_train.silver.jsonl \
        --out data/interim/licence/medcasereasoning.licence.jsonl

MedCaseReasoning's dataset card is MIT, but its case reports come from the whole PMC Open Access
subset, which also contains CC BY-NC / CC BY-NC-ND / CC BY-ND articles. Text under those licences
must not shape weights released under Apache-2.0, so public training keeps only CC BY / CC0 articles
(training.sft: ``licence_files``; compliance.guard.assert_public_release enforces the allow-list).

Sources: Europe PMC REST search (batched ``PMCID:`` queries), then the NCBI PMC OA web service for
anything Europe PMC leaves blank. Only public identifiers are sent; generic User-Agent, no e-mail.
Resumable: PMCIDs already in ``--out`` are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.data.pmc_harvest import EPMC, _get, _session  # noqa: E402
from clinblueprint.utils.io import iter_jsonl  # noqa: E402

OA_FCGI = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"


def norm_licence(s: str | None) -> str | None:
    """'CC BY-NC-SA' / 'cc-by-nc-sa' / 'creative commons attribution' -> 'cc by-nc-sa' style."""
    if not s:
        return None
    t = s.strip().lower().replace("_", " ")
    t = re.sub(r"^cc[- ]", "cc ", t)
    if t in ("no-cc code", "none", ""):
        return "no-cc"
    return t


def pmcids_of(path: str) -> list[str]:
    out = []
    for row in iter_jsonl(path):
        rec = row.get("record", row)
        pmcid = (rec.get("meta") or {}).get("pmcid")
        if pmcid:
            pmcid = str(pmcid).upper()
            out.append(pmcid if pmcid.startswith("PMC") else "PMC" + pmcid)
    return sorted(set(out))


def europe_pmc(session, ids: list[str]) -> dict[str, str | None]:
    q = " OR ".join(f"PMCID:{i}" for i in ids)
    r = _get(session, f"{EPMC}/search", {"query": q, "format": "json", "resultType": "core", "pageSize": len(ids)})
    found = {}
    for res in (r.json().get("resultList") or {}).get("result", []):
        if res.get("pmcid"):
            found[res["pmcid"].upper()] = norm_licence(res.get("license"))
    return found


def ncbi_oa(session, pmcid: str) -> str | None:
    r = _get(session, OA_FCGI, {"id": pmcid})
    if r is None:  # 404: not in the OA web service
        return None
    m = re.search(r'license="([^"]+)"', r.text)
    return norm_licence(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["pmcid"] for r in iter_jsonl(out)} if out.exists() else set()
    ids = sorted({i for p in a.input for i in pmcids_of(p)} - done)
    print(f"[licence] {len(ids)} PMCIDs to check ({len(done)} cached)", flush=True)
    session = _session()
    with open(out, "a", encoding="utf-8") as fh:
        for k in range(0, len(ids), a.batch):
            chunk = ids[k:k + a.batch]
            found = europe_pmc(session, chunk)
            for pmcid in chunk:
                lic, src = found.get(pmcid), "europepmc"
                if not lic:
                    lic, src = ncbi_oa(session, pmcid), "ncbi_oa"
                    time.sleep(0.35)  # NCBI: <= 3 requests/s without an API key
                fh.write(json.dumps({"pmcid": pmcid, "license": lic, "source": src}) + "\n")
            fh.flush()
            print(f"[licence] {min(k + a.batch, len(ids))}/{len(ids)}", flush=True)
    from collections import Counter

    c = Counter(r["license"] for r in iter_jsonl(out))
    print(f"[licence] {sum(c.values())} articles: {dict(c.most_common())}", flush=True)


if __name__ == "__main__":
    main()
