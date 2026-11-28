"""Fill attribution fields (authors, DOI, PMID) for training-manifest articles that lack them.

    python scripts/data/fetch_article_attribution.py \
        --manifest outputs/sft/public_qwen3_4b_v0_1/training_manifest.jsonl \
        --out data/interim/licence/attribution.jsonl

MedCaseReasoning records carry a PMCID, title, journal and date, but no authors, DOI or PMID. CC BY asks
for the creators to be credited, so the release script (scripts/release/push_public_model.py) merges these
fields into the published attribution manifest, filling blanks only.

Source: Europe PMC REST search (batched ``PMCID:`` queries). Only public identifiers are sent, with a
generic User-Agent and no e-mail. Resumable: PMCIDs already in ``--out`` are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.data.pmc_harvest import EPMC, _get, _session  # noqa: E402
from clinblueprint.utils.io import iter_jsonl  # noqa: E402

FIELDS = ("authors", "doi", "pmid")


def lookup(session, ids: list[str]) -> dict[str, dict]:
    q = " OR ".join(f"PMCID:{i}" for i in ids)
    r = _get(session, f"{EPMC}/search", {"query": q, "format": "json", "resultType": "core", "pageSize": len(ids)})
    found = {}
    for res in ((r.json() if r is not None else {}).get("resultList") or {}).get("result", []):
        if res.get("pmcid"):
            found[res["pmcid"].upper()] = {"authors": res.get("authorString"), "doi": res.get("doi"),
                                           "pmid": res.get("pmid")}
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["pmcid"] for r in iter_jsonl(out)} if out.exists() else set()
    need = {str(m["pmcid"]).upper() for p in a.manifest for m in iter_jsonl(p)
            if m.get("pmcid") and not all(m.get(k) for k in FIELDS)}
    ids = sorted(need - done)
    print(f"[attribution] {len(ids)} PMCIDs to look up ({len(need & done)} cached)", flush=True)
    session = _session()
    with open(out, "a", encoding="utf-8") as fh:
        for k in range(0, len(ids), a.batch):
            chunk = ids[k:k + a.batch]
            found = lookup(session, chunk)
            for pmcid in chunk:
                fh.write(json.dumps({"pmcid": pmcid, **found.get(pmcid, dict.fromkeys(FIELDS)),
                                     "source": "europepmc"}) + "\n")
            fh.flush()
            print(f"[attribution] {min(k + a.batch, len(ids))}/{len(ids)}", flush=True)
    rows = list(iter_jsonl(out))
    print(f"[attribution] {len(rows)} articles; missing: "
          f"{ {f: sum(not r.get(f) for r in rows) for f in FIELDS} }", flush=True)


if __name__ == "__main__":
    main()
