"""Clinician sign-off app: agreement statistics, storage validation, blinding, server guards, report/apply."""
from __future__ import annotations

import http.client
import json
import shutil
import socket
import sys
import threading
from pathlib import Path

import pytest
import yaml

from clinblueprint.signoff.results import packet_results
from clinblueprint.signoff.stats import cohen_kappa, kappa_ci, stratified_rate
from clinblueprint.signoff.store import SignoffError, Store

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "signoff"))


# ------------------------------------------------------------------------------------------------ statistics
def test_kappa_known_values():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    # linear-weighted, hand-computed: d_obs 0.25, d_exp 0.4375
    assert cohen_kappa([0, 1, 2, 2], [0, 2, 2, 1], labels=[0, 1, 2], weights="linear") == pytest.approx(1 - 0.25 / 0.4375)
    assert cohen_kappa([1, 1], [1, 1]) != cohen_kappa([1, 1], [1, 1])  # nan: chance agreement is perfect


def test_kappa_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.metrics")
    a = [1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 3, 3]
    b = [1, 3, 3, 5, 5, 4, 4, 2, 2, 1, 1, 3]
    for w in (None, "linear", "quadratic"):
        assert cohen_kappa(a, b, labels=[1, 2, 3, 4, 5], weights=w) == pytest.approx(
            sk.cohen_kappa_score(a, b, labels=[1, 2, 3, 4, 5], weights=w))


def test_kappa_ci_brackets_estimate():
    a = [i % 3 for i in range(60)]
    b = [(i % 3) if i % 5 else (i + 1) % 3 for i in range(60)]
    est, lo, hi = kappa_ci(a, b, n_boot=300)
    assert lo <= est <= hi


def test_stratified_rate_reweights():
    assert stratified_rate({"t": (90, [True, True]), "f": (10, [False, False])}) == pytest.approx(0.9)
    assert stratified_rate({"t": (90, [True]), "f": (10, [])}) == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------ fixtures
REGISTRY = {
    "updated": "2026-12-20",
    "decisions": [{"id": "S3", "group": "g", "title": "MNM", "why": "w", "draft": "x", "ask": "a"},
                  {"id": "B1", "group": "g", "title": "Bystander", "why": "w", "draft": "x", "ask": "a"},
                  {"id": "PR1", "group": "g", "title": "delta", "why": "w", "draft": "x", "ask": "a"}],
    "packets": [{"id": "pk", "task": "F17", "purpose": "p", "minutes_per_item": 1}],
    "readiness": [{"id": "N01", "area": "Claims", "item": "i", "owner": "E", "status": "open", "evidence": "e",
                   "next": "n", "blocked_by": ["PR1"]}],
}
PACKET = {
    "id": "pk", "title": "Test packet", "instructions": ["do it"],
    "fields": [{"name": "score", "label": "Score", "type": "choice", "required": True,
                "options": [{"value": str(i), "label": str(i)} for i in range(1, 6)]},
               {"name": "comment", "label": "Comment", "type": "text"}],
    "compare": {"field": "score", "labels": ["1", "2", "3", "4", "5"], "weights": "linear",
                "binary": {"name": "close", "positive": ["4", "5"]}},
    "items": [{"id": "a", "blocks": [{"label": "x", "text": "y"}]}, {"id": "b", "blocks": []}],
}
KEYS = {"items": {"a": {"judge": "5", "source": "s"}, "b": {"judge": "1", "source": "s"}},
        "population": {"s": {"true": 30, "false": 70}}}


@pytest.fixture()
def store(tmp_path):
    reg = tmp_path / "registry.yaml"
    reg.write_text(yaml.safe_dump(REGISTRY), encoding="utf-8")
    out = tmp_path / "outputs"
    (out / "packets").mkdir(parents=True)
    (out / "keys").mkdir()
    (out / "packets" / "pk.json").write_text(json.dumps(PACKET), encoding="utf-8")
    (out / "keys" / "pk.json").write_text(json.dumps(KEYS), encoding="utf-8")
    return Store(root=tmp_path, registry=reg, responses=tmp_path / "responses", outputs=out)


# ------------------------------------------------------------------------------------------------ storage
def test_save_review_and_audit_log(store):
    e = store.save_review("pk", "AB", "a", {"score": "4", "comment": "close"})
    assert e["score"] == "4" and e["saved_at"].endswith("Z")
    assert store.reviews("pk", "AB")["a"]["comment"] == "close"
    log = (store.resp / "audit_log.jsonl").read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["kind"] == "review"
    assert store.progress() == {"pk": {"AB": 1}}


@pytest.mark.parametrize("args", [
    ("pk", "ab", "a", {"score": "4"}),          # lower-case initials
    ("pk", "../X", "a", {"score": "4"}),        # path traversal
    ("pk", "AB", "zzz", {"score": "4"}),        # unknown item
    ("pk", "AB", "a", {"score": "9"}),          # invalid option
    ("pk", "AB", "a", {"comment": "no score"}),  # required field missing
    ("pk", "AB", "a", {"score": "4", "x": 1}),  # unknown field
    ("nope", "AB", "a", {"score": "4"}),        # unknown packet
])
def test_save_review_rejects(store, args):
    with pytest.raises(SignoffError):
        store.save_review(*args)


def test_decisions_and_notes(store):
    with pytest.raises(SignoffError):
        store.save_decision("PR1", "AB", "reject", "x", "")  # reject needs a reason
    with pytest.raises(SignoffError):
        store.save_decision("XX", "AB", "approve")
    with pytest.raises(SignoffError):
        store.save_decision("PR1", "AB", "maybe")
    store.save_decision("PR1", "AB", "approve", "δ = 0.05")
    store.save_decision("PR1", "AB", "approve_with_changes", "δ = 0.08", "larger set unlikely")
    assert [e["choice"] for e in store.decisions()["PR1"]] == ["approve", "approve_with_changes"]
    with pytest.raises(SignoffError):
        store.save_note("N01", "AB", "t", status="finished")
    store.save_note("N01", "AB", "agree", status="blocked")
    assert store.notes()["N01"][-1]["status"] == "blocked"


# ------------------------------------------------------------------------------------------------ blinding
def test_judge_agreement_hidden_until_packet_complete(store):
    store.save_review("pk", "AB", "a", {"score": "5"})
    assert "locked" in packet_results(store, "pk", "AB")["judge"]
    store.save_review("pk", "AB", "b", {"score": "2"})
    j = packet_results(store, "pk", "AB")["judge"]
    assert j["n"] == 2 and j["binary"]["table"] == {"both_positive": 1, "clinician_only": 0, "judge_only": 0,
                                                    "both_negative": 1}
    assert j["population_estimate"]["s"]["clinician_rate"] == pytest.approx(0.3)


def test_inter_rater_hidden_until_both_finish(store):
    for i in ("a", "b"):
        store.save_review("pk", "AB", i, {"score": "5"})
    store.save_review("pk", "CD", "a", {"score": "5"})
    assert "locked" in packet_results(store, "pk", "AB")["inter_rater"]["CD"]
    store.save_review("pk", "CD", "b", {"score": "4"})
    x = packet_results(store, "pk", "AB")["inter_rater"]["CD"]
    assert x["n"] == 2 and x["agreement"] == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------------ server
@pytest.fixture()
def server(store, tmp_path):
    import serve

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = serve.make_server(store, port)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield port
    srv.shutdown()
    srv.server_close()


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
    r = c.getresponse()
    data = r.read()
    return r.status, dict(r.getheaders()), data


def test_server_guards_and_blinding(server):
    port = server
    st, hd, data = _req(port, "GET", "/api/bootstrap")
    assert st == 200 and "default-src 'none'" in hd["Content-Security-Policy"]
    boot = json.loads(data)
    assert boot["packets"][0]["built"] and boot["packets"][0]["blinded"]
    st, _, data = _req(port, "GET", "/api/packet?id=pk")
    assert st == 200 and b"judge" not in data  # the judge's answers never reach the browser
    assert _req(port, "GET", "/api/bootstrap", headers={"Host": "evil.example:80"})[0] == 403
    body = {"packet": "pk", "rater": "AB", "item_id": "a", "response": {"score": "3"}}
    assert _req(port, "POST", "/api/review", body, {"Content-Type": "application/json"})[0] == 403
    st, _, data = _req(port, "POST", "/api/review", body, {"Content-Type": "application/json", "X-Signoff": "1"})
    assert st == 200 and json.loads(data)["score"] == "3"
    bad = dict(body, rater="../../etc")
    assert _req(port, "POST", "/api/review", bad, {"Content-Type": "application/json", "X-Signoff": "1"})[0] == 400
    assert _req(port, "OPTIONS", "/api/review")[0] == 403
    assert _req(port, "GET", "/../registry.yaml")[0] == 404


# ------------------------------------------------------------------------------------------------ report / apply
def test_apply_writes_approved_lists(store, tmp_path):
    import report

    from clinblueprint.kg.must_not_miss import load_must_not_miss

    (tmp_path / "configs" / "schema").mkdir(parents=True)
    (tmp_path / "configs" / "benchmark").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "schema" / "must_not_miss.yaml", tmp_path / "configs" / "schema")
    shutil.copy(ROOT / "configs" / "benchmark" / "bystander_facts.yaml", tmp_path / "configs" / "benchmark")
    cur = yaml.safe_load((ROOT / "configs" / "schema" / "must_not_miss.yaml").read_text())["categories"]
    lines = [f"{c}: " + "; ".join(v) for c, v in cur.items()]
    lines[0] += "; Test addition"
    store.save_decision("S3", "AB", "approve_with_changes", "\n".join(lines), "added one")
    store.save_decision("B1", "AB", "approve", "The patient prefers morning appointments.\n\nParking was validated.")
    msgs = report.apply(store, root=tmp_path)
    assert any(m.startswith("S3") for m in msgs) and any(m.startswith("B1") for m in msgs)
    mnm = load_must_not_miss(tmp_path / "configs" / "schema" / "must_not_miss.yaml", strict=True)
    assert mnm[next(iter(cur))][-1] == "Test addition"
    by = yaml.safe_load((tmp_path / "configs" / "benchmark" / "bystander_facts.yaml").read_text())
    assert by["status"] == "APPROVED" and len(by["facts"]) == 2
    store.save_decision("S3", "AB", "approve_with_changes", "Renamed: a; b", "renamed")
    with pytest.raises(SystemExit):
        report.apply(store, root=tmp_path)
    assert "| S3 |" in report.build_report(store)


# ------------------------------------------------------------------------------------------------ real registry
def test_real_registry_is_consistent():
    import build_packets

    reg = yaml.safe_load((ROOT / "clinician" / "signoff" / "registry.yaml").read_text(encoding="utf-8"))
    ids = [d["id"] for d in reg["decisions"]] + [r["id"] for r in reg["readiness"]]
    assert len(ids) == len(set(ids))
    for d in reg["decisions"]:
        assert d.get("draft") or d.get("draft_from") in ("emergency_list", "must_not_miss", "bystander_facts")
        assert d["why"] and d["ask"] and d["title"]
    for r in reg["readiness"]:
        assert r["status"] in ("done", "partial", "open", "blocked", "not_started")
        assert all(b in ids for b in r["blocked_by"]), r["id"]
    assert {p["id"] for p in reg["packets"]} <= set(build_packets.BUILDERS)


def test_pretty_regex_is_readable():
    import build_packets

    s = build_packets._pretty_regex(r"intracerebral (haem|hem)orrh|\bich\b|(?-i:\bTEN\b)|cerebral venous (sinus )?thrombosis")
    assert s == "intracerebral (haem/hem)orrh; ich; (TEN); cerebral venous (sinus )thrombosis"
