"""Regression tests for the public-data pipeline and the clinical-alignment fixes (audit A1)."""

import pytest

from clinblueprint.checks.hard_checks import check_graph
from clinblueprint.compliance.guard import ComplianceError, assert_public_release
from clinblueprint.data.pmc_cases_build import build_record, split_sentences, string_leak
from clinblueprint.data.pmc_harvest import diversify_journals, month_windows
from clinblueprint.data.records import CaseRecord
from clinblueprint.eval.clinical_alignment import graph_indicators, leak_type
from clinblueprint.readout.hard import HardReadout
from clinblueprint.schema.graph import Polarity
from clinblueprint.schema.serialize import graph_from_json_dict

NOTE = "A 54-year-old man had fever and productive cough. He denied chest pain. No leg swelling. Possible mild rales."


def _graph():
    return graph_from_json_dict({
        "observations": [
            {"id": "O1", "text": "54-year-old man", "polarity": "present"},
            {"id": "O2", "text": "fever and productive cough", "polarity": "present"},
            {"id": "O3", "text": "No leg swelling", "polarity": "absent"},
            {"id": "O4", "text": "Possible mild rales", "polarity": "uncertain"},
        ],
        "rationales": [
            {"id": "R1", "premises": ["O2"], "claim": "infection", "target": "D1", "relation": "supports", "strength": 0.6},
            {"id": "R2", "premises": ["O3"], "claim": "no DVT signs", "target": "D2", "relation": "refutes", "strength": 0.6},
            {"id": "R3", "premises": ["O4"], "claim": "focal lung sign", "target": "D1", "relation": "supports", "strength": 0.6},
        ],
        "diagnoses": [{"id": "D1", "category": "open", "leaf": "Pneumonia"},
                      {"id": "D2", "category": "open", "leaf": "Pulmonary embolism"}],
        "must_not_miss": [{"id": "M1", "dx": "Pulmonary embolism", "status": "excluded", "evidence": ["O3"]}],
    }, "c1")


def test_pertinent_negative_survives_checks_and_counts():
    G, rep = check_graph(_graph(), NOTE)
    assert "R2" in G.rationales, "a rationale built on a pertinent negative must not be pruned"
    assert G.rationales["R2"].expected_polarity("O3") == Polarity.ABSENT
    assert "R3" in G.rationales and G.rationales["R3"].expected_polarity("O4") == Polarity.PRESENT
    ro = HardReadout(None)
    assert ro.rationale_factor(G, "R2") == 1.0
    assert ro.rationale_factor(G, "R3") == pytest.approx(ro.cfg.uncertain_factor)  # hedged finding discounted


def test_negating_a_pertinent_negative_removes_its_rationale():
    G, _ = check_graph(_graph(), NOTE)
    G.observations["O3"].polarity = Polarity.PRESENT  # "leg swelling present"
    G2, rep = check_graph(G, NOTE)
    assert "R2" not in G2.rationales


def test_leak_types():
    assert leak_type("Foreign body aspiration", "Given the clinical suspicion of foreign body aspiration, CT was done.") == "suspected"
    assert leak_type("tuberculosis", "He had no known tuberculosis exposure.") == "negated"
    assert leak_type("germinoma", "A man with a history of intracranial germinoma treated three years earlier.") == "history"
    assert leak_type("Sarcoidosis", "A 40-year-old woman presented with cough.") is None


def test_clinical_indicators_on_toy_graph():
    rec = CaseRecord(case_id="c1", dataset="pmc_cr", note=NOTE, final_dx="open::Pneumonia")
    G, _ = check_graph(_graph(), NOTE)
    ind = graph_indicators(rec, G)
    assert ind["C1_grounding"] == 1.0 and ind["C2_context_anchoring"] and ind["C3_pertinent_negatives"]
    assert ind["C4_differential"] and ind["C5_disconfirmation"] and ind["C6_mnm_excluded_justified"]
    assert ind["C11_top1"] is True and ind["C10_leakage"] is False


def test_public_release_guard():
    ok = [CaseRecord(case_id="a", dataset="medcasereasoning", provenance="public", note="x"),
          CaseRecord(case_id="b", dataset="pmc_cr", provenance="public", note="x", meta={"license": "cc by"})]
    assert assert_public_release(ok)["n_records"] == 2
    for bad in (CaseRecord(case_id="d", dataset="direct", provenance="physionet", note="x"),
                CaseRecord(case_id="e", dataset="pmc_cr", provenance="public", note="x", meta={"license": "cc by-nc"})):
        with pytest.raises(ComplianceError):
            assert_public_release(ok + [bad])
    with pytest.raises(ComplianceError):  # dataset card licence is not an article licence (audit A5)
        assert_public_release(ok, require_licence=True)


def test_article_licence_filter_fills_and_drops():
    from clinblueprint.training.sft import filter_by_article_licence

    recs = [CaseRecord(case_id=f"m{i}", dataset="medcasereasoning", note="x", meta={"pmcid": p})
            for i, p in enumerate(["PMC1", "2", "PMC3", "PMC4"])]
    recs.append(CaseRecord(case_id="p1", dataset="pmc_cr", note="x", meta={"license": "cc0"}))
    lic = {"PMC1": "cc by", "PMC2": "cc by-nc-nd", "PMC3": None}
    kept, dropped = filter_by_article_licence([(r, None) for r in recs], lic, ["cc by", "cc0"])
    assert [r.case_id for r, _ in kept] == ["m0", "p1"]
    assert dropped == {"cc by-nc-nd": 1, "unknown": 2}
    assert kept[0][0].meta["license"] == "cc by"
    assert assert_public_release([r for r, _ in kept], require_licence=True)["n_records"] == 2


def test_sentence_split_and_string_leak():
    t = "A 3-year-old boy had fever. Blood cultures grew S. aureus. Dr. Lee reviewed him.\nTable row | 5 | mg/dL"
    sents = [t[a:b] for a, b in split_sentences(t)]
    assert sents == ["A 3-year-old boy had fever.", "Blood cultures grew S. aureus.", "Dr. Lee reviewed him.",
                     "Table row | 5 | mg/dL"]
    assert string_leak("Pasteurella multocida bacteremia", "The culture identified Pasteurella multocida bacteremia.")
    assert string_leak("Pasteurella multocida bacteremia", "Blood culture grew gram-negative rods.") is None


def test_build_record_truncates_before_diagnostic_moment():
    case = ("A 30-year-old woman presented with fatigue. She had joint pain. Examination showed a malar rash. "
            "Urinalysis showed proteinuria. Complement levels were low. Anti-dsDNA antibodies were strongly positive, "
            "and systemic lupus erythematosus was diagnosed. She was treated.")
    art = {"pmcid": "PMC1", "case_text": case, "title": "Lupus", "abstract": "", "license": "cc by",
           "discussion_text": "We considered rheumatoid arthritis but the malar rash argued against it."}
    ex = {"single_patient": True, "diagnostic_case": True, "final_diagnosis": "Systemic lupus erythematosus",
          "diagnosis_sentence": 6,
          "differential": [{"diagnosis": "Rheumatoid arthritis", "reasoning": "excluded",
                            "quote": "We considered rheumatoid arthritis but the malar rash argued against it."}],
          "key_reasoning": [{"statement": "Low complement supports lupus", "quote": "Complement levels were low."}]}
    rec, why = build_record(art, ex, "train", {"min_sentences": 5, "min_chars": 50})
    assert why == "ok" and rec.note.endswith("Complement levels were low.")
    assert "lupus" not in rec.note.lower() and rec.provenance == "public"
    rec2, why2 = build_record(art, {**ex, "diagnosis_sentence": 7}, "train", {"min_sentences": 5, "min_chars": 50})
    assert rec2 is None and why2.startswith("dx_")  # cut after the reveal -> leak caught in code


def test_harvest_helpers():
    assert month_windows("2025-01-15", "2025-03-02") == [("2025-01-15", "2025-01-31"), ("2025-02-01", "2025-02-28"),
                                                        ("2025-03-01", "2025-03-02")]
    metas = [{"journal": "Big", "pmcid": f"PMC{i}"} for i in range(10)] + [{"journal": "Small", "pmcid": "PMC99"}]
    picked = diversify_journals(metas, 4, seed="s")
    assert len(picked) == 4 and any(m["journal"] == "Small" for m in picked)


def test_failure_analysis_separates_considered_and_silent_misses():
    from clinblueprint.eval.failure_analysis import analyse, time_critical_group

    assert time_critical_group("Acute ST-elevation myocardial infarction") == "acute coronary syndrome"
    assert time_critical_group("Sarcoidosis") is None
    base = {"gold": "Pulmonary embolism", "parsed": True, "top3": False, "preds": ["Pneumonia"]}
    rows = [{**base, "case_id": "a", "graph": {"diagnoses": {"D1": {"leaf": "Pneumonia"}}, "must_not_miss": {}}},
            {**base, "case_id": "b", "graph": {"diagnoses": {"D1": {"leaf": "Pneumonia"}},
                                               "must_not_miss": {"M1": {"dx": "Pulmonary embolism",
                                                                        "status": "not_addressed"}}}}]
    a = analyse(rows, lambda x, y: x.lower() == y.lower())
    assert a["top3_misses"] == 2 and a["misses_considered"] == 1 and a["misses_absent"] == 1
    assert a["time_critical"]["silent_misses"] == 1 and a["time_critical"]["flagged_must_not_miss_rate"] == 0.5
    assert a["silent_miss_sample"][0]["case_id"] == "a"
    # an unparsable output offers no differential: it is a silent miss, and stays in the denominator
    rows.append({**base, "case_id": "c", "parsed": False, "top3": True, "graph": None})
    a = analyse(rows, lambda x, y: x.lower() == y.lower())
    tc = a["time_critical"]
    assert a["n"] == 3 and a["n_parsed"] == 2 and a["top3_misses"] == 3
    assert tc["n"] == 3 and tc["silent_misses"] == 2 and tc["unparsed"] == 1 and tc["flagged_must_not_miss_rate"] == 1 / 3
    assert [s["case_id"] for s in a["silent_miss_sample"]] == ["a"]


def test_graph_json_follows_clinical_order_and_is_bounded():
    """Prompt v3 (audit A4): findings -> differential -> rationales -> must-not-miss, with bounded arrays."""
    from clinblueprint.schema.serialize import DRAFTER_JSON_SCHEMA, GRAPH_BOUNDS, graph_to_json_dict

    order = ["observations", "diagnoses", "rationales", "must_not_miss"]
    assert list(graph_to_json_dict(_graph()).keys()) == order
    assert list(DRAFTER_JSON_SCHEMA["properties"]) == order and DRAFTER_JSON_SCHEMA["required"] == order
    for k in order:  # bounds sit above the largest public training graph (53 / 20 / 20 / 7)
        assert DRAFTER_JSON_SCHEMA["properties"][k]["maxItems"] == GRAPH_BOUNDS[k]
    assert GRAPH_BOUNDS["observations"] > 53 and GRAPH_BOUNDS["rationales"] > 20 and GRAPH_BOUNDS["diagnoses"] >= 20


def test_mnm_exclusion_needs_decisive_evidence():
    from clinblueprint.checks.hard_checks import calibrate_mnm_exclusions
    from clinblueprint.schema.graph import MNMStatus

    G = graph_from_json_dict({
        "observations": [{"id": "O1", "text": "normal CT pulmonary angiogram", "polarity": "present"},
                         {"id": "O2", "text": "normal procalcitonin", "polarity": "present"},
                         {"id": "O3", "text": "fever", "polarity": "present"},
                         {"id": "O4", "text": "negative blood cultures", "polarity": "present"}],
        "diagnoses": [{"id": "D1", "category": "open", "leaf": "Pulmonary embolism"},
                      {"id": "D2", "category": "open", "leaf": "Bacterial meningitis"},
                      {"id": "D3", "category": "open", "leaf": "Sepsis"},
                      {"id": "D4", "category": "open", "leaf": "Bacteraemia"}],
        "rationales": [
            {"id": "R1", "premises": ["O1"], "claim": "rules out PE", "target": "D1", "relation": "refutes", "strength": 0.9},
            {"id": "R2", "premises": ["O2"], "claim": "against bacterial", "target": "D2", "relation": "refutes", "strength": 0.6},
            {"id": "R3", "premises": ["O3"], "claim": "fever", "target": "D3", "relation": "supports", "strength": 0.9},
            {"id": "R4", "premises": ["O4"], "claim": "cultures negative", "target": "D3", "relation": "refutes", "strength": 0.9},
            {"id": "R5", "premises": ["O4"], "claim": "no bacteraemia", "target": "D4", "relation": "refutes", "strength": 0.9}],
        "must_not_miss": [
            {"id": "M1", "dx": "Pulmonary embolism", "status": "excluded", "evidence": ["O1"]},   # decisive: stays
            {"id": "M2", "dx": "Bacterial meningitis", "status": "excluded", "evidence": ["O2"]},  # 0.6 only: open
            {"id": "M3", "dx": "Sepsis", "status": "excluded", "evidence": ["O4"]},               # mixed 0.9 / 0.9: open
            {"id": "M4", "dx": "Bloodstream infection", "status": "excluded", "evidence": ["R5"]},  # cited refutation: stays
            {"id": "M5", "dx": "Aortic dissection", "status": "open", "evidence": []}],
    }, "c2")
    G2 = G.copy_deep()
    assert calibrate_mnm_exclusions(G, 0.9) == 2
    st = {k: m.status for k, m in G.must_not_miss.items()}
    assert st == {"M1": MNMStatus.EXCLUDED, "M2": MNMStatus.OPEN, "M3": MNMStatus.OPEN,
                  "M4": MNMStatus.EXCLUDED, "M5": MNMStatus.OPEN}
    # with the readout: a diagnosis whose summed support outweighs a decisive refutation is not "excluded"
    from clinblueprint.readout.hard import HardReadout
    from clinblueprint.schema.graph import Rationale, Relation

    for i, o in enumerate(("O2", "O3")):
        G2.add(Rationale(id=f"R{9 + i}", premises=[o], claim="supports PE", target="D1", relation=Relation.SUPPORTS,
                         strength=0.6))
    assert calibrate_mnm_exclusions(G2, 0.9, readout=HardReadout(None)) == 3  # M1 now open, as are M2 and M3
    assert G2.must_not_miss["M1"].status == MNMStatus.OPEN and G2.must_not_miss["M4"].status == MNMStatus.EXCLUDED


def test_failure_analysis_class_level_and_false_exclusions():
    from clinblueprint.eval.failure_analysis import analyse

    same = lambda x, y: x.lower() == y.lower()  # noqa: E731
    g = lambda dx, mm=None: {"diagnoses": {f"D{i}": {"leaf": d} for i, d in enumerate(dx)}, "must_not_miss": mm or {}}  # noqa: E731
    rows = [
        # subtype near-miss: myocarditis named, not the eosinophilic subtype -> not a class-level silent miss
        {"case_id": "n", "gold": "Eosinophilic myocarditis", "parsed": True, "top3": False, "preds": ["Viral myocarditis"],
         "graph": g(["Viral myocarditis"])},
        # true silent miss: no CNS infection anywhere
        {"case_id": "s", "gold": "HSV encephalitis", "parsed": True, "top3": False, "preds": ["Migraine"],
         "graph": g(["Migraine"])},
        # false exclusion: the published diagnosis is marked excluded
        {"case_id": "x", "gold": "Pulmonary embolism", "parsed": True, "top3": False, "preds": ["Pneumonia"],
         "graph": g(["Pneumonia"], {"M1": {"dx": "Pulmonary embolism", "status": "excluded"},
                                    "M2": {"dx": "Aortic dissection", "status": "open"}})},
    ]
    a = analyse(rows, same)
    tc = a["time_critical"]
    assert tc["n"] == 3 and tc["silent_misses"] == 2 and tc["silent_misses_class"] == 1
    assert tc["class_named_rate"] == 2 / 3 and a["false_exclusions"] == 1
    assert [x["case_id"] for x in a["silent_miss_sample"]] == ["s"] and [x["case_id"] for x in a["near_miss_sample"]] == ["n"]
    assert a["must_not_miss_per_graph"] == 2 / 3 and a["must_not_miss_excluded_share"] == 0.5


def test_release_manifest_attribution_fills_blanks_only(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "push_public_model", Path(__file__).resolve().parents[1] / "scripts/release/push_public_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cache = tmp_path / "attribution.jsonl"
    cache.write_text("\n".join(json.dumps(r) for r in [
        {"pmcid": "PMC1", "authors": "Doe J, Roe A", "doi": "10.1/x", "pmid": "11"},
        {"pmcid": "PMC2", "authors": "Wrong B", "doi": None, "pmid": None}]) + "\n")
    man = [{"pmcid": "pmc1", "dataset": "medcasereasoning", "license": "cc by", "authors": None, "doi": None, "pmid": None},
           {"pmcid": "PMC2", "dataset": "pmc_cr", "license": "cc by", "authors": "Kept C", "doi": "10.2/y", "pmid": None},
           {"pmcid": "PMC3", "dataset": "pmc_cr", "license": "cc0", "authors": None, "doi": None, "pmid": "33"}]
    out, missing = mod.enrich_manifest(man, cache)
    assert out[0]["authors"] == "Doe J, Roe A" and out[0]["doi"] == "10.1/x" and out[0]["pmid"] == "11"
    assert out[1]["authors"] == "Kept C" and out[1]["doi"] == "10.2/y"  # never overwritten
    assert [m["license"] for m in out] == ["cc by", "cc by", "cc0"] and man[0]["authors"] is None
    assert missing == {"authors": 1, "doi": 1, "pmid": 1}


def test_time_critical_classes_abbreviations_and_namesakes():
    from clinblueprint.eval.failure_analysis import analyse, time_critical_groups

    assert time_critical_groups("HLH") == ["haematological emergency"]
    assert set(time_critical_groups("IE complicated by embolic stroke")) == {"endocarditis / myocarditis",
                                                                             "stroke / intracranial haemorrhage"}
    for x in ("Idiopathic hypertrophic pachymeningitis", "Chronic compartment syndrome", "ten-year history", "i.e. viral"):
        assert time_critical_groups(x) == [], x
    # a graph naming only "infective endocarditis" names the class of "IE complicated by embolic stroke"
    g = {"diagnoses": {"D1": {"leaf": "infective endocarditis"}}, "must_not_miss": {}}
    row = {"case_id": "c1", "gold": "IE complicated by embolic stroke", "parsed": True, "graph": g, "top3": False,
           "preds": ["infective endocarditis"]}
    tc = analyse([row], lambda a, b: a == b)["time_critical"]
    assert tc["n"] == 1 and tc["class_named_rate"] == 1.0 and tc["silent_misses_class"] == 0 and tc["silent_misses"] == 1


def test_seeded_scoring_counts_kept_seeds_by_label():
    """F8 diagnostics: seeds are matched to diagnosis labels (node ids are keys like 'D1'), regression for 24 Dec."""
    import json

    from clinblueprint.eval.public_eval import score_case
    from clinblueprint.schema.serialize import graph_to_json_dict

    rec = CaseRecord(case_id="c1", dataset="pmc_cr", note=NOTE, final_dx="open::Pneumonia")
    raw = {"text": json.dumps(graph_to_json_dict(_graph())), "seeds": ["pneumonia", "Sarcoidosis"]}
    row = score_case(rec, raw, "graph", HardReadout(None), lambda a, b: a.lower() == b.lower())
    assert row["seeds_kept"] == 1
    assert row["leader_from_seeds"] is True
