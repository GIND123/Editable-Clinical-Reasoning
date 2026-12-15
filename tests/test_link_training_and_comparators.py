"""F18 link-step training examples, chat end-of-turn handling, the free-text SCT comparator variants,
and F9 gold chains. Synthetic data only."""

import json
import random

from clinblueprint.data.records import CaseRecord
from clinblueprint.schema import Diagnosis, MustNotMiss, Observation, Rationale, ReasoningGraph
from clinblueprint.schema.graph import Polarity, Relation


def _graph():
    G = ReasoningGraph(case_id="c1")
    G.add(Observation(id="O1", text="Pleuritic chest pain"))
    G.add(Observation(id="O2", text="D-dimer elevated"))
    G.add(Observation(id="O3", text="Productive cough"))
    G.add(Observation(id="O4", text="fever", polarity=Polarity.ABSENT))      # reads wrongly without "(absent)"
    G.add(Observation(id="O5", text="Recent long-haul flight"))              # unlinked
    G.add(Diagnosis(id="D1", leaf="Pulmonary embolism"))
    G.add(Diagnosis(id="D2", leaf="Pneumonia"))
    G.add(Rationale(id="R1", premises=["O2"], claim="An elevated D-dimer supports PE.", target="D1", strength=0.6))
    G.add(Rationale(id="R2", premises=["O2"], claim="D-dimer elevation is not specific for pneumonia.",
                    target="D2", relation=Relation.REFUTES, strength=0.2))
    G.add(Rationale(id="R3", premises=["O1", "O3"], claim="Pleuritic pain with cough suggests pneumonia.",
                    target="D2", strength=0.5))
    G.add(Rationale(id="R4", premises=["O4"], claim="No fever argues against pneumonia.", target="D2",
                    relation=Relation.REFUTES, strength=0.4, premise_polarity={"O4": Polarity.ABSENT}))
    G.add(MustNotMiss(id="M1", dx="Pulmonary embolism", evidence=["R1", "O2"]))
    return G


def _rec():
    return CaseRecord(case_id="c1", dataset="pmc_cr", note="synthetic note", final_dx="open::Pulmonary embolism")


def test_link_example_holds_out_a_clean_finding_and_its_links():
    from clinblueprint.training.examples import link_example

    ex = link_example(_rec(), _graph(), random.Random(0), p_empty=0.0)
    assert ex.kind == "link"
    target = json.loads(ex.completion)["links"]
    # only O2 is clean: O1/O3 share a two-premise rationale, O4 needs "(absent)", O5 has no links
    assert sorted((ln["leaf"], ln["relation"]) for ln in target) == [("Pneumonia", "refutes"),
                                                                    ("Pulmonary embolism", "supports")]
    assert list(target[0]) == ["leaf", "relation", "strength", "claim"]      # drafter.link_schema key order
    user = ex.messages[1]["content"]
    assert 'New finding (note): "D-dimer elevated"' in user
    graph_part = user.split("Candidate diagnoses")[0]
    assert "D-dimer" not in graph_part and "R1" not in graph_part            # held-out finding and links removed
    assert "Pulmonary embolism\nPneumonia" in user or "Pneumonia\nPulmonary embolism" in user


def test_link_example_focus_names_a_target_hypothesis():
    from clinblueprint.training.examples import link_example

    plain = link_example(_rec(), _graph(), random.Random(0), p_empty=0.0)
    same = link_example(_rec(), _graph(), random.Random(0), p_empty=0.0, p_focus=0.0)
    assert plain.messages == same.messages and plain.completion == same.completion   # v1 sample unchanged
    ex = link_example(_rec(), _graph(), random.Random(0), p_empty=0.0, p_focus=1.0)
    assert ex.kind == "link_focus" and ex.completion == plain.completion
    leaves = {ln["leaf"] for ln in json.loads(ex.completion)["links"]}
    user = ex.messages[1]["content"]
    named = [leaf for leaf in leaves if f'The clinician is weighing "{leaf}"' in user]
    assert len(named) == 1                                                      # one target hypothesis is named
    empty = link_example(_rec(), _graph(), random.Random(0), p_empty=1.0, p_focus=1.0)
    assert empty.kind == "link" and "weighing" not in empty.messages[1]["content"]   # never on empty targets


def test_link_example_empty_target_and_no_example():
    from clinblueprint.training.examples import link_example

    ex = link_example(_rec(), _graph(), random.Random(0), p_empty=1.0)
    assert json.loads(ex.completion) == {"links": []} and '"Recent long-haul flight"' in ex.messages[1]["content"]
    G = ReasoningGraph(case_id="c2")
    G.add(Observation(id="O1", text="a"))
    G.add(Observation(id="O2", text="b"))
    G.add(Diagnosis(id="D1", leaf="X"))
    G.add(Rationale(id="R1", premises=["O1", "O2"], claim="", target="D1"))
    assert link_example(_rec(), G, random.Random(0), p_empty=0.0) is None


def test_build_examples_link_fraction_keeps_the_v0_1_sample():
    from clinblueprint.training.sft import build_examples

    corpus = [(_rec(), _graph())] * 4
    base = build_examples(corpus, None, {"seed": 0, "verbalizer_fraction": 0.5})
    plus = build_examples(corpus, None, {"seed": 0, "verbalizer_fraction": 0.5, "link_fraction": 1.0,
                                         "link_p_empty": 0.0})
    kinds = lambda exs: sorted(e.kind for e in exs if e.kind != "link")  # noqa: E731
    assert kinds(base) == kinds(plus)
    assert sum(e.kind == "link" for e in plus) == 4 and not any(e.kind == "link" for e in base)


class _Tok:
    """Minimal chat tokenizer with a Gemma-style template whose eos differs from the end of turn."""
    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        s = "".join(f"<|turn>{m['role']}\n{m['content']}<turn|>\n" for m in messages)
        return s + ("<|turn>model\n" if add_generation_prompt else "")


def test_end_of_turn_uses_the_template_not_eos():
    from clinblueprint.models.backbone import end_of_turn

    assert end_of_turn(_Tok()) == "<turn|>"

    class NoTemplate:
        eos_token = "</s>"

        def apply_chat_template(self, *a, **k):
            raise ValueError("no template")

    assert end_of_turn(NoTemplate()) == "</s>"


def test_reasoned_likert_parser():
    from clinblueprint.eval.sct_runner import parse_likert_reasoned as p

    assert p("Fever for 2 days fits infection.\nAnswer: -1") == -1
    assert p("**Answer:** +2") == 2
    assert p("Answer: 1. On reflection, answer: -2") == -2
    assert p("The finding is neutral.\n0") == 0
    assert p("long reasoning that mentions 2 days only") is None
    assert p("Final answer: 0.5") is None


class _LikertClient:
    def __init__(self, text):
        self.text, self.calls = text, []

    def chat(self, messages, temperature=None, json_schema=None, max_tokens=None, **kw):
        self.calls.append({"messages": messages, "schema": json_schema, "max_tokens": max_tokens,
                           "choice": kw.get("choice")})
        return {"text": self.text}


def test_direct_likert_guided_and_reasoned_variants():
    from clinblueprint.data.sct import SCTItem
    from clinblueprint.eval.sct_runner import LIKERT_SCHEMA, run_direct_likert

    items = [SCTItem(item_id="i1", case_id="c", timestep=1, vignette="v", hypothesis="h", new_info="n",
                     gold_update=1)]
    c = _LikertClient('{"answer": -1}')
    rows = run_direct_likert(c, items, concurrency=1, guided=True)
    assert c.calls[0]["schema"] == LIKERT_SCHEMA and rows[0]["pred_update"] == -1
    c = _LikertClient("-2")
    rows = run_direct_likert(c, items, concurrency=1, guided="choice")
    assert c.calls[0]["schema"] is None and c.calls[0]["choice"] == ["-2", "-1", "0", "1", "2"]
    assert rows[0]["pred_update"] == -2
    c = _LikertClient("Brief reasoning.\nAnswer: 2")
    rows = run_direct_likert(c, items, concurrency=1, reason=True, max_tokens=1024)
    assert c.calls[0]["schema"] is None and c.calls[0]["max_tokens"] == 1024 and rows[0]["pred_update"] == 2
    assert "Answer: <integer>" in c.calls[0]["messages"][1]["content"]


def test_direct_gold_chain(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "direct_hierarchical", Path(__file__).resolve().parents[1] / "scripts/analysis/direct_hierarchical.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rec = {"case_id": "d1", "patient_id": "p1", "category": "Heart Failure", "final_dx": "Heart Failure::HFrEF",
           "gold_graph": {"diagnoses": {
               "D1": {"id": "D1", "category": "Heart Failure", "leaf": "Suspected Heart Failure", "refines": None},
               "D2": {"id": "D2", "category": "Heart Failure", "leaf": "Heart Failure", "refines": "D1"},
               "D3": {"id": "D3", "category": "Heart Failure", "leaf": "HFrEF", "refines": "D2"}}}}
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(rec) + "\n")
    g = mod.gold_chains(str(p))["d1"]
    assert g == {"final": "HFrEF", "ancestors": ["Heart Failure", "Suspected Heart Failure"],
                 "category": "Heart Failure", "patient": "p1"}


def test_link_focus_names_the_asked_hypothesis_only_when_requested():
    from clinblueprint.edits.ops import apply_edit
    from clinblueprint.edits.types import Edit, EditClass, EditMode, EditOp, ExpectedEffect
    from clinblueprint.models.drafter import ServerGraphDrafter
    from clinblueprint.schema.graph import dx_key

    class Client:
        def __init__(self):
            self.msgs = []

        def chat(self, messages, temperature=None, json_schema=None, max_tokens=None, **kw):
            self.msgs.append(messages)
            return {"text": '{"links": []}'}

    c = Client()
    d = ServerGraphDrafter(c)
    fixed = [dx_key("open", "Pulmonary embolism"), dx_key("open", "Pneumonia")]
    G = apply_edit(ReasoningGraph(case_id="c"), Edit(
        edit_id="e", case_id="c", op=EditOp.INSERT, mode=EditMode.ASSERTION, edit_class=EditClass.NEW_FINDING,
        new_text="D-dimer elevated", measured_dx=fixed[0], expected_effect=ExpectedEffect.NO_CHANGE))
    d.link_new_observation(G, G.meta["last_inserted"], "v", candidates=fixed)
    d.link_new_observation(G, G.meta["last_inserted"], "v", candidates=fixed, focus="pulmonary embolism")
    plain, focused = c.msgs[0][1]["content"], c.msgs[1][1]["content"]
    assert "weighing" not in plain
    assert 'The clinician is weighing "Pulmonary embolism"' in focused   # candidate spelling, not the query's
