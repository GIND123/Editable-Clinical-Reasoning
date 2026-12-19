"""Build SFT / DPO text examples from records + gold/silver graphs.

Verbaliser targets are *template renderings* of the graph, so they are faithful
by construction. The verbaliser learns to explain the graph, not to bring
in knowledge from elsewhere. Reasoning recall against clinician rationales
(MedCaseReasoning) is evaluated, not trained on directly.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from clinblueprint.data.records import CaseRecord
from clinblueprint.models import prompts as P
from clinblueprint.models.drafter import kg_block, training_categories
from clinblueprint.readout.differential import Differential
from clinblueprint.schema.graph import Polarity, ReasoningGraph, Relation, natural_id_key, split_dx_key
from clinblueprint.schema.serialize import graph_to_json_dict, serialize_graph


@dataclass
class TextExample:
    messages: List[Dict[str, str]]
    completion: str
    kind: str
    case_id: str


def drafter_example(rec: CaseRecord, G: ReasoningGraph, kg, rng: random.Random, n_distractors: int = 2,
                    use_premise: bool = True) -> TextExample:
    if kg is not None and rec.category in getattr(kg, "categories", []):
        cats = training_categories(kg, rec.category, n_distractors, rng)
        kgt = kg_block(kg, cats, use_premise)
    else:
        kgt = "(open-ended: name diagnoses freely, category 'open')"
    return TextExample(P.drafter_messages(rec.note, kgt), json.dumps(graph_to_json_dict(G)), "drafter", rec.case_id)


_NEG_TEXT = re.compile(r"\b(?:no|not|non|without|denie[sd]|deny|negative|absent|absence|unremarkable|normal|"
                       r"free of|ruled out|none)\b|\bnon-", re.I)


def finding_text(o) -> str:
    """Clinician-readable finding: a negated span is shown as written ("no fever"), never as the
    double negative "no fever (absent)"; a hedged finding is marked "(uncertain)"."""
    if o.polarity == Polarity.ABSENT:
        return o.text if _NEG_TEXT.search(o.text) else f"{o.text} (absent)"
    if o.polarity == Polarity.UNCERTAIN:
        return f"{o.text} (uncertain)"
    return o.text


def render_explanation(G: ReasoningGraph, ddx: Differential, k: int = 3) -> str:
    """Template explanation (verbaliser target). Readout values are shown as *relative support*
    from this graph, not as calibrated probabilities (clinical-alignment audit A3)."""
    top = ddx.top(k)
    if not top:
        return "No diagnosis is supported by the current reasoning graph."
    lines = [f"Leading diagnosis: {split_dx_key(top[0][0])[1]} (relative support {top[0][1]:.2f})."]
    sup, ref = [], []
    for r in sorted(G.rationales.values(), key=lambda n: natural_id_key(n.id)):
        d = G.diagnoses.get(r.target)
        if d is None:
            continue
        prem = ", ".join(f"{finding_text(G.observations[p])} [{p}]" for p in r.premises if p in G.observations)
        item = f"- {prem} -> {d.leaf}: {r.claim} [{r.id}]"
        (sup if r.relation == Relation.SUPPORTS else ref).append(item)
    if sup:
        lines += ["Supporting evidence:"] + sup
    if ref:
        lines += ["Evidence against:"] + ref
    if len(top) > 1:
        lines.append("Alternatives still to consider: " + "; ".join(f"{split_dx_key(kk)[1]} ({p:.2f})" for kk, p in top[1:]))
    for m in sorted(G.must_not_miss.values(), key=lambda n: natural_id_key(n.id)):
        lines.append(f"Must-not-miss: {m.dx} - {m.status.value.replace('_', ' ')} [{m.id}]")
    lines.append("Support values summarise the evidence in this graph; they are not calibrated probabilities.")
    return "\n".join(lines)


def verbalizer_example(G: ReasoningGraph, ddx: Differential) -> TextExample:
    from clinblueprint.models.verbalizer import ddx_text

    msgs = P.verbalizer_messages(serialize_graph(G).text, ddx_text(ddx))
    return TextExample(msgs, render_explanation(G, ddx), "verbalizer", G.case_id)


def link_example(rec: CaseRecord, G: ReasoningGraph, rng: random.Random, p_empty: float = 0.1,
                 p_refute: float = 0.3, p_focus: float = 0.0) -> Optional[TextExample]:
    """F18: teach the link step (a new finding -> the differential), refutations included.

    One finding is held out of a silver graph together with every rationale built on it; the target
    is those rationales as links, in the inference format (``prompts.link_messages``, the
    ``drafter.link_schema`` key order). Only findings whose rationales all have that finding as their
    single premise are used, so each target claim is about the new finding alone (F20). With
    probability ``p_empty`` an unlinked finding is held out instead and the target is no links; graphs
    without a clean linked finding give no example, so empty targets stay near ``p_empty``. A finding is
    eligible only if its text reads correctly on its own (no "(absent)" / "(uncertain)" marker), because
    the link prompt shows the raw text. Returns None when the graph has no eligible finding.

    F18 v2: with probability ``p_focus`` (linked findings only) the prompt names one of the target
    hypotheses, as the F19 prompt does at inference, so a named hypothesis is linked rather than left out.
    The random draw happens only when ``p_focus > 0``, so v1 samples are unchanged.
    """
    using: Dict[str, list] = {}
    for r in G.rationales.values():
        for pid in r.premises:
            using.setdefault(pid, []).append(r)
    readable = [oid for oid, o in G.observations.items() if finding_text(o) == o.text]
    clean = [oid for oid in readable if oid in using
             and all(len(r.premises) == 1 and r.target in G.diagnoses for r in using[oid])]
    unlinked = [oid for oid in readable if oid not in using]
    clean.sort(key=natural_id_key)
    unlinked.sort(key=natural_id_key)
    if unlinked and rng.random() < p_empty:
        oid, held = rng.choice(unlinked), []
    elif clean:
        refuting = [oid for oid in clean if any(r.relation == Relation.REFUTES for r in using[oid])]
        oid = rng.choice(refuting if refuting and rng.random() < p_refute else clean)
        held = using[oid]
    else:
        return None
    o = G.observations[oid]
    H = G.copy_deep()
    gone = {oid} | {r.id for r in held}
    for rid in [r.id for r in held]:
        H.remove(rid)
    H.remove(oid)
    for m in H.must_not_miss.values():
        m.evidence = [e for e in m.evidence if e not in gone]
    changed = True
    while changed:  # drop rationales left pointing at removed nodes (chains through a held-out rationale)
        dangling = [r.id for r in H.rationales.values()
                    if r.target not in H.diagnoses or any(p not in H.observations and p not in H.rationales
                                                          for p in r.premises)]
        changed = bool(dangling)
        for rid in dangling:
            H.remove(rid)
    names: List[str] = []
    for key in sorted({d.key for d in H.diagnoses.values()}):
        leaf = split_dx_key(key)[1]
        if leaf not in names:
            names.append(leaf)
    best: Dict[tuple, dict] = {}
    for r in held:
        leaf = G.diagnoses[r.target].leaf
        ln = {"leaf": leaf, "relation": r.relation.value, "strength": round(float(r.strength), 2), "claim": r.claim}
        k = (leaf, r.relation.value)
        if k not in best or ln["strength"] > best[k]["strength"]:
            best[k] = ln
    focus = None
    if p_focus > 0 and best and rng.random() < p_focus:
        focus = rng.choice(sorted({ln["leaf"] for ln in best.values()}))
    msgs = P.link_messages(serialize_graph(H).text, names, o.text, o.source.value, focus=focus)
    return TextExample(msgs, json.dumps({"links": list(best.values())}), "link_focus" if focus else "link",
                       rec.case_id)


def tokenize_example(tok, ex: TextExample, max_len: int) -> Optional[dict]:
    from clinblueprint.models.backbone import chat_prompt, end_of_turn

    prompt = chat_prompt(tok, ex.messages, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(ex.completion + end_of_turn(tok), add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_len:
        # Drop rather than truncate: cutting the prompt's end removes the assistant header and the
        # end of the note, so the target would quote text the model cannot see.
        return None
    ids = p_ids + c_ids
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + c_ids, "attention_mask": [1] * len(ids)}


def pad_collate(batch: List[dict], pad_id: int):
    import torch

    L = max(len(b["input_ids"]) for b in batch)
    out = {k: torch.full((len(batch), L), v, dtype=torch.long)
           for k, v in (("input_ids", pad_id), ("labels", -100), ("attention_mask", 0))}
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        for k in out:
            out[k][i, :n] = torch.tensor(b[k])
    return out


def warmup_arguments(arguments_type, ratio: float) -> dict:
    """Keep fraction-of-training warmup compatible across Transformers 4 and 5."""
    from dataclasses import fields

    keyword = "warmup_ratio" if any(f.name == "warmup_ratio" for f in fields(arguments_type)) else "warmup_steps"
    return {keyword: ratio}
