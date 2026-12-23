"""All prompt templates in one place (versioned; the paper's Supplementary lists them)."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence

from clinblueprint.schema.serialize import DRAFTER_JSON_SCHEMA

PROMPT_VERSION = "v3"
# v3 (2026-11-28, audit A4): the drafter lists the differential before the rationales (findings ->
# differential -> evidence for and against each listed diagnosis -> must-not-miss), and "excluded" is
# reserved for a dangerous diagnosis that a finding in the note rules out decisively. The teacher prompt
# is unchanged from v2 (it already listed diagnoses before rationales).
# v2 (2026-11-28, clinical-alignment audit A1, docs/CLINICAL_ALIGNMENT_AUDIT.md): the drafter and
# teacher prompts now ask for the parts of a clinician's work-up that v1 left implicit: patient
# context first, pertinent negatives, a differential rather than a single answer, refuting evidence
# for excluded alternatives, and strength graded by how discriminating a finding is.

DRAFTER_SYSTEM = """You are a clinical reasoning assistant. Read the clinical note and write your diagnostic reasoning as a JSON reasoning graph, the way a careful clinician works up a case.

Rules:
1. "observations": findings copied VERBATIM from the note (exact substrings, no paraphrase). Start with the patient context that frames the problem (age, sex, relevant history, medications, exposures), then symptoms and their time course, examination, laboratory, imaging and other results. Include pertinent negatives (polarity "absent") and hedged findings ("uncertain"). Give the note section.
2. "diagnoses": your differential: the leading diagnosis and the main alternatives you are weighing (not a single answer). When a diagnostic knowledge graph is given below, use its exact category and node names. Use "refines" to point a more specific diagnosis to the more general one it specialises.
3. "rationales": each links one or more premises (observation ids, or other rationale ids) to ONE diagnosis id from your differential, with relation "supports" or "refutes", a strength in [0,1], and a one-sentence medical claim. Strength reflects how discriminating the evidence is: about 0.9 for confirmatory findings, 0.6 for strongly suggestive findings, 0.3 for non-specific findings. Record evidence against a diagnosis as "refutes".
4. "must_not_miss": dangerous diagnoses that must be considered, with the evidence ids. Status "excluded" only when a finding in the note rules the diagnosis out decisively; "open" when it cannot yet be ruled out; "not_addressed" when the note gives nothing to decide it.
5. Work as a clinician does: gather the findings, list the differential, then weigh the evidence for and against each listed diagnosis. Rationales target only diagnoses you listed.
6. Output only the JSON object. No text outside it."""

CATEGORY_SELECT = """Read the clinical note and choose up to {k} disease categories from the list that best explain the presentation, most likely first.

Categories:
{categories}

Note:
{note}

Answer with a JSON list of category names only."""

DRAFTER_USER = """Diagnostic knowledge graph (candidate categories; node: diagnostic criteria):
{kg}

Clinical note:
{note}

Return the reasoning graph JSON."""

LINK_SYSTEM = """You update a clinical reasoning graph when a new finding arrives. Decide which candidate diagnoses the finding bears on, in which direction, and how strongly. If it does not bear on any candidate, return []. Output only JSON."""

LINK_USER = """Current reasoning graph:
{graph}

Candidate diagnoses (copy names exactly):
{candidates}

New finding ({source}): "{finding}"

Return JSON {{"links": [{{"leaf": "<candidate diagnosis name>", "relation": "supports|refutes", "strength": 0.0-1.0, "claim": "..."}}]}} with one link per candidate the finding bears on, or {{"links": []}} if it bears on none."""

REPAIR_USER = """The reasoning-graph node below failed a check ({problem}).
Node: {node}

Clinical note:
{note}

Return a corrected JSON object for this single node (same id). If an observation cannot be quoted verbatim from the note, return {{"delete": true}}."""

VERBALIZER_SYSTEM = """You explain a diagnostic reasoning graph to a clinician. Use ONLY the graph below; do not add findings, numbers or diagnoses that are not in it. Cite node ids in brackets, e.g. [O3], [R2]. Be concise: a summary line, the key supporting evidence, the evidence against, and the must-not-miss items with their status."""

VERBALIZER_USER = """Reasoning graph:
{graph}

Readout (probabilities computed from the graph):
{ddx}

Write the explanation."""

COT_SYSTEM = "You are an experienced physician. Reason step by step about the case, then state the single most likely diagnosis."
COT_USER = """Clinical note:
{note}

{candidates_block}Think step by step. End with a line of the form:
Final diagnosis: <diagnosis>"""

CRITIQUE_USER = """Here is a reasoning graph for the note. List concrete problems: unsupported diagnoses, observations not quoted verbatim, missing key findings, wrong relations, unaddressed must-not-miss diagnoses.

Note:
{note}

Graph:
{graph}"""

REVISE_USER = """Revise the reasoning graph to fix these problems. Return only the corrected JSON.

Problems:
{critique}

Note:
{note}

Graph:
{graph}"""

TEACHER_SYSTEM = """You convert a published clinical case and the authors' diagnostic reasoning into a reasoning graph (JSON) that follows the schema exactly. The graph must show how the authors reasoned from the findings to the diagnosis, the way a clinician presents a case.

Rules:
1. "observations": exact substrings of the CASE TEXT only. Never paraphrase, and never take an observation from the authors' reasoning or from the final diagnosis. Start with the patient context the authors relied on (age, sex, relevant history, exposures), then symptoms and their time course, examination, laboratory, imaging and other results. Include the pertinent negatives the authors relied on (polarity "absent"); mark hedged findings "uncertain".
2. "diagnoses": the final diagnosis AND each alternative the authors considered (their differential). The final diagnosis is the most specific node; use "refines" to link it to a broader diagnosis when the reasoning moves from general to specific.
3. "rationales": link findings to diagnoses as the authors did: "supports" for evidence for a diagnosis, "refutes" for evidence against it. Every alternative the authors argued against needs at least one refuting rationale that cites the finding that argued against it. Strength reflects how discriminating the evidence is: about 0.9 for confirmatory findings, 0.6 for strongly suggestive findings, 0.3 for non-specific findings.
4. "must_not_miss": dangerous diagnoses that had to be considered, with status "excluded" (cite the evidence ids that argued against them) or "open".
5. The case text stops before the diagnosis was established. The authors' reasoning may cite results obtained later (for example biopsy, culture, operative or follow-up findings). Those results were not yet available: never create observations for them and never use them as premises. Reason only from what the case text shows. An alternative that only the later results excluded stays in the differential without a refuting rationale (must_not_miss status "open" if it is dangerous).
6. Use only information in the case text and the authors' reasoning. Do not invent findings, test results or diagnoses.
7. Output only JSON."""

TEACHER_USER = """{kg_block}CASE TEXT:
{case}

AUTHORS' DIAGNOSTIC REASONING:
{reasoning}

FINAL DIAGNOSIS: {final_dx}

Return the reasoning graph JSON."""

TEACHER_OPEN_KG = ('No diagnostic knowledge graph applies to this case: set "category" to "open" for every diagnosis '
                   'and name diagnoses as the authors do.\n\n')

NLI_USER = """Premise (from the patient's record):
{premise}

Claim:
{claim}

Does the record entail, contradict, or say nothing about the claim? Answer with one word: entailment, contradiction, or neutral."""

JUDGE_USER = """Are these two diagnoses the same clinical entity (synonyms or one being an acceptable, equally specific name for the other)?
A: {a}
B: {b}
Answer yes or no."""

COUNTERFACTUAL_AGENT_USER = """Clinical note:
{note}

Candidate diagnoses: {candidates}

For each candidate, give a probability (0-1) that it is the correct diagnosis. Return JSON {{"<diagnosis>": p, ...}}."""


def schema_block() -> str:
    return json.dumps(DRAFTER_JSON_SCHEMA)


def drafter_messages(note: str, kg_text: str, include_schema: bool = True) -> List[Dict[str, str]]:
    sys = DRAFTER_SYSTEM + (f"\n\nJSON schema:\n{schema_block()}" if include_schema else "")
    return [{"role": "system", "content": sys}, {"role": "user", "content": DRAFTER_USER.format(kg=kg_text, note=note)}]


def category_messages(note: str, categories: Sequence[str], k: int = 3) -> List[Dict[str, str]]:
    return [{"role": "user", "content": CATEGORY_SELECT.format(k=k, categories="\n".join(categories), note=note)}]


LINK_FOCUS = ('\nThe clinician is weighing "{focus}". Decide in particular whether the new finding makes it more or '
              'less likely, and include that link unless the finding is irrelevant to it.\n')


def link_messages(graph_text: str, candidates: Sequence[str], finding: str, source: str,
                  focus: Optional[str] = None) -> List[Dict[str, str]]:
    """``focus`` (F19, exploratory): the hypothesis the question is about, as in an SCT item, which also names it
    to the free-text comparator. Without it the prompt is the trained one."""
    user = LINK_USER.format(graph=graph_text, candidates="\n".join(candidates), finding=finding, source=source)
    if focus:
        marker = f'New finding ({source}): "{finding}"\n'
        user = user.replace(marker, marker + LINK_FOCUS.format(focus=focus), 1)
    return [{"role": "system", "content": LINK_SYSTEM}, {"role": "user", "content": user}]


def verbalizer_messages(graph_text: str, ddx_text: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": VERBALIZER_SYSTEM},
            {"role": "user", "content": VERBALIZER_USER.format(graph=graph_text, ddx=ddx_text)}]


def cot_messages(note: str, candidates: Optional[Sequence[str]] = None) -> List[Dict[str, str]]:
    block = ("Candidate diagnoses:\n" + "\n".join(f"- {c}" for c in candidates) + "\n\n") if candidates else ""
    return [{"role": "system", "content": COT_SYSTEM},
            {"role": "user", "content": COT_USER.format(note=note, candidates_block=block)}]


# F14 (audit A6): the free-text baseline gives a ranked differential, so top-k comparisons are like for like.
DDX_SYSTEM = ("You are an experienced physician. Reason step by step about the case, then give your differential "
              "diagnosis, most likely first.")
DDX_USER = """Clinical note:
{note}

Think step by step. Then end with your differential diagnosis, most likely first, in exactly this form:
Differential:
1. <diagnosis>
2. <diagnosis>
3. <diagnosis>
4. <diagnosis>
5. <diagnosis>"""

_DDX_ITEM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+(.+?)\s*$")


def ddx_messages(note: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": DDX_SYSTEM}, {"role": "user", "content": DDX_USER.format(note=note)}]


def parse_ddx(text: str, k: int = 5) -> List[str]:
    """Ranked diagnoses after the last 'Differential:' header (numbered or bulleted lines); [] if absent."""
    parts = re.split(r"(?im)^\s*\**\s*differential(?: diagnosis)?\s*\**\s*:\s*\**\s*$", text or "")
    if len(parts) < 2:
        return []
    out: List[str] = []
    for line in parts[-1].splitlines():
        m = _DDX_ITEM.match(line)
        if not m:
            if out and line.strip():
                break  # prose after the list
            continue
        dx = re.sub(r"\s*[(\[—–-]\s*(most likely|likely|less likely|unlikely).*$", "", m.group(1), flags=re.I)
        dx = dx.strip().strip("*").strip().rstrip(".").strip()
        # a trailing parenthetical that qualifies rather than names ("(due to ...)", "(though less likely ...)")
        dx = re.sub(r"\s*\((?:(?:due|secondary|related|leading|owing) to|caused by|from|to|with|though|although|"
                    r"e\.g\.|i\.e\.|likely|less|most|unlikely|possibl[ey]|given|if|especially|given)\b[^()]*\)\s*$",
                    "", dx, flags=re.I)
        dx = re.sub(r"\s*\((?:[^()\s]+\s+){3,}[^()]*\)\s*$", "", dx).strip()  # any parenthetical of 4+ words
        if dx and dx.lower() not in {d.lower() for d in out}:
            out.append(dx)
        if len(out) == k:
            break
    return out


# F8 at inference (exploratory): the graph weighs the hypotheses of an initial free-text assessment. The readout
# still ranks only from the graph's evidence; the seeds only widen which diagnoses are considered.
def seeded_kg_text(candidates: Sequence[str]) -> str:
    return ("(open-ended: name diagnoses freely, category 'open'. Hypotheses from an initial assessment, to weigh "
            "against the evidence; keep each in your differential and add any other the findings call for: "
            + "; ".join(candidates) + ")")


SCT_SYSTEM = ("You are an experienced emergency physician answering a Script Concordance Test item. "
              "Answer with a single integer from -2 to 2.")
SCT_USER = """Case: {vignette}
{earlier_block}
If you were thinking of: {hypothesis}
and then you find: {new_info}
this hypothesis becomes:
-2 much less likely, -1 less likely, 0 neither more nor less likely, 1 more likely, 2 much more likely.
Answer with the integer only."""


SCT_REASON_TAIL = ("Reason briefly (at most five sentences), then give your final answer on the last line "
                   "as \"Answer: <integer>\".")


def sct_likert_messages(vignette: str, hypothesis: str, new_info: str,
                        earlier: Optional[Sequence[str]] = None, reason: bool = False) -> List[Dict[str, str]]:
    """Direct SCT question (free-text comparator for graph-mediated updating). ``earlier``: findings already
    revealed at previous timesteps, so the model sees the same accumulated evidence as the graph system.
    ``reason``: brief reasoning before a final "Answer: k" line (the stronger free-text comparator)."""
    block = ("Findings already known:\n" + "\n".join(f"- {e}" for e in earlier) + "\n") if earlier else ""
    user = SCT_USER.format(vignette=vignette, earlier_block=block, hypothesis=hypothesis, new_info=new_info)
    system = SCT_SYSTEM
    if reason:
        user = user.replace("Answer with the integer only.", SCT_REASON_TAIL)
        system = SCT_SYSTEM.replace("Answer with a single integer from -2 to 2.",
                                    "End with a single integer from -2 to 2.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def teacher_messages(case: str, reasoning: str, final_dx: str, kg_text: Optional[str]) -> List[Dict[str, str]]:
    kg_block = (f"Diagnostic knowledge graph (use these node names when applicable):\n{kg_text}\n\n" if kg_text
                else TEACHER_OPEN_KG)
    return [{"role": "system", "content": TEACHER_SYSTEM + f"\n\nJSON schema:\n{schema_block()}"},
            {"role": "user", "content": TEACHER_USER.format(kg_block=kg_block, case=case, reasoning=reasoning,
                                                            final_dx=final_dx)}]
