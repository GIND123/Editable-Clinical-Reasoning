"""Hard (symbolic) checks applied after drafting and after every edit.

1. Span grounding   every note-sourced Observation cites a verbatim (or
                    near-verbatim, fuzzy >= threshold) span of the note.
2. KG validity      every Diagnosis in a KG category is a node of that
                    category; ``refines`` must point to a KG ancestor.
3. Premise validity a Rationale holds only if all premises exist and each
                    observation premise has the polarity the rationale
                    expects. Invalid rationales are pruned to a fixed point
                    (this is the *cascade* that makes edits propagate).
4. Support          every Diagnosis should have >= 1 supporting rationale.
5. Must-not-miss    the clinician list for each active category is present
                    (missing entries are inserted as ``not_addressed``).

``check_graph`` never mutates its input; it returns ``(G_checked, report)``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from clinblueprint.schema.graph import (
    EvidenceSource,
    MNMStatus,
    MustNotMiss,
    Observation,
    Polarity,
    ReasoningGraph,
    Relation,
    Span,
    normalize_label,
)

try:  # rapidfuzz is a core dependency, but keep checks importable without it
    from rapidfuzz import fuzz as _fuzz
except Exception:  # pragma: no cover
    _fuzz = None


@dataclass
class Violation:
    code: str
    node_id: Optional[str]
    message: str
    severity: str = "error"  # error | warning


@dataclass
class CheckReport:
    violations: List[Violation] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    added_mnm: List[str] = field(default_factory=list)
    unsupported_dx: List[str] = field(default_factory=list)
    merged: Dict[str, str] = field(default_factory=dict)  # duplicate diagnosis id -> id it was merged into
    grounding_rate: float = 1.0
    n_note_observations: int = 0

    def add(self, code: str, node_id: Optional[str], message: str, severity: str = "error") -> None:
        self.violations.append(Violation(code, node_id, message, severity))

    @property
    def ok(self) -> bool:
        return not any(v.severity == "error" for v in self.violations)

    def codes(self) -> Counter:
        return Counter(v.code for v in self.violations)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d


# ----------------------------------------------------------------- grounding
def _span(note: str, start: int, end: int, section: Optional[str], score: float) -> Span:
    return Span(start=start, end=end, text=note[start:end], section=section, score=score)


def ground_observation(
    obs: Observation,
    note: str,
    section_range: Optional[Tuple[int, int]] = None,
    fuzzy_threshold: float = 90.0,
) -> Optional[Span]:
    """Locate ``obs.text`` in ``note``. Returns a Span or None.

    Order: existing valid span -> exact -> case/whitespace-insensitive ->
    fuzzy partial alignment (rapidfuzz) with score >= ``fuzzy_threshold``.
    """
    text = (obs.text or "").strip()
    if not text:
        return None
    if obs.span is not None:
        s = obs.span
        if 0 <= s.start <= s.end <= len(note) and note[s.start:s.end] == s.text and s.text:
            return s
    lo, hi = section_range if section_range else (0, len(note))
    hay = note[lo:hi]

    i = hay.find(text)
    if i >= 0:
        return _span(note, lo + i, lo + i + len(text), obs.section, 100.0)

    toks = text.split()
    if toks:
        pattern = r"\s+".join(re.escape(t) for t in toks)
        m = re.search(pattern, hay, re.IGNORECASE)
        if m:
            return _span(note, lo + m.start(), lo + m.end(), obs.section, 99.0)

    if _fuzz is not None and fuzzy_threshold < 100 and len(text) >= 4 and hay:
        a, b = text.lower(), hay.lower()
        if len(a) != len(text) or len(b) != len(hay):  # unicode case-mapping changed lengths
            a, b = text, hay
        al = _fuzz.partial_ratio_alignment(a, b, score_cutoff=fuzzy_threshold)
        if al is not None and al.score >= fuzzy_threshold and al.dest_end > al.dest_start:
            return _span(note, lo + al.dest_start, lo + al.dest_end, obs.section, float(al.score))
    return None


# --------------------------------------------------------------------- check
def check_graph(
    G: ReasoningGraph,
    note: str,
    kg=None,  # Optional[DiagnosticKG]
    mnm: Optional[Dict[str, List[str]]] = None,
    *,
    repair: bool = True,
    fuzzy_threshold: float = 90.0,
    section_offsets: Optional[Dict[str, Tuple[int, int]]] = None,
    add_missing_mnm: bool = True,
    unsupported_severity: str = "warning",
    merge_duplicates: bool = True,
) -> Tuple[ReasoningGraph, CheckReport]:
    G = G.copy_deep()
    rep = CheckReport()

    # 1. grounding ---------------------------------------------------------
    n_note = n_ok = 0
    for o in list(G.observations.values()):
        if o.source != EvidenceSource.NOTE:
            continue
        n_note += 1
        rng = section_offsets.get(o.section) if (section_offsets and o.section) else None
        span = ground_observation(o, note, rng, fuzzy_threshold)
        if span is None and rng is not None:
            span = ground_observation(o, note, None, fuzzy_threshold)
        if span is None:
            rep.add("UNGROUNDED_SPAN", o.id, f"not found in note: {o.text[:80]!r}")
            if repair:
                G.remove(o.id)
                rep.removed.append(o.id)
        else:
            o.span = span
            n_ok += 1
    rep.n_note_observations = n_note
    rep.grounding_rate = (n_ok / n_note) if n_note else 1.0

    # 2. KG validity --------------------------------------------------------
    if kg is not None:
        for d in list(G.diagnoses.values()):
            if d.category not in kg.categories:
                continue  # open-ended / non-KG category: allowed
            canon = kg.canonical(d.category, d.leaf)
            if canon is None:
                rep.add("INVALID_KG_NODE", d.id, f"{d.leaf!r} is not a node of {d.category!r}")
                if repair:
                    G.remove(d.id)
                    rep.removed.append(d.id)
            else:
                d.leaf = canon
        for d in G.diagnoses.values():
            if not d.refines or d.refines not in G.diagnoses or d.category not in kg.categories:
                continue
            par = G.diagnoses[d.refines]
            if par.category == d.category and not kg.is_valid_refinement(d.category, d.leaf, par.leaf):
                rep.add("INVALID_REFINEMENT", d.id, f"{d.leaf!r} does not refine {par.leaf!r}", "warning")
                if repair:
                    kp = kg.parent(d.category, d.leaf)
                    match = G.find_dx(kp, d.category) if kp else None
                    d.refines = match.id if match is not None and match.id != d.id else None

    # 2b. duplicate diagnoses (F1, audit A6: 10-16% of drafted graphs) ------------
    if repair and merge_duplicates:
        merge_duplicate_diagnoses(G, rep)

    # 3. referential integrity + premise validity (fixed point) ---------------
    changed = True
    while changed:
        changed = False
        for d in G.diagnoses.values():
            if d.refines and d.refines not in G.diagnoses:
                rep.add("DANGLING_REFINES", d.id, f"refines missing node {d.refines}", "warning")
                d.refines = None
        for r in list(G.rationales.values()):
            problem: Optional[Tuple[str, str]] = None
            if r.target not in G.diagnoses:
                problem = ("DANGLING_TARGET", f"target {r.target} missing")
            elif not r.premises:
                problem = ("NO_PREMISES", "rationale has no premises")
            else:
                for p in r.premises:
                    if p == r.id:
                        problem = ("SELF_PREMISE", "rationale cites itself")
                    elif p in G.observations:
                        # only a direct contradiction (present vs absent) invalidates a rationale; an
                        # UNCERTAIN side is a partial match that the readout discounts
                        if {G.observations[p].polarity, r.expected_polarity(p)} == {Polarity.PRESENT,
                                                                                    Polarity.ABSENT}:
                            problem = (
                                "PREMISE_POLARITY_MISMATCH",
                                f"premise {p} is {G.observations[p].polarity.value}, "
                                f"rationale needs {r.expected_polarity(p).value}",
                            )
                    elif p not in G.rationales:
                        problem = ("DANGLING_PREMISE", f"premise {p} missing")
                    if problem:
                        break
            if problem:
                # polarity mismatches / pruned premises are the normal cascade after an
                # edit; report them as warnings so a post-edit graph can still be "ok"
                sev = "warning" if problem[0] in ("PREMISE_POLARITY_MISMATCH", "DANGLING_PREMISE") else "error"
                rep.add(problem[0], r.id, problem[1], sev)
                if repair:
                    G.remove(r.id)
                    rep.removed.append(r.id)
                    changed = True

    for m in G.must_not_miss.values():
        if repair:
            m.evidence = [e for e in m.evidence if e in G]

    # 4. support -------------------------------------------------------------
    for d in G.diagnoses.values():
        if not G.rationales_for(d.id, Relation.SUPPORTS):
            rep.unsupported_dx.append(d.id)
            rep.add("UNSUPPORTED_DIAGNOSIS", d.id, f"{d.leaf!r} has no supporting rationale",
                    unsupported_severity)

    # 5. must-not-miss coverage ------------------------------------------------
    if mnm:
        cats = sorted({d.category for d in G.diagnoses.values()})
        present = {normalize_label(m.dx) for m in G.must_not_miss.values()}
        for c in cats:
            for need in mnm.get(c, []):
                if normalize_label(need) in present:
                    continue
                rep.add("MISSING_MUST_NOT_MISS", None, f"{c}: {need}", "warning")
                if repair and add_missing_mnm:
                    nid = G.new_id("M")
                    G.add(MustNotMiss(id=nid, dx=need, status=MNMStatus.NOT_ADDRESSED))
                    rep.added_mnm.append(nid)
                present.add(normalize_label(need))
    return G, rep


def merge_duplicate_diagnoses(G: ReasoningGraph, rep: Optional[CheckReport] = None) -> Dict[str, str]:
    """Merge diagnoses with the same category and normalised label into the first one (F1).

    Two nodes for one disease split its evidence and can tie with themselves at the top of the
    differential. Links, refinements and must-not-miss evidence are re-pointed to the kept node, then
    links that became identical (same target, relation and premises) collapse to the strongest one.
    Returns {merged id: kept id}.
    """
    keep: Dict[Tuple[str, str], str] = {}
    merged: Dict[str, str] = {}
    for d in list(G.diagnoses.values()):
        k = (d.category, normalize_label(d.leaf))
        if k not in keep:
            keep[k] = d.id
        else:
            merged[d.id] = keep[k]
    if not merged:
        return merged
    for dup, kid in merged.items():
        kd, dd = G.diagnoses[kid], G.diagnoses[dup]
        if kd.refines is None and dd.refines not in (None, kid):
            kd.refines = dd.refines
        for r in G.rationales.values():
            if r.target == dup:
                r.target = kid
        for d in G.diagnoses.values():
            if d.refines == dup:
                d.refines = kid if d.id != kid else None
        for m in G.must_not_miss.values():
            m.evidence = list(dict.fromkeys(kid if e == dup else e for e in m.evidence))
        G.remove(dup)
        if rep is not None:
            rep.add("DUPLICATE_DIAGNOSIS", dup, f"merged into {kid}", "warning")
            rep.merged[dup] = kid
    best: Dict[Tuple, str] = {}
    for r in list(G.rationales.values()):
        sig = (r.target, r.relation, tuple(sorted(r.premises)))
        other = best.get(sig)
        if other is None:
            best[sig] = r.id
            continue
        drop, keep_id = (r.id, other) if r.strength <= G.rationales[other].strength else (other, r.id)
        best[sig] = keep_id
        for rr in G.rationales.values():  # a rationale may cite the dropped one as a premise
            rr.premises = [keep_id if p == drop else p for p in rr.premises]
        G.remove(drop)
        if rep is not None:
            rep.add("DUPLICATE_LINK", drop, f"collapsed into {keep_id}", "warning")
    return merged


def calibrate_mnm_exclusions(G: ReasoningGraph, min_strength: float = 0.9, same=None, readout=None) -> int:
    """Hindsight-bias control for must-not-miss items (clinical-alignment audit A4). Mutates ``G``.

    Before the diagnosis is established a clinician keeps a dangerous alternative *open* unless a finding
    rules it out decisively. Silver graphs were written by a teacher that knew the final diagnosis, so
    dangerous alternatives looked "excluded" in hindsight (60-73% of their must-not-miss items), and the
    student learnt to exclude about 80% of the dangerous diagnoses it listed, sometimes the true one.

    An item stays "excluded" only if a refuting rationale, on a matching diagnosis or cited in the item's
    evidence, has strength >= ``min_strength`` (the prompt's "confirmatory" grade) and outweighs every
    supporting rationale of the matching diagnosis. Otherwise it becomes "open". The threshold is an
    engineering proposal for the clinician co-author to confirm.

    ``readout`` (a ``HardReadout``): the item must also be consistent with the readout's own arithmetic. If
    a matching diagnosis has net evidence >= 0 (summed support at least summed refutation,
    ``readout.node_evidence``), the graph does not argue against it, so it is not "excluded"; the drafter
    sometimes ranked a diagnosis first and marked it excluded (audit A4, attempt 3). Neither rule changes
    the ranking, which ignores must-not-miss status. Returns the number of items changed.
    """
    if same is None:
        from clinblueprint.eval.accuracy import string_judge

        same = string_judge(0.6)
    E = readout.node_evidence(G) if readout is not None else {}
    changed = 0
    for m in G.must_not_miss.values():
        if m.status != MNMStatus.EXCLUDED:
            continue
        dx_ids = {d.id for d in G.diagnoses.values() if same(d.leaf, m.dx)}
        rats = [r for r in G.rationales.values() if r.target in dx_ids]
        refute = [r.strength for r in rats if r.relation == Relation.REFUTES]
        refute += [G.rationales[e].strength for e in m.evidence
                   if e in G.rationales and G.rationales[e].relation == Relation.REFUTES]
        support = [r.strength for r in rats if r.relation == Relation.SUPPORTS]
        decisive = bool(refute) and max(refute) >= min_strength and max(refute) > max(support, default=0.0)
        if not decisive or any(E.get(d, -1.0) >= 0 for d in dx_ids):
            m.status = MNMStatus.OPEN
            changed += 1
    return changed
