"""Diagnosis equivalence for secondary analyses of public-evaluation drafts: exact normalised label, string
judge, or a cached verdict of the teacher judge (``judge_cache.jsonl`` written by ``evaluate-public``)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from clinblueprint.eval.accuracy import string_judge
from clinblueprint.schema.graph import normalize_label


class JudgedMatcher:
    def __init__(self, eval_dir: Optional[Path] = None, threshold: float = 0.6):
        self.sj = string_judge(threshold)
        self.cache: Dict[Tuple[str, str], bool] = {}
        cp = Path(eval_dir) / "judge_cache.jsonl" if eval_dir else None
        if cp is not None and cp.exists():
            with open(cp, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    self.cache[(r["a"], r["b"])] = r["same"]

    def same(self, a: Optional[str], b: Optional[str]) -> bool:
        if not a or not b:
            return False
        na, nb = normalize_label(a), normalize_label(b)
        return na == nb or bool(self.sj(a, b)) or bool(self.cache.get((na, nb)) or self.cache.get((nb, na)))

    def rank(self, preds: Sequence[str], gold: Optional[str]) -> Optional[int]:
        """1-based rank of the first prediction equivalent to the gold diagnosis; None if absent."""
        for i, p in enumerate(preds or []):
            if self.same(p, gold):
                return i + 1
        return None

    def correct(self, preds: Sequence[str], gold: Optional[str], k: int) -> float:
        r = self.rank(list(preds or [])[:k], gold)
        return float(r is not None)

    def unjudged(self, preds: Sequence[str], gold: Optional[str]) -> int:
        """Prediction-gold pairs with neither a match nor a cached judge verdict (need the teacher judge)."""
        return sum(1 for p in preds or [] if p and gold and not self.same(p, gold)
                   and (normalize_label(p), normalize_label(gold)) not in self.cache)
