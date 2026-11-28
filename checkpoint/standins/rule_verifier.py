"""Stand-in Verifier: compares the figures in a claim with the figures stored in
the evidence. It is only good enough for the example data. Its answer
goes through the same checks (check_answer) as a real model's answer would."""
import re
from typing import Optional, Sequence

from checkpoint.contracts import (CONTRADICTED, NOT_ENOUGH, SUPPORTED, Assessment,
                                  Claim, Evidence, RetrievalResult, SourceInfo)
from checkpoint.verifier import check_answer, not_enough

RELATIONS = (("doubled", 2.0), ("tripled", 3.0), ("halved", 0.5),
             ("by a third", 2 / 3), ("by half", 0.5))
UP = ("over", "more than", "above", "at least", "exceeds")
DOWN = ("below", "under", "less than", "fewer than")


def read_claim(text: str) -> dict:
    lowered = text.lower()
    ratio = next((r for word, r in RELATIONS if word in lowered), None)
    years = [int(y) for y in re.findall(r"\b(19\d\d|20\d\d)\b", text)]
    since_years = [int(y) for y in re.findall(r"\b(?:since|from)\s+(19\d\d|20\d\d)\b", lowered)]
    level_years = [y for y in years if y not in since_years]
    numbers = []
    for token in re.findall(r"\d[\d,]*\.?\d*", text):
        value = float(token.replace(",", ""))
        if re.fullmatch(r"(19|20)\d\d", token):
            continue                 # a year, not a quantity
        numbers.append(value)
    qualifier = "="
    if any(w in lowered for w in UP):
        qualifier = ">"
    elif any(w in lowered for w in DOWN):
        qualifier = "<"
    return {"ratio": ratio, "since": since_years[0] if since_years else None,
            "year": level_years[0] if level_years else None,
            "number": numbers[0] if numbers else None, "qualifier": qualifier}


def judge_fact(fact: dict, parsed: dict) -> Optional[bool]:
    """True = the fact supports the claim, False = contradicts, None = says nothing."""
    if parsed["ratio"] is not None:
        if fact["kind"] != "change":
            return None
        if parsed["since"] and parsed["since"] != fact["from_year"]:
            return None
        return abs(parsed["ratio"] - fact["ratio"]) <= 0.05 * parsed["ratio"]
    if parsed["number"] is None or fact["kind"] != "level":
        return None
    if parsed["year"] and parsed["year"] != fact["year"]:
        return None
    value, claimed = fact["value"], parsed["number"]
    if parsed["qualifier"] == ">":
        return value > claimed
    if parsed["qualifier"] == "<":
        return value < claimed
    return abs(value - claimed) <= 0.02 * max(abs(claimed), 1)


class RuleVerifier:
    def __init__(self, cutoff: float = 0.6, max_reason: int = 300) -> None:
        self._cutoff = cutoff
        self._max_reason = max_reason

    def assess(self, claim: Claim, retrieval: RetrievalResult,
               sources: Sequence[SourceInfo]) -> Assessment:
        if not retrieval.evidence:
            return not_enough(claim.claim_id, "No evidence was found in the chosen sources.",
                              retrieval.answered)
        parsed = read_claim(claim.text)
        supports, contradicts = [], []
        lowered = claim.text.lower()
        for item in retrieval.evidence:
            for fact in item.facts:
                if not any(k in lowered for k in fact.get("keywords", ())):
                    continue
                verdict = judge_fact(fact, parsed)
                if verdict is True and item not in supports:
                    supports.append(item)
                elif verdict is False and item not in contradicts:
                    contradicts.append(item)
        if supports and not contradicts:
            raw = self._raw(SUPPORTED, supports, 0.9)
        elif contradicts and not supports:
            raw = self._raw(CONTRADICTED, contradicts, 0.9)
        elif supports and contradicts:
            raw = self._raw(NOT_ENOUGH, supports + contradicts, 0.5,
                            "The evidence disagrees, so the claim is not settled.")
        else:
            raw = {"verdict": NOT_ENOUGH, "reason": "The evidence found does not address this claim.",
                   "cited_evidence_ids": [], "confidence": 0.3}
        return check_answer(raw, claim, retrieval, sources, self._cutoff, self._max_reason)

    @staticmethod
    def _raw(verdict: str, items: Sequence[Evidence], confidence: float, reason: str = "") -> dict:
        if not reason:
            lead = items[0]
            snippet = lead.text if len(lead.text) <= 200 else lead.text[:197] + "..."
            reason = (f"{lead.title}: {snippet}" if verdict == CONTRADICTED
                      else f"Matches {lead.title}: {snippet}")
        return {"verdict": verdict, "reason": reason, "cited_evidence_ids": [e.evidence_id for e in items],
                "confidence": confidence}
