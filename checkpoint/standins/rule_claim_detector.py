"""Stand-in Claim Detector: simple rules instead of a language model.

A sentence counts as a claim when it states a figure (a digit or a word like
"doubled" or "third") and is not a question or an opinion."""
import re
from typing import Sequence

from checkpoint.claim_detector import is_on_brief
from checkpoint.contracts import Brief, Claim, Segment

NUMBER_WORDS = ("doubled", "tripled", "halved", "third", "half", "quarter",
                "percent", "million", "billion", "thousand")
OPINION_START = re.compile(r"^(i (honestly |really )?(think|believe|feel|reckon)|in my (view|opinion))\b", re.I)
FILLER_START = re.compile(r"^(well|so|and|but|look|now),?\s+", re.I)


class RuleClaimDetector:
    def detect(self, segment: Segment, brief: Brief) -> Sequence[Claim]:
        sentence = segment.text.strip()
        if not sentence or sentence.endswith("?") or OPINION_START.match(sentence):
            return []
        has_digit = re.search(r"\d", sentence) is not None
        has_number_word = any(w in sentence.lower() for w in NUMBER_WORDS)
        if not (has_digit or has_number_word):
            return []
        text = FILLER_START.sub("", sentence)
        text = text[0].upper() + text[1:]
        return [Claim(f"{segment.segment_id}-c1", segment.session_id, segment.segment_id,
                      sentence, text, is_on_brief(text, brief), segment.speaker, segment.start_s)]
