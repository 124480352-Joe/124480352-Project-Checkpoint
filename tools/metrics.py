"""Small scoring helpers shared by the evaluation tools (no outside libraries)."""
import re
from collections import Counter

LABELS = ("Supported", "Contradicted", "Not enough evidence")


def normalise(text: str) -> list[str]:
    """Lower case, no punctuation, numbers written without commas: "180,000" -> "180000"."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word error rate: (substitutions + deletions + insertions) / words in the reference."""
    ref, hyp = normalise(reference), normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i]
        for j, h in enumerate(hyp, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(ref)


def number_recall(reference: str, hypothesis: str) -> tuple[int, int]:
    """How many of the figures in the reference also appear in the transcript (figures matter most here)."""
    wanted = [w for w in normalise(reference) if re.fullmatch(r"\d+(\.\d+)?", w)]
    heard = Counter(normalise(hypothesis))
    found = 0
    for w in wanted:
        if heard[w] > 0:
            heard[w] -= 1
            found += 1
    return found, len(wanted)


def confusion(pairs) -> dict:
    """pairs = (expected, got). Returns {expected: {got: count}} for every label."""
    table = {e: {g: 0 for g in LABELS} for e in LABELS}
    for expected, got in pairs:
        table[expected][got] += 1
    return table


def verdict_summary(pairs) -> dict:
    pairs = list(pairs)
    total = len(pairs)
    right = sum(1 for e, g in pairs if e == g)
    opposite = sum(1 for e, g in pairs if {e, g} == {"Supported", "Contradicted"})
    confident_wrong = sum(1 for e, g in pairs if e != g and g != "Not enough evidence")
    abstained = sum(1 for _, g in pairs if g == "Not enough evidence")
    missed = sum(1 for e, g in pairs if e != "Not enough evidence" and g == "Not enough evidence")
    return {"total": total, "correct": right, "accuracy": right / total if total else 0.0,
            "opposite_verdicts": opposite, "wrong_but_confident": confident_wrong,
            "abstained": abstained, "abstain_rate": abstained / total if total else 0.0,
            "missed_checkable": missed}


def detection_summary(pairs) -> dict:
    """pairs = (is_claim expected, is_claim got)."""
    pairs = list(pairs)
    tp = sum(1 for e, g in pairs if e and g)
    fp = sum(1 for e, g in pairs if not e and g)
    fn = sum(1 for e, g in pairs if e and not g)
    tn = sum(1 for e, g in pairs if not e and not g)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"true_claims_found": tp, "false_alarms": fp, "claims_missed": fn, "correct_ignores": tn,
            "precision": precision, "recall": recall, "total": len(pairs)}
