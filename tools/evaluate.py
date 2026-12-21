"""Measure how well the claim detector and the verifier do on a labelled set.

Run it from the project folder:

    python -m tools.evaluate                 # uses whatever the settings say (stand-ins by default)
    CHECKPOINT_LLM=local LLM_MODEL=llama3.2:3b python -m tools.evaluate

It writes a results table to results/ (a .md file you can paste into the test
report and a .json file with every answer). Run it with the stand-ins and with
the real model and keep both: the difference is itself a finding.

The stand-ins were written for the example debate, so a high score for them
says nothing about how a real model will do. Only the real model's numbers
measure the AI component."""
import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from checkpoint.app import build_services
from checkpoint.contracts import Brief, Claim, Segment
from checkpoint.settings import ROOT, load_settings
from tools.metrics import LABELS, confusion, detection_summary, verdict_summary

DEFAULT_SET = ROOT / "data" / "example" / "eval_set.json"


def run(eval_set: dict, settings):
    services = build_services(replace(settings, replay_speed=0, outages=()))
    brief_data = json.loads((settings.data_dir / "brief.json").read_text(encoding="utf-8"))
    brief = Brief(brief_data["title"], tuple(brief_data["topics"]), tuple(brief_data["key_terms"]))
    all_sources = brief_data["source_ids"]

    sentences = []
    for item in eval_set["sentences"]:
        segment = Segment(item["id"], "eval", item["text"], 0.0, 3.0, "Speaker")
        started = time.time()
        try:
            claims = services.detector.detect(segment, brief)
            error = ""
        except Exception as err:                    # a failure is a result, not a reason to stop
            claims, error = [], f"{type(err).__name__}: {err}"
        sentences.append({**item, "found_claim": bool(claims), "error": error,
                          "seconds": round(time.time() - started, 2)})

    verdicts = []
    for item in eval_set["verdicts"]:
        source_ids = item.get("sources") or all_sources
        claim = Claim(item["id"], "eval", item["id"], item["text"], item["text"], True, "Speaker", 0.0)
        started = time.time()
        try:
            sources = services.registry.resolve(source_ids)
            retrieval = services.retriever.retrieve(claim, sources)
            assessment = services.verifier.assess(claim, retrieval, [s.info for s in sources])
            got, reason, error = assessment.verdict, assessment.reason, ""
            cited = list(assessment.cited_evidence_ids)
        except Exception as err:
            got, reason, cited, error = "Not enough evidence", "", [], f"{type(err).__name__}: {err}"
        verdicts.append({**item, "got": got, "reason": reason, "cited": cited, "error": error,
                         "seconds": round(time.time() - started, 2)})
    calls = services.budget.used if services.budget else 0
    return sentences, verdicts, calls


def percent(x: float) -> str:
    return f"{x * 100:.0f}%"


def report(settings, sentences, verdicts, calls) -> str:
    v = verdict_summary((r["expected"], r["got"]) for r in verdicts)
    d = detection_summary((r["is_claim"], r["found_claim"]) for r in sentences)
    table = confusion((r["expected"], r["got"]) for r in verdicts)
    errors = [r for r in sentences + verdicts if r["error"]]
    seconds = [r["seconds"] for r in verdicts]
    lines = [
        f"# Evaluation results ({datetime.now():%Y-%m-%d %H:%M})", "",
        f"- Language model: **{settings.llm_mode}**" + (f" ({settings.llm_model})" if settings.llm_mode != "standin" else " (rule-based stand-ins)"),
        f"- Language model calls used: {calls}",
        f"- Labelled sentences: {d['total']}; labelled claims: {v['total']}", "",
        "## Claim detection", "",
        f"- Real claims found: {d['true_claims_found']} of {d['true_claims_found'] + d['claims_missed']} (recall {percent(d['recall'])})",
        f"- Sentences wrongly picked as claims: {d['false_alarms']} (precision {percent(d['precision'])})", "",
        "## Verdicts", "",
        f"- Correct: {v['correct']} of {v['total']} ({percent(v['accuracy'])})",
        f"- Wrong and confident (a wrong Supported/Contradicted): {v['wrong_but_confident']}",
        f"- Supported and Contradicted swapped (worst kind of mistake): {v['opposite_verdicts']}",
        f"- Said \"Not enough evidence\": {v['abstained']} ({percent(v['abstain_rate'])}); of those, {v['missed_checkable']} had a checkable answer",
        f"- Average time per claim: {sum(seconds) / len(seconds):.1f} s" if seconds else "", "",
        "Rows are the correct answer, columns are what the system said:", "",
        "| Correct answer | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for expected in LABELS:
        lines.append(f"| {expected} | " + " | ".join(str(table[expected][g]) for g in LABELS) + " |")
    lines += ["", "## Every claim", "", "| ID | Claim | Correct | Got | OK | What it tests |", "|---|---|---|---|---|---|"]
    for r in verdicts:
        lines.append(f"| {r['id']} | {r['text'][:70]} | {r['expected']} | {r['got']} | {'yes' if r['expected'] == r['got'] else '**no**'} | {r['tests']} |")
    lines += ["", "## Every sentence", "", "| ID | Sentence | Is a claim | Picked as a claim | OK |", "|---|---|---|---|---|"]
    for r in sentences:
        lines.append(f"| {r['id']} | {r['text'][:70]} | {r['is_claim']} | {r['found_claim']} | {'yes' if r['is_claim'] == r['found_claim'] else '**no**'} |")
    if errors:
        lines += ["", "## Errors during the run (counted as no answer)", ""] + [f"- {r['id']}: {r['error']}" for r in errors]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", type=Path, default=DEFAULT_SET, help="labelled set (JSON)")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="folder for the results files")
    args = parser.parse_args(argv)
    settings = load_settings()
    eval_set = json.loads(args.set.read_text(encoding="utf-8"))
    print(f"Running {len(eval_set['sentences'])} sentences and {len(eval_set['verdicts'])} claims "
          f"(language model: {settings.llm_mode}). A local model can take a few minutes...")
    sentences, verdicts, calls = run(eval_set, settings)
    text = report(settings, sentences, verdicts, calls)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = f"{settings.llm_mode}_{datetime.now():%Y%m%d_%H%M%S}"
    (args.out / f"evaluation_{stamp}.md").write_text(text, encoding="utf-8")
    (args.out / f"evaluation_{stamp}.json").write_text(
        json.dumps({"settings": {"llm_mode": settings.llm_mode, "llm_model": settings.llm_model},
                    "sentences": sentences, "verdicts": verdicts}, indent=2), encoding="utf-8")
    print(text)
    print(f"Saved to {args.out / ('evaluation_' + stamp + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
