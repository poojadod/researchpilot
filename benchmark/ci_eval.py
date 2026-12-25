"""Step 6.3: the CI eval. Fails when a change makes the pipeline's reviews worse.

    uv run --env-file .env python -m benchmark.ci_eval
    uv run --env-file .env python -m benchmark.ci_eval --report eval.json

Runs the real pipeline (gpt-oss on Bedrock) on the questions that have recorded search
results (tests/fixtures/recorded/), with Semantic Scholar answered from those recordings
(SCHOLAR_REPLAY=1), so a score changes only when our code or the model's luck does. Then
it scores every review as benchmark/evaluate.py does, looking papers up in the same
recordings, and checks the rules below. Exit code 1 means a rule was broken.

Hard rules: working code never breaks these, whatever the model's luck.
    every question gets a review
    every cited paper exists (citation validity 100%)
    every [n] is one of the numbered papers

Loose floors: the model varies from run to run, so these catch big breaks only.
    words between GROSS_MIN_WORDS and GROSS_MAX_WORDS
    at least GROSS_MIN_PAPERS papers cited
    the judge's citation accuracy, averaged over the questions, at least MIN_ACCURACY
    the judge read at least 3 of every 4 claims in each review (MAX_UNJUDGED_SHARE)

Must-cite coverage is printed but never fails a run: with 3 questions it jumps too much.

The citation checker isn't started (it waits for Claude on Bedrock), so the reviews are
the pipeline's up to the reviser, as in the benchmark.

Cost: about $0.02 a question for the pipeline, plus the judge (DeepSeek V3.2).
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from servers.scholar_replay import RECORDINGS

GROSS_MIN_WORDS, GROSS_MAX_WORDS = 300, 700
GROSS_MIN_PAPERS = 6
# Calibrated on 3 local runs (averages 94%, 92%, 94%; lowest question 83%):
# 85% leaves room for chance but catches a writer that starts overclaiming.
MIN_ACCURACY = 0.85
# A judge reply it can't read leaves up to 10 claims unscored. Above this share of a
# review's claims, its accuracy says too little to pass. The first GitHub run left 8 of
# q17's 18 claims unscored and still passed, which is why this rule exists.
MAX_UNJUDGED_SHARE = 0.25


def recorded_questions(recordings: Path = RECORDINGS) -> list[str]:
    """The question ids that have recorded search results."""
    return sorted(path.stem for path in recordings.glob("*.json"))


def problems(runs: list[dict[str, Any]], scores: list[dict[str, Any]]) -> list[str]:
    """Every rule the runs broke, one line each; an empty list means the eval passed.

    `runs` are run_safely results; `scores` are evaluate()'s scores for the same runs.
    """
    found = []
    by_question = {s["question"]: s for s in scores}
    for run in runs:
        q = run["question"]
        answer = run.get("answer") or {}
        if run.get("error") or not answer.get("review"):
            found.append(f"{q}: no review ({run.get('error') or 'empty answer'})")
            continue
        score = by_question.get(q, {})
        if score.get("invalid_ids"):
            found.append(f"{q}: cites papers that don't exist: {', '.join(score['invalid_ids'])}")
        if answer.get("unknown_citations"):
            found.append(f"{q}: cites [n] that aren't among its papers: {answer['unknown_citations']}")
        words, papers = answer.get("words") or 0, answer.get("papers_cited") or 0
        if not GROSS_MIN_WORDS <= words <= GROSS_MAX_WORDS:
            found.append(f"{q}: {words} words, outside {GROSS_MIN_WORDS}-{GROSS_MAX_WORDS}")
        if papers < GROSS_MIN_PAPERS:
            found.append(f"{q}: {papers} papers cited, fewer than {GROSS_MIN_PAPERS}")
    reviewed = [s for s in scores if (s.get("words") or 0) > 0]
    unjudged = [s["question"] for s in reviewed if s.get("citation_accuracy") is None]
    if unjudged:
        found.append(f"the judge couldn't score {', '.join(unjudged)}")
    for s in reviewed:
        missing, total = unjudged_claims(s)
        if s.get("citation_accuracy") is not None and missing > MAX_UNJUDGED_SHARE * total:
            found.append(f"{s['question']}: the judge couldn't read {missing} of {total} claims, so its accuracy "
                         f"says too little (judge trouble, not necessarily our code: see judge_problem)")
    accuracies = [s["citation_accuracy"] for s in reviewed if s.get("citation_accuracy") is not None]
    if accuracies and mean(accuracies) < MIN_ACCURACY:
        found.append(f"citation accuracy {mean(accuracies):.0%} on average, below {MIN_ACCURACY:.0%}")
    return found


def unjudged_claims(score: dict[str, Any]) -> tuple[int, int]:
    """(claims the judge couldn't read, claims it should have judged) for one score."""
    missing = score.get("pairs_unjudged") or 0
    return missing, missing + (score.get("pairs_judged") or 0)


def table(runs: list[dict[str, Any]], scores: list[dict[str, Any]]) -> str:
    """One line per question, for reading in the CI log."""
    by_question = {s["question"]: s for s in scores}
    pct = lambda x: "  -" if x is None else f"{x:4.0%}"
    lines = ["question  words papers  valid  cover  accur  faith  unjudged   cost  attempts"]
    for run in runs:
        s = by_question.get(run["question"], {})
        missing, total = unjudged_claims(s)
        lines.append(
            f"{run['question']:8} {s.get('words') or 0:6} {s.get('papers_cited') or 0:6}  {pct(s.get('citation_validity'))}  "
            f"{pct(s.get('coverage'))}  {pct(s.get('citation_accuracy'))}  {pct(s.get('faithfulness'))}  "
            f"{f'{missing}/{total}':>8}  {run.get('cost_usd') or 0:.3f}  {run.get('attempts', 1)}"
        )
    return "\n".join(lines)


async def main(questions: list[str], report: Path | None) -> int:
    # Searches come from the recordings, and these runs aren't traced. Both must be set
    # before the pipeline is imported: the Semantic Scholar toolset reads its settings then.
    os.environ["SCHOLAR_REPLAY"] = "1"
    os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
    from agents.researchpilot import agent as pipeline
    from benchmark import judge
    from benchmark import run as bench
    from benchmark.evaluate import evaluate
    from benchmark.score import load_questions
    from servers.scholar_replay import ReplayScholarClient

    chosen = [q for q in load_questions() if q["id"] in questions]
    if not chosen:
        print(f"no questions match {questions}")
        return 1
    runs = []
    try:
        for question in chosen:
            result = await bench.run_safely("pipeline", pipeline.root_agent, question)
            print(f"{question['id']}: {result['seconds']} s, ${result['cost_usd']}", flush=True)
            runs.append(result)
    finally:
        await pipeline.scholar_tools.close()
    scores = await evaluate(runs, ReplayScholarClient(), judge.ask_judge)
    broken = problems(runs, scores)
    cost = sum(r["cost_usd"] or 0 for r in runs) + sum(s["judge_cost_usd"] or 0 for s in scores)

    print()
    print(table(runs, scores))
    print(f"\ncost ${cost:.4f} (pipeline and judge)")
    if report:
        report.write_text(json.dumps({"problems": broken, "runs": [{k: v for k, v in r.items() if k != "answer"} for r in runs],
                                      "scores": scores}, indent=2, ensure_ascii=False) + "\n")
    if broken:
        print("\nFAILED:")
        for line in broken:
            print(f"  - {line}")
        return 1
    print("\nPASSED: every rule held.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", default=",".join(recorded_questions()), help="question ids (default: every recorded one)")
    parser.add_argument("--report", type=Path, help="also save the scores here as JSON")
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.questions.split(","), args.report)))
