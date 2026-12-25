"""Score saved answers with every check (steps 4.6 and later).

    uv run --env-file .env python -m benchmark.evaluate              # every saved answer
    uv run --env-file .env python -m benchmark.evaluate q05,q08      # only these questions

For each answer in benchmark/results/<system>/<question>.json:
- model-free (score.py): citation validity and must-cite coverage, through one lookup;
- the judge (judge.py): citation accuracy and faithfulness, from the same lookup's abstracts;
- from the run itself: words, papers cited, seconds and cost.
Each answer's scores go to benchmark/scores/<system>/<question>.json (no abstracts and no
judge reasons, which can quote abstracts). Printed: a table, per-system means with a bootstrap
95% interval, and the pipeline-minus-baseline difference per metric, paired by question.
"""

import asyncio
import json
import os
import random
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from benchmark import judge
from benchmark.run import RESULTS
from benchmark.score import Resolver, cited_ids, load_questions, score

SCORES = Path(__file__).with_name("scores")
METRICS = ("citation_validity", "coverage", "citation_accuracy", "faithfulness")
MEASURES = (*METRICS, "words", "papers_cited", "seconds", "cost_usd")
# Bootstrap: resample the questions with replacement this many times; a fixed seed makes
# the same scores always give the same interval.
DRAWS = 10_000
SEED = 0


def load_results(questions: set[str] | None = None, results: Path = RESULTS) -> list[dict[str, Any]]:
    """Every saved run (system, question, answer, seconds, cost), only for `questions` if given."""
    runs = [json.loads(p.read_text()) for p in sorted(results.glob("*/*.json"))]
    return [r for r in runs if questions is None or r["question"] in questions]


async def evaluate(runs: list[dict[str, Any]], resolver: Resolver, ask: judge.Ask = judge.ask_judge) -> list[dict[str, Any]]:
    """Score every run with one lookup for all ids, then one judge call per answer."""
    must = {q["id"]: [m["id"] for m in q["must_cite"]] for q in load_questions()}
    ids = list(dict.fromkeys([i for r in runs for i in cited_ids(r["answer"] or {})] +
                             [i for r in runs for i in must[r["question"]]]))
    resolved = await resolver.resolve(ids)
    out = []
    for run in runs:
        answer = run["answer"] or {}
        model_free = score(answer, must[run["question"]], resolved)
        judged = await judge.judge_answer(answer, resolved, ask)
        out.append({
            "system": run["system"], "question": run["question"],
            "words": answer.get("words"), "papers_cited": answer.get("papers_cited"),
            "seconds": run.get("seconds"), "cost_usd": run.get("cost_usd"),
            "citation_validity": model_free["citation_validity"], "coverage": model_free["coverage"],
            "missed_must_cite": model_free["missed"], "invalid_ids": model_free["invalid_ids"],
            "citation_accuracy": judged["citation_accuracy"], "faithfulness": judged["faithfulness"],
            "pairs_judged": judged["judged"], "pairs_unjudged": judged["unjudged"], "no_abstract": judged["no_abstract"],
            "unsupported": [{k: v[k] for k in ("n", "id", "claim")} for v in judged["verdicts"] if v["verdict"] != "supported"],
            "judge_problem": judged["problem"], "judge_cost_usd": judged["cost_usd"],
        })
    return out


def save(scores: list[dict[str, Any]], folder: Path = SCORES) -> None:
    """Write each answer's scores to scores/<system>/<question>.json."""
    for s in scores:
        path = folder / s["system"] / f"{s['question']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n")


def summary(scores: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Per-system means of the four metrics, words, seconds and cost (missing values skipped)."""
    out = {}
    for system in sorted({s["system"] for s in scores}):
        rows = [s for s in scores if s["system"] == system]
        out[system] = {k: (round(mean(v), 3) if (v := [r[k] for r in rows if r[k] is not None]) else None)
                       for k in MEASURES}
        out[system]["answers"] = len(rows)
    return out


def interval(values: list[float], draws: int = DRAWS, seed: int = SEED) -> tuple[float, float] | None:
    """Bootstrap 95% interval for the mean of `values`.

    Draw len(values) of them with replacement, take the mean, repeat `draws` times; the
    interval runs from the 2.5th to the 97.5th percentile of those means. None for no values.
    """
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return round(means[int(0.025 * draws)], 3), round(means[int(0.975 * draws) - 1], 3)


def intervals(scores: list[dict[str, Any]]) -> dict[str, dict[str, tuple[float, float] | None]]:
    """Per system, a bootstrap 95% interval for the mean of every measure."""
    return {system: {k: interval([s[k] for s in scores if s["system"] == system and s[k] is not None]) for k in MEASURES}
            for system in sorted({s["system"] for s in scores})}


def compare(scores: list[dict[str, Any]], a: str = "pipeline", b: str = "baseline") -> dict[str, dict[str, Any]]:
    """Mean difference a - b for every measure, paired by question, with a bootstrap 95% interval.

    Only questions where both systems have a value count. When the interval leaves out 0,
    the difference is larger than chance across questions explains.
    """
    by = {(s["system"], s["question"]): s for s in scores}
    out = {}
    for k in MEASURES:
        diffs = [by[(a, q)][k] - by[(b, q)][k] for (system, q) in by
                 if system == a and (b, q) in by and by[(a, q)][k] is not None and by[(b, q)][k] is not None]
        out[k] = {"difference": round(mean(diffs), 3) if diffs else None, "interval": interval(diffs), "questions": len(diffs)}
    return out


def report(scores: list[dict[str, Any]]) -> str:
    """Means with 95% intervals per system, then the paired differences, for reading."""
    means, ranges = summary(scores), intervals(scores)
    systems = sorted(means)
    span = lambda r: "" if r is None else f" [{r[0]:.3f}, {r[1]:.3f}]"
    num = lambda x: "-" if x is None else f"{x:.3f}"
    lines = ["measure            " + "".join(f"{s:>30}" for s in systems)]
    for k in MEASURES:
        lines.append(f"{k:18} " + "".join(f"{num(means[s][k]) + span(ranges[s][k]):>30}" for s in systems))
    if {"pipeline", "baseline"} <= set(systems):
        lines.append("")
        lines.append("pipeline - baseline, paired by question")
        for k, d in compare(scores).items():
            lines.append(f"{k:18} {num(d['difference']):>8}{span(d['interval'])}  ({d['questions']} questions)")
    return "\n".join(lines)


def table(scores: list[dict[str, Any]]) -> str:
    """One line per answer, side by side, for reading."""
    fmt = lambda x: "  - " if x is None else f"{x:4.2f}"
    lines = ["question system   words cited valid cover accur faith  cost"]
    for s in sorted(scores, key=lambda s: (s["question"], s["system"])):
        lines.append(f"{s['question']:8} {s['system']:9} {s['words'] or 0:5} {s['papers_cited'] or 0:5} "
                     f"{fmt(s['citation_validity'])}  {fmt(s['coverage'])}  {fmt(s['citation_accuracy'])}  "
                     f"{fmt(s['faithfulness'])} {s['cost_usd'] or 0:.3f}")
    return "\n".join(lines)


async def main(which: str | None) -> None:
    """Score the saved answers, save the scores, print the table and the means."""
    from servers.cache import PaperCache
    from servers.scholar_client import ScholarClient

    runs = load_results(set(which.split(",")) if which else None)
    with PaperCache() as cache:
        async with ScholarClient(api_key=os.environ.get("S2_API_KEY"), cache=cache) as client:
            scores = await evaluate(runs, client)
    save(scores)
    print(table(scores))
    print()
    print(report(scores))
    print(f"judge cost ${sum(s['judge_cost_usd'] for s in scores):.4f}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))
