"""Step 5.7: time and cost per question, read back from the Langfuse traces.

Run from the project root:
    uv run --env-file .env python scripts/trace_dashboard.py

Every benchmark question is one trace ("pipeline q24"), tagged with its system and the
git commit it ran on (agents/researchpilot/tracing.py). This reads the top of each trace:
how long it took, and the cost benchmark/run.py recorded there (Langfuse itself shows $0
for gpt-oss until its price is added on the website). It prints one row per system and
commit, so runs of different code are never mixed:

    p50: the typical question, half take less.
    p95: the slow ones, only 1 in 20 takes longer.

A question retried after a crash has a trace for each attempt; each counts as one run.

Cost: $0 (it only reads from Langfuse).
"""

import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

SYSTEMS = ("pipeline", "baseline")


def percentile(values: list[float], p: float) -> float:
    """The p-th percentile (0-100), interpolating between the two nearest values."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    rank = (len(ordered) - 1) * p / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def run_of(root: Any) -> dict[str, Any] | None:
    """One question's numbers from the top of its trace, or None if it isn't a benchmark question.

    `root` is a Langfuse root observation: name, start_time, end_time, metadata, output.
    """
    system = (root.metadata or {}).get("system")
    if system not in SYSTEMS or not root.end_time:
        return None
    output = root.output
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            output = None
    cost = output.get("cost_usd") if isinstance(output, dict) else None
    return {
        "system": system,
        "commit": (root.metadata or {}).get("git_commit", "?"),
        "question": (root.metadata or {}).get("question", "?"),
        "seconds": (root.end_time - root.start_time).total_seconds(),
        "cost_usd": cost,
        "started": root.start_time,
    }


def summarize(runs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per system and commit: runs, questions, p50/p95 seconds and cost, total cost."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[(run["system"], run["commit"])].append(run)
    rows = []
    for (system, commit), group in groups.items():
        seconds = [r["seconds"] for r in group]
        costs = [r["cost_usd"] for r in group if r["cost_usd"] is not None]
        rows.append({
            "system": system,
            "commit": commit,
            "runs": len(group),
            "questions": len({r["question"] for r in group}),
            "last_run": max(r["started"] for r in group),
            "p50_s": percentile(seconds, 50),
            "p95_s": percentile(seconds, 95),
            "p50_usd": percentile(costs, 50) if costs else None,
            "p95_usd": percentile(costs, 95) if costs else None,
            "total_usd": sum(costs) if costs else None,
        })
    return sorted(rows, key=lambda r: (r["system"], r["last_run"]))


def table(rows: list[dict[str, Any]]) -> str:
    """The rows as a plain-text table."""
    money = lambda x: "    -" if x is None else f"{x:.3f}"
    lines = ["system    commit            runs  qs   p50 s  p95 s  p50 $  p95 $  total $  last run (UTC)"]
    for r in rows:
        lines.append(
            f"{r['system']:9} {r['commit']:17} {r['runs']:4} {r['questions']:3}  {r['p50_s']:6.0f} {r['p95_s']:6.0f}  "
            f"{money(r['p50_usd'])}  {money(r['p95_usd'])}  {money(r['total_usd']):>7}  {r['last_run']:%Y-%m-%d %H:%M}"
        )
    return "\n".join(lines)


def root_observations() -> Iterable[Any]:
    """Every root observation in the Langfuse project, newest first, 50 a page."""
    from langfuse import get_client

    api = get_client().api
    cursor = None
    while True:
        for attempt in range(5):
            try:
                page = api.observations.get_many(
                    is_root_observation=True, limit=50, cursor=cursor, fields="core,basic,io,time,metadata"
                )
                break
            except Exception as error:  # noqa: BLE001 - Langfuse's API times out now and then
                print(f"Langfuse: {type(error).__name__}; try {attempt + 2} of 5", file=sys.stderr)
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError("the Langfuse API kept failing")
        yield from page.data
        cursor = page.meta.cursor
        if not page.data or not cursor:
            return


def main() -> None:
    runs = [run for root in root_observations() if (run := run_of(root))]
    if not runs:
        print("No benchmark traces found. Run the benchmark with the LANGFUSE_* settings in .env.")
        return
    print(table(summarize(runs)))


if __name__ == "__main__":
    main()
