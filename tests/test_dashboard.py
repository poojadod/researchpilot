"""Step 5.7: the time and cost dashboard read from Langfuse traces (no Langfuse needed)."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import trace_dashboard as dash

START = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


def root(system: str, question: str, seconds: float, cost: float | None, commit: str = "abc1234", started: datetime = START):
    """A fake root observation, as Langfuse returns the top of one question's trace."""
    output = json.dumps({"words": 500, "cost_usd": cost}) if cost is not None else None
    return SimpleNamespace(
        name=f"{system} {question}",
        start_time=started,
        end_time=started + timedelta(seconds=seconds),
        metadata={"system": system, "question": question, "git_commit": commit},
        output=output,
    )


def test_percentiles_interpolate_between_the_nearest_values() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert dash.percentile(values, 50) == 30.0
    assert dash.percentile(values, 95) == pytest.approx(48.0)
    assert dash.percentile([5.0], 95) == 5.0


def test_a_run_has_the_traces_time_and_recorded_cost() -> None:
    run = dash.run_of(root("pipeline", "q24", 47.5, 0.019))
    assert run["system"] == "pipeline" and run["question"] == "q24" and run["commit"] == "abc1234"
    assert run["seconds"] == 47.5
    assert run["cost_usd"] == 0.019


def test_traces_that_arent_benchmark_questions_are_skipped() -> None:
    adk_web = SimpleNamespace(name="invocation", start_time=START, end_time=START, metadata={}, output=None)
    assert dash.run_of(adk_web) is None
    unfinished = root("pipeline", "q01", 10, 0.01)
    unfinished.end_time = None
    assert dash.run_of(unfinished) is None


def test_a_trace_without_a_recorded_cost_still_counts_for_time() -> None:
    rows = dash.summarize([dash.run_of(root("pipeline", "q01", 30, None))])
    assert rows[0]["p50_s"] == 30
    assert rows[0]["p50_usd"] is None and rows[0]["total_usd"] is None


def test_rows_are_split_by_system_and_commit() -> None:
    runs = [
        dash.run_of(root("pipeline", "q01", 40, 0.02)),
        dash.run_of(root("pipeline", "q02", 60, 0.04)),
        dash.run_of(root("pipeline", "q01", 50, 0.03, commit="def5678")),
        dash.run_of(root("baseline", "q01", 20, 0.003)),
    ]
    rows = {(r["system"], r["commit"]): r for r in dash.summarize(runs)}
    assert set(rows) == {("pipeline", "abc1234"), ("pipeline", "def5678"), ("baseline", "abc1234")}
    first = rows[("pipeline", "abc1234")]
    assert (first["runs"], first["questions"]) == (2, 2)
    assert first["p50_s"] == 50 and first["p50_usd"] == pytest.approx(0.03)
    assert first["total_usd"] == pytest.approx(0.06)


def test_a_retried_question_counts_each_attempt_as_a_run() -> None:
    runs = [dash.run_of(root("pipeline", "q05", 20, 0.01)), dash.run_of(root("pipeline", "q05", 50, 0.02))]
    row = dash.summarize(runs)[0]
    assert (row["runs"], row["questions"]) == (2, 1)


def test_the_table_has_one_line_per_row() -> None:
    rows = dash.summarize([dash.run_of(root("pipeline", "q01", 46, 0.019)), dash.run_of(root("baseline", "q01", 19, 0.003))])
    lines = dash.table(rows).splitlines()
    assert len(lines) == 3
    assert lines[1].startswith("baseline ") and "0.003" in lines[1]
    assert lines[2].startswith("pipeline ") and "0.019" in lines[2]
