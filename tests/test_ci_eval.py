"""Step 6.3: the CI eval's rules, and Semantic Scholar answered from recordings (no network, no model)."""

import json
from pathlib import Path
from typing import Any

import pytest
import respx
import yaml
from mcp import Client

from benchmark import ci_eval
from servers import scholar_replay, scholar_server
from servers.paper import Paper


def run(question: str, words: int = 520, papers: int = 15, unknown: list[int] | None = None, error: str | None = None) -> dict[str, Any]:
    """A run_safely result with a review of this size."""
    answer = None if error else {"review": "A review.", "words": words, "papers_cited": papers, "unknown_citations": unknown or []}
    return {"question": question, "answer": answer, "error": error, "cost_usd": 0.02, "attempts": 1}


def score(question: str, accuracy: float | None = 0.95, invalid: list[str] | None = None, words: int = 520,
          judged: int = 18, unjudged: int = 0) -> dict[str, Any]:
    """evaluate()'s score for one answer."""
    return {"question": question, "words": words, "papers_cited": 15, "citation_validity": 0.9 if invalid else 1.0,
            "invalid_ids": invalid or [], "coverage": 0.5, "citation_accuracy": accuracy, "faithfulness": 0.95,
            "pairs_judged": judged, "pairs_unjudged": unjudged}


def test_good_reviews_pass() -> None:
    runs = [run("q08"), run("q17"), run("q24")]
    assert ci_eval.problems(runs, [score("q08"), score("q17"), score("q24")]) == []


def test_a_made_up_citation_fails() -> None:
    broken = ci_eval.problems([run("q08")], [score("q08", invalid=["arXiv:2501.99999"])])
    assert broken == ["q08: cites papers that don't exist: arXiv:2501.99999"]


def test_an_unknown_number_fails() -> None:
    broken = ci_eval.problems([run("q08", unknown=[42])], [score("q08")])
    assert broken == ["q08: cites [n] that aren't among its papers: [42]"]


def test_a_missing_review_fails() -> None:
    broken = ci_eval.problems([run("q08", error="EmptyReply: planner")], [score("q08", accuracy=None, words=0)])
    assert broken == ["q08: no review (EmptyReply: planner)"]


def test_only_gross_length_or_paper_count_failures_fail() -> None:
    # 385 words is under the pipeline's own 400 floor, but within the eval's loose one.
    assert ci_eval.problems([run("q08", words=385, papers=7)], [score("q08")]) == []
    broken = ci_eval.problems([run("q08", words=900, papers=3)], [score("q08")])
    assert broken == ["q08: 900 words, outside 300-700", "q08: 3 papers cited, fewer than 6"]


def test_low_average_accuracy_fails_but_one_low_question_alone_need_not() -> None:
    fine = [score("q08", 0.75), score("q17", 0.90), score("q24", 0.95)]  # 87% on average
    assert ci_eval.problems([run("q08"), run("q17"), run("q24")], fine) == []
    low = [score("q08", 0.60), score("q17", 0.70), score("q24", 0.80)]
    assert ci_eval.problems([run("q08"), run("q17"), run("q24")], low) == ["citation accuracy 70% on average, below 85%"]


def test_more_than_a_quarter_of_claims_unread_by_the_judge_fails() -> None:
    # The first GitHub run: 8 of q17's 18 claims unread, 100% on the other 10.
    broken = ci_eval.problems([run("q17")], [score("q17", accuracy=1.0, judged=10, unjudged=8)])
    assert broken == [("q17: the judge couldn't read 8 of 18 claims, so its accuracy says too little "
                       "(judge trouble, not necessarily our code: see judge_problem)")]
    # A quarter or less still passes: 4 of 16, 3 of 18.
    assert ci_eval.problems([run("q17")], [score("q17", judged=12, unjudged=4)]) == []
    assert ci_eval.problems([run("q17")], [score("q17", judged=15, unjudged=3)]) == []


def test_the_table_shows_unread_claims() -> None:
    lines = ci_eval.table([run("q17")], [score("q17", judged=10, unjudged=8)]).splitlines()
    assert "unjudged" in lines[0] and "8/18" in lines[1]


def test_an_answer_the_judge_couldnt_score_fails() -> None:
    assert ci_eval.problems([run("q08")], [score("q08", accuracy=None)]) == ["the judge couldn't score q08"]


def test_the_default_questions_are_the_recorded_ones(tmp_path: Path) -> None:
    for q in ("q24", "q08"):
        (tmp_path / f"{q}.json").write_text("{}")
    assert ci_eval.recorded_questions(tmp_path) == ["q08", "q24"]


def test_the_table_has_one_line_per_question() -> None:
    lines = ci_eval.table([run("q08"), run("q17")], [score("q08"), score("q17")]).splitlines()
    assert len(lines) == 3 and lines[1].startswith("q08") and "95%" in lines[1]


# --- Semantic Scholar answered from recordings ------------------------------------------


def recorded(tmp_path: Path) -> Path:
    """A folder with one made-up recording."""
    paper = Paper(id="arXiv:2001.00002", title="Speculative Decoding for Transformers", authors=[], year=2022,
                  venue=None, abstract="A draft model proposes tokens.", url="https://example.org/1",
                  source="semantic_scholar", citation_count=2500)
    (tmp_path / "q99.json").write_text(json.dumps({"question": "q99", "searches": [], "papers": [paper.model_dump()]}))
    return tmp_path


async def test_the_replay_resolves_ids_like_the_live_client(tmp_path: Path) -> None:
    replay = scholar_replay.ReplayScholarClient(recorded(tmp_path))
    found = await replay.resolve(["2001.00002v2", "arXiv:2501.99999"])
    assert found["2001.00002v2"].title == "Speculative Decoding for Transformers"
    assert found["arXiv:2501.99999"] is None


@pytest.mark.parametrize(("value", "replay"), [("1", True), ("true", True), ("", False), ("0", False)])
def test_scholar_replay_switches_the_server(monkeypatch: pytest.MonkeyPatch, value: str, replay: bool) -> None:
    monkeypatch.setenv("SCHOLAR_REPLAY", value)
    assert scholar_server.replaying() is replay


@respx.mock  # any real HTTP request would fail the test
async def test_with_scholar_replay_the_server_answers_from_recordings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder = recorded(tmp_path)
    monkeypatch.setenv("SCHOLAR_REPLAY", "1")
    monkeypatch.setattr(scholar_server, "ReplayScholarClient", lambda: scholar_replay.ReplayScholarClient(folder))
    async with Client(scholar_server.server) as client:
        result = await client.call_tool("search_scholar_classics", {"topic": "speculative decoding"})
    assert not result.is_error
    assert [p["id"] for p in result.structured_content["result"]] == ["arXiv:2001.00002"]


def test_the_scholar_toolset_hands_scholar_replay_to_its_server() -> None:
    """A stdio server gets only the settings it's given, so tools.py must pass SCHOLAR_REPLAY on."""
    source = Path("agents/researchpilot/tools.py").read_text()
    assert '"SCHOLAR_REPLAY"' in source


def test_the_github_eval_job_runs_on_pull_requests_after_the_tests_with_no_stored_keys() -> None:
    """The paid eval runs only on pull requests, only once lint and tests pass, through OIDC."""
    text = Path(".github/workflows/tests.yml").read_text()
    job = yaml.safe_load(text)["jobs"]["eval"]
    assert job["needs"] == "test"
    assert job["if"] == "github.event_name == 'pull_request'"
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert "benchmark.ci_eval" in text
    assert "secrets.AWS_ROLE_ARN" in text
    assert "AWS_ACCESS_KEY_ID" not in text and "aws-secret-access-key" not in text

