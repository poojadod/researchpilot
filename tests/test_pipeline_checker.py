"""Tests for the citation checker's place in the pipeline (agents/researchpilot/agent.py).

Covers what the checker is sent (send_draft_only), how it is reached (citation_checker),
and how its report is read (read_verdicts). Offline: no server, no model.
"""

import json
from types import ModuleType, SimpleNamespace
from typing import Any

from google.genai import types

DRAFT = {
    "review": "Retrieval helps code models [1].",
    "sources": [{"n": 1, "id": "arXiv:2101.00001", "title": "Retrieval for code", "year": 2021, "url": "u"}],
    "words": 5,
    "papers_cited": 1,
    "unknown_citations": [],
    "checks": {"400-600 words": False, "at least 8 papers cited": False, "every [n] is a paper we found": True},
}
REPORT = {
    "verdicts": [{"n": 1, "claim": "Retrieval helps code models", "verdict": "supported", "reason": "r"}],
    "problems": [],
    "is_error": False,
    "stop": "success",
    "reply": "Done.",
    "turns": 2,
    "cost_usd": 0.0021,
}


def test_the_checker_is_sent_only_the_review_and_its_sources(agent: ModuleType) -> None:
    ctx = SimpleNamespace(session=SimpleNamespace(state={"draft": DRAFT, "plan": "not sent"}))
    parts, context_id = agent.send_draft_only(ctx, "citation_checker", lambda part: part)
    assert context_id is None  # every check starts fresh
    [part] = parts
    assert json.loads(part.text) == {"review": DRAFT["review"], "sources": DRAFT["sources"]}


def test_the_converter_may_return_a_list_of_parts(agent: ModuleType) -> None:
    ctx = SimpleNamespace(session=SimpleNamespace(state={"draft": DRAFT}))
    parts, _ = agent.send_draft_only(ctx, "citation_checker", lambda part: [part])
    assert len(parts) == 1


def test_the_checker_is_reached_over_a2a_without_streaming(agent: ModuleType) -> None:
    checker = agent.citation_checker
    assert checker.name == "citation_checker"
    # Private attributes, read only here: they guard the fixes from step 3.1 (D32).
    assert checker._agent_card_source == f"{agent.CHECKER_URL}/.well-known/agent-card.json"
    assert checker._a2a_client_factory._config.streaming is False
    assert checker._context_builder is agent.send_draft_only


def test_check_draft_saves_its_result_for_the_checker(agent: ModuleType) -> None:
    source = {"n": 1, "id": "arXiv:1", "title": "T", "year": 2020, "url": "u", "abstract": "a"}
    ctx = SimpleNamespace(state={"sources": [source]})
    result = agent.check_draft(ctx, "A claim [1].")
    assert ctx.state["draft"] is result
    assert result["sources"] == [{"n": 1, "id": "arXiv:1", "title": "T", "year": 2020, "url": "u"}]


def read(agent: ModuleType, node_input: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run read_verdicts on `node_input` after check_draft saved DRAFT; return (result, state)."""
    ctx = SimpleNamespace(state={"draft": DRAFT})
    return agent.read_verdicts(ctx, node_input), ctx.state


def test_a_report_is_saved_and_added_to_the_draft(agent: ModuleType) -> None:
    result, state = read(agent, json.dumps(REPORT))
    assert state["verdicts"] == REPORT  # where the reviser will read it
    assert result["review"] == DRAFT["review"]
    assert result["checker"] == REPORT
    assert result["checks"]["every citation checked by the checker"] is True
    assert result["checks"]["every [n] is a paper we found"] is True  # check_draft's checks kept


def test_no_reply_means_not_checked_and_says_how_to_start_the_server(agent: ModuleType) -> None:
    result, state = read(agent, None)
    assert state["verdicts"]["is_error"] is True
    assert "python -m checker.server" in state["verdicts"]["reply"]
    assert result["checks"]["every citation checked by the checker"] is False
    assert result["review"] == DRAFT["review"]  # the review isn't lost


def test_a_reply_that_isnt_json_is_reported(agent: ModuleType) -> None:
    result, state = read(agent, "Send one text part holding JSON: ...")
    assert state["verdicts"]["reply"] == "The checker's reply wasn't JSON."
    assert result["checks"]["every citation checked by the checker"] is False


def test_a_report_with_problems_or_an_error_isnt_fully_checked(agent: ModuleType) -> None:
    with_problems = REPORT | {"problems": ["no verdict for [2]"]}
    failed = REPORT | {"verdicts": None, "is_error": True, "reply": "API Error"}
    for report in (with_problems, failed):
        result, _ = read(agent, json.dumps(report))
        assert result["checks"]["every citation checked by the checker"] is False
        assert result["checker"] == report


def test_the_checker_runs_after_check_draft(agent: ModuleType) -> None:
    edges = {(edge.from_node.name, edge.to_node.name) for edge in agent.root_agent.graph.edges}
    assert ("check_draft", "citation_checker") in edges
    assert ("citation_checker", "read_verdicts") in edges


def test_the_message_part_is_plain_text(agent: ModuleType) -> None:
    """ADK passes only text parts on; the checker's server reads the JSON from text."""
    ctx = SimpleNamespace(session=SimpleNamespace(state={"draft": DRAFT}))
    [part], _ = agent.send_draft_only(ctx, "citation_checker", lambda part: part)
    assert isinstance(part, types.Part) and part.text
