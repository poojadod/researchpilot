"""Tests for the single-agent baseline (agents/baseline/agent.py). Offline: no model, no server.

Covers its prompt, its two guards, splitting off the reference list, and the measurements
read_baseline makes, including made-up reference ids.
"""

from types import ModuleType, SimpleNamespace
from typing import Any

from google.adk.events import Event
from google.genai import types


def search_event(papers: list[dict[str, Any]], invocation: str = "run", author: str = "single_agent") -> Event:
    """One search_scholar result in the session, as ADK stores it after keep_structured_result."""
    response = types.FunctionResponse(name="search_scholar", response={"result": papers})
    return Event(invocation_id=invocation, author=author, content=types.Content(role="user", parts=[types.Part(function_response=response)]))


def model_event(invocation: str = "run", author: str = "single_agent") -> Event:
    """One model reply in the session."""
    return Event(invocation_id=invocation, author=author, content=types.Content(role="model", parts=[types.Part(text="...")]))


def paper(n: int) -> dict[str, Any]:
    """A paper as search_scholar returns it."""
    return {"id": f"arXiv:2401.{n:05d}", "title": f"Paper {n}", "year": 2024, "url": f"u{n}"}


def ctx_with(events: list[Event]) -> SimpleNamespace:
    """A context whose session holds `events`, for the run "run"."""
    return SimpleNamespace(invocation_id="run", session=SimpleNamespace(events=events), state={})


def test_the_prompt_has_the_writers_rules_and_the_search_budget(baseline: ModuleType) -> None:
    prompt = baseline.BASELINE_PROMPT
    for rule in ("450 to 550 words", "Cite a paper as [n]", "at least 8 different papers", "title or abstract", "up to 17 times", "max_results 10", "search_scholar_classics", "max_results 15"):
        assert rule in prompt
    assert "References" in prompt


def test_the_search_budget_matches_the_four_search_agents(agent: ModuleType, baseline: ModuleType) -> None:
    assert baseline.MAX_SEARCHES == 3 * agent.MAX_SEARCHES + agent.FOUNDATIONS_JOB.limit == 17


def test_only_search_scholar_is_allowed(baseline: ModuleType) -> None:
    ctx = ctx_with([])
    refused = baseline.baseline_rules(SimpleNamespace(name="get_scholar_papers"), {}, ctx)
    assert "only search_scholar and search_scholar_classics" in refused["error"]
    assert baseline.baseline_rules(SimpleNamespace(name="search_scholar"), {}, ctx) is None
    assert baseline.baseline_rules(SimpleNamespace(name="search_scholar_classics"), {}, ctx) is None


def test_the_eighteenth_search_is_refused(baseline: ModuleType) -> None:
    ctx = ctx_with([search_event([]) for _ in range(16)])
    assert baseline.baseline_rules(SimpleNamespace(name="search_scholar"), {}, ctx) is None
    ctx = ctx_with([search_event([]) for _ in range(17)])
    refused = baseline.baseline_rules(SimpleNamespace(name="search_scholar_classics"), {}, ctx)
    assert "Search limit reached" in refused["error"]


def test_searches_from_other_runs_or_agents_dont_count(baseline: ModuleType) -> None:
    others = [search_event([], invocation="old") for _ in range(12)] + [search_event([], author="search_1")]
    assert baseline.searches_done(ctx_with(others)) == 0


def test_the_model_is_stopped_after_16_calls(baseline: ModuleType) -> None:
    assert baseline.stop_runaway(ctx_with([model_event() for _ in range(15)]), None) is None
    stopped = baseline.stop_runaway(ctx_with([model_event() for _ in range(16)]), None)
    assert stopped.content.parts[0].text == baseline.STOPPED


def test_references_are_split_off_in_common_forms(baseline: ModuleType) -> None:
    reply = "A claim [1]. Another [2].\n\n**References:**\n[1] arXiv:2401.00001\n- [2]: DOI:10.1/x. — Some title\n"
    review, refs = baseline.split_references(reply)
    assert review == "A claim [1]. Another [2]."
    assert refs == {1: "arXiv:2401.00001", 2: "DOI:10.1/x"}


def test_a_reply_without_references_has_none(baseline: ModuleType) -> None:
    assert baseline.split_references("A claim [1].") == ("A claim [1].", {})


def test_the_last_references_heading_wins(baseline: ModuleType) -> None:
    reply = "We discuss references here.\nReferences\n[1] arXiv:1\nText [1].\nReferences\n[1] arXiv:2401.00001"
    review, refs = baseline.split_references(reply)
    assert refs == {1: "arXiv:2401.00001"}
    assert review.endswith("Text [1].")


def test_read_baseline_measures_a_good_reply(baseline: ModuleType) -> None:
    ctx = ctx_with([search_event([paper(1), paper(2)])])
    out = baseline.read_baseline(ctx, "Claim [1]. Claim [2].\nReferences\n[1] arXiv:2401.00001\n[2] ARXIV:2401.00002")
    assert out["papers_cited"] == 2
    assert out["made_up_ids"] == []  # case doesn't matter
    assert out["sources"][0] == {"n": 1, "id": "arXiv:2401.00001", "title": "Paper 1", "year": 2024, "url": "u1"}
    assert out["searches"] == 1
    assert out["checks"]["every reference is a paper search_scholar returned"] is True
    assert out["checks"]["every [n] has a reference"] is True


def test_read_baseline_flags_made_up_ids_and_missing_references(baseline: ModuleType) -> None:
    ctx = ctx_with([search_event([paper(1)])])
    out = baseline.read_baseline(ctx, "Claim [1]. Claim [2]. Claim [3].\nReferences\n[1] arXiv:2401.00001\n[2] arXiv:9999.99999")
    assert out["made_up_ids"] == ["arXiv:9999.99999"]
    assert out["unknown_citations"] == [3]
    assert out["sources"][1]["title"] is None  # nothing known about a made-up id
    assert out["checks"]["every reference is a paper search_scholar returned"] is False
    assert out["checks"]["every [n] has a reference"] is False


def test_read_baseline_counts_words_like_the_pipeline(agent: ModuleType, baseline: ModuleType) -> None:
    out = baseline.read_baseline(ctx_with([]), "RAG helps [1], [2]; it scales [3].")
    assert out["words"] == agent.count_words("RAG helps [1], [2]; it scales [3].") == 4


def test_the_baseline_is_one_agent_then_one_python_step(baseline: ModuleType) -> None:
    edges = {(edge.from_node.name, edge.to_node.name) for edge in baseline.root_agent.graph.edges}
    assert ("single_agent", "read_baseline") in edges
    assert len(edges) == 2  # START -> single_agent -> read_baseline, nothing else
    assert baseline.single_agent.tools[0]._toolset is baseline.scholar_tools  # a view of the shared toolset


def test_read_baseline_reads_gpt_oss_style_citations(baseline: ModuleType) -> None:
    out = baseline.read_baseline(ctx_with([search_event([paper(1)])]), "Claim 【1】.\nReferences\n【1】 arXiv:2401.00001")
    assert out["papers_cited"] == 1 and out["made_up_ids"] == []
