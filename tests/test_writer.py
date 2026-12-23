"""Tests for the writer step in agents/researchpilot/agent.py. Offline.

Covers the writer's prompt, the numbered paper list it reads, finding [n] citations,
and check_draft. The `agent` fixture (in conftest.py) imports agent.py with made-up
model names; no model is called.
"""

from types import ModuleType, SimpleNamespace
from typing import Any

from google.adk.events import Event
from google.genai import types


def source(n: int, subtopic: str = "Basics", abstract: str | None = "An abstract.") -> dict[str, Any]:
    """One numbered paper, as rank_papers saves it in state["sources"]."""
    return {
        "n": n,
        "subtopic": subtopic,
        "id": f"arXiv:2401.{n:05d}",
        "title": f"Paper {n}",
        "year": 2024,
        "citation_count": n * 10,
        "url": f"https://arxiv.org/abs/2401.{n:05d}",
        "abstract": abstract,
    }


def words(count: int) -> str:
    """Filler text with exactly `count` words."""
    return " ".join(["word"] * count)


def test_the_writer_gets_the_question(agent: ModuleType) -> None:
    question = Event(
        invocation_id="run",
        author="user",
        content=types.Content(role="user", parts=[types.Part(text=" How does RAG help code? ")]),
    )
    ctx = SimpleNamespace(invocation_id="run", session=SimpleNamespace(events=[question]))
    prompt = agent.writer_prompt(ctx)
    assert "Question: How does RAG help code?\n" in prompt
    assert "Cite at least 8 different papers." in prompt
    assert "Write 450 to 550 words" in prompt


def test_papers_are_listed_by_number_and_grouped_by_subtopic(agent: ModuleType) -> None:
    text = agent.papers_for_writer([source(1), source(2), source(3, "Uses", abstract=None)])
    assert text.splitlines() == [
        "Subtopic: Basics",
        "[1] Paper 1 (2024, 10 citations)",
        "Abstract: An abstract.",
        "[2] Paper 2 (2024, 20 citations)",
        "Abstract: An abstract.",
        "",
        "Subtopic: Uses",
        "[3] Paper 3 (2024, 30 citations)",
        "Abstract: (no abstract)",
    ]


def test_citations_are_found_in_every_common_form(agent: ModuleType) -> None:
    review = "A [2]. B [3, 5]. C [6-8]. D [9–10]. E [4; 2]. Again [2]."
    assert agent.cited_numbers(review) == [2, 3, 5, 6, 7, 8, 9, 10, 4]


def test_a_backwards_or_huge_range_counts_as_its_two_ends(agent: ModuleType) -> None:
    assert agent.cited_numbers("[8-3] and [1-500]") == [8, 3, 1, 500]


def test_a_good_draft_passes_every_check(agent: ModuleType) -> None:
    review = words(440) + " " + " ".join(f"[{n}]" for n in range(1, 10))
    ctx = SimpleNamespace(state={"sources": [source(n) for n in range(1, 12)]})
    result = agent.check_draft(ctx, review)
    assert result["words"] == 440  # the [n] markers aren't counted
    assert result["papers_cited"] == 9
    assert [s["n"] for s in result["sources"]] == list(range(1, 10))
    assert result["sources"][0] == {
        "n": 1,
        "id": "arXiv:2401.00001",
        "title": "Paper 1",
        "year": 2024,
        "url": "https://arxiv.org/abs/2401.00001",
    }
    assert all(result["checks"].values())


def test_a_short_draft_citing_too_few_and_unknown_papers_fails(agent: ModuleType) -> None:
    ctx = SimpleNamespace(state={"sources": [source(1), source(2)]})
    result = agent.check_draft(ctx, words(100) + " [1] [2] [7]")
    assert result["unknown_citations"] == [7]
    assert result["papers_cited"] == 2
    assert result["checks"] == {
        "400-600 words": False,
        "at least 8 papers cited": False,
        "every [n] is a paper we found": False,
    }


def test_the_workflow_ends_with_the_writer_then_the_check(agent: ModuleType) -> None:
    edges = {(edge.from_node.name, edge.to_node.name) for edge in agent.root_agent.graph.edges}
    assert ("rank_papers", "writer") in edges
    assert ("writer", "check_draft") in edges


def test_gpt_oss_style_citations_become_plain_ones(agent: ModuleType) -> None:
    """Found in step 4.5: a review citing 【1】 counted as citing nothing."""
    text = "A [1]. B 【2】. C 【3†source】. D ［4］. E 【5, 6】. F 【7–8】."
    assert agent.normalize_citations(text) == "A [1]. B [2]. C [3]. D [4]. E [5, 6]. F [7–8]."
    assert agent.normalize_citations("No 【citation】 here.") == "No 【citation】 here."


def test_check_draft_reads_gpt_oss_style_citations(agent: ModuleType) -> None:
    ctx = SimpleNamespace(state={"sources": [source(1), source(2)]})
    result = agent.check_draft(ctx, "One claim 【1】. Another 【2†source】.")
    assert result["papers_cited"] == 2
    assert result["review"] == "One claim [1]. Another [2]."


def test_the_writer_is_told_not_to_overclaim(agent: ModuleType) -> None:
    for rule in ("never more", "foundational work first", "Don't add praise", "right after the words that paper supports"):
        assert rule in agent.WRITER_PROMPT
