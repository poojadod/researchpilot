"""Step 6.2: Semantic Scholar answered from recordings, and the recorder (no network, no model).

The papers here are made up, abstracts included.
"""

import importlib
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from google.adk.events import Event
from google.genai import types

from servers.paper import Paper
from servers.scholar_replay import RECORDINGS, ReplayScholarClient, search_words


def paper(pid: str, title: str, citations: int, abstract: str | None = None) -> dict[str, Any]:
    """A recorded paper, as the recorder saves it."""
    return Paper(
        id=pid, title=title, authors=[], year=2020, venue=None, abstract=abstract,
        url=f"https://example.org/{pid}", source="semantic_scholar", citation_count=citations,
    ).model_dump()


POOL = [
    paper("arXiv:2001.00001", "Fast Decoding with Draft Models", 900, "We speed up speculative decoding of large language models."),
    paper("arXiv:2001.00002", "Speculative Decoding for Transformers", 2500, "A draft model proposes tokens and the large model verifies them."),
    paper("arXiv:2001.00003", "Tree Attention for Verification", 300, "Speculative decoding with a tree of draft tokens."),
    paper("CorpusId:123", "Reward Models for Dialogue", 50, None),
]


@pytest.fixture
def replay(tmp_path: Path) -> ReplayScholarClient:
    """A replay of one made-up recording."""
    (tmp_path / "q99.json").write_text(json.dumps({"question": "q99", "searches": [], "papers": POOL}))
    return ReplayScholarClient(tmp_path)


def ids(papers: list[Paper]) -> list[str]:
    return [p.id for p in papers]


async def test_a_search_returns_papers_sharing_most_of_its_words_best_first(replay: ReplayScholarClient) -> None:
    # 2001.00002 has both words in its title (2 points each: 4); 2001.00001 has "decoding"
    # in its title and "speculative" in its abstract (3); 2001.00003 both in its abstract (2).
    found = await replay.search("speculative decoding", 10)
    assert ids(found) == ["arXiv:2001.00002", "arXiv:2001.00001", "arXiv:2001.00003"]


async def test_a_search_needs_at_least_half_its_words(replay: ReplayScholarClient) -> None:
    assert await replay.search("reward shaping for robotics grasping", 10) == []  # 1 of 4 words
    assert ids(await replay.search("reward models dialogue", 10)) == ["CorpusId:123"]


async def test_common_words_dont_count(replay: ReplayScholarClient) -> None:
    assert search_words("How do the models use a draft?") == {"models", "draft"}


async def test_the_same_search_always_gets_the_same_answer_and_max_results_holds(replay: ReplayScholarClient) -> None:
    first = await replay.search("speculative decoding draft", 2)
    assert len(first) == 2
    assert first == await replay.search("  Draft   speculative DECODING ", 2)


async def test_an_empty_search_is_an_error_as_on_the_live_site(replay: ReplayScholarClient) -> None:
    with pytest.raises(ValueError):
        await replay.search("   ")
    with pytest.raises(ValueError):
        await replay.most_cited('""')


async def test_the_classics_search_matches_the_whole_phrase_most_cited_first(replay: ReplayScholarClient) -> None:
    assert ids(await replay.most_cited("speculative decoding", 15)) == ["arXiv:2001.00002", "arXiv:2001.00001", "arXiv:2001.00003"]
    # The words apart, or in another order, aren't the phrase.
    assert await replay.most_cited("decoding speculative", 15) == []
    # Hyphens and case don't matter: "Draft-Models" is the phrase "draft models".
    assert ids(await replay.most_cited("Draft-Models", 15)) == ["arXiv:2001.00001"]


async def test_papers_are_looked_up_by_id_in_any_form(replay: ReplayScholarClient) -> None:
    lookup = await replay.get_papers(["2001.00002v3", "arXiv:2001.00002", "corpusid:123", "arXiv:2501.99999"])
    assert ids(lookup.papers) == ["arXiv:2001.00002", "CorpusId:123"]
    assert lookup.not_found == ["arXiv:2501.99999"]


def test_a_folder_with_no_recordings_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ReplayScholarClient(tmp_path)


# --- The recorder ---------------------------------------------------------------------


@pytest.fixture
def recorder(agent: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """scripts/record_questions.py, imported after the pipeline it runs.

    Importing it switches tracing off for its own runs; monkeypatch puts the setting back
    afterwards, so other tests don't see it.
    """
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    return importlib.import_module("scripts.record_questions")


def event(role: str, part: types.Part) -> Event:
    return Event(invocation_id="run", author="search_1", content=types.Content(role=role, parts=[part]))


def call(call_id: str, tool: str, args: dict[str, Any]) -> Event:
    return event("model", types.Part(function_call=types.FunctionCall(id=call_id, name=tool, args=args)))


def result(call_id: str, tool: str, response: dict[str, Any]) -> Event:
    return event("user", types.Part(function_response=types.FunctionResponse(id=call_id, name=tool, response=response)))


def test_the_recorder_reads_every_search_that_ran(recorder: ModuleType) -> None:
    events = [
        call("a", "search_scholar", {"query": "speculative decoding", "max_results": 10}),
        result("a", "search_scholar", {"result": POOL[:2]}),
        call("b", "search_scholar_classics", {"topic": "speculative decoding", "max_results": 15}),
        result("b", "search_scholar_classics", {"result": POOL[1:3]}),
        call("c", "search_scholar", {"query": "refused"}),
        result("c", "search_scholar", {"error": "Search limit reached: ..."}),
        call("d", "search_scholar", {"query": "busy"}),
        result("d", "search_scholar", {"content": [{"type": "text", "text": "Semantic Scholar is busy"}], "isError": True}),
        call("e", "set_model_response", {"ids": ["arXiv:2001.00001"]}),
        result("e", "set_model_response", {"ids": ["arXiv:2001.00001"]}),
    ]
    found = recorder.searches_in(events)
    assert [(s["tool"], s["query"], s["max_results"]) for s in found] == [
        ("search_scholar", "speculative decoding", 10),
        ("search_scholar_classics", "speculative decoding", 15),
    ]
    assert [p["id"] for p in found[1]["papers"]] == ["arXiv:2001.00002", "arXiv:2001.00003"]


def test_a_recorded_paper_keeps_no_semantic_scholar_abstract_or_venue(recorder: ModuleType) -> None:
    live = paper("arXiv:2001.00001", "Fast Decoding", 900, "Semantic Scholar's abstract") | {"venue": "ACL", "authors": ["S2 Author"]}
    from_arxiv = SimpleNamespace(abstract="arXiv's abstract", authors=["A. Author"])
    assert recorder.public_paper(live, from_arxiv) | {} == live | {"venue": None, "abstract": "arXiv's abstract", "authors": ["A. Author"]}
    no_arxiv = recorder.public_paper(live, None)
    assert (no_arxiv["abstract"], no_arxiv["authors"], no_arxiv["venue"]) == (None, [], None)
    assert no_arxiv["title"] == "Fast Decoding" and no_arxiv["citation_count"] == 900


# --- The recordings in the repo -------------------------------------------------------


RECORDED = sorted(RECORDINGS.glob("*.json"))


@pytest.mark.skipif(not RECORDED, reason="no recordings yet")
@pytest.mark.parametrize("path", RECORDED, ids=lambda p: p.stem)
def test_recordings_hold_no_semantic_scholar_abstracts(path: Path) -> None:
    """Only papers with an arXiv id may have an abstract (it came from arXiv), and none has a venue."""
    recording = json.loads(path.read_text())
    for item in recording["papers"]:
        if item["abstract"] or item["authors"]:
            assert item["id"].startswith("arXiv:"), item["id"]
        assert item["venue"] is None
    pool = {item["id"] for item in recording["papers"]}
    assert all(set(search["ids"]) <= pool for search in recording["searches"])
