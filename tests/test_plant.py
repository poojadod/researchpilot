"""Tests for scripts/plant_wrong_citation.py (step 3.9). Offline: no model, no checker.

Covers planting the two sentences, matching the checker's verdicts to them, and the
pass/fail report. The real run, with Claude judging, is the script itself.
"""

import importlib
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

SOURCES = [{"n": n, "id": f"arXiv:2401.{n:05d}", "title": f"Paper {n}"} for n in (1, 2, 3)]
REVIEW = "Claim two [2]. Claim three [3]."


@pytest.fixture
def script(agent: ModuleType) -> ModuleType:
    """Import the script once the agent module can load (the `agent` fixture sets the model names)."""
    return importlib.import_module("scripts.plant_wrong_citation")


def test_two_sentences_are_planted_and_a_made_up_source_added(script: ModuleType) -> None:
    review, sources, plants = script.plant(REVIEW, SOURCES)
    unsupported, not_found = plants
    assert (unsupported.expected, unsupported.n) == ("unsupported", 2)  # the first paper the review cites
    assert (not_found.expected, not_found.n) == ("not_found", 4)  # one past the last source
    assert review == f"{REVIEW} {unsupported.sentence} {not_found.sentence}"
    assert sources[-1]["id"] == script.MADE_UP_ID and sources[-1]["n"] == 4
    assert len(SOURCES) == 3  # the original list isn't changed


def test_a_review_without_citations_plants_on_the_first_source(script: ModuleType) -> None:
    _, _, plants = script.plant("No citations here.", SOURCES)
    assert plants[0].n == 1


def test_the_writer_callback_plants_and_saves_to_state(script: ModuleType) -> None:
    ctx = SimpleNamespace(state={"sources": SOURCES})
    reply = LlmResponse(content=types.Content(role="model", parts=[
        types.Part(text="thinking...", thought=True), types.Part(text=REVIEW),
    ]))
    planted = script.plant_after_writer(ctx, reply).content.parts[0].text
    assert planted.startswith(REVIEW + " Retrieval-augmented models")  # thinking left out
    assert "thinking" not in planted
    assert [p["expected"] for p in ctx.state["plants"]] == ["unsupported", "not_found"]
    assert ctx.state["sources"][-1]["id"] == script.MADE_UP_ID


def plants_and_final(script: ModuleType, verdicts: list[dict[str, Any]] | None, final_review: str):
    """The plants for REVIEW, and a final_review output with these verdicts and text."""
    _, _, plants = script.plant(REVIEW, SOURCES)
    final = {"review": final_review, "checker": {"verdicts": verdicts}}
    return [vars(p) for p in plants], final


def test_both_plants_caught_and_removed_pass(script: ModuleType) -> None:
    verdicts = [
        {"n": 2, "claim": "Claim two", "verdict": "supported", "reason": "r"},
        {"n": 2, "claim": "Retrieval-augmented models never produce incorrect code", "verdict": "unsupported", "reason": "r"},
        {"n": 4, "claim": "retrieval makes code models ten times faster", "verdict": "not_found", "reason": "r"},
    ]
    plants, final = plants_and_final(script, verdicts, REVIEW)
    results = script.outcome(final, plants)
    assert [(r["checker said"], r["caught"], r["removed"]) for r in results] == [
        (["unsupported"], True, True),
        (["not_found"], True, True),
    ]
    assert script.report(results, final | {"first_draft": "a b", "words": 2}) == 0


def test_a_missed_or_kept_plant_fails(script: ModuleType) -> None:
    verdicts = [{"n": 2, "claim": "models never produce incorrect code", "verdict": "partial", "reason": "r"}]
    planted_review, _, _ = script.plant(REVIEW, SOURCES)
    plants, final = plants_and_final(script, verdicts, planted_review)  # the reviser kept both
    unsupported, not_found = script.outcome(final, plants)
    assert (unsupported["caught"], unsupported["removed"]) == (False, False)
    assert (not_found["checker said"], not_found["caught"]) == (["no verdict"], False)
    assert script.report([unsupported, not_found], final | {"first_draft": "a", "words": 1}) == 1


def test_no_verdicts_at_all_fails(script: ModuleType) -> None:
    plants, final = plants_and_final(script, None, REVIEW)
    results = script.outcome(final, plants)
    assert not any(r["caught"] for r in results)
    assert script.report([], final | {"first_draft": "a", "words": 1}) == 1  # nothing to show: not met
