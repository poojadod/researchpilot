"""Tests for the planner's output shape, `Plan` in agents/researchpilot/agent.py. Offline.

The `agent` fixture (in conftest.py) imports agent.py with made-up model names.
"""

from types import ModuleType

import pytest
from pydantic import ValidationError


def subtopic(n: int, queries: int = 2) -> dict:
    """One subtopic with the given number of queries."""
    return {"title": f"Subtopic {n}", "queries": [f"query {n} {i}" for i in range(queries)]}


def test_a_plan_of_3_subtopics_with_2_queries_each_is_accepted(agent: ModuleType) -> None:
    plan = agent.Plan.model_validate({"topic": "speculative decoding", "subtopics": [subtopic(1), subtopic(2), subtopic(3)]})
    assert [len(s.queries) for s in plan.subtopics] == [2, 2, 2]
    assert plan.topic == "speculative decoding"


def test_a_plan_without_a_main_topic_is_rejected(agent: ModuleType) -> None:
    with pytest.raises(ValidationError):
        agent.Plan.model_validate({"subtopics": [subtopic(1), subtopic(2), subtopic(3)]})


def test_the_planner_is_asked_for_the_main_topic(agent: ModuleType) -> None:
    assert "main topic" in agent.PLANNER_PROMPT


@pytest.mark.parametrize("count", [2, 4])
def test_a_plan_without_exactly_3_subtopics_is_rejected(agent: ModuleType, count: int) -> None:
    with pytest.raises(ValidationError):
        agent.Plan.model_validate({"subtopics": [subtopic(n) for n in range(count)]})


@pytest.mark.parametrize("queries", [1, 3])
def test_a_subtopic_without_exactly_2_queries_is_rejected(agent: ModuleType, queries: int) -> None:
    with pytest.raises(ValidationError):
        agent.Plan.model_validate({"subtopics": [subtopic(1), subtopic(2), subtopic(3, queries)]})


def test_a_broken_plan_is_retried(agent: ModuleType) -> None:
    """gpt-oss sometimes answers in markdown; a reply that isn't a Plan runs the planner again."""
    retry = agent.planner.retry_config
    assert retry.max_attempts == agent.PLANNER_ATTEMPTS == 3
    assert retry.exceptions == ["ValidationError", "EmptyReply"]
    assert agent.planner.after_model_callback is agent.retry_empty_reply  # ADK matches by name; pydantic's error is named ValidationError


def test_the_planner_is_told_to_reply_with_json_only(agent: ModuleType) -> None:
    """7 of 30 first replies were markdown in step 5.6."""
    assert "Reply with only the JSON object" in agent.PLANNER_PROMPT
