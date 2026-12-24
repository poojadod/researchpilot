"""Tests for agents/researchpilot/tracing.py. Offline: nothing is sent to Langfuse."""

from types import ModuleType

import pytest


@pytest.fixture
def tracing(agent: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The tracing module with a fresh start, and no Langfuse settings."""
    from agents.researchpilot import tracing as module

    for name in module.SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module, "_started", None)
    return module


def test_tracing_is_off_without_the_langfuse_settings(tracing: ModuleType) -> None:
    assert tracing.tracing_wanted() is False
    assert tracing.start_tracing() is False


def test_tracing_can_be_switched_off_with_the_keys_set(tracing: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tracing.SETTINGS:
        monkeypatch.setenv(name, "x")
    assert tracing.tracing_wanted() is True
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    assert tracing.tracing_wanted() is False


def test_a_question_trace_is_a_harmless_stand_in_when_off(tracing: ModuleType) -> None:
    with tracing.question_trace("pipeline", {"id": "q24", "question": "Q?"}) as trace:
        trace.update(output={"words": 500})  # does nothing, raises nothing
    tracing.flush()


def test_each_trace_is_labelled_with_system_question_commit_and_models(tracing: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WRITER_MODEL", "openai.gpt-oss-120b-1:0")
    details = tracing.trace_details("pipeline", "q24")
    assert details["trace_name"] == "pipeline q24"
    assert details["tags"] == ["pipeline", "q24", "benchmark"]
    meta = details["metadata"]
    assert meta["system"] == "pipeline" and meta["question"] == "q24" and meta["writer_model"] == "openai.gpt-oss-120b-1:0"
    assert meta["git_commit"]  # a commit id, or "unknown" outside git
    assert all(len(str(value)) <= 200 for value in meta.values())  # Langfuse's limit per value
    assert set(tracing.trace_details("baseline", "q01")["metadata"]) == {"system", "question", "git_commit", "baseline_model"}
