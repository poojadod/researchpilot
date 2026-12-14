"""Tests for agents/researchpilot/tools.py: the callback that gives the model one copy of a tool result. Offline."""

import importlib
from types import ModuleType

import pytest

# What our MCP servers return for a search: the same papers as JSON...
PAPERS = {"result": [{"id": "arXiv:1706.03762", "title": "Attention Is All You Need"}]}
# ...and as text, both inside one result.
RESULT = {
    "content": [{"type": "text", "text": '[{"id": "arXiv:1706.03762", "title": "Attention Is All You Need"}]'}],
    "structuredContent": PAPERS,
    "isError": False,
}


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the tools module. Importing the package also builds the agent, which needs a model name."""
    monkeypatch.setenv("PLANNER_MODEL", "test-model")
    return importlib.import_module("agents.researchpilot.tools")


def test_the_model_gets_only_the_structured_copy(tools: ModuleType) -> None:
    assert tools.keep_structured_result(None, {}, None, RESULT) == PAPERS


def test_an_error_passes_through_unchanged(tools: ModuleType) -> None:
    # A tool error has no structuredContent; its message is in content. None means "keep it".
    error = {"content": [{"type": "text", "text": "arXiv is busy (HTTP 429)"}], "isError": True}
    assert tools.keep_structured_result(None, {}, None, error) is None


def test_a_result_without_structured_content_is_kept(tools: ModuleType) -> None:
    assert tools.keep_structured_result(None, {}, None, {"content": []}) is None
