"""Tests for the guards against broken model replies (step 4.6). Offline: replies are made up."""

from types import ModuleType, SimpleNamespace

import pytest
from google.adk.models.llm_response import LlmResponse
from google.genai import types


def reply(*parts: types.Part) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=list(parts)))


CONTEXT = SimpleNamespace(agent_name="writer")


def test_a_garbled_tool_name_is_cut_to_its_valid_start(agent: ModuleType) -> None:
    response = reply(types.Part(function_call=types.FunctionCall(name="search_scholar<|channel|>commentary", args={})))
    assert agent.repair_tool_names(CONTEXT, response) is None  # changed in place, so later callbacks still run
    assert response.content.parts[0].function_call.name == "search_scholar"


def test_a_valid_tool_name_is_left_alone(agent: ModuleType) -> None:
    response = reply(types.Part(function_call=types.FunctionCall(name="set_model_response", args={})))
    agent.repair_tool_names(CONTEXT, response)
    assert response.content.parts[0].function_call.name == "set_model_response"


def test_a_name_with_no_valid_start_gets_a_placeholder(agent: ModuleType) -> None:
    response = reply(types.Part(function_call=types.FunctionCall(name="<|x|>", args={})))
    agent.repair_tool_names(CONTEXT, response)
    assert response.content.parts[0].function_call.name == "unknown_tool"


def test_a_reply_with_only_thinking_raises(agent: ModuleType) -> None:
    with pytest.raises(agent.EmptyReply, match="writer"):
        agent.retry_empty_reply(CONTEXT, reply(types.Part(text="Let me think...", thought=True), types.Part(text="  ")))


def test_a_reply_with_text_or_a_tool_call_passes(agent: ModuleType) -> None:
    assert agent.retry_empty_reply(CONTEXT, reply(types.Part(text="A review [1].")) ) is None
    call = types.Part(function_call=types.FunctionCall(name="search_scholar", args={}))
    assert agent.retry_empty_reply(CONTEXT, reply(call)) is None


def test_the_writer_and_reviser_run_again_after_an_empty_reply(agent: ModuleType) -> None:
    for step in (agent.writer, agent.reviser):
        assert step.after_model_callback is agent.retry_empty_reply
        assert step.retry_config.max_attempts == agent.EMPTY_REPLY_ATTEMPTS
        assert step.retry_config.exceptions == ["EmptyReply"]


def test_every_search_agent_repairs_tool_names(agent: ModuleType) -> None:
    for step in (*agent.search_agents, agent.foundations_agent):
        assert step.after_model_callback is agent.repair_tool_names


def test_the_baseline_gets_the_same_guards(agent: ModuleType, baseline: ModuleType) -> None:
    single = baseline.single_agent
    assert single.after_model_callback == [agent.repair_tool_names, agent.retry_empty_reply]
    assert single.retry_config.exceptions == ["EmptyReply"]
