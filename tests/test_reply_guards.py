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


def call_reply(name: str) -> LlmResponse:
    return reply(types.Part(function_call=types.FunctionCall(name=name, args={})))


@pytest.mark.parametrize(("agent_name", "garbled", "fixed"), [
    ("search_foundations", "search_scholar<|channel|>commentary", "search_scholar_classics"),  # seen 7 times in one run
    ("search_2", "search_scholar<|channel|>commentary", "search_scholar"),
    ("search_foundations", "set_model_response<|channel|>x", "set_model_response"),  # the answer tool is never remapped
    ("single_agent", "search_scholar_classics<|x|>", "search_scholar_classics"),
    ("single_agent", "<|x|>", "unknown_tool"),  # two search tools and no clue: left for ADK to refuse
])
def test_a_garbled_name_becomes_a_tool_this_agent_may_use(agent: ModuleType, agent_name: str, garbled: str, fixed: str) -> None:
    response = call_reply(garbled)
    agent.repair_tool_names(SimpleNamespace(agent_name=agent_name), response)
    assert response.content.parts[0].function_call.name == fixed


def test_each_agent_sees_only_its_own_tools(agent: ModuleType, baseline: ModuleType) -> None:
    for step in (*agent.search_agents, agent.foundations_agent, baseline.single_agent):
        (view,) = step.tools
        assert isinstance(view, agent.OnlyTheseTools)
        assert tuple(view.tool_filter) == agent.TOOLS_FOR[step.name]
        assert view._toolset is agent.scholar_tools  # one shared server and rate limit
    assert agent.TOOLS_FOR[agent.FOUNDATIONS] == ("search_scholar_classics",)


async def test_the_view_filters_the_shared_toolset_and_never_closes_it(agent: ModuleType) -> None:
    class Shared(agent.OnlyTheseTools.__mro__[1]):  # a BaseToolset standing in for the MCP toolset
        closed = False

        async def get_tools(self, readonly_context=None):
            return [SimpleNamespace(name=n) for n in ("search_scholar", "search_scholar_classics", "get_scholar_papers")]

        async def close(self) -> None:
            Shared.closed = True

    view = agent.OnlyTheseTools(Shared(), ("search_scholar_classics",))
    assert [tool.name for tool in await view.get_tools()] == ["search_scholar_classics"]
    await view.close()
    assert Shared.closed is False
