"""Tests for the citation checker's set-up (checker/agent.py), all offline.

Nothing here starts Claude Code or calls Claude: `ask_claude` is replaced by a fake that
returns a ready-made ResultMessage.
"""

import sys
from typing import Any

import pytest
from claude_agent_sdk import ClaudeAgentOptions, ProcessError, ResultMessage
from mcp import Client

from checker import agent as checker
from servers import arxiv_server, scholar_server

MODEL = "global.anthropic.claude-haiku-5-5"
SOURCES = [
    {"n": 1, "id": "arXiv:2101.00001", "title": "Retrieval for code", "year": 2021, "url": "u1"},
    {"n": 2, "id": "CorpusId:42", "title": "Code models", "year": None, "url": "u2"},
]


@pytest.fixture(autouse=True)
def checker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts with CHECKER_MODEL set and no Semantic Scholar key."""
    monkeypatch.setenv("CHECKER_MODEL", MODEL)
    monkeypatch.delenv("S2_API_KEY", raising=False)


def fake_result(**changes: Any) -> ResultMessage:
    """A finished check as the SDK would report it; `changes` overrides any field."""
    fields = {
        "subtype": "success",
        "duration_ms": 1200,
        "duration_api_ms": 900,
        "is_error": False,
        "num_turns": 2,
        "session_id": "s1",
        "total_cost_usd": 0.0021,
        "result": "Retrieval helps code models [1]: supported.",
    }
    return ResultMessage(**(fields | changes))


def test_the_model_comes_from_checker_model() -> None:
    assert checker.checker_model() == MODEL


@pytest.mark.parametrize("value", [None, "", "  "])
def test_no_checker_model_refuses_to_run(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("CHECKER_MODEL")
    else:
        monkeypatch.setenv("CHECKER_MODEL", value)
    with pytest.raises(RuntimeError, match="Opus"):
        checker.checker_options()


def test_options_lock_the_checker_down() -> None:
    options = checker.checker_options()
    assert options.model == MODEL
    assert options.tools == []  # no built-in tools at all
    assert options.allowed_tools == checker.LOOKUP_TOOLS
    assert options.disallowed_tools == checker.SEARCH_TOOLS
    assert options.setting_sources == []  # none of your own settings, hooks or CLAUDE.md
    assert options.system_prompt == checker.CHECKER_PROMPT
    assert (options.max_turns, options.max_budget_usd) == (6, 0.05)
    assert options.cwd == checker.PROJECT_ROOT


def test_options_send_claude_code_to_bedrock_with_our_model() -> None:
    env = checker.checker_options().env
    assert env["CLAUDE_CODE_USE_BEDROCK"] == "1"
    assert (env["AWS_PROFILE"], env["AWS_REGION"]) == ("default", "us-east-1")
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == MODEL  # background calls use it too
    assert env["CLAUDE_CODE_MAX_RETRIES"] == "3"  # not 10 tries over about 2.5 minutes


def test_servers_start_with_the_projects_python() -> None:
    servers = checker.mcp_servers()
    assert servers["scholar"]["args"] == ["-m", "servers.scholar_server"]
    assert servers["arxiv"]["args"] == ["-m", "servers.arxiv_server"]
    assert {s["command"] for s in servers.values()} == {sys.executable}
    assert servers["scholar"]["env"] == {}  # the key isn't set in this test


def test_the_semantic_scholar_key_is_passed_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("S2_API_KEY", "test-key")
    servers = checker.mcp_servers()
    assert servers["scholar"]["env"] == {"S2_API_KEY": "test-key"}
    assert servers["arxiv"]["env"] == {}


async def test_tool_names_match_the_servers_real_tools() -> None:
    """mcp__<server>__<tool>: each name must be a tool its server really offers."""
    offered = {}
    for name, server in (("scholar", scholar_server.server), ("arxiv", arxiv_server.server)):
        async with Client(server) as client:
            offered[name] = {tool.name for tool in (await client.list_tools()).tools}
    for full_name in checker.LOOKUP_TOOLS + checker.SEARCH_TOOLS:
        _, server, tool = full_name.split("__")
        assert tool in offered[server], full_name


def test_the_message_has_the_review_and_one_line_per_source() -> None:
    message = checker.checker_message("Retrieval helps code models [1].", SOURCES)
    assert message == (
        "Review:\nRetrieval helps code models [1].\n\n"
        "Sources:\n"
        "[1] arXiv:2101.00001 · Retrieval for code (2021)\n"
        "[2] CorpusId:42 · Code models (n.d.)"
    )


async def test_check_citations_returns_the_reply_cost_and_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    async def fake_ask(prompt: str, options: ClaudeAgentOptions) -> ResultMessage:
        sent["prompt"], sent["options"] = prompt, options
        return fake_result()

    monkeypatch.setattr(checker, "ask_claude", fake_ask)
    outcome = await checker.check_citations("Retrieval helps code models [1].", SOURCES)
    assert outcome == {
        "reply": "Retrieval helps code models [1]: supported.",
        "is_error": False,
        "stop": "success",
        "turns": 2,
        "cost_usd": 0.0021,
    }
    assert sent["prompt"].startswith("Review:\nRetrieval helps code models [1].")
    assert sent["options"].model == MODEL


def fake_query(*messages: Any, then_exit_code: int | None = None):
    """Stands in for claude_agent_sdk.query: yields `messages`, then maybe fails like Claude Code.

    With then_exit_code set, it ends as Claude Code does after a failed model call: the
    SDK raises ProcessError because the program exited with that code.
    """

    async def run(*, prompt: str, options: ClaudeAgentOptions):
        for message in messages:
            yield message
        if then_exit_code is not None:
            raise ProcessError("Command failed", exit_code=then_exit_code)

    return run


async def test_ask_claude_returns_the_final_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checker, "query", fake_query(fake_result()))
    result = await checker.ask_claude("prompt", checker.checker_options())
    assert result.result == "Retrieval helps code models [1]: supported."


async def test_a_failed_model_call_returns_its_error_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude Code reports the error, then exits with code 1: we keep the report."""
    error = fake_result(is_error=True, num_turns=1, total_cost_usd=0, result="API Error: Connection refused")
    monkeypatch.setattr(checker, "query", fake_query(error, then_exit_code=1))
    result = await checker.ask_claude("prompt", checker.checker_options())
    assert (result.is_error, result.result) == (True, "API Error: Connection refused")


async def test_a_crash_before_any_result_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checker, "query", fake_query(then_exit_code=1))
    with pytest.raises(ProcessError):
        await checker.ask_claude("prompt", checker.checker_options())


async def test_no_result_at_all_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checker, "query", fake_query())
    with pytest.raises(RuntimeError, match="without a result"):
        await checker.ask_claude("prompt", checker.checker_options())


async def test_a_run_stopped_by_a_cap_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_ask(prompt: str, options: ClaudeAgentOptions) -> ResultMessage:
        return fake_result(subtype="error_max_turns", is_error=True, num_turns=6, result=None)

    monkeypatch.setattr(checker, "ask_claude", fake_ask)
    outcome = await checker.check_citations("Claim [1].", SOURCES)
    assert (outcome["is_error"], outcome["stop"], outcome["reply"]) == (True, "error_max_turns", None)
