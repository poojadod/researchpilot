"""Call every MCP tool by hand, the way an agent will (step 1.8).

It starts each of our two MCP servers as a child process over stdio, exactly as an agent
does, and for each server:
  1. does the MCP handshake (initialize),
  2. lists the tools and what they take, as the LLM will see them (tools/list),
  3. calls every tool with real arguments, prints each answer and checks it (tools/call),
  4. prints what the server logged meanwhile: cache hits, retries, errors.

Run it from the project folder. The Semantic Scholar key comes from .env:

    uv run --env-file .env python scripts/try_servers.py

It ends with "All 6 calls behaved as expected" (exit code 0), or lists what didn't (exit code 1).
Answers come from the paper cache when they're in it; the server log says when.
"""

import asyncio
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, Tool

# The project folder. This file is researchpilot/scripts/try_servers.py, so go up two levels.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The loggers our own code writes to. The server log printout keeps only these lines.
OUR_LOGGERS = {"arxiv_server", "scholar_server", "servers.arxiv_client", "servers.scholar_client"}


@dataclass
class ToolCall:
    """One tool call to make, and what a correct answer looks like."""

    tool: str  # the tool's name, e.g. "search_arxiv"
    arguments: dict[str, Any]  # what an agent would send
    expect_error: bool = False  # True if this call should fail, with a clear message
    expect_not_found: list[str] | None = None  # for lookups: the ids that should come back missing


@dataclass
class ServerToTry:
    """One MCP server: how to start it, and which calls to make."""

    name: str  # for the printout
    module: str  # the Python module that runs it, e.g. "servers.arxiv_server"
    env_names: list[str] = field(default_factory=list)  # environment variables it needs
    calls: list[ToolCall] = field(default_factory=list)


SERVERS = [
    ServerToTry(
        name="arXiv",
        module="servers.arxiv_server",
        calls=[
            ToolCall("search_arxiv", {"query": "retrieval augmented generation evaluation", "max_results": 3}),
            ToolCall(
                "get_arxiv_papers",
                # Two real papers in different forms, one made-up id, and one that isn't an id at all.
                {"ids": ["1706.03762v7", "arXiv:2309.15217", "2401.99999", "not-an-id"]},
                expect_not_found=["2401.99999", "not-an-id"],
            ),
            # An empty query should fail with a message the LLM can act on.
            ToolCall("search_arxiv", {"query": ""}, expect_error=True),
        ],
    ),
    ServerToTry(
        name="Semantic Scholar",
        module="servers.scholar_server",
        # A stdio server doesn't inherit our environment, so the key must be passed explicitly.
        env_names=["S2_API_KEY"],
        calls=[
            ToolCall("search_scholar", {"query": "retrieval augmented generation evaluation", "max_results": 3}),
            ToolCall(
                "get_scholar_papers",
                # "Attention Is All You Need" twice (by arXiv id and by CorpusId), Ragas by DOI,
                # one made-up id and one junk id.
                {
                    "ids": [
                        "1706.03762v7",
                        "CorpusId:13756489",
                        "DOI:10.48550/arXiv.2309.15217",
                        "arXiv:2401.99999",
                        "nonsense-id",
                    ]
                },
                expect_not_found=["arXiv:2401.99999", "nonsense-id"],
            ),
            ToolCall("search_scholar", {"query": ""}, expect_error=True),
        ],
    ),
]


def server_params(server: ServerToTry) -> StdioServerParameters:
    """Describe how to start a server: the command, the folder to run it in, and its environment.

    The MCP library passes a server only a few basics (such as PATH and HOME), plus the
    variables given here. That's why S2_API_KEY has to be listed explicitly.
    """
    return StdioServerParameters(
        command="uv",
        args=["run", "python", "-m", server.module],
        cwd=PROJECT_ROOT,
        env={name: os.environ[name] for name in server.env_names},
    )


def print_tools(tools: list[Tool]) -> None:
    """Print each tool as the LLM will see it: name, inputs, description and hints.

    Required inputs are marked with *. The servers' `ctx` parameter shouldn't appear:
    MCP fills it in itself, and the LLM never sees it.
    """
    for tool in tools:
        inputs = tool.input_schema.get("properties", {})
        required = set(tool.input_schema.get("required", []))
        listed = ", ".join(f"{name}*" if name in required else name for name in inputs)
        first_line = (tool.description or "").strip().splitlines()[0]
        read_only = bool(tool.annotations and tool.annotations.read_only_hint)
        print(f"   {tool.name}({listed})")
        print(f"      {first_line}")
        print(
            f"      output schema: {'yes' if tool.output_schema else 'no'}"
            f" · read-only: {'yes' if read_only else 'no'}"
        )


def print_answer(result: CallToolResult) -> None:
    """Print a tool's answer: the error message, or the papers and any ids not found."""
    if result.is_error:
        # An error's message arrives as text in the first content block.
        print(f"      error: {result.content[0].text}")
        return
    data = result.structured_content or {}
    # A search returns a list, which MCP wraps as {"result": [...]}.
    # A lookup returns {"papers": [...], "not_found": [...]}.
    papers = data.get("result", data.get("papers", []))
    for paper in papers:
        # arXiv doesn't count citations, so its papers show "cited -".
        cited = "cited -" if paper["citation_count"] is None else f"cited {paper['citation_count']}"
        abstract = "abstract" if paper["abstract"] else "NO abstract"
        print(f"      {paper['id']:24} {paper['year']}  {cited:12} {abstract:11}  {paper['title'][:45]}")
    if "not_found" in data:
        print(f"      not_found: {data['not_found']}")


def check(call: ToolCall, result: CallToolResult) -> str | None:
    """Compare an answer with what the call expects.

    Returns None if it's right, or one line saying what's wrong.
    """
    if call.expect_error and not result.is_error:
        return f"{call.tool}: expected an error, got an answer"
    if not call.expect_error and result.is_error:
        return f"{call.tool}: expected an answer, got an error: {result.content[0].text}"
    if call.expect_not_found is not None:
        got = (result.structured_content or {}).get("not_found")
        if got != call.expect_not_found:
            return f"{call.tool}: expected not_found {call.expect_not_found}, got {got}"
    return None


def print_server_log(log_file: Any) -> None:
    """Print the lines our own code logged, without the date and time.

    A log line looks like '2026-12-12 23:49:01,047 arxiv_server INFO search_arxiv ...',
    so splitting on the first four spaces gives date, time, logger, level and message.
    """
    log_file.seek(0)
    for line in log_file.read().splitlines():
        parts = line.split(" ", 4)
        if len(parts) == 5 and parts[2] in OUR_LOGGERS:
            _date, _time, logger, level, message = parts
            print(f"   {logger} {level}: {message}")


async def try_server(server: ServerToTry) -> list[str]:
    """Start one server, list its tools, make every call, and return the problems found."""
    problems: list[str] = []
    print(f"\n=== {server.name} server ({server.module}) ===")
    # The server writes its log to stderr. Sending that to a temporary file keeps it out of
    # this printout; step 4 shows the interesting lines afterwards.
    with tempfile.TemporaryFile(mode="w+") as server_log:
        # stdio_client starts the server as a child process and connects to its stdin/stdout;
        # ClientSession then speaks MCP over that connection.
        async with (
            stdio_client(server_params(server), errlog=server_log) as (read, write),
            ClientSession(read, write) as session,
        ):
            # 1. The handshake: we and the server agree on the protocol.
            init = await session.initialize()
            print(f'1. initialize: connected to "{init.server_info.name}"')

            # 2. What the server offers.
            tools = (await session.list_tools()).tools
            print(f"2. tools/list: {len(tools)} tools")
            print_tools(tools)

            # 3. Every call: the answer, then whether it's what we expected.
            print("3. tools/call:")
            for call in server.calls:
                print(f"   {call.tool}({call.arguments})")
                result = await session.call_tool(call.tool, call.arguments)
                print_answer(result)
                problem = check(call, result)
                print("      -> as expected" if problem is None else "      -> NOT as expected")
                if problem:
                    problems.append(problem)
        # Leaving the 'async with' block stopped the server; now show what it logged.
        print("4. server log:")
        print_server_log(server_log)
    return problems


async def main() -> int:
    """Try every server in turn, print a summary, and return the exit code (0 means all good)."""
    # Check the needed environment variables first, so we don't stop halfway through.
    missing = sorted({name for server in SERVERS for name in server.env_names if not os.environ.get(name)})
    if missing:
        print(f"{', '.join(missing)} isn't set. Run: uv run --env-file .env python scripts/try_servers.py")
        return 1

    problems: list[str] = []
    for server in SERVERS:
        problems += await try_server(server)

    total = sum(len(server.calls) for server in SERVERS)
    print()
    if problems:
        print(f"{len(problems)} of {total} calls did NOT behave as expected:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"All {total} calls behaved as expected.")
    return 0


if __name__ == "__main__":
    # asyncio.run starts the event loop; sys.exit passes main()'s result on as the exit code.
    sys.exit(asyncio.run(main()))
