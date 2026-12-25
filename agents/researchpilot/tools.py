"""The MCP toolsets: how the agents reach our arXiv and Semantic Scholar servers.

Each toolset is an MCP client. On first use it starts one of our servers as a child
process, runs the MCP handshake, and asks for the server's tools. After that, every
tool call the model asks for goes to that server over stdio (a pipe).

Each toolset is created exactly once, in this file, and every agent that needs papers
is handed these same objects. That matters because:
- ADK keeps one connection, and so one server process, per McpToolset object.
- Each server process has its own rate limiter. One arXiv server keeps us at one
  request every 3 seconds; three servers (one per search agent) would send three.

It also has `keep_structured_result`, the callback every agent with these tools uses so
the model gets each tool result once, not twice.
"""

import os
import sys
from pathlib import Path
from typing import Any

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools import BaseTool, ToolContext
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.mcp_tool import McpToolset, StdioConnectionParams
from mcp import StdioServerParameters

# The project folder: this file is agents/researchpilot/tools.py, two levels below it.
# The servers start from here, so `python -m servers.…` finds our code.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# How long ADK waits for a server to start, and for each tool call to finish.
# ADK's default is 5 s. A search queued behind arXiv's 3-second gap, or a Semantic
# Scholar call retrying a 429 (waits of 1, 2, 4, 8 s), can take longer than that.
TOOL_TIMEOUT_SECONDS = 60.0


def server_toolset(module: str, env_names: tuple[str, ...] = ()) -> McpToolset:
    """Build the toolset that starts `python -m <module>` and connects to it.

    `sys.executable` is the Python that is running ADK right now (the project's
    .venv), so the server gets the same packages without starting uv again.

    A server process starts with only basic variables such as PATH and HOME, not our
    whole environment. `env_names` lists the extra ones to hand over, such as
    S2_API_KEY. A name that isn't set is skipped rather than passed as empty.

    Nothing starts here: ADK starts the server the first time an agent needs its tools.
    """
    env = {name: os.environ[name] for name in env_names if os.environ.get(name)}
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=["-m", module],
                cwd=str(PROJECT_ROOT),
                env=env,
            ),
            timeout=TOOL_TIMEOUT_SECONDS,
        ),
    )


# search_arxiv and get_arxiv_papers. arXiv needs no key.
arxiv_tools = server_toolset("servers.arxiv_server")

# search_scholar and get_scholar_papers. Without S2_API_KEY the server still works,
# through Semantic Scholar's slower shared pool, and logs a warning. SCHOLAR_REPLAY=1
# makes it answer from recorded papers instead (the CI eval, step 6.3). PAPER_CACHE moves
# its cache file where the code's folder is read-only (AgentCore Runtime, step 7.2).
scholar_tools = server_toolset("servers.scholar_server", env_names=("S2_API_KEY", "SCHOLAR_REPLAY", "PAPER_CACHE"))


class OnlyTheseTools(BaseToolset):
    """One agent's view of a shared toolset: only the tools named.

    Every agent used to see all of a server's tools, and its guard refused the wrong ones
    afterwards. gpt-oss kept trying tools it could see but mustn't use, sometimes with a
    garbled name (step 4.6: search_foundations tried search_scholar 7 times in one run).
    Showing each agent only its own tools removes the temptation.

    It wraps the shared toolset rather than making a new one, so there is still one
    server process and one rate limit for every agent.
    """

    def __init__(self, toolset: BaseToolset, names: tuple[str, ...]) -> None:
        super().__init__(tool_filter=list(names))
        self._toolset = toolset

    async def get_tools(self, readonly_context: ReadonlyContext | None = None) -> list[BaseTool]:
        """The shared toolset's tools, keeping only the names given."""
        tools = await self._toolset.get_tools(readonly_context)
        return [tool for tool in tools if self._is_tool_selected(tool, readonly_context)]

    async def close(self) -> None:
        """Leave the shared toolset running: other agents still use it, and its owner closes it."""


def keep_structured_result(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext, tool_response: Any
) -> dict[str, Any] | None:
    """ADK after_tool_callback: send the model one copy of an MCP tool's result, not two.

    An MCP tool result holds the same data twice: `content` (as text) and
    `structuredContent` (as JSON), and ADK passes both to the model. ADK runs this
    callback after each tool call, before the model sees the result. If there's a
    structuredContent, the model gets only that: one search_scholar result went from
    7,898 tokens to about half. An error has no structuredContent, so it passes
    through unchanged, with its message in content.

    Returning None tells ADK to keep the result as it was; returning a dict replaces it.
    """
    if isinstance(tool_response, dict) and tool_response.get("structuredContent") is not None:
        return tool_response["structuredContent"]
    return None
