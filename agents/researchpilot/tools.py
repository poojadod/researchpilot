"""The MCP toolsets: how the agents reach our arXiv and Semantic Scholar servers.

Each toolset is an MCP client. On first use it starts one of our servers as a child
process, runs the MCP handshake, and asks for the server's tools. After that, every
tool call the model asks for goes to that server over stdio (a pipe).

Each toolset is created exactly once, in this file, and every agent that needs papers
is handed these same objects. That matters because:
- ADK keeps one connection, and so one server process, per McpToolset object.
- Each server process has its own rate limiter. One arXiv server keeps us at one
  request every 3 seconds; three servers (one per search agent) would send three.
"""

import os
import sys
from pathlib import Path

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
# through Semantic Scholar's slower shared pool, and logs a warning.
scholar_tools = server_toolset("servers.scholar_server", env_names=("S2_API_KEY",))
