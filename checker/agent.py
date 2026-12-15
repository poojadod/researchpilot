"""The citation checker: Claude checks each cited claim against the paper's abstract.

It trusts nothing the writer says. It gets the review and its numbered sources, looks
every cited paper up itself through our Semantic Scholar and arXiv MCP servers, and
judges each claim only from that paper's title and abstract.

It runs on the Claude Agent SDK. `query()` starts the Claude Code program that comes
inside the SDK as a child process. That program starts our two MCP servers (as ADK
does for the search agents), calls Claude on Amazon Bedrock, runs the tools Claude asks
for, and finally sends back one ResultMessage with the reply, the cost and the turns.

Locked down on purpose:
- No built-in tools (no Bash, files or web): only the two batch-lookup tools.
- None of your own Claude Code settings, hooks or CLAUDE.md files are loaded.
- The model always comes from CHECKER_MODEL: the SDK's Bedrock default is Opus, the
  most expensive model.
- Caps on turns and dollars per check.
"""

import os
import sys
from pathlib import Path
from typing import Any

from claude_agent_sdk import ClaudeAgentOptions, ProcessError, ResultMessage, query

# The project folder: this file is checker/agent.py, one level below it. The Claude
# Code program runs from here, so `python -m servers.…` finds our servers.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Claude on Bedrock uses this AWS profile and region, like the rest of the project.
AWS_PROFILE = "default"
AWS_REGION = "us-east-1"

# Hard caps for one check. A turn is one Claude reply: about 1 lookup, a second lookup
# if Semantic Scholar has no abstract for an arXiv paper, then the verdicts.
MAX_TURNS = 6
MAX_BUDGET_USD = 0.05

# How often Claude Code retries a failed model call. Its default is 10, with waits doubling
# up to about 40 s: about 2.5 minutes before it gives up. 3 waits about 4 s in all, enough
# for a brief "too busy" from Bedrock, and otherwise fails fast with a clear error.
MAX_MODEL_RETRIES = 3

# The SDK names an MCP tool mcp__<server name>__<tool name>; the server names are the
# keys in mcp_servers() below.
LOOKUP_TOOLS = ["mcp__scholar__get_scholar_papers", "mcp__arxiv__get_arxiv_papers"]
# The checker judges the papers it is given; it doesn't go looking for new ones.
SEARCH_TOOLS = ["mcp__scholar__search_scholar", "mcp__arxiv__search_arxiv"]

CHECKER_PROMPT = """\
You check the citations in a short literature review.
The message has the review and its numbered sources: [n], the paper's id and its title.
1. Call get_scholar_papers once, with the ids of all the sources.
2. If a paper comes back without an abstract and its id starts with arXiv:, look it up
   with get_arxiv_papers. An id listed in not_found doesn't exist.
3. For each sentence that cites [n], compare its claim with paper n's title and abstract.
   Judge only from the title and abstract, never from what you remember about the paper.
4. If a lookup fails, say which claims you could not check. Don't guess.
Reply with one line per cited claim: the claim, its [n], and whether the abstract
supports it.
"""


def checker_model() -> str:
    """The Bedrock model id for the checker, from CHECKER_MODEL in .env.

    Refuses to run without it, rather than letting the SDK fall back to Opus.
    """
    model = os.environ.get("CHECKER_MODEL", "").strip()
    if not model:
        raise RuntimeError("Set CHECKER_MODEL in .env: the SDK's Bedrock default is Opus.")
    return model


def mcp_servers() -> dict[str, dict[str, Any]]:
    """How the Claude Code program starts our two MCP servers, over stdio.

    The same servers the search agents use, started with the project's own Python
    (`sys.executable`). Each server gets only the variables listed here; S2_API_KEY is
    passed only when it's set.
    """
    scholar_env = {"S2_API_KEY": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
    return {
        "scholar": {
            "type": "stdio",
            "command": sys.executable,
            "args": ["-m", "servers.scholar_server"],
            "env": scholar_env,
        },
        "arxiv": {
            "type": "stdio",
            "command": sys.executable,
            "args": ["-m", "servers.arxiv_server"],
            "env": {},
        },
    }


def checker_options() -> ClaudeAgentOptions:
    """The checker's settings for the Claude Agent SDK.

    - tools=[] turns off every built-in tool; allowed_tools lets the two lookups run
      without asking, and disallowed_tools blocks the two searches.
    - setting_sources=[] loads no settings files. By default the SDK loads all of them,
      including your own ~/.claude/settings.json with its hooks, and CLAUDE.md files.
    - env sends Claude Code to Bedrock with our AWS profile. ANTHROPIC_DEFAULT_HAIKU_MODEL
      makes its small background calls use the checker's model too,
      CLAUDE_CODE_MAX_RETRIES caps its retries of a failed model call, and
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC turns off telemetry and update checks.
    - system_prompt as a plain string replaces Claude Code's coding prompt entirely.
    """
    model = checker_model()
    return ClaudeAgentOptions(
        model=model,
        system_prompt=CHECKER_PROMPT,
        tools=[],
        mcp_servers=mcp_servers(),
        allowed_tools=LOOKUP_TOOLS,
        disallowed_tools=SEARCH_TOOLS,
        setting_sources=[],
        max_turns=MAX_TURNS,
        max_budget_usd=MAX_BUDGET_USD,
        cwd=PROJECT_ROOT,
        env={
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "AWS_PROFILE": AWS_PROFILE,
            "AWS_REGION": AWS_REGION,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "CLAUDE_CODE_MAX_RETRIES": str(MAX_MODEL_RETRIES),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        },
    )


def checker_message(review: str, sources: list[dict[str, Any]]) -> str:
    """The message Claude gets: the review, then one line per source.

    `sources` is check_draft()'s list of cited papers: n, id, title, year, url.
    A line looks like: [3] arXiv:2101.00001 · Retrieval for code (2021)
    """
    lines = [
        f"[{source['n']}] {source['id']} · {source['title']} ({source.get('year') or 'n.d.'})"
        for source in sources
    ]
    return f"Review:\n{review}\n\nSources:\n" + "\n".join(lines)


async def ask_claude(prompt: str, options: ClaudeAgentOptions) -> ResultMessage:
    """Run one check through the Claude Agent SDK and return its final ResultMessage.

    The only function that starts Claude Code and calls Claude; tests replace it.

    When the model call fails (Bedrock refuses, or can't be reached), Claude Code first
    sends a ResultMessage with is_error=True and the error text, then exits with code 1,
    which the SDK raises as ProcessError. The result already says what went wrong, so it
    is returned instead of being lost in the exception.
    """
    result = None
    try:
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, ResultMessage):
                result = message
    except ProcessError:
        if result is None:
            raise
    if result is None:
        raise RuntimeError("Claude Code ended without a result.")
    return result


async def check_citations(review: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Check every cited claim in `review` against its source's abstract.

    Returns Claude's reply (plain text for now; step 3.4 turns it into verdicts), whether
    the run failed and why (for example "error_max_turns"), its turns and its cost.
    """
    result = await ask_claude(checker_message(review, sources), checker_options())
    return {
        "reply": result.result,
        "is_error": result.is_error,
        "stop": result.subtype,
        "turns": result.num_turns,
        "cost_usd": result.total_cost_usd,
    }
