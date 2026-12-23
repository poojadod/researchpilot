"""The citation checker: Claude checks each cited claim against the paper's abstract.

It trusts nothing the writer says. It gets the review and its numbered sources, looks
every cited paper up itself through our Semantic Scholar and arXiv MCP servers, and
judges each claim only from that paper's title and abstract. It hands back one verdict
per claim and paper: supported, partial, unsupported, not_found or unchecked.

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
from typing import Any, Literal

from claude_agent_sdk import ClaudeAgentOptions, ProcessError, ResultMessage, query
from pydantic import BaseModel, Field, ValidationError

# The project folder: this file is checker/agent.py, one level below it. The Claude
# Code program runs from here, so `python -m servers.…` finds our servers.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Claude on Bedrock uses this AWS profile and region, like the rest of the project.
AWS_PROFILE = "default"
AWS_REGION = "us-east-1"

# Hard caps for one check. A turn is one Claude reply: about 1 lookup, a second lookup
# if Semantic Scholar has no abstract for an arXiv paper, then the verdicts (and a retry
# if Claude Code finds they don't fit the Verdicts shape).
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
# output_format adds this tool: Claude hands in its verdicts by calling it. Allowed by
# name, so the final answer is never stopped by a permission check.
ANSWER_TOOL = "StructuredOutput"

CHECKER_PROMPT = """\
You check the citations in a short literature review.
The message has the review and its numbered sources: [n], the paper's id and its title.
1. Call get_scholar_papers once, with the ids of all the sources.
2. If a paper comes back without an abstract and its id starts with arXiv:, look it up
   with get_arxiv_papers.
3. Give one verdict for each paper each sentence cites. Copy the claim from the review.
   If a sentence cites several papers for different parts, judge each paper only on its part.
4. Judge only from the paper's title and abstract, never from what you remember about it.

Verdicts:
- supported: the title or abstract says it, or something that directly implies it.
  Different wording is fine; the numbers, the direction (better or worse) and the scope
  must match.
- partial: the abstract backs part of the claim, but the claim goes further: broader
  ("for code" when the paper tested only Python), stronger ("proves" when it "suggests"),
  or with a detail or number the abstract doesn't have.
- unsupported: the abstract doesn't say it, or says something different or opposite.
  Being on the same topic isn't enough.
- not_found: the lookup listed the paper's id in not_found: it isn't a real paper.
- unchecked: the paper exists but has no abstract in either source, or the lookup failed,
  so the claim can't be judged. Don't guess.
Between two verdicts, pick the weaker one.
Give each verdict a one-line reason that points at what the abstract says or leaves out.
"""


class Verdict(BaseModel):
    """The checker's judgment of one claim against one cited paper."""

    n: int = Field(description="The paper's number in the sources, as cited: [n]")
    claim: str = Field(description="The claim, copied from the review")
    verdict: Literal["supported", "partial", "unsupported", "not_found", "unchecked"]
    reason: str = Field(description="One line: what the abstract says or leaves out")


class Verdicts(BaseModel):
    """Everything the checker hands back: one verdict per paper per citing sentence."""

    verdicts: list[Verdict]


# What Claude Code is told to reply with. It checks the reply against this JSON schema
# and asks Claude again if it doesn't fit; the reply arrives in ResultMessage.structured_output.
OUTPUT_FORMAT = {"type": "json_schema", "schema": Verdicts.model_json_schema()}


def checker_model() -> str:
    """The checker's model id, from CHECKER_MODEL in .env.

    A plain Claude id (claude-haiku-5-5) is called through Anthropic's API; a Bedrock id
    (global.anthropic.claude-haiku-5-5) through Amazon Bedrock. Refuses to run without
    one, rather than letting the SDK fall back to its default, Opus.
    """
    model = os.environ.get("CHECKER_MODEL", "").strip()
    if not model:
        raise RuntimeError("Set CHECKER_MODEL in .env: the SDK's Bedrock default is Opus.")
    return model


def uses_anthropic_api(model: str) -> bool:
    """True when the checker calls Claude through Anthropic's API, False for Bedrock."""
    return model.startswith("claude-")


def model_env(model: str) -> dict[str, str]:
    """The settings that send Claude Code to the checker's model, and nowhere else.

    Bedrock: our AWS profile and region. Anthropic's API: the key from ANTHROPIC_API_KEY,
    required, because without one Claude Code would fall back to your own Claude login and
    bill your subscription. Bedrock is switched off explicitly in that case, in case your
    shell has it on.
    """
    if not uses_anthropic_api(model):
        return {"CLAUDE_CODE_USE_BEDROCK": "1", "AWS_PROFILE": AWS_PROFILE, "AWS_REGION": AWS_REGION}
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Set ANTHROPIC_API_KEY in .env for an Anthropic API model "
            "(otherwise Claude Code would use your own Claude login)."
        )
    return {"CLAUDE_CODE_USE_BEDROCK": "0", "ANTHROPIC_API_KEY": key}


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

    - tools=[] turns off every built-in tool; allowed_tools lets the two lookups and
      the answer tool run without asking, and disallowed_tools blocks the two searches.
    - setting_sources=[] loads no settings files. By default the SDK loads all of them,
      including your own ~/.claude/settings.json with its hooks, and CLAUDE.md files.
    - env sends Claude Code to the checker's model only (model_env: Bedrock or Anthropic's
      API, never your own Claude login). ANTHROPIC_DEFAULT_HAIKU_MODEL
      makes its small background calls use the checker's model too,
      CLAUDE_CODE_MAX_RETRIES caps its retries of a failed model call, and
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC turns off telemetry and update checks.
    - system_prompt as a plain string replaces Claude Code's coding prompt entirely.
    - output_format makes the reply a Verdicts object instead of free text.
    """
    model = checker_model()
    return ClaudeAgentOptions(
        model=model,
        system_prompt=CHECKER_PROMPT,
        tools=[],
        mcp_servers=mcp_servers(),
        allowed_tools=[*LOOKUP_TOOLS, ANSWER_TOOL],
        disallowed_tools=SEARCH_TOOLS,
        setting_sources=[],
        max_turns=MAX_TURNS,
        max_budget_usd=MAX_BUDGET_USD,
        output_format=OUTPUT_FORMAT,
        cwd=PROJECT_ROOT,
        env=model_env(model) | {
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


def verdict_problems(verdicts: Verdicts, sources: list[dict[str, Any]]) -> list[str]:
    """What's wrong with a set of verdicts, as short lines; an empty list means nothing.

    Every source we sent was cited in the review, so each needs at least one verdict,
    and a verdict may only name a paper we sent.
    """
    sent = {source["n"] for source in sources}
    judged = {verdict.n for verdict in verdicts.verdicts}
    return [f"no verdict for [{n}]" for n in sorted(sent - judged)] + [
        f"a verdict for [{n}], a paper we didn't send" for n in sorted(judged - sent)
    ]


async def check_citations(review: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Check every cited claim in `review` against its source's title and abstract.

    Returns the verdicts as plain dicts (None if the run failed or they don't fit the
    Verdicts shape), any problems with them, and the run's details: whether it failed
    (read is_error: a failed model call still has stop "success"), why it stopped,
    Claude's text reply (the error message when it failed), turns and cost.
    """
    result = await ask_claude(checker_message(review, sources), checker_options())
    verdicts, problems = None, []
    if not result.is_error:
        try:
            checked = Verdicts.model_validate(result.structured_output)
        except ValidationError as error:
            problems = [f"the verdicts don't fit the Verdicts shape: {error.error_count()} errors"]
        else:
            verdicts = [verdict.model_dump() for verdict in checked.verdicts]
            problems = verdict_problems(checked, sources)
    return {
        "verdicts": verdicts,
        "problems": problems,
        "is_error": result.is_error,
        "stop": result.subtype,
        "reply": result.result,
        "turns": result.num_turns,
        "cost_usd": result.total_cost_usd,
    }
