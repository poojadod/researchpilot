"""The ResearchPilot pipeline: a Workflow of agents and one Python step.

`root_agent` is an ADK Workflow: a graph of steps (nodes) joined by arrows (edges).

    START -> planner -> search_1 ┐
                     -> search_2 ├-> wait_for_searches -> rank_papers -> (writer, step 2.7)
                     -> search_3 ┘

- planner (an LlmAgent) splits the question into 3 subtopics with 2 queries each and
  saves the plan in session state["plan"].
- search_1..3 (LlmAgents) run at the same time. Each reads its own subtopic from
  state["plan"], calls search_scholar for its 2 queries, and replies with the ids of
  the relevant papers.
- wait_for_searches (a JoinNode) waits until all three have replied.
- rank_papers (a plain Python function) keeps only ids that search_scholar really
  returned, sorts them by citation count and keeps the best ones.

Each agent talks to a Bedrock model through LiteLLM; the tools come from our MCP
servers (see tools.py).

Run the web UI from the project root, then open http://localhost:8000:
    uv run --env-file .env adk web agents
"""

import os
from collections.abc import Callable, Container, Iterator
from datetime import date
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.events import Event
from google.adk.models import LlmCapabilities
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import BaseTool, ToolContext
from google.adk.workflow import JoinNode, RetryConfig, Workflow
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from .tools import keep_structured_result, scholar_tools

# The most tokens one reply may use. gpt-oss "thinks" before it answers, and that
# thinking counts toward this cap too. 1,024 tokens cost at most about $0.0006 on
# gpt-oss-120b, so a runaway reply can't get expensive.
MAX_REPLY_TOKENS = 1024


class AnswerByToolLiteLlm(LiteLlm):
    """A LiteLlm that makes an agent with tools hand in its JSON answer as a tool call.

    An agent with both tools and an output_schema needs its final reply in the schema's
    shape. LiteLLM tells ADK that gpt-oss on Bedrock can do that in one reply, but in
    practice gpt-oss ignores the shape when it also has tools: a search agent replied in
    markdown, and the check failed.

    Reporting output_schema_and_tools=False makes ADK use its fallback instead: it gives
    the model one more tool, set_model_response, whose arguments are the schema, and
    tells the model to finish by calling it. Tool calls are something gpt-oss does
    reliably, and ADK checks the arguments against the schema.
    """

    @property
    def capabilities(self) -> LlmCapabilities:
        """What LiteLlm reports, except that JSON shape and tools can't share a reply."""
        reported = super().capabilities.model_dump()
        return LlmCapabilities(**reported | {"output_schema_and_tools": False})


def bedrock_model(role: str, *, answer_by_tool: bool = False) -> LiteLlm:
    """Build the model object for one role, such as "PLANNER_MODEL".

    The Bedrock model ID comes from that environment variable (set in .env), so moving
    a role from gpt-oss to Claude is a one-line .env change, not a code change.

    LiteLLM can call many providers; the "bedrock/" prefix tells it which one. It then
    signs the request with the AWS profile and region from the environment
    (AWS_PROFILE and AWS_REGION in .env), the same way the AWS CLI does.

    `answer_by_tool=True` is for agents with tools and an output_schema
    (see AnswerByToolLiteLlm).
    """
    model_id = os.environ.get(role)
    if not model_id:
        raise RuntimeError(
            f"{role} is not set. Start from the project root with "
            "`uv run --env-file .env ...`, or add it to .env."
        )
    model_class = AnswerByToolLiteLlm if answer_by_tool else LiteLlm
    return model_class(model=f"bedrock/{model_id}")


# --- The planner (step 2.5) ----------------------------------------------------------

# The planner's prompt, which you wrote. ADK would read {words} in braces as
# session-state placeholders, so prompts here must not contain braces.
PLANNER_PROMPT = """\
You plan research for a question about computer science.
Create a plan that splits the question into 3 subtopics, so the question can be researched in depth.
- The subtopics must not overlap each other, and together they must cover the whole question.
- For each subtopic, write 2 search queries of 2 to 5 key words each. Every word must
  appear in a paper for it to match, so keep queries short.
- Do not answer the question. Only plan.
"""


class Subtopic(BaseModel):
    """One part of the question, and the two searches that will research it."""

    title: str = Field(description="A short name for this subtopic.")
    queries: list[str] = Field(
        min_length=2, max_length=2, description="2 search queries of 2 to 5 key words each."
    )


class Plan(BaseModel):
    """The planner's reply: exactly 3 subtopics. ADK checks the reply against this shape."""

    subtopics: list[Subtopic] = Field(min_length=3, max_length=3)


planner = LlmAgent(
    name="planner",
    model=bedrock_model("PLANNER_MODEL"),
    description="Splits a research question into 3 subtopics, with 2 search queries each.",
    instruction=PLANNER_PROMPT,
    # The reply must be JSON in the shape of Plan. ADK sends the shape to the model and
    # checks the reply against it.
    output_schema=Plan,
    # ADK saves the checked plan in session state["plan"]; the search agents read it there.
    output_key="plan",
    generate_content_config=types.GenerateContentConfig(max_output_tokens=MAX_REPLY_TOKENS),
)


# --- The search agents (step 2.6) ----------------------------------------------------

# The search agents' prompt, which you wrote. search_prompt() below fills in {title} and
# {queries} with Python's str.format. ADK reads braces as state placeholders only in a
# prompt given as a plain string, not in one a function returns, so braces are fine here.
SEARCH_PROMPT = """\
You find research papers for one subtopic of a research question.
Question: {question}
Subtopic: {title}
Queries: {queries}
Goal: the {most} papers most relevant to this subtopic, as it applies to the question.
1. Call search_scholar for each query: 2 calls. Do not skip one.
   Use max_results {results} for every search.
2. A paper is relevant only if it is about this subtopic as it applies to the question,
   not if it only shares some words with it.
3. If fewer than {most} papers are relevant, call search_scholar again with other key
   words, at most {extra} more times.
4. Return the ids of the {most} most relevant papers (fewer if there aren't {most}),
   copied exactly from the tool results.
"""

# How many relevant papers each search agent aims for. rank_papers keeps the best 5.
MOST_PICKED = 8

# How many searches of its own an agent may add when the planned ones find too few.
EXTRA_SEARCHES = 2

# Papers per search. The model asked for 20 when free to choose; every model call re-reads
# all the results so far, so 10 halves the cost and still gives 20+ to pick 8 from.
RESULTS_PER_SEARCH = 10


class PickedPapers(BaseModel):
    """A search agent's reply: which of the papers it found are about its subtopic."""

    ids: list[str] = Field(
        description="Ids of the papers about this subtopic, copied exactly from the search results."
    )


def search_prompt(number: int) -> Callable[[ReadonlyContext], str]:
    """Build the prompt function for search agent `number` (1, 2 or 3).

    ADK calls the returned function just before each model call of that agent. It reads
    the planner's plan from session state and fills subtopic `number` into SEARCH_PROMPT,
    so all three agents share one prompt but each searches its own subtopic.

    The question comes from ctx.user_content, the user's message that started this run:
    the agent needs it to tell a paper about the subtopic *for this question* from one
    that only shares some words with it.
    """

    def prompt(ctx: ReadonlyContext) -> str:
        subtopic = ctx.state["plan"]["subtopics"][number - 1]
        queries = ", ".join(f'"{query}"' for query in subtopic["queries"])
        question = "".join(part.text or "" for part in ctx.user_content.parts or [])
        return SEARCH_PROMPT.format(
            question=question.strip(),
            title=subtopic["title"],
            queries=queries,
            most=MOST_PICKED,
            extra=EXTRA_SEARCHES,
            results=RESULTS_PER_SEARCH,
        )

    return prompt


# A search agent picks papers by thinking through every paper it was shown, and that
# thinking counts toward the reply cap. With 20 to 40 papers, the final reply used about
# 1,000 tokens, so 1,024 cut one agent off before it answered. 4,096 tokens cost at most
# about $0.0025 on gpt-oss-120b.
SEARCH_REPLY_TOKENS = 4096

# How many times a search agent is sent back to run a planned query it skipped. After
# that its answer is accepted as it is, so a model that won't comply can't loop forever.
MAX_SEND_BACKS = 2

# How the guard's answer starts, so the guard can count how often it has sent an agent back.
NOT_FINISHED = "Not finished"


def this_runs_events(ctx: ReadonlyContext, agent_name: str) -> Iterator[Event]:
    """The session events one agent produced in this run (one question).

    ADK keeps every model reply and tool result in the session as an event. Matching the
    run (invocation_id) and the agent (author) leaves out earlier questions and sibling agents.
    """
    for event in ctx.session.events:
        if event.invocation_id == ctx.invocation_id and event.author == agent_name:
            yield event


def query_words(query: str) -> frozenset[str]:
    """The words of a query, in lower case, so case, order and extra spaces don't matter."""
    return frozenset(query.casefold().split())


def require_planned_searches(
    number: int,
) -> Callable[[BaseTool, dict[str, Any], ToolContext], dict[str, str] | None]:
    """Build the before_tool_callback that makes search agent `number` run both planned queries.

    gpt-oss sometimes skips a planned query, even when the prompt says not to. ADK calls
    this callback before each of the agent's tool calls. It acts only on set_model_response,
    the agent's "I'm done" call. If a planned query hasn't been searched yet, the callback
    answers in the tool's place with an error naming it. The tool didn't run, so ADK
    doesn't save the answer, and the agent carries on: it runs the search, then answers again.
    """

    def guard(
        tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
    ) -> dict[str, str] | None:
        if tool.name != "set_model_response":
            return None  # None lets the tool run as usual
        events = list(this_runs_events(tool_context, tool_context.agent_name))
        searched = [
            query_words(str(call.args.get("query", "")))
            for event in events
            for call in event.get_function_calls()
            if call.name == "search_scholar" and call.args
        ]
        # A planned query counts as searched if some search used all of its words: the
        # agent may add a word, such as "decoding" to "GPU latency speculative".
        planned = tool_context.state["plan"]["subtopics"][number - 1]["queries"]
        missing = [
            query
            for query in planned
            if not any(query_words(query) <= words for words in searched)
        ]
        sent_back = sum(
            1
            for event in events
            for response in event.get_function_responses()
            if response.name == "set_model_response"
            and str((response.response or {}).get("error", "")).startswith(NOT_FINISHED)
        )
        if not missing or sent_back >= MAX_SEND_BACKS:
            return None
        queries = ", ".join(f'"{query}"' for query in missing)
        return {
            "error": f"{NOT_FINISHED}: you haven't searched for {queries} yet. Call "
            "search_scholar for each of them, then call set_model_response again "
            "with your final ids."
        }

    return guard


def search_agent(number: int) -> LlmAgent:
    """Build search agent `number` (1, 2 or 3), which researches subtopic `number`."""
    return LlmAgent(
        name=f"search_{number}",
        # Hands in its final ids by calling set_model_response (see AnswerByToolLiteLlm).
        model=bedrock_model("SEARCH_MODEL", answer_by_tool=True),
        description=f"Finds papers on subtopic {number} of the plan with search_scholar.",
        instruction=search_prompt(number),
        # The shared Semantic Scholar toolset (search_scholar and get_scholar_papers).
        # All three agents use this one object, so they share one server process and
        # its one-request-per-second rate limit.
        tools=[scholar_tools],
        # Sends the agent back if it tries to finish before searching both planned queries.
        before_tool_callback=require_planned_searches(number),
        # The model gets each search result once, not twice (see tools.py).
        after_tool_callback=keep_structured_result,
        # The final answer must be in the shape of PickedPapers.
        output_schema=PickedPapers,
        # If the answer still fails that check (say, plain text instead of the
        # set_model_response call), the Workflow runs this agent once more instead of
        # stopping every agent.
        retry_config=RetryConfig(max_attempts=2, exceptions=[ValidationError]),
        generate_content_config=types.GenerateContentConfig(max_output_tokens=SEARCH_REPLY_TOKENS),
    )


search_agents = [search_agent(number) for number in (1, 2, 3)]


# --- Ranking the papers (step 2.6) ---------------------------------------------------

# How many papers to keep for each subtopic, most cited first.
PAPERS_PER_SUBTOPIC = 5

# "Recent" means published this year or last year. Ranking by citations alone favours
# old papers, because new work hasn't had time to be cited yet.
RECENT_YEARS = 2


def papers_in_result(response: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the papers in one search_scholar result, as ADK stored it in the session.

    keep_structured_result has usually reduced the result to MCP's structured copy,
    {"result": [paper, ...]}. If it hasn't, the papers are one level down, under
    "structuredContent". An error result has neither, so it gives no papers.
    """
    structured = response.get("structuredContent", response)
    if not isinstance(structured, dict):
        return []
    papers = structured.get("result")
    return papers if isinstance(papers, list) else []


def found_papers(ctx: Context, agent_name: str) -> dict[str, dict[str, Any]]:
    """Every paper search_scholar returned to one search agent in this run, by id.

    Only this run's events from this agent count (see this_runs_events), so a paper from
    an earlier question or from a sibling agent can't sneak in.
    """
    papers: dict[str, dict[str, Any]] = {}
    for event in this_runs_events(ctx, agent_name):
        for response in event.get_function_responses():
            if response.name == "search_scholar" and isinstance(response.response, dict):
                for paper in papers_in_result(response.response):
                    papers[paper["id"]] = paper
    return papers


def rank(
    picked_ids: list[str],
    found: dict[str, dict[str, Any]],
    this_year: int,
    already_kept: Container[str] = frozenset(),
) -> tuple[list[dict[str, Any]], list[str]]:
    """Turn one agent's picked ids into its best papers. Plain Python, so tests can check it.

    1. Drop any id search_scholar didn't return: the model may only pick, not invent.
    2. Skip papers in `already_kept` (kept for an earlier subtopic), so the next-best
       paper moves up instead of the same paper appearing twice.
    3. Sort by citation count, most cited first, and keep the top PAPERS_PER_SUBTOPIC.
    4. If none of those is recent, add the most-cited recent paper, if there is one.

    Returns the papers kept and the ids dropped in step 1.
    """
    unique_ids = list(dict.fromkeys(picked_ids))
    dropped = [paper_id for paper_id in unique_ids if paper_id not in found]
    papers = [
        found[paper_id]
        for paper_id in unique_ids
        if paper_id in found and paper_id not in already_kept
    ]

    def citations(paper: dict[str, Any]) -> int:
        return paper.get("citation_count") or 0

    def is_recent(paper: dict[str, Any]) -> bool:
        return (paper.get("year") or 0) > this_year - RECENT_YEARS

    papers.sort(key=citations, reverse=True)
    kept = papers[:PAPERS_PER_SUBTOPIC]
    if not any(is_recent(paper) for paper in kept):
        recent = [paper for paper in papers[PAPERS_PER_SUBTOPIC:] if is_recent(paper)]
        if recent:
            kept.append(recent[0])  # already sorted, so this is the most cited
    return kept, dropped


def rank_papers(ctx: Context, node_input: dict[str, Any]) -> dict[str, Any]:
    """The Python step after the three search agents.

    `node_input` comes from wait_for_searches: each search agent's reply by name, such as
    {"search_1": {"ids": [...]}, ...}. For each subtopic in the plan, in order, this looks
    up the papers that agent's searches returned and keeps the best ones (see rank()).
    A paper kept for one subtopic is skipped for the later ones, so every paper appears
    once and the writer gets as many different papers as possible.
    """
    this_year = date.today().year
    kept_ids: set[str] = set()
    subtopics = []
    for number, subtopic in enumerate(ctx.state["plan"]["subtopics"], start=1):
        name = f"search_{number}"
        picked_ids = (node_input.get(name) or {}).get("ids", [])
        papers, dropped = rank(picked_ids, found_papers(ctx, name), this_year, kept_ids)
        kept_ids.update(paper["id"] for paper in papers)
        subtopics.append({"title": subtopic["title"], "papers": papers, "dropped_ids": dropped})
    return {"subtopics": subtopics}


# --- The pipeline adk web runs -------------------------------------------------------

# `adk web` looks for a variable with exactly this name.
root_agent = Workflow(
    name="researchpilot",
    description="Plans a research question, then searches each part at the same time.",
    # One chain of edges. A tuple fans out: the three search agents start together.
    # Without the JoinNode, rank_papers would run three times, once per search agent.
    edges=[
        (
            "START",
            planner,
            tuple(search_agents),
            JoinNode(name="wait_for_searches"),
            rank_papers,
        )
    ],
)
