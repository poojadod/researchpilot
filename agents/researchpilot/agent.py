"""The ResearchPilot pipeline: a Workflow of agents and one Python step.

`root_agent` is an ADK Workflow: a graph of steps (nodes) joined by arrows (edges).

    START -> planner -> search_1           ┐
                     -> search_2           ├-> wait_for_searches -> rank_papers -> writer
                     -> search_3           │     -> check_draft -> citation_checker
                     -> search_foundations ┘     -> read_verdicts -> reviser -> length_check_1
                                                 -> cutter_1 -> length_check_2 -> cutter_2 -> final_review

- planner (an LlmAgent) names the question's main topic and splits the question into
  3 subtopics with 2 queries each, and saves the plan in session state["plan"].
- search_1..3 (LlmAgents) run at the same time. Each reads its own subtopic from
  state["plan"], calls search_scholar for its 2 queries, and replies with the ids of
  the relevant papers.
- search_foundations (an LlmAgent) runs beside them. It searches the main topic's
  most-cited papers with search_scholar_classics and keeps the ones that started the field.
- wait_for_searches (a JoinNode) waits until all four have replied.
- rank_papers (a plain Python function) keeps only ids the searches really returned,
  sorts them by citation count, keeps the best ones (foundational work first) and
  numbers them 1, 2, 3...
- writer (an LlmAgent, no tools) writes a 450-550 word review, citing papers as [n].
- check_draft (Python) counts the words, checks every [n] is one of our papers, and
  lists the sources the review cites.
- citation_checker (a RemoteA2aAgent) sends the review and its sources to our checker,
  a separate program reached over A2A (checker/server.py), which judges each claim
  against the cited paper's abstract.
- read_verdicts (Python) reads the checker's report and writes the reviser's message.
- reviser (an LlmAgent, no tools) keeps supported claims, narrows partial ones, softens
  unchecked ones and removes unsupported and not_found ones, and cuts a review that is
  over 600 words. It is skipped when there's nothing to fix.
- length_check_1/2 (Python) count the words. A review still over 600 words goes to the
  next cutter with the exact number of words to remove; a version cut too far (under 400
  words or 8 papers) is dropped for the one before it.
- cutter_1/2 (LlmAgents, no tools) remove whole sentences until the review is short
  enough. Skipped, with no model call, when it already is.
- final_review (Python) checks the review again and puts the report beside it.

Each agent talks to a Bedrock model through LiteLLM; the tools come from our MCP
servers (see tools.py).

Run the checker in one terminal and the web UI in another, both from the project root,
then open http://localhost:8000:
    uv run --env-file .env python -m checker.server
    uv run --env-file .env adk web agents
"""

import json
import logging
import os
import re
from collections.abc import Callable, Container, Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx
from a2a.client.client import ClientConfig
from a2a.client.client_factory import ClientFactory
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.events import Event
from google.adk.models import LlmCapabilities
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.adk.workflow import JoinNode, RetryConfig, Workflow
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from .tools import OnlyTheseTools, keep_structured_result, scholar_tools
from .tracing import start_tracing

# Warnings go through Python's logging, which adk web prints in its terminal.
log = logging.getLogger(__name__)

# Tracing to Langfuse, if it is set up in .env (see tracing.py). Started here, as the
# pipeline loads, so adk web runs are traced too; the benchmark labels each question.
start_tracing()

# The most tokens one reply may use. gpt-oss "thinks" before it answers, and that
# thinking counts toward this cap too. 2,048 tokens cost at most about $0.0012 on
# gpt-oss-120b, so a runaway reply can't get expensive.
MAX_REPLY_TOKENS = 2048

# How many times the planner may try for a valid plan. gpt-oss sometimes answers in
# markdown instead of the JSON shape (1 of 30 questions in step 4.6), and without a
# plan the whole question is lost; a planner call costs about $0.0002.
PLANNER_ATTEMPTS = 3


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


# --- Guards against broken model replies (step 4.6) ----------------------------------

# Bedrock accepts only these characters in a tool name. gpt-oss once sent a garbled name,
# and Bedrock then refused every later request that carried it in the history.
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")

# The search tools each agent sees (OnlyTheseTools) and may call. ADK adds
# set_model_response to the search agents itself, and every agent may call it.
TOOLS_FOR: dict[str, tuple[str, ...]] = {
    "search_1": ("search_scholar",),
    "search_2": ("search_scholar",),
    "search_3": ("search_scholar",),
    "search_foundations": ("search_scholar_classics",),
    "single_agent": ("search_scholar", "search_scholar_classics"),
}
ANSWER_TOOL = "set_model_response"


def allowed_tool_for(agent_name: str, name: str) -> str:
    """The tool a garbled call most likely meant, among the ones this agent may use.

    `name` is the garbled name's valid start. Kept if the agent may use it; otherwise the
    agent's only tool that starts with it ("search_scholar" for search_foundations is
    search_scholar_classics), or the agent's only search tool. Failing that, kept as it is,
    and ADK tells the model the tool doesn't exist.
    """
    tools = TOOLS_FOR.get(agent_name, ())
    if name in (*tools, ANSWER_TOOL):
        return name
    starting = [tool for tool in tools if name and tool.startswith(name)]
    if len(starting) == 1:
        return starting[0]
    if len(tools) == 1:
        return tools[0]
    return name or "unknown_tool"


class EmptyReply(Exception):
    """A model reply with no text and no tool call: nothing for the step to pass on."""


def reply_summary(llm_response: LlmResponse) -> str:
    """Why a reply ended and what it held, for the log: finish reason, tokens, and each part."""
    usage = llm_response.usage_metadata
    parts = llm_response.content.parts if llm_response.content and llm_response.content.parts else []
    kinds = [("thought" if part.thought else "text") + f" {len(part.text or '')} chars" for part in parts]
    return (f"finish={llm_response.finish_reason}, error={llm_response.error_code}, "
            f"tokens out={usage.candidates_token_count if usage else None}, "
            f"thinking={getattr(usage, 'thoughts_token_count', None) if usage else None}, parts={kinds or 'none'}")


def repair_tool_names(callback_context: Context, llm_response: LlmResponse) -> None:
    """after_model_callback: fix a garbled tool name before ADK runs the call or saves it.

    gpt-oss sometimes leaks its own message markers into the name:
    "search_scholar<|channel|>commentary". This keeps the name's first run of allowed
    characters, then maps it to a tool this agent may use (allowed_tool_for). Fixing it
    here, before the reply is saved, matters: a saved bad name would be sent back to
    Bedrock with every later request, and each would fail. Changes the reply in place and
    returns None, so other callbacks still run.
    """
    parts = llm_response.content.parts if llm_response.content and llm_response.content.parts else []
    for part in parts:
        call = part.function_call
        if call and call.name and not TOOL_NAME.fullmatch(call.name):
            start = TOOL_NAME.match(call.name)
            fixed = allowed_tool_for(callback_context.agent_name, start.group(0) if start else "")
            log.warning("%s sent a garbled tool name %r; using %r.", callback_context.agent_name, call.name, fixed)
            call.name = fixed


def retry_empty_reply(callback_context: Context, llm_response: LlmResponse) -> None:
    """after_model_callback: raise EmptyReply when a reply has no text and no tool call.

    gpt-oss sometimes ends a reply with only its thinking (3 of 30 questions in step 4.6,
    even with 8,192 tokens of room). The log caught one: finish reason STOP after 282
    tokens, 249 of them thinking, and no text. So the model simply stopped, it didn't run
    out of room; asking again works. The error makes the Workflow run the step again (its
    retry_config), and the log line records why the reply ended.
    """
    parts = llm_response.content.parts if llm_response.content and llm_response.content.parts else []
    if any(part.function_call for part in parts) or any((part.text or "").strip() and not part.thought for part in parts):
        return
    summary = reply_summary(llm_response)
    log.warning("%s sent an empty reply (%s); running it again.", callback_context.agent_name, summary)
    raise EmptyReply(f"{callback_context.agent_name}: {summary}")


# How many times a step may run when its reply comes back empty (see retry_empty_reply).
EMPTY_REPLY_ATTEMPTS = 3


# --- The planner (step 2.5) ----------------------------------------------------------

# The planner's prompt, which you wrote. ADK would read {words} in braces as
# session-state placeholders, so prompts here must not contain braces.
PLANNER_PROMPT = """\
You plan research for a question about computer science.
Create a plan that splits the question into 3 subtopics, so the question can be researched in depth.
- The subtopics must not overlap each other, and together they must cover the whole question.
- For each subtopic, write 2 search queries of 2 to 5 key words each. Every word must
  appear in a paper for it to match, so keep queries short.
- Also name the question's main topic: the exact phrase papers use for it, 1 to 4 words,
  such as "speculative decoding". It is used to find the papers that started the field.
- Do not answer the question. Only plan.
- Reply with only the JSON object: no markdown, no headings, no explanation.
"""


class Subtopic(BaseModel):
    """One part of the question, and the two searches that will research it."""

    title: str = Field(description="A short name for this subtopic.")
    queries: list[str] = Field(
        min_length=2, max_length=2, description="2 search queries of 2 to 5 key words each."
    )


class Plan(BaseModel):
    """The planner's reply: the main topic and exactly 3 subtopics. ADK checks the reply against this shape."""

    topic: str = Field(
        description="The question's main topic, as the exact phrase papers use: 1 to 4 words."
    )
    subtopics: list[Subtopic] = Field(min_length=3, max_length=3)


planner = LlmAgent(
    name="planner",
    model=bedrock_model("PLANNER_MODEL"),
    description="Names the main topic and splits the question into 3 subtopics, with 2 search queries each.",
    instruction=PLANNER_PROMPT,
    # The reply must be JSON in the shape of Plan. ADK sends the shape to the model and
    # checks the reply against it.
    output_schema=Plan,
    # ADK saves the checked plan in session state["plan"]; the search agents read it there.
    output_key="plan",
    generate_content_config=types.GenerateContentConfig(max_output_tokens=MAX_REPLY_TOKENS),
    # A reply that isn't a valid Plan raises ValidationError, and an empty one (only
    # thinking, no text: it gave no plan and no error in step 5.6) raises EmptyReply;
    # either way ADK runs the planner again.
    after_model_callback=retry_empty_reply,
    retry_config=RetryConfig(max_attempts=PLANNER_ATTEMPTS, exceptions=[ValidationError, EmptyReply]),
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


def the_question(ctx: ReadonlyContext) -> str:
    """The user's question: the first message of this run, the one the user typed.

    Inside a Workflow, ctx.user_content is each step's own input (for a search agent,
    the planner's plan; for the writer, the numbered papers), so it can't be used here.
    The Workflow adds those inputs to the session later in the run, so the first
    "user" event of this run is always the user's own message.
    """
    for event in ctx.session.events:
        if event.invocation_id == ctx.invocation_id and event.author == "user" and event.content:
            return "".join(part.text or "" for part in event.content.parts or []).strip()
    return ""


def search_prompt(number: int) -> Callable[[ReadonlyContext], str]:
    """Build the prompt function for search agent `number` (1, 2 or 3).

    ADK calls the returned function just before each model call of that agent. It reads
    the planner's plan from session state and fills subtopic `number` into SEARCH_PROMPT,
    so all three agents share one prompt but each searches its own subtopic.

    The question comes from the_question(): the agent needs it to tell a paper about
    the subtopic *for this question* from one that only shares some words with it.
    """

    def prompt(ctx: ReadonlyContext) -> str:
        subtopic = ctx.state["plan"]["subtopics"][number - 1]
        queries = ", ".join(f'"{query}"' for query in subtopic["queries"])
        return SEARCH_PROMPT.format(
            question=the_question(ctx),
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

# How the guard's answer to a repeated search starts. The step 5.6 traces showed agents
# making the same search again ("ReAct" twice, "GLUE benchmark" three times), which
# returns the same papers and used up the limit, so a missing classic was then refused.
# A repeat is refused and doesn't count toward the limit.
ALREADY_SEARCHED = "Already searched"

# The most searches one agent may make: its 2 planned queries plus EXTRA_SEARCHES.
MAX_SEARCHES = 2 + EXTRA_SEARCHES

# The tools a search agent may use. get_scholar_papers is in the shared toolset too, but
# search results already have every field, so looking papers up again only costs turns.
ALLOWED_TOOLS = {"search_scholar", "set_model_response"}

# The tools whose results hold papers: the plain search, and the most-cited search the
# foundations agent uses.
SEARCH_TOOLS = {"search_scholar", "search_scholar_classics"}


@dataclass(frozen=True)
class SearchJob:
    """What one search agent's guard enforces: its tool, its limit and its planned searches.

    tool:     the one search tool it may call (besides set_model_response).
    arg:      that tool's argument holding the query.
    limit:    the most searches it may make.
    planned:  reads its planned queries from session state; each must be searched once.
    """

    tool: str
    arg: str
    limit: int
    planned: Callable[[dict[str, Any]], list[str]]


def subtopic_job(number: int) -> SearchJob:
    """The job of search agent `number`: search_scholar, its subtopic's 2 queries first."""
    return SearchJob(
        tool="search_scholar",
        arg="query",
        limit=MAX_SEARCHES,
        planned=lambda state: state["plan"]["subtopics"][number - 1]["queries"],
    )

# The most model calls one search agent may make. A normal run takes 3 to 5 (search,
# search, answer, maybe a send-back). One agent once made 18, re-reading every result
# each time: 664,000 tokens, about $0.10 for one subtopic.
MAX_MODEL_CALLS = 8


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


def search_rules(
    job: int | SearchJob,
) -> Callable[[BaseTool, dict[str, Any], ToolContext], dict[str, str] | None]:
    """Build the before_tool_callback that keeps a search agent to its job.

    `job` is a SearchJob, or a subtopic number (1, 2 or 3) for that search agent's job.
    The rules below are written for a subtopic agent; the foundations agent has the
    same four, with search_scholar_classics, its own limit and its one planned topic.

    ADK calls it before each of the agent's tool calls. Returning a dict answers in the
    tool's place: the tool doesn't run, and the model reads the dict as the result.
    Returning None lets the tool run as usual. Four rules:

    1. Only search_scholar and set_model_response (ALLOWED_TOOLS).
    2. No repeated search: a query with the same words as an earlier search that ran is
       refused ("Already searched"), and the refusal doesn't count as a search.
    3. At most MAX_SEARCHES searches. After that: "Search limit reached, answer now."
    4. Before set_model_response, the agent's "I'm done" call, both planned queries must
       have been searched: gpt-oss sometimes skips one, whatever the prompt says. If one
       is missing, the answer names it. The tool didn't run, so ADK doesn't save the
       answer, and the agent carries on: it searches, then answers again. After
       MAX_SEND_BACKS of these, the answer is accepted as it is.
    """

    if isinstance(job, int):
        job = subtopic_job(job)

    def guard(
        tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
    ) -> dict[str, str] | None:
        if tool.name not in {job.tool, "set_model_response"}:
            return {"error": f"Use only {job.tool} and set_model_response here, not {tool.name}."}
        events = list(this_runs_events(tool_context, tool_context.agent_name))
        if tool.name == job.tool:
            # The searches that ran: each has a result with its call's id. A refused repeat
            # has a result too, so it is left out. The call being checked has no result yet.
            ran = [
                response
                for event in events
                for response in event.get_function_responses()
                if response.name == job.tool
                and not str((response.response or {}).get("error", "")).startswith(ALREADY_SEARCHED)
            ]
            ran_ids = {response.id for response in ran if response.id}
            earlier = {
                query_words(str(call.args.get(job.arg, "")))
                for event in events
                for call in event.get_function_calls()
                if call.name == job.tool and call.id in ran_ids and call.args
            }
            query = str(args.get(job.arg, ""))
            if query_words(query) in earlier:
                return {
                    "error": f'{ALREADY_SEARCHED}: you already searched for "{query.strip()}", '
                    "and the same search returns the same papers. This doesn't count toward "
                    "your limit. Search for something different, or call set_model_response "
                    "with your final ids."
                }
            done = len(ran)
            if done >= job.limit:
                return {
                    "error": f"Search limit reached: you have made {done} searches. "
                    "Call set_model_response now with your final ids."
                }
            return None
        searched = [
            query_words(str(call.args.get(job.arg, "")))
            for event in events
            for call in event.get_function_calls()
            if call.name == job.tool and call.args
        ]
        # A planned query counts as searched if some search used all of its words: the
        # agent may add a word, such as "decoding" to "GPU latency speculative".
        planned = job.planned(tool_context.state)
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
            f"{job.tool} for each of them, then call set_model_response again "
            "with your final ids."
        }

    return guard


def stop_when_too_long(callback_context: Context, llm_request: LlmRequest) -> LlmResponse | None:
    """before_model_callback: stop a search agent once it has made MAX_MODEL_CALLS.

    ADK calls it before each of the agent's model calls; returning a reply skips the call
    and uses that reply instead. Below the limit it returns None. At the limit, the reply
    is a final answer handing in every paper the agent's searches found, and
    rank_papers sorts them by citations as usual. So a confused agent costs at most
    MAX_MODEL_CALLS calls, and its subtopic still gets papers.
    """
    name = callback_context.agent_name
    calls = sum(
        1
        for event in this_runs_events(callback_context, name)
        if event.content and event.content.role == "model"
    )
    if calls < MAX_MODEL_CALLS:
        return None
    found = list(found_papers(callback_context, name))
    log.warning("%s stopped after %d model calls; handing in all %d papers found", name, calls, len(found))
    answer = types.Part(text=json.dumps({"ids": found}))
    return LlmResponse(content=types.Content(role="model", parts=[answer]))


def search_agent(number: int) -> LlmAgent:
    """Build search agent `number` (1, 2 or 3), which researches subtopic `number`."""
    return LlmAgent(
        name=f"search_{number}",
        # Hands in its final ids by calling set_model_response (see AnswerByToolLiteLlm).
        model=bedrock_model("SEARCH_MODEL", answer_by_tool=True),
        description=f"Finds papers on subtopic {number} of the plan with search_scholar.",
        instruction=search_prompt(number),
        # Only search_scholar, from the shared Semantic Scholar toolset: all the agents
        # share its one server process and its one-request-per-second rate limit.
        tools=[OnlyTheseTools(scholar_tools, TOOLS_FOR[f"search_{number}"])],
        # Keeps the agent to its tools, its search limit and its planned queries.
        before_tool_callback=search_rules(number),
        # Stops an agent that keeps going, handing in what it found.
        before_model_callback=stop_when_too_long,
        # The model gets each search result once, not twice (see tools.py).
        after_tool_callback=keep_structured_result,
        # A garbled tool name is fixed before it is run or saved.
        after_model_callback=repair_tool_names,
        # The final answer must be in the shape of PickedPapers.
        output_schema=PickedPapers,
        # If the answer still fails that check (say, plain text instead of the
        # set_model_response call), the Workflow runs this agent once more instead of
        # stopping every agent.
        retry_config=RetryConfig(max_attempts=2, exceptions=[ValidationError]),
        generate_content_config=types.GenerateContentConfig(max_output_tokens=SEARCH_REPLY_TOKENS),
    )


search_agents = [search_agent(number) for number in (1, 2, 3)]


# --- The foundations search agent (step 4.5) -------------------------------------------

# The subtopic searches rank papers by how well their words match, so recent papers win
# and the papers that started a field are missed: on mixture of experts, the pipeline
# found none of Shazeer 2017, GShard, Switch Transformers or Mixtral (step 4.5). This
# agent searches the planner's main topic by citation count, then keeps the papers that
# started or defined the field. rank_papers puts them first, as "Foundational work".
FOUNDATIONS = "search_foundations"
FOUNDATIONS_TITLE = "Foundational work"

FOUNDATIONS_PROMPT = """\
You find the papers that started or defined the field behind a research question.
Question: {question}
Main topic: {topic}
1. Call search_scholar_classics with the topic "{topic}" and max_results {results}.
2. Keep a paper only if it introduced, defined or is a best-known example of an idea
   the question asks about. Skip papers that only mention the topic in passing, such as
   the technical report of a model that happens to use it.
3. If fewer than {most} papers are kept, or a landmark paper you know of is missing, call
   search_scholar_classics again, with another name papers use for the topic or with the
   name of that paper, model or benchmark, at most {extra} more times.
4. Return the ids of the papers you kept (at most {most}), copied exactly from the tool results.
"""

# How many most-cited papers one search returns. 15 found all 4 classics for mixture of
# experts; the off-topic ones among them (technical reports) are for the agent to skip.
CLASSICS_PER_SEARCH = 15

# How many more classics searches search_foundations may make after its planned topic.
# The traces in step 5.6 showed it trying to fetch missing classics by name (Toolformer,
# MMLU, REALM, GPT-1) and being refused at 3 searches in all, so it gets 5.
FOUNDATIONS_EXTRA_SEARCHES = 4

FOUNDATIONS_JOB = SearchJob(
    tool="search_scholar_classics",
    arg="topic",
    limit=1 + FOUNDATIONS_EXTRA_SEARCHES,
    planned=lambda state: [state["plan"]["topic"]],
)


def foundations_prompt(ctx: ReadonlyContext) -> str:
    """The foundations agent's prompt, with the question and the planner's main topic."""
    return FOUNDATIONS_PROMPT.format(
        question=the_question(ctx),
        topic=ctx.state["plan"]["topic"],
        results=CLASSICS_PER_SEARCH,
        most=MOST_PICKED,
        extra=FOUNDATIONS_EXTRA_SEARCHES,
    )


# Built like a subtopic search agent: same model, guard, stop and answer shape.
foundations_agent = LlmAgent(
    name=FOUNDATIONS,
    model=bedrock_model("SEARCH_MODEL", answer_by_tool=True),
    description="Finds the papers that started the field, with search_scholar_classics.",
    instruction=foundations_prompt,
    tools=[OnlyTheseTools(scholar_tools, TOOLS_FOR[FOUNDATIONS])],
    before_tool_callback=search_rules(FOUNDATIONS_JOB),
    before_model_callback=stop_when_too_long,
    after_tool_callback=keep_structured_result,
    after_model_callback=repair_tool_names,
    output_schema=PickedPapers,
    retry_config=RetryConfig(max_attempts=2, exceptions=[ValidationError]),
    generate_content_config=types.GenerateContentConfig(max_output_tokens=SEARCH_REPLY_TOKENS),
)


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
    """Every paper a search tool returned to one search agent in this run, by id.

    Only this run's events from this agent count (see this_runs_events), so a paper from
    an earlier question or from a sibling agent can't sneak in.
    """
    papers: dict[str, dict[str, Any]] = {}
    for event in this_runs_events(ctx, agent_name):
        for response in event.get_function_responses():
            if response.name in SEARCH_TOOLS and isinstance(response.response, dict):
                for paper in papers_in_result(response.response):
                    papers[paper["id"]] = paper
    return papers


def rank(
    picked_ids: list[str],
    found: dict[str, dict[str, Any]],
    this_year: int,
    already_kept: Container[str] = frozenset(),
    add_recent: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Turn one agent's picked ids into its best papers. Plain Python, so tests can check it.

    1. Drop any id search_scholar didn't return: the model may only pick, not invent.
    2. Skip papers in `already_kept` (kept for an earlier subtopic), so the next-best
       paper moves up instead of the same paper appearing twice.
    3. Sort by citation count, most cited first, and keep the top PAPERS_PER_SUBTOPIC.
    4. If none of those is recent, add the most-cited recent paper, if there is one
       (unless add_recent is False: foundational work is old on purpose).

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
    if add_recent and not any(is_recent(paper) for paper in kept):
        recent = [paper for paper in papers[PAPERS_PER_SUBTOPIC:] if is_recent(paper)]
        if recent:
            kept.append(recent[0])  # already sorted, so this is the most cited
    return kept, dropped


def rank_papers(ctx: Context, node_input: dict[str, Any]) -> str:
    """The Python step after the three search agents.

    `node_input` comes from wait_for_searches: each search agent's reply by name, such as
    {"search_1": {"ids": [...]}, ...}. For the foundational work, then each subtopic in the
    plan, this looks up the papers that agent's searches returned and keeps the best ones
    (see rank()).
    A paper kept for one subtopic is skipped for the later ones, so every paper appears
    once and the writer gets as many different papers as possible.

    Then it numbers the kept papers 1, 2, 3... across all subtopics and saves them in
    state["sources"], where check_draft looks the numbers up. Ids the model made up go
    in state["dropped_ids"]. It returns the numbered list as text: that text is the
    writer's input, so the writer cites [n] and never has to copy an id.
    """
    this_year = date.today().year
    kept_ids: set[str] = set()
    sources: list[dict[str, Any]] = []
    dropped_ids: list[str] = []
    # Foundational work first, so a classic a subtopic agent also found is kept there.
    groups = [(FOUNDATIONS, FOUNDATIONS_TITLE, False)] + [
        (f"search_{number}", subtopic["title"], True)
        for number, subtopic in enumerate(ctx.state["plan"]["subtopics"], start=1)
    ]
    for name, title, add_recent in groups:
        picked_ids = (node_input.get(name) or {}).get("ids", [])
        papers, dropped = rank(picked_ids, found_papers(ctx, name), this_year, kept_ids, add_recent)
        kept_ids.update(paper["id"] for paper in papers)
        dropped_ids += dropped
        for paper in papers:
            sources.append({"n": len(sources) + 1, "subtopic": title, **paper})
    ctx.state["sources"] = sources
    ctx.state["dropped_ids"] = dropped_ids
    return papers_for_writer(sources)


def papers_for_writer(sources: list[dict[str, Any]]) -> str:
    """The numbered papers as plain text, grouped by subtopic, for the writer to read.

        Subtopic: Fundamentals of speculative decoding
        [1] Fast Inference from Transformers via Speculative Decoding (2022, 2651 citations)
        Abstract: ...
    """
    lines: list[str] = []
    for source in sources:
        if not lines or source["subtopic"] != sources[source["n"] - 2]["subtopic"]:
            lines += ["", f"Subtopic: {source['subtopic']}"]
        lines.append(
            f"[{source['n']}] {source['title']} "
            f"({source.get('year') or 'year unknown'}, {source.get('citation_count') or 0} citations)"
        )
        lines.append(f"Abstract: {source.get('abstract') or '(no abstract)'}")
    return "\n".join(lines).strip()


# --- The writer (step 2.7) -----------------------------------------------------------

# The writer's prompt, which you approved. writer_prompt() fills in the question; the
# numbered papers arrive as the writer's input, from rank_papers.
WRITER_PROMPT = """\
You write a short literature review that answers a research question.
Question: {question}
The papers are in the message below, numbered and grouped: foundational work first, then
one group per subtopic.
- Write 450 to 550 words in total, never more: one opening sentence, then one paragraph
  per group, the paragraphs of about equal length.
- Cite a paper as [n], using its number. If an important paper is missing from the
  list, cite it too, numbering it after the last paper in the list.
- Cite at least 8 different papers.
- Claim only what a paper's title or abstract says, in its own terms. Don't add praise
  or rankings it doesn't make ("dominant", "state of the art", "strong performance"),
  or numbers it doesn't give.
- Put each [n] right after the words that paper supports, so no paper is credited with
  another paper's findings.
"""

# 600 words is about 800 tokens, plus gpt-oss's thinking. 4,096 tokens cost at most
# about $0.0025 on gpt-oss-120b.
WRITER_REPLY_TOKENS = 8192


def writer_prompt(ctx: ReadonlyContext) -> str:
    """The writer's prompt with this run's question filled in."""
    return WRITER_PROMPT.format(question=the_question(ctx))


writer = LlmAgent(
    name="writer",
    model=bedrock_model("WRITER_MODEL"),
    description="Writes a 400-600 word review of the ranked papers, citing them as [n].",
    instruction=writer_prompt,
    # Only this step's input (the numbered papers), not the whole conversation: the
    # plan and the raw search results would add thousands of tokens it doesn't need.
    include_contents="none",
    # No output_schema: the reply is the review itself, as plain text. check_draft
    # builds the structured result, so 600 words never have to be wrapped in JSON.
    generate_content_config=types.GenerateContentConfig(max_output_tokens=WRITER_REPLY_TOKENS),
    # A reply with no text is logged and the writer runs again.
    after_model_callback=retry_empty_reply,
    retry_config=RetryConfig(max_attempts=EMPTY_REPLY_ATTEMPTS, exceptions=[EmptyReply]),
)


# --- Checking the draft (step 2.7) ---------------------------------------------------

# The rules a draft must meet (Phase 2 is done when a test question meets them all).
MIN_WORDS, MAX_WORDS = 400, 600
MIN_PAPERS_CITED = 8

# A citation in the review: [3], [3, 5], [3; 5] or a range such as [6-8] or [6–8].
CITATION = re.compile(r"\[(\d+(?:\s*[,;–-]\s*\d+)*)\]")
# gpt-oss sometimes writes citations its own way: 【3】, 【3†source】 or full-width ［3］.
OTHER_CITATION = re.compile(r"[【［]\s*(\d+(?:\s*[,;–-]\s*\d+)*)[^】］\]\n]*[】］]")


def normalize_citations(text: str) -> str:
    """Turn every 【3】-style citation into a plain [3], so the checks and the checker see it.

    Without this, a review citing 【1】…【15】 counted as citing nothing (found in step 4.5).
    """
    return OTHER_CITATION.sub(lambda m: f"[{m.group(1)}]", text)


def cited_numbers(review: str) -> list[int]:
    """Every paper number the review cites, once each, in the order first cited."""
    numbers: list[int] = []
    for group in CITATION.findall(review):
        for part in re.split(r"\s*[,;]\s*", group):
            if span := re.fullmatch(r"(\d+)\s*[–-]\s*(\d+)", part):
                first, last = int(span[1]), int(span[2])
                # A range such as [6-8] cites 6, 7 and 8. A backwards or huge one is
                # read as its two ends, so a typo can't cite hundreds of papers.
                if first <= last <= first + 20:
                    numbers += range(first, last + 1)
                else:
                    numbers += [first, last]
            else:
                numbers.append(int(part))
    return list(dict.fromkeys(numbers))


def count_words(review: str) -> int:
    """The review's words, without the [n] markers.

    Removing a marker can leave punctuation on its own ("one [1]." becomes "one ."),
    so only pieces with a letter or a digit count as words.
    """
    return sum(any(c.isalnum() for c in piece) for piece in CITATION.sub("", review).split())


def draft_checks(review: str, all_sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Check a review against the rules, and list the sources it cites.

    Each [n] is looked up in `all_sources` (rank_papers' numbered papers). A number that
    isn't there is reported in unknown_citations. Words are counted without the [n]
    markers. Used on the writer's draft (check_draft) and on the revision (final_review).
    """
    review = review.strip()
    sources = {source["n"]: source for source in all_sources}
    numbers = cited_numbers(review)
    unknown = [n for n in numbers if n not in sources]
    cited = [sources[n] for n in sorted(n for n in numbers if n in sources)]
    words = count_words(review)
    return {
        "review": review,
        "sources": [
            {key: source.get(key) for key in ("n", "id", "title", "year", "url")}
            for source in cited
        ],
        "words": words,
        "papers_cited": len(cited),
        "unknown_citations": unknown,
        "checks": {
            f"{MIN_WORDS}-{MAX_WORDS} words": MIN_WORDS <= words <= MAX_WORDS,
            f"at least {MIN_PAPERS_CITED} papers cited": len(cited) >= MIN_PAPERS_CITED,
            "every [n] is a paper we found": not unknown,
        },
    }


def check_draft(ctx: Context, node_input: str) -> dict[str, Any]:
    """Check the writer's review (`node_input`, plain text) with draft_checks.

    The result is also saved in state["draft"]: the citation checker sends its review and
    sources from there, and the reviser and final_review read it.
    """
    draft = draft_checks(normalize_citations(node_input), ctx.state["sources"])
    ctx.state["draft"] = draft
    return draft


# --- The citation checker, a separate program reached over A2A ------------------------

# Where the checker's server is. It runs on its own (checker/server.py), started in
# another terminal. In Phase 7 it moves to AgentCore, and only this setting changes.
CHECKER_URL = os.environ.get("CHECKER_URL", "http://localhost:9000").rstrip("/")
CHECKER_NAME = "citation_checker"

# How long to wait for one check: Claude's turns plus its paper lookups, which may
# retry a busy Semantic Scholar. The same as RemoteA2aAgent's own default.
CHECKER_TIMEOUT_SECONDS = 600.0


def send_draft_only(
    ctx: InvocationContext, agent_name: str, to_a2a_part: Callable[[types.Part], Any]
) -> tuple[list[Any], str | None]:
    """The checker's context_builder: what RemoteA2aAgent sends it (D32).

    Without this, RemoteA2aAgent ignores the step before it and sends the session's
    history instead: the plan, every search result and the review. This sends one text
    part holding only the review and its cited sources, as JSON, the shape the checker's
    server expects. `to_a2a_part` is ADK's converter from a genai Part to an A2A part.
    Returns (the message's parts, context id); no context id, so every check starts fresh.
    """
    draft = ctx.session.state["draft"]
    message = {"review": draft["review"], "sources": draft["sources"]}
    parts = to_a2a_part(types.Part(text=json.dumps(message)))
    return (parts if isinstance(parts, list) else [parts]), None


# The checker, as a step in our Workflow. It has no model of its own: it reads the
# checker's agent card, sends the draft over A2A and hands the reply to the next step.
# streaming=False: one finished reply. With streaming on (a2a-sdk 1.x's default), every
# piece is marked "working" and ADK passes nothing to the next step (D32). Our own HTTP
# client replaces ADK's, so it carries the timeout.
citation_checker = RemoteA2aAgent(
    name=CHECKER_NAME,
    description="Checks every citation in the review against the cited paper's abstract.",
    agent_card=f"{CHECKER_URL}/.well-known/agent-card.json",
    context_builder=send_draft_only,
    a2a_client_factory=ClientFactory(
        ClientConfig(httpx_client=httpx.AsyncClient(timeout=CHECKER_TIMEOUT_SECONDS), streaming=False)
    ),
)

NOT_CHECKED = (
    f"The checker sent no reply. Is its server running at {CHECKER_URL}? "
    "Start it with: uv run --env-file .env python -m checker.server"
)


# A review over MAX_WORDS goes to the reviser to be cut to this many words, the writer's
# own target, which leaves room below the limit. The writer went over on 2 of 5
# questions (685 and 628 words) in step 4.5, whatever its prompt said.
CUT_TO_WORDS = 550

# The reviser's claim list when the checker sent no verdicts. Without this, gpt-oss read
# an empty list as "every claim is unchecked" and softened them all with "may" (step 4.6).
NO_VERDICTS = "(none: the checker sent no verdicts, so leave every claim's wording as it is)"


def too_long(draft: dict[str, Any]) -> bool:
    """Whether the draft has more words than the rules allow."""
    return draft.get("words", 0) > MAX_WORDS


def revision_message(review: str, verdicts: list[dict[str, Any]], words: int = 0) -> str:
    """The reviser's message: the review, one line per checked claim, and a Length line if too long.

    A claim line looks like: [5] unsupported: "RAG doubles accuracy": the abstract reports 12%
    """
    lines = [f'[{v["n"]}] {v["verdict"]}: "{v["claim"]}": {v["reason"]}' for v in verdicts]
    message = f"Review:\n{review}\n\nChecked claims:\n" + ("\n".join(lines) or NO_VERDICTS)
    if words > MAX_WORDS:
        message += f"\n\nLength: the review has {words} words; cut it to at most {CUT_TO_WORDS}."
    return message


def read_verdicts(ctx: Context, node_input: str | None) -> str:
    """Read the checker's report, save it, and write the reviser's message.

    `node_input` is the checker's reply: its report as JSON text, or None when it couldn't
    be reached (RemoteA2aAgent then only logs why). A report that's missing or unreadable
    is replaced by one that says why, with is_error true, so the pipeline still finishes
    with the review. The report is saved in state["verdicts"].
    """
    try:
        report = json.loads(node_input) if node_input else None
    except json.JSONDecodeError:
        report = None
        reason = "The checker's reply wasn't JSON."
    else:
        reason = NOT_CHECKED
    if not isinstance(report, dict):
        report = {"verdicts": None, "problems": [], "is_error": True, "reply": reason}
    ctx.state["verdicts"] = report
    draft = ctx.state["draft"]
    return revision_message(draft["review"], report.get("verdicts") or [], draft.get("words", 0))


# --- The reviser (step 3.8) ------------------------------------------------------------

REVISER_PROMPT = """\
You revise a short literature review after its citations were checked.
Question: {question}
The message has the review, then one line per checked claim: [n], its verdict, the claim,
and the checker's reason.
Change only the claims that have a verdict:
- supported: keep the claim as it is.
- partial: rewrite the claim so it says only what the reason shows the paper supports.
- unchecked: soften the claim ("may", "suggests") and keep its [n].
- unsupported or not_found: remove the claim and its [n]. If the sentence has other
  citations, keep the part they support. If a paragraph ends up empty, remove it.
Don't add new claims, papers or citations, and don't renumber the [n].
If the message ends with a Length line, the review is too long: also cut it to the word
count given, by shortening or dropping the least important sentences, and keep at least
{min_papers} different papers cited.
If there are no checked claims, change no claim's wording: only cut for length.
Keep everything else as it is, paragraph by paragraph.
Reply with the revised review only.
"""

# The same room as the writer: about 800 tokens of review plus gpt-oss's thinking.
REVISER_REPLY_TOKENS = WRITER_REPLY_TOKENS

# Verdicts that remove a claim, and the ones that change nothing.
REJECTED = {"unsupported", "not_found"}


def reviser_prompt(ctx: ReadonlyContext) -> str:
    """The reviser's prompt with this run's question filled in."""
    return REVISER_PROMPT.format(question=the_question(ctx), min_papers=MIN_PAPERS_CITED)


def skip_when_nothing_to_fix(callback_context: Context, llm_request: LlmRequest) -> LlmResponse | None:
    """The reviser's before_model_callback: hand back the review unchanged when there's nothing to fix.

    Nothing to fix means the draft isn't too long, and the checker gave no verdicts (it
    failed or couldn't be reached) or every verdict is supported. Returning an LlmResponse
    skips the model call, so it costs nothing; returning None lets the reviser call its
    model as usual.
    """
    verdicts = callback_context.state["verdicts"].get("verdicts")
    if too_long(callback_context.state["draft"]):
        return None
    if verdicts and any(v["verdict"] != "supported" for v in verdicts):
        return None
    why = "every claim is supported" if verdicts else "there are no verdicts"
    log.info("Reviser skipped: %s.", why)
    review = callback_context.state["draft"]["review"]
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=review)]))


reviser = LlmAgent(
    name="reviser",
    model=bedrock_model("REVISER_MODEL"),
    description="Revises the review from the checker's verdicts (keeps, narrows, softens or removes claims) and cuts it if too long.",
    instruction=reviser_prompt,
    # Only this step's input (the review and its verdicts), as for the writer.
    include_contents="none",
    before_model_callback=skip_when_nothing_to_fix,
    generate_content_config=types.GenerateContentConfig(max_output_tokens=REVISER_REPLY_TOKENS),
    # As for the writer. (A skipped reviser makes no model call, so this doesn't run.)
    after_model_callback=retry_empty_reply,
    retry_config=RetryConfig(max_attempts=EMPTY_REPLY_ATTEMPTS, exceptions=[EmptyReply]),
)


# --- Cutting a review that is still too long (step 5.6) --------------------------------

# The traces showed the reviser can't cut to a word count: of 12 drafts over 600 words,
# 8 were still over 600 after it ("666 -> 664") and one was cut to 360 words. Python
# counts instead, and asks a cutter to remove an exact number of words, up to twice.
CUTTER_PROMPT = """\
You shorten a literature review that is too long.
The message has the review, then a Length line saying how many words to remove.
- Remove whole sentences, the least important first, until at least that many words are gone.
- Don't rewrite, reorder or add anything, and keep each [n] in the sentences you keep.
- Keep at least {min_papers} different papers cited.
Reply with the shortened review only.
"""


def cut_too_far(checks: dict[str, Any]) -> bool:
    """Whether a version has fewer words or papers than the rules ask for."""
    return checks["words"] < MIN_WORDS or checks["papers_cited"] < MIN_PAPERS_CITED


def choose_review(ctx: Context, candidate: str | None) -> str:
    """Decide which version of the review to keep, save it in state["kept_review"], and return it.

    `candidate` is the latest step's text: the reviser's, or a cutter's.
    - Empty (gpt-oss can stop with no text): the version kept so far, or the draft.
    - The reviser's version (nothing kept yet): kept, unless it was cut too far while only
      cutting for length (no verdicts); then the draft is kept and the cutters shorten it.
    - A cutter's version: kept, unless it was cut too far; then the one before stays.
    """
    draft = ctx.state["draft"]["review"]
    kept = ctx.state.get("kept_review")
    text = normalize_citations((candidate or "").strip())
    if not text:
        log.warning("The step before sent no text; keeping the last version.")
        text = kept or draft
    elif cut_too_far(draft_checks(text, ctx.state["sources"])):
        if kept is not None:
            log.warning("A cutter cut the review too far; keeping the version before.")
            text = kept
        elif not (ctx.state["verdicts"].get("verdicts") or []):
            log.warning("The reviser cut the review too far; starting again from the draft.")
            text = draft
    ctx.state["kept_review"] = text
    return text


def length_check(ctx: Context, node_input: str) -> str:
    """Keep the right version (choose_review), then write the next cutter's message with its word count.

    Saves state["needs_cut"]: whether the review is still over MAX_WORDS. The cutter is
    skipped, at no cost, when it isn't.
    """
    review = choose_review(ctx, node_input)
    words = count_words(review)
    ctx.state["needs_cut"] = words > MAX_WORDS
    return (f"Review:\n{review}\n\nLength: the review has {words} words; remove at least "
            f"{max(words - CUT_TO_WORDS, 0)} words, so it has at most {CUT_TO_WORDS}.")


def length_check_1(ctx: Context, node_input: str) -> str:
    """length_check after the reviser."""
    return length_check(ctx, node_input)


def length_check_2(ctx: Context, node_input: str) -> str:
    """length_check after the first cutter."""
    return length_check(ctx, node_input)


def skip_when_short_enough(callback_context: Context, llm_request: LlmRequest) -> LlmResponse | None:
    """The cutters' before_model_callback: hand back the kept review, with no model call, if it isn't too long."""
    if callback_context.state.get("needs_cut"):
        return None
    review = callback_context.state["kept_review"]
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=review)]))


def cutter(number: int) -> LlmAgent:
    """Cutter `number` (1 or 2): removes whole sentences from a review that is still too long."""
    return LlmAgent(
        name=f"cutter_{number}",
        model=bedrock_model("REVISER_MODEL"),
        description="Removes whole sentences from a review that is still over 600 words.",
        instruction=CUTTER_PROMPT.format(min_papers=MIN_PAPERS_CITED),
        include_contents="none",
        before_model_callback=skip_when_short_enough,
        after_model_callback=retry_empty_reply,
        retry_config=RetryConfig(max_attempts=EMPTY_REPLY_ATTEMPTS, exceptions=[EmptyReply]),
        generate_content_config=types.GenerateContentConfig(max_output_tokens=REVISER_REPLY_TOKENS),
    )


cutter_1, cutter_2 = cutter(1), cutter(2)


def final_review(ctx: Context, node_input: str) -> dict[str, Any]:
    """The last step: check the revised review again, and put the checker's report beside it.

    `node_input` is the last cutter's reply; choose_review decides the version kept (the
    one before, if the cutter cut too far or sent nothing). On top of draft_checks:
    - "every citation checked by the checker": verdicts came back, with no problems.
    - "no rejected paper still cited": a paper whose claims were all unsupported or
      not_found must no longer be cited (step 3.9 plants one to test this).
    The first draft is kept too, to compare.
    """
    draft = ctx.state["draft"]
    report = ctx.state["verdicts"]
    verdicts = report.get("verdicts") or []
    final = draft_checks(choose_review(ctx, node_input), ctx.state["sources"])
    by_paper: dict[int, set[str]] = {}
    for verdict in verdicts:
        by_paper.setdefault(verdict["n"], set()).add(verdict["verdict"])
    rejected = {n for n, kinds in by_paper.items() if kinds <= REJECTED}
    still_cited = sorted(rejected & set(cited_numbers(final["review"])))
    checked = report.get("verdicts") is not None and not report.get("problems")
    return final | {
        "first_draft": draft["review"],
        "rejected_but_still_cited": still_cited,
        "checks": final["checks"]
        | {"every citation checked by the checker": checked, "no rejected paper still cited": not still_cited},
        "checker": report,
    }


# --- The pipeline adk web runs -------------------------------------------------------

# `adk web` looks for a variable with exactly this name.
root_agent = Workflow(
    name="researchpilot",
    description=(
        "Plans a research question, searches each part at the same time, writes a cited "
        "review, has a separate checker judge every citation, then revises the review."
    ),
    # One chain of edges. A tuple fans out: the four search agents start together.
    # Without the JoinNode, rank_papers would run four times, once per search agent.
    edges=[
        (
            "START",
            planner,
            (*search_agents, foundations_agent),
            JoinNode(name="wait_for_searches"),
            rank_papers,
            writer,
            check_draft,
            citation_checker,
            read_verdicts,
            reviser,
            length_check_1,
            cutter_1,
            length_check_2,
            cutter_2,
            final_review,
        )
    ],
)
