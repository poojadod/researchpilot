"""The single-agent baseline: what one agent does with the same model and the same tool.

Phase 4 asks whether ResearchPilot's extra agents are worth their cost, so it needs
something simple to compare against. This is one LlmAgent with:
- the same model family (BASELINE_MODEL, gpt-oss-120b like the pipeline's agents),
- the same tools (search_scholar and search_scholar_classics, through the same shared
  Scholar server),
- the same writing rules as the pipeline's writer (450-550 words, cite [n], at least
  8 papers, claim only what titles and abstracts say, no added praise),
- and no planner, no parallel search, no ranking in Python, no checker, no reviser.

It searches as it likes (within the same budget as the four search agents together),
writes the review, and lists its references with the paper ids it copied from the
search results. A Python step then measures the reply exactly as the pipeline measures
its own draft, and also flags reference ids the searches never returned. The
Python step only measures; it changes nothing the agent wrote.

    START -> single_agent (gpt-oss + both search tools) -> read_baseline (Python)

Run it beside the pipeline: uv run --env-file .env adk web agents, then pick "baseline".
"""

import re
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.adk.workflow import RetryConfig, Workflow
from google.genai import types

# adk web puts agents/ on Python's path, so the pipeline's package is `researchpilot`
# there; the tests run from the project folder, where it is `agents.researchpilot`.
# Either way it is the same module, so both apps share one Scholar server (one rate limit).
try:
    from researchpilot import agent as pipeline
    from researchpilot.tools import (
        OnlyTheseTools,
        keep_structured_result,
        scholar_tools,
    )
except ImportError:
    from agents.researchpilot import agent as pipeline
    from agents.researchpilot.tools import (
        OnlyTheseTools,
        keep_structured_result,
        scholar_tools,
    )

AGENT_NAME = "single_agent"

# The same search budget as the pipeline's four search agents together (3 x 4 + 3).
MAX_SEARCHES = 3 * pipeline.MAX_SEARCHES + pipeline.FOUNDATIONS_JOB.limit

# The tools it sees and may use: the two the pipeline's search agents use.
SEARCH_TOOLS = pipeline.TOOLS_FOR[AGENT_NAME]
# A hard stop, so one confused run can't cost dollars: about one call per search,
# plus room to write. Each call re-reads every search result so far.
MAX_MODEL_CALLS = 16
# Writing 600 words plus gpt-oss's thinking, as for the writer.
REPLY_TOKENS = 4096

BASELINE_PROMPT = f"""\
You write a short literature review that answers the user's research question.
Find papers with search_scholar (max_results {pipeline.RESULTS_PER_SEARCH}) and \
search_scholar_classics, which finds a topic's most-cited papers (max_results \
{pipeline.CLASSICS_PER_SEARCH}). You may search up to {MAX_SEARCHES} times in all; choose your own queries.
- Write 450 to 550 words in total, never more. Cite a paper as [n].
- Cite at least 8 different papers, and only papers the searches returned.
- Claim only what a paper's title or abstract says, in its own terms. Don't add praise
  or rankings it doesn't make ("dominant", "state of the art", "strong performance"),
  or numbers it doesn't give.
- Put each [n] right after the words that paper supports, so no paper is credited with
  another paper's findings.
After the review, write a line with only the word References, then one line per cited
paper: [n] and its id, copied exactly from the search results, for example
[1] arXiv:2401.15884
"""


def searches_done(ctx: Context) -> int:
    """How many search results (either tool) the single agent has had in this run."""
    return sum(
        response.name in SEARCH_TOOLS
        for event in pipeline.this_runs_events(ctx, AGENT_NAME)
        for response in event.get_function_responses()
    )


def baseline_rules(tool: BaseTool, args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any] | None:
    """before_tool_callback: only the two search tools, and at most MAX_SEARCHES searches in all.

    Returning a dict answers in the tool's place (the tool doesn't run); None lets it run.
    """
    if tool.name not in SEARCH_TOOLS:
        return {"error": f"Use only search_scholar and search_scholar_classics here, not {tool.name}."}
    if searches_done(tool_context) >= MAX_SEARCHES:
        return {"error": f"Search limit reached ({MAX_SEARCHES} searches). Write the review now from the papers you have."}
    return None


STOPPED = f"Stopped: the single agent used {MAX_MODEL_CALLS} model calls without finishing."


def stop_runaway(callback_context: Context, llm_request: LlmRequest) -> LlmResponse | None:
    """before_model_callback: after MAX_MODEL_CALLS model calls, stop with a short note instead of calling again."""
    calls = sum(
        bool(event.content and event.content.role == "model")
        for event in pipeline.this_runs_events(callback_context, AGENT_NAME)
    )
    if calls < MAX_MODEL_CALLS:
        return None
    pipeline.log.warning("%s stopped after %d model calls.", AGENT_NAME, calls)
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=STOPPED)]))


single_agent = LlmAgent(
    name=AGENT_NAME,
    model=pipeline.bedrock_model("BASELINE_MODEL"),
    description="One agent that searches and writes a cited review by itself.",
    instruction=BASELINE_PROMPT,
    tools=[OnlyTheseTools(scholar_tools, SEARCH_TOOLS)],
    before_tool_callback=baseline_rules,
    before_model_callback=stop_runaway,
    after_tool_callback=keep_structured_result,
    # The pipeline's guards against broken replies, so both systems are treated the same:
    # a garbled tool name is fixed, and an empty reply runs the agent again.
    after_model_callback=[pipeline.repair_tool_names, pipeline.retry_empty_reply],
    retry_config=RetryConfig(max_attempts=pipeline.EMPTY_REPLY_ATTEMPTS, exceptions=[pipeline.EmptyReply]),
    generate_content_config=types.GenerateContentConfig(max_output_tokens=REPLY_TOKENS),
)

# "References" on a line of its own, maybe in bold or with a colon or a markdown heading.
REFERENCES = re.compile(r"^[\W_]*references[\W_]*$", re.IGNORECASE | re.MULTILINE)
# "[3] arXiv:2401.15884", maybe "[3]: DOI:10.1/x — Title" or "- [3] CorpusId:42".
REFERENCE = re.compile(r"^[\s*\-•]*\[(\d+)\]\s*[:\-–—]?\s*(\S+)", re.MULTILINE)


def split_references(reply: str) -> tuple[str, dict[int, str]]:
    """Split the agent's reply into the review and its reference list, {n: id}.

    The last "References" line starts the list. Without one, the whole reply is the review
    and there are no references. Trailing punctuation and markdown are trimmed off ids.
    """
    headings = list(REFERENCES.finditer(reply))
    if not headings:
        return reply.strip(), {}
    start = headings[-1]
    refs = {int(n): paper_id.strip("`*_.,;)") for n, paper_id in REFERENCE.findall(reply[start.end():])}
    return reply[:start.start()].strip(), refs


def read_baseline(ctx: Context, node_input: str) -> dict[str, Any]:
    """Measure the single agent's review the way the pipeline measures its draft.

    On top of the draft checks: every [n] needs a reference line, and every cited
    reference id must be a paper the searches returned in this run (a made-up id is
    listed in made_up_ids). Ids are compared without regard to case.
    """
    review, refs = split_references(pipeline.normalize_citations(node_input or ""))
    found = {paper_id.lower(): paper for paper_id, paper in pipeline.found_papers(ctx, AGENT_NAME).items()}
    numbers = set(pipeline.cited_numbers(review))
    cited = sorted(n for n in numbers if n in refs)
    unknown = sorted(n for n in numbers if n not in refs)
    made_up = [refs[n] for n in cited if refs[n].lower() not in found]
    sources = [
        {"n": n, "id": refs[n]} | {key: found.get(refs[n].lower(), {}).get(key) for key in ("title", "year", "url")}
        for n in cited
    ]
    words = pipeline.count_words(review)
    return {
        "review": review,
        "sources": sources,
        "words": words,
        "papers_cited": len(cited),
        "unknown_citations": unknown,
        "made_up_ids": made_up,
        "searches": searches_done(ctx),
        "checks": {
            f"{pipeline.MIN_WORDS}-{pipeline.MAX_WORDS} words": pipeline.MIN_WORDS <= words <= pipeline.MAX_WORDS,
            f"at least {pipeline.MIN_PAPERS_CITED} papers cited": len(cited) >= pipeline.MIN_PAPERS_CITED,
            "every [n] has a reference": not unknown,
            "every reference is a paper search_scholar returned": not made_up,
        },
    }


# `adk web` looks for a variable with exactly this name.
root_agent = Workflow(
    name="baseline",
    description="One agent searches and writes a cited review by itself: the comparison for ResearchPilot.",
    edges=[("START", single_agent, read_baseline)],
)
