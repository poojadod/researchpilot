"""The ResearchPilot agent: for now, one agent with our paper tools.

One LlmAgent talking to a Bedrock model through LiteLLM, with the four tools from our
MCP servers (see tools.py):

    adk web  ->  LlmAgent  ->  LiteLlm  ->  Amazon Bedrock
                    |
                    +-- tool calls over stdio -> our arXiv and Semantic Scholar servers

Later steps grow this file into the full pipeline: the planner, the parallel search
agents and the writer.

Run the web UI from the project root, then open http://localhost:8000:
    uv run --env-file .env adk web agents
"""

import os

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.genai import types

from .tools import arxiv_tools, keep_structured_result, scholar_tools

# The most tokens one reply may use. gpt-oss "thinks" before it answers, and that
# thinking counts toward this cap too. 1,024 tokens cost at most about $0.0006 on
# gpt-oss-120b, so a runaway reply can't get expensive.
MAX_REPLY_TOKENS = 1024

# A working instruction for testing the tools. The real prompts for the planner,
# search agents and writer come later, and you write them.
INSTRUCTION = """\
You are ResearchPilot, an assistant for questions about computer science research.

You have four tools:
- search_arxiv and search_scholar find papers on a topic.
- get_arxiv_papers and get_scholar_papers look up papers by their ids.

For any question about research, search before you answer.
Search with a few key words, not a whole sentence: every word must match.
Answer in at most 200 words.
Cite a paper only by an id that a tool returned in this conversation, written in
parentheses exactly as the tool gave it. Never cite a paper from memory.
If the tools find nothing useful, say so.
"""


def bedrock_model(role: str) -> LiteLlm:
    """Build the model object for one role, such as "PLANNER_MODEL".

    The Bedrock model ID comes from that environment variable (set in .env), so moving
    a role from gpt-oss to Claude is a one-line .env change, not a code change.

    LiteLLM can call many providers; the "bedrock/" prefix tells it which one. It then
    signs the request with the AWS profile and region from the environment
    (AWS_PROFILE and AWS_REGION in .env), the same way the AWS CLI does.
    """
    model_id = os.environ.get(role)
    if not model_id:
        raise RuntimeError(
            f"{role} is not set. Start from the project root with "
            "`uv run --env-file .env ...`, or add it to .env."
        )
    return LiteLlm(model=f"bedrock/{model_id}")


# `adk web` looks for a variable with exactly this name.
root_agent = LlmAgent(
    # Shown in adk web and in traces. It must be a valid Python identifier.
    name="researchpilot",
    # This first agent borrows the planner's model; each agent gets its own role later.
    model=bedrock_model("PLANNER_MODEL"),
    # Read by a parent agent deciding whom to hand a question to (not used yet).
    description="Answers research questions, citing papers found on arXiv and Semantic Scholar.",
    # The system prompt: sent to the model at the start of every turn.
    instruction=INSTRUCTION,
    # Both toolsets: ADK lists their four tools to the model and runs the calls it asks for.
    tools=[arxiv_tools, scholar_tools],
    # Runs after each tool call: the model gets each result once, not twice (see tools.py).
    after_tool_callback=keep_structured_result,
    # ADK names it max_output_tokens; LiteLLM passes it to Bedrock as maxTokens.
    generate_content_config=types.GenerateContentConfig(max_output_tokens=MAX_REPLY_TOKENS),
)
