"""Step 2.2: the first ResearchPilot agent.

One LlmAgent with no tools, talking to a Bedrock model through LiteLLM. Its only job
is to prove the whole chain works:

    adk web  ->  LlmAgent  ->  LiteLlm  ->  Amazon Bedrock  ->  the answer in your browser

Later steps grow this file into the full pipeline: the MCP tools (2.3), then the
planner, the parallel search agents and the writer (2.5-2.7).

Run the web UI from the project root, then open http://localhost:8000:
    uv run --env-file .env adk web agents
"""

import os

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.genai import types

# The most tokens one reply may use. gpt-oss "thinks" before it answers, and that
# thinking counts toward this cap too. 1,024 tokens cost at most about $0.0006 on
# gpt-oss-120b, so a runaway reply can't get expensive.
MAX_REPLY_TOKENS = 1024

INSTRUCTION = """\
You are ResearchPilot, an assistant for questions about computer science research.

You have no tools yet, so you cannot search for papers or read them.
Answer from what you already know, in at most 150 words.
Do not name specific papers, authors or years, because you can't check them yet.
If the user asks for sources, say that paper search arrives in a later version.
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
    description="Answers research questions. It has no tools yet, so it can't look papers up.",
    # The system prompt: sent to the model at the start of every turn.
    instruction=INSTRUCTION,
    # ADK names it max_output_tokens; LiteLLM passes it to Bedrock as maxTokens.
    generate_content_config=types.GenerateContentConfig(max_output_tokens=MAX_REPLY_TOKENS),
)
