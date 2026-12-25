"""Step 7.2: ResearchPilot on AgentCore Runtime. One request is one research question.

    agentcore invoke --runtime researchpilot --payload '{"prompt": "How does speculative decoding speed up LLM inference?"}'

AgentCore starts this file and sends each request's JSON payload to `answer`. The pipeline
runs exactly as in the benchmark (benchmark.run.run_safely): planner, four search agents
using our Semantic Scholar MCP server (a child process, as on your Mac), ranking, writer,
reviser. The citation checker isn't deployed (it waits for Claude on Bedrock), so reviews
come back marked "not checked". Models are reached through the runtime's IAM role.
"""

from typing import Any

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from agents.researchpilot import agent as pipeline
from benchmark.run import run_safely

app = BedrockAgentCoreApp()


@app.entrypoint
async def answer(payload: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Answer {"prompt": "<research question>"} with a cited review, time and cost."""
    question = str(payload.get("prompt", "")).strip()
    if not question:
        return {"error": 'Send {"prompt": "<a research question>"}.'}
    result = await run_safely("pipeline", pipeline.root_agent, {"id": "request", "question": question})
    answer = result.get("answer") or {}
    return {
        "review": answer.get("review"),
        "sources": answer.get("sources"),
        "checks": answer.get("checks"),
        "words": answer.get("words"),
        "papers_cited": answer.get("papers_cited"),
        "seconds": result["seconds"],
        "cost_usd": result["cost_usd"],
        "error": result.get("error"),
    }


if __name__ == "__main__":
    app.run()
