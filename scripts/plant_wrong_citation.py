"""Plant two wrong citations in a real review and check they are caught and removed (step 3.9).

Runs the whole pipeline on one question with the real models. Right after the writer,
two sentences are added to its review:
- a claim no paper makes ("...never produce incorrect code"), cited to a real paper the
  review already cites: the checker should call it unsupported;
- a claim cited to a new number whose source has a made-up id (arXiv:2501.99999): the
  checker should call it not_found.
At the end it prints what the checker said about each plant and whether the reviser
removed it, and exits with 1 if either survived. Phase 3 is done when both are caught
and removed.

The checker's server must be running first, in another terminal:
    uv run --env-file .env python -m checker.server
Then, from the project folder (about $0.03: gpt-oss for the pipeline, Claude for the check):
    uv run --env-file .env python -m scripts.plant_wrong_citation ["your question"]
"""

import asyncio
import sys
from dataclasses import asdict, dataclass
from typing import Any

import httpx
from google.adk.agents.context import Context
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.researchpilot import agent as pipeline

QUESTION = "How is retrieval-augmented generation used for code generation?"

# The two plants. Each phrase is what we look for in the checker's claims and the final review.
UNSUPPORTED_PHRASE = "never produce incorrect code"
NOT_FOUND_PHRASE = "ten times faster"
MADE_UP_ID = "arXiv:2501.99999"  # arXiv numbered about 25,000 papers in January 2025


@dataclass
class Plant:
    """One planted sentence and the verdict it should get."""

    expected: str  # "unsupported" or "not_found"
    n: int  # the [n] it cites
    phrase: str
    sentence: str


def plant(review: str, sources: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]], list[Plant]]:
    """Add the two planted sentences to `review`; return (review, sources, plants).

    The unsupported plant cites the first paper the review already cites. The not_found
    plant cites a new number, one past the last source, whose source has MADE_UP_ID.
    """
    cited = pipeline.cited_numbers(review)
    real_n = cited[0] if cited else sources[0]["n"]
    fake_n = max(source["n"] for source in sources) + 1
    plants = [
        Plant("unsupported", real_n, UNSUPPORTED_PHRASE,
              f"Retrieval-augmented models {UNSUPPORTED_PHRASE} [{real_n}]."),
        Plant("not_found", fake_n, NOT_FOUND_PHRASE,
              f"A 2025 study found that retrieval makes code models {NOT_FOUND_PHRASE} [{fake_n}]."),
    ]
    made_up = {
        "n": fake_n, "subtopic": "planted", "id": MADE_UP_ID, "title": "Faster code models with retrieval",
        "year": 2025, "citation_count": 0, "url": "", "abstract": None,
    }
    planted_review = review.rstrip() + " " + " ".join(p.sentence for p in plants)
    return planted_review, [*sources, made_up], plants


def plant_after_writer(callback_context: Context, llm_response: LlmResponse) -> LlmResponse:
    """The writer's after_model_callback: plant the two sentences in its review.

    Also adds the made-up source to state["sources"], so check_draft sends it to the
    checker, and saves the plants in state["plants"] for the report.
    """
    parts = llm_response.content.parts if llm_response.content else []
    review = "".join(part.text or "" for part in parts if not part.thought)
    planted, sources, plants = plant(review, callback_context.state["sources"])
    callback_context.state["sources"] = sources
    callback_context.state["plants"] = [asdict(p) for p in plants]
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=planted)]))


def outcome(final: dict[str, Any], plants: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For each plant: what the checker said about it, and whether the reviser removed it.

    A verdict belongs to a plant when it names the plant's [n] and its claim has the
    plant's phrase. Caught means unsupported or not_found; removed means the phrase is
    no longer in the final review.
    """
    verdicts = final["checker"].get("verdicts") or []
    results = []
    for p in plants:
        said = [v["verdict"] for v in verdicts if v["n"] == p["n"] and p["phrase"] in v["claim"].lower()]
        results.append({
            "expected": p["expected"],
            "n": p["n"],
            "checker said": said or ["no verdict"],
            "caught": any(kind in pipeline.REJECTED for kind in said),
            "removed": p["phrase"] not in final["review"].lower(),
        })
    return results


async def run(question: str, runner: Runner) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the pipeline once; return final_review's output and the plants from state."""
    session = await runner.session_service.create_session(app_name="researchpilot", user_id="me")
    message = types.Content(role="user", parts=[types.Part(text=question)])
    final = None
    async for event in runner.run_async(user_id="me", session_id=session.id, new_message=message):
        if getattr(event, "output", None) is not None:
            final = event.output
    session = await runner.session_service.get_session(app_name="researchpilot", user_id="me", session_id=session.id)
    return final, session.state.get("plants", [])


def report(results: list[dict[str, Any]], final: dict[str, Any]) -> int:
    """Print what happened to each plant; return the exit code (0 when both were caught and removed)."""
    for r in results:
        print(f"Plant [{r['n']}], should be {r['expected']}: checker said {', '.join(r['checker said'])}"
              f" | caught: {'yes' if r['caught'] else 'NO'} | removed: {'yes' if r['removed'] else 'NO'}")
    checker = final["checker"]
    print(f"Checker: {checker.get('turns')} turns, ${checker.get('cost_usd')}, error: {checker.get('is_error')}")
    print(f"Words: {pipeline.count_words(final['first_draft'])} in the first draft, {final['words']} after revision")
    passed = bool(results) and all(r["caught"] and r["removed"] for r in results)
    print("Phase 3 done-when:", "met" if passed else "NOT met")
    return 0 if passed else 1


async def main() -> int:
    """Check the checker is up, plant the citations through the writer, run, report."""
    question = sys.argv[1] if len(sys.argv) > 1 else QUESTION
    card = f"{pipeline.CHECKER_URL}/.well-known/agent-card.json"
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            (await client.get(card)).raise_for_status()
    except httpx.HTTPError:
        print(f"The checker isn't running at {pipeline.CHECKER_URL}. Start it first:\n"
              "    uv run --env-file .env python -m checker.server")
        return 2
    for node in pipeline.root_agent.graph.nodes:  # the Workflow's own copies of the agents
        if node.name == "writer":
            node.after_model_callback = plant_after_writer
    runner = Runner(app_name="researchpilot", agent=pipeline.root_agent, session_service=InMemorySessionService())
    try:
        final, plants = await run(question, runner)
    finally:
        await pipeline.scholar_tools.close()
    return report(outcome(final, plants), final)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
