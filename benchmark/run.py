"""Run a system on benchmark questions and save each answer (steps 4.5 and 4.6).

    uv run --env-file .env python -m benchmark.run pipeline q05,q08
    uv run --env-file .env python -m benchmark.run baseline all

Each answer is saved as benchmark/results/<system>/<question>.json: the system's final
output (review, sources, checks) plus seconds taken, tokens in and out, and estimated
cost. The files hold the systems' own text and paper ids and titles, never abstracts,
so they can be public. The pipeline runs with or without its checker: without one, the
review is kept and marked "not checked".
"""

import asyncio
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import litellm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from benchmark.score import load_questions

SYSTEMS = {"pipeline": "agents.researchpilot.agent", "baseline": "agents.baseline.agent"}
RESULTS = Path(__file__).with_name("results")
# Which .env setting holds each agent's model; the three search agents share SEARCH_MODEL.
ROLE_MODEL = {"planner": "PLANNER_MODEL", "writer": "WRITER_MODEL", "reviser": "REVISER_MODEL", "single_agent": "BASELINE_MODEL"}


def model_for(author: str) -> str | None:
    """The Bedrock model id behind one event's author, or None for Python steps."""
    role = "SEARCH_MODEL" if author.startswith("search_") else ROLE_MODEL.get(author)
    return os.environ.get(role) if role else None


def token_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimated dollars for these tokens on this Bedrock model, from LiteLLM's price list (0 if unknown)."""
    try:
        cost_in, cost_out = litellm.cost_per_token(model=f"bedrock/{model}", prompt_tokens=tokens_in, completion_tokens=tokens_out)
    except Exception:  # noqa: BLE001 - an unknown price must not lose the answer
        return 0.0
    return cost_in + cost_out


async def run_one(system: str, root_agent: Any, question: dict[str, Any]) -> dict[str, Any]:
    """Ask one system one question; return its final output with time, tokens and cost.

    Tokens come from each model reply's usage in ADK's events; the checker's own Claude
    cost is in its report, not here.
    """
    # Loaded here, after the system's agents: importing the package builds the pipeline.
    from agents.researchpilot.tracing import question_trace

    runner = Runner(app_name=system, agent=root_agent, session_service=InMemorySessionService())
    session = await runner.session_service.create_session(app_name=system, user_id="bench")
    message = types.Content(role="user", parts=[types.Part(text=question["question"])])
    start, final, tokens_in, tokens_out, cost = time.monotonic(), None, 0, 0, 0.0
    # One trace per question when tracing is on (Phase 5); every step nests under it.
    with question_trace(system, question) as trace:
        async for event in runner.run_async(user_id="bench", session_id=session.id, new_message=message):
            usage = event.usage_metadata
            model = model_for(event.author)
            if usage and model:
                used_in, used_out = usage.prompt_token_count or 0, usage.candidates_token_count or 0
                tokens_in, tokens_out = tokens_in + used_in, tokens_out + used_out
                cost += token_cost(model, used_in, used_out)
            if getattr(event, "output", None) is not None:
                final = event.output
        result = {
            "system": system,
            "question": question["id"],
            "seconds": round(time.monotonic() - start, 1),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": round(cost, 6),
            "answer": final,
        }
        answer = final if isinstance(final, dict) else {}
        trace.update(output={k: answer.get(k) for k in ("words", "papers_cited", "checks")} | {"cost_usd": result["cost_usd"]})
    return result


# How many times a question may run when it crashes or comes back empty. The same for
# both systems, so neither gets an extra chance.
QUESTION_ATTEMPTS = 2


def failed(result: dict[str, Any]) -> bool:
    """Whether a run crashed or produced no review."""
    return bool(result.get("error")) or not (result["answer"] or {}).get("words")


async def run_safely(system: str, root_agent: Any, question: dict[str, Any]) -> dict[str, Any]:
    """run_one, but a crash becomes a saved failure, and a failed question runs once more.

    A crash is saved as no answer with the error, and the other questions go on (step 4.6:
    one planner error stopped the run at question 26). A question that crashed or came back
    empty runs again, up to QUESTION_ATTEMPTS times; "attempts" says how many it took.
    Seconds, tokens and cost add up over every attempt, so a retry's cost isn't hidden.
    (A crashed attempt's tokens aren't known, so it adds only its seconds.)
    """
    spent = {"seconds": 0.0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
    for attempt in range(1, QUESTION_ATTEMPTS + 1):
        start = time.monotonic()
        try:
            result = await run_one(system, root_agent, question)
        except Exception as error:  # noqa: BLE001 - one question's crash must not stop the benchmark
            result = {"system": system, "question": question["id"], "seconds": round(time.monotonic() - start, 1),
                      "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "answer": None,
                      "error": f"{type(error).__name__}: {error}"[:500]}
        for key in spent:
            spent[key] += result[key]
        result |= {"seconds": round(spent["seconds"], 1), "cost_usd": round(spent["cost_usd"], 6),
                   "tokens_in": spent["tokens_in"], "tokens_out": spent["tokens_out"], "attempts": attempt}
        if not failed(result):
            break
    return result


def save(result: dict[str, Any], results: Path = RESULTS) -> Path:
    """Write one result to results/<system>/<question>.json and return the path."""
    path = results / result["system"] / f"{result['question']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return path


def pick(questions: list[dict[str, Any]], which: str) -> list[dict[str, Any]]:
    """The questions named in `which` ("all", or ids like "q05,q08"), in benchmark order."""
    if which == "all":
        return questions
    wanted = set(which.split(","))
    unknown = wanted - {q["id"] for q in questions}
    if unknown:
        raise SystemExit(f"Unknown question ids: {', '.join(sorted(unknown))}")
    return [q for q in questions if q["id"] in wanted]


async def main(system: str, which: str) -> None:
    """Run `system` on the chosen questions one after another, saving and printing each."""
    if system not in SYSTEMS:
        raise SystemExit(f"Pick a system: {', '.join(SYSTEMS)}")
    module = importlib.import_module(SYSTEMS[system])
    pipeline = importlib.import_module(SYSTEMS["pipeline"])
    try:
        for question in pick(load_questions(), which):
            result = await run_safely(system, module.root_agent, question)
            answer = result["answer"] or {}
            print(f"{system} {question['id']}: {result['seconds']} s, ${result['cost_usd']}, "
                  f"{answer.get('words')} words, {answer.get('papers_cited')} papers cited"
                  f"{' FAILED: ' + result['error'] if result.get('error') else ''} -> {save(result)}", flush=True)
    finally:
        await pipeline.scholar_tools.close()
        importlib.import_module("agents.researchpilot.tracing").flush()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m benchmark.run pipeline|baseline all|q05,q08")
    asyncio.run(main(sys.argv[1], sys.argv[2]))
