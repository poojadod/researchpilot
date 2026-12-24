"""Step 6.2: record what real searches return for a few questions, for the CI eval.

Run from the project root:
    uv run --env-file .env python -m scripts.record_questions q08,q17,q24 --runs 3

For each question it runs the real pipeline `--runs` times (gpt-oss on Bedrock, live
Semantic Scholar), then reads every search_scholar and search_scholar_classics result
from the run's session. Every paper any search returned goes into the question's pool,
saved as tests/fixtures/recorded/<question>.json; servers/scholar_replay.py answers
searches from these pools.

What is saved, so the files can be public:
    from Semantic Scholar: id, title, year, citation count, link, and each search's
        words and the ids it returned; never its abstracts (its terms), nor venue
    from arXiv (metadata free to reuse, CC0): the abstract and authors, for papers
        with an arXiv id; other papers get no abstract and no authors

At the end it checks the replay: each recorded search is asked again of the replay,
and it prints how many of the live search's papers the replay returns too.

Cost: about $0.02 a run (gpt-oss); arXiv and Semantic Scholar are free.
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

# The recording runs aren't benchmark questions, so they aren't traced.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents.researchpilot import agent as pipeline
from agents.researchpilot.tracing import git_commit
from benchmark import run as bench
from benchmark.score import load_questions
from servers.arxiv_client import ArxivClient
from servers.cache import PaperCache
from servers.paper import Paper
from servers.scholar_replay import RECORDINGS, ReplayScholarClient

# Each search tool's argument holding its words.
QUERY_ARG = {"search_scholar": "query", "search_scholar_classics": "topic"}


def searches_in(events: list[Any]) -> list[dict[str, Any]]:
    """Every search that ran in a session: tool, words, max_results and the papers it returned.

    A search the guard refused, or one that failed at Semantic Scholar, has an error
    instead of papers, and is left out: it says nothing about what the search finds.
    """
    calls = {
        call.id: call
        for event in events
        for call in event.get_function_calls()
        if call.name in QUERY_ARG
    }
    found = []
    for event in events:
        for response in event.get_function_responses():
            call = calls.get(response.id)
            result = response.response or {}
            if call is None or "error" in result or result.get("isError"):
                continue
            args = call.args or {}
            found.append({
                "tool": call.name,
                "query": str(args.get(QUERY_ARG[call.name], "")),
                "max_results": args.get("max_results"),
                "papers": pipeline.papers_in_result(result),
            })
    return found


async def run_once(question: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    """Run the pipeline once on a question; return its searches and its model cost."""
    runner = Runner(app_name="pipeline", agent=pipeline.root_agent, session_service=InMemorySessionService())
    session = await runner.session_service.create_session(app_name="pipeline", user_id="record")
    message = types.Content(role="user", parts=[types.Part(text=question["question"])])
    cost = 0.0
    async for event in runner.run_async(user_id="record", session_id=session.id, new_message=message):
        usage, model = event.usage_metadata, bench.model_for(event.author)
        if usage and model:
            cost += bench.token_cost(model, usage.prompt_token_count or 0, usage.candidates_token_count or 0)
    done = await runner.session_service.get_session(app_name="pipeline", user_id="record", session_id=session.id)
    return searches_in(done.events), cost


def public_paper(paper: dict[str, Any], from_arxiv: Paper | None) -> dict[str, Any]:
    """One recorded paper: Semantic Scholar's facts, and arXiv's abstract and authors if it has them."""
    return Paper(
        id=paper["id"],
        title=paper["title"],
        authors=from_arxiv.authors if from_arxiv else [],
        year=paper.get("year"),
        venue=None,
        abstract=from_arxiv.abstract if from_arxiv else None,
        url=paper["url"],
        source="semantic_scholar",
        citation_count=paper.get("citation_count"),
    ).model_dump()


async def record(question: dict[str, Any], runs: int, arxiv: ArxivClient) -> tuple[dict[str, Any], float]:
    """Record one question: its pool of papers and every search, from `runs` pipeline runs."""
    searches, pool, cost = [], {}, 0.0
    for number in range(1, runs + 1):
        found, run_cost = await run_once(question)
        cost += run_cost
        for search in found:
            for paper in search["papers"]:
                pool.setdefault(paper["id"], paper)
            searches.append({k: v for k, v in search.items() if k != "papers"} | {"ids": [p["id"] for p in search["papers"]]})
        print(f"  {question['id']} run {number}: {len(found)} searches, {len(pool)} papers so far, ${run_cost:.4f}", flush=True)
    arxiv_ids = [pid for pid in pool if pid.startswith("arXiv:")]
    from_arxiv = {p.id: p for p in await arxiv.get_papers(arxiv_ids)}
    papers = [public_paper(paper, from_arxiv.get(pid)) for pid, paper in sorted(pool.items())]
    recording = {
        "question": question["id"],
        "about": "Papers real searches returned for this question, for the CI eval's replay "
        "(servers/scholar_replay.py). Ids, titles, years, citation counts and links from "
        "Semantic Scholar; abstracts and authors from arXiv (CC0), only for papers with an arXiv id.",
        "recorded_on": date.today().isoformat(),
        "git_commit": git_commit(),
        "runs": runs,
        "searches": searches,
        "papers": papers,
    }
    return recording, cost


async def check_replay(recordings: list[dict[str, Any]], folder: Path) -> None:
    """Ask the replay each recorded search again; print how much of each live answer it gives back."""
    replay = ReplayScholarClient(folder)
    for recording in recordings:
        kept = total = 0
        for search in recording["searches"]:
            if not search["ids"]:
                continue
            ask = replay.search if search["tool"] == "search_scholar" else replay.most_cited
            got = {p.id for p in await ask(search["query"], len(search["ids"]))}
            kept += len(got & set(search["ids"]))
            total += len(search["ids"])
        with_abstract = sum(1 for p in recording["papers"] if p["abstract"])
        print(f"{recording['question']}: {len(recording['papers'])} papers ({with_abstract} with an arXiv abstract); "
              f"the replay gives back {kept} of {total} papers the live searches returned "
              f"({100 * kept / max(total, 1):.0f}%)")


async def main(which: str, runs: int, folder: Path) -> None:
    questions = [q for q in load_questions() if q["id"] in which.split(",")]
    if not questions:
        sys.exit(f"no questions match {which!r}")
    folder.mkdir(parents=True, exist_ok=True)
    recordings, total = [], 0.0
    try:
        with PaperCache() as cache:
            async with ArxivClient(cache=cache) as arxiv:
                for question in questions:
                    recording, cost = await record(question, runs, arxiv)
                    total += cost
                    path = folder / f"{question['id']}.json"
                    path.write_text(json.dumps(recording, indent=1, ensure_ascii=False) + "\n")
                    recordings.append(recording)
                    print(f"saved {path}", flush=True)
    finally:
        await pipeline.scholar_tools.close()
    print(f"model cost ${total:.4f}")
    await check_replay(recordings, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("questions", help="question ids, comma-separated, e.g. q08,q17,q24")
    parser.add_argument("--runs", type=int, default=3, help="pipeline runs per question (default 3)")
    parser.add_argument("--to", type=Path, default=RECORDINGS, help="folder for the recordings")
    args = parser.parse_args()
    asyncio.run(main(args.questions, args.runs, args.to))
