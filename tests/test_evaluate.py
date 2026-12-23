"""Tests for benchmark/evaluate.py: every check on saved answers. Offline: fake lookup, fake judge."""

import importlib
import json
from pathlib import Path
from types import ModuleType

import pytest

from servers.paper import Paper


@pytest.fixture
def evaluate(agent: ModuleType) -> ModuleType:
    """Import evaluate once the pipeline module can load (the judge reuses its citation finder)."""
    return importlib.import_module("benchmark.evaluate")


def paper(paper_id: str) -> Paper:
    """A resolved paper with an abstract."""
    return Paper(id=paper_id, title="T", authors=[], year=2021, venue=None, abstract="An abstract.",
                 url="u", source="semantic_scholar", citation_count=1)


class Resolver:
    """Resolves every arXiv id to itself, except a made-up one."""

    async def resolve(self, ids: list[str]) -> dict[str, Paper | None]:
        return {i: (None if "9999" in i else paper(i)) for i in ids}


async def supported(system: str, message: str) -> tuple[str, float]:
    """A judge that finds every item supported, for $0.001."""
    count = message.count("Item ")
    return json.dumps([{"item": i, "verdict": "supported", "reason": "r"} for i in range(1, count + 1)]), 0.001


def run(system: str, ids: list[str]) -> dict:
    """A saved run of question q01 citing these ids, one sentence each."""
    review = " ".join(f"Claim {n} [{n}]." for n in range(1, len(ids) + 1))
    return {"system": system, "question": "q01", "seconds": 10.0, "cost_usd": 0.01,
            "answer": {"review": review, "words": 4, "papers_cited": len(ids),
                       "sources": [{"n": n, "id": i} for n, i in enumerate(ids, 1)]}}


async def test_every_answer_gets_all_four_scores(evaluate: ModuleType) -> None:
    runs = [run("pipeline", ["arXiv:2005.11401", "arXiv:2002.08909"]), run("baseline", ["arXiv:2005.11401", "arXiv:9999.99999"])]
    scores = await evaluate.evaluate(runs, Resolver(), supported)
    pipe, base = scores
    assert pipe["coverage"] == 0.5  # q01's must-cite: RAG, REALM, FiD, RETRO → 2 of 4
    assert pipe["citation_validity"] == 1.0 and pipe["citation_accuracy"] == 1.0 and pipe["faithfulness"] == 1.0
    assert base["citation_validity"] == 0.5 and base["invalid_ids"] == ["arXiv:9999.99999"]
    assert base["pairs_judged"] == 1  # the made-up paper can't be judged


async def test_scores_are_saved_and_summarised(evaluate: ModuleType, tmp_path: Path) -> None:
    scores = await evaluate.evaluate([run("pipeline", ["arXiv:2005.11401"])], Resolver(), supported)
    evaluate.save(scores, tmp_path)
    saved = json.loads((tmp_path / "pipeline" / "q01.json").read_text())
    assert saved["coverage"] == 0.25 and "abstract" not in json.dumps(saved).lower().replace("no_abstract", "")
    means = evaluate.summary(scores)
    assert means["pipeline"]["coverage"] == 0.25 and means["pipeline"]["answers"] == 1
    assert "q01      pipeline" in evaluate.table(scores)
