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
    assert base["pairs_unjudged"] == 0  # and isn't counted as a claim the judge failed to read


async def test_scores_are_saved_and_summarised(evaluate: ModuleType, tmp_path: Path) -> None:
    scores = await evaluate.evaluate([run("pipeline", ["arXiv:2005.11401"])], Resolver(), supported)
    evaluate.save(scores, tmp_path)
    saved = json.loads((tmp_path / "pipeline" / "q01.json").read_text())
    assert saved["coverage"] == 0.25 and "abstract" not in json.dumps(saved).lower().replace("no_abstract", "")
    means = evaluate.summary(scores)
    assert means["pipeline"]["coverage"] == 0.25 and means["pipeline"]["answers"] == 1
    assert "q01      pipeline" in evaluate.table(scores)


def test_the_interval_holds_the_mean_and_is_repeatable(evaluate: ModuleType) -> None:
    values = [0.0, 0.25, 0.5, 0.5, 0.75, 1.0]
    low, high = evaluate.interval(values)
    assert low < 0.5 < high and 0.0 <= low and high <= 1.0
    assert evaluate.interval(values) == (low, high)  # fixed seed
    assert evaluate.interval([0.4, 0.4, 0.4]) == (0.4, 0.4)
    assert evaluate.interval([]) is None


MEASURES = ("citation_validity", "coverage", "citation_accuracy", "faithfulness", "words", "papers_cited", "seconds", "cost_usd")


def score_row(system: str, question: str, coverage: float | None) -> dict:
    """A saved score with only coverage set."""
    return {"system": system, "question": question} | dict.fromkeys(MEASURES, None) | {"coverage": coverage}


def test_the_comparison_is_paired_by_question(evaluate: ModuleType) -> None:
    scores = [score_row("pipeline", "q01", 0.75), score_row("baseline", "q01", 0.25),
              score_row("pipeline", "q02", 0.5), score_row("baseline", "q02", 0.5),
              score_row("pipeline", "q03", 1.0)]  # no baseline answer: left out
    coverage = evaluate.compare(scores)["coverage"]
    assert coverage["questions"] == 2 and coverage["difference"] == 0.25
    assert coverage["interval"] == (0.0, 0.5)  # the two differences: 0.5 and 0.0
    assert evaluate.compare(scores)["words"] == {"difference": None, "interval": None, "questions": 0}
    text = evaluate.report(scores)
    assert "pipeline - baseline, paired by question" in text and "coverage" in text
