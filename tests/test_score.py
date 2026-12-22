"""Tests for the model-free checks (benchmark/score.py). Offline: a fake resolver stands in for Semantic Scholar."""

from typing import Any

from benchmark import score as bench
from servers.paper import Paper


def paper(paper_id: str) -> Paper:
    """A Paper with our own id, as ScholarClient.resolve returns it."""
    return Paper(id=paper_id, title="T", authors=[], year=2020, venue=None, abstract=None, url="u", source="semantic_scholar", citation_count=1)


# What each id resolves to. The DOI and the CorpusId are other forms of the arXiv papers.
RESOLVED: dict[str, Paper | None] = {
    "arXiv:2005.11401": paper("arXiv:2005.11401"),
    "DOI:10.5555/rag": paper("arXiv:2005.11401"),
    "arXiv:2002.08909": paper("arXiv:2002.08909"),
    "CorpusId:42": paper("arXiv:2002.08909"),
    "arXiv:2007.01282": paper("arXiv:2007.01282"),
    "arXiv:9999.99999": None,
}
MUST = ["arXiv:2005.11401", "arXiv:2002.08909", "arXiv:2007.01282"]


def answer(*ids: str) -> dict[str, Any]:
    """An answer whose sources cite these ids, in either system's shape."""
    return {"review": "…", "sources": [{"n": n, "id": i} for n, i in enumerate(ids, 1)]}


class FakeResolver:
    """Records the ids it was asked about, and answers from RESOLVED."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def resolve(self, ids: list[str]) -> dict[str, Paper | None]:
        self.calls.append(ids)
        return {i: RESOLVED.get(i) for i in ids}


def test_the_benchmark_file_loads_with_30_questions() -> None:
    questions = bench.load_questions()
    assert len(questions) == 30
    assert all(3 <= len(q["must_cite"]) <= 5 for q in questions)
    assert len({q["id"] for q in questions}) == 30


def test_a_perfect_answer_scores_one_and_one() -> None:
    result = bench.score(answer(*MUST), MUST, RESOLVED)
    assert (result["citation_validity"], result["coverage"]) == (1.0, 1.0)
    assert result["missed"] == [] and result["invalid_ids"] == []


def test_a_paper_cited_by_another_id_form_still_counts() -> None:
    result = bench.score(answer("DOI:10.5555/rag", "CorpusId:42"), MUST, RESOLVED)
    assert result["covered"] == ["arXiv:2005.11401", "arXiv:2002.08909"]
    assert result["coverage"] == 2 / 3
    assert result["missed"] == ["arXiv:2007.01282"]


def test_a_made_up_id_lowers_validity() -> None:
    result = bench.score(answer("arXiv:2005.11401", "arXiv:9999.99999"), MUST, RESOLVED)
    assert result["citation_validity"] == 0.5
    assert result["invalid_ids"] == ["arXiv:9999.99999"]
    assert result["coverage"] == 1 / 3


def test_an_answer_that_cites_nothing() -> None:
    result = bench.score({"review": "no citations", "sources": []}, MUST, RESOLVED)
    assert result["citation_validity"] is None  # nothing to be valid
    assert result["coverage"] == 0.0


def test_repeated_ids_count_once() -> None:
    result = bench.score(answer("arXiv:2005.11401", "arXiv:2005.11401"), MUST, RESOLVED)
    assert result["cited"] == 1


def test_an_unresolvable_must_cite_is_missed_and_flagged() -> None:
    result = bench.score(answer(*MUST), [*MUST, "arXiv:9999.99999"], RESOLVED)
    assert result["coverage"] == 3 / 4
    assert result["unresolved_must_cite"] == ["arXiv:9999.99999"]


async def test_many_answers_are_scored_with_one_lookup() -> None:
    questions = [{"id": "q01", "must_cite": [{"id": m} for m in MUST]}, {"id": "q02", "must_cite": [{"id": MUST[0]}]}]
    pairs = [(questions[0], answer(*MUST)), (questions[1], answer("arXiv:9999.99999"))]
    resolver = FakeResolver()
    results = await bench.score_answers(pairs, resolver)
    assert len(resolver.calls) == 1  # one batch for everything
    assert sorted(resolver.calls[0]) == sorted({*MUST, "arXiv:9999.99999"})  # each id once
    assert [(r["question"], r["coverage"], r["citation_validity"]) for r in results] == [("q01", 1.0, 1.0), ("q02", 0.0, 0.0)]
