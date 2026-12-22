"""Checks that need no model (step 4.3): citation validity and must-cite coverage.

Both systems are scored the same way, by one independent lookup, so neither grades itself:

    answer (ResearchPilot's final_review output, or the baseline's read_baseline output)
      + the question's must-cite papers (benchmark/questions.json)
      -> resolve every cited id and every must-cite id through ScholarClient.resolve
      -> citation validity = cited ids that resolve to a real paper / cited ids
      -> source coverage   = must-cite papers the answer cites / must-cite papers

The lookup gives every paper our own id (arXiv first, then DOI, then CorpusId), and the
two sides are compared by that id, so a paper cited by its DOI still counts as the
must-cite paper listed by its arXiv id.

Averages over the 30 questions, with confidence intervals, come later (step 4.6).
"""

import json
from pathlib import Path
from typing import Any, Protocol

from servers.paper import Paper

QUESTIONS = Path(__file__).with_name("questions.json")


class Resolver(Protocol):
    """Anything that resolves ids, as ScholarClient.resolve does: {id as given: Paper or None}."""

    async def resolve(self, ids: list[str]) -> dict[str, Paper | None]: ...


def load_questions(path: Path = QUESTIONS) -> list[dict[str, Any]]:
    """The benchmark questions, each with its id, topic, question and must_cite list."""
    return json.loads(path.read_text())


def cited_ids(answer: dict[str, Any]) -> list[str]:
    """The paper ids an answer cites, from its sources, each once, in order."""
    return list(dict.fromkeys(source["id"] for source in answer.get("sources") or [] if source.get("id")))


def score(answer: dict[str, Any], must_cite: list[str], resolved: dict[str, Paper | None]) -> dict[str, Any]:
    """Score one answer against its question's must-cite ids, given what every id resolved to.

    citation_validity is None when the answer cites nothing (there is nothing to be valid);
    its coverage is then 0. A must-cite id that doesn't resolve still counts as missed, and
    is listed under unresolved_must_cite so a broken question is easy to spot.
    """
    cited = cited_ids(answer)
    valid = [i for i in cited if resolved.get(i)]
    cited_papers = {resolved[i].id for i in valid}
    covered = [m for m in must_cite if resolved.get(m) and resolved[m].id in cited_papers]
    return {
        "cited": len(cited),
        "valid": len(valid),
        "citation_validity": len(valid) / len(cited) if cited else None,
        "invalid_ids": [i for i in cited if not resolved.get(i)],
        "coverage": len(covered) / len(must_cite) if must_cite else None,
        "covered": covered,
        "missed": [m for m in must_cite if m not in covered],
        "unresolved_must_cite": [m for m in must_cite if not resolved.get(m)],
    }


async def score_answers(pairs: list[tuple[dict[str, Any], dict[str, Any]]], resolver: Resolver) -> list[dict[str, Any]]:
    """Score many (question, answer) pairs with one batch lookup for every id involved.

    Returns one result per pair: the question's id, then the fields from score().
    """
    must = {q["id"]: [m["id"] for m in q["must_cite"]] for q, _ in pairs}
    ids = list(dict.fromkeys([i for _, a in pairs for i in cited_ids(a)] + [i for q, _ in pairs for i in must[q["id"]]]))
    resolved = await resolver.resolve(ids)
    return [{"question": q["id"]} | score(a, must[q["id"]], resolved) for q, a in pairs]
