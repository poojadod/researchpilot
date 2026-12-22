"""The LLM judge (step 4.4): does each cited paper's abstract support the claim that cites it?

Python can check that a citation exists (benchmark/score.py), not what a paper says. The
judge, Amazon Nova 2 Lite (JUDGE_MODEL), reads each claim beside the cited paper's title
and abstract and answers supported or not_supported. Nova is a different model family
from the agents (gpt-oss) and the checker (Claude), so it has no reason to favour either.

    answer (either system) -> each cited sentence x each paper it cites = one pair
      -> abstracts from the same independent lookup as score.py (neither system's own copy)
      -> one judge call per answer, temperature 0 -> a verdict and reason per pair
      -> citation accuracy = supported pairs / judged pairs
      -> faithfulness      = cited sentences backed by at least one of their papers / cited sentences

Pairs whose paper has no abstract, or doesn't resolve at all, are left out of both scores
and counted (validity in score.py already counts a citation that doesn't resolve).

Limits, on purpose: the judge reads abstracts only, as the writer and the checker do. A
claim that depends on a detail deep inside a paper, or an abstract that oversells its
paper, can't be caught; both systems are judged the same way.
"""

import os
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import litellm
from pydantic import BaseModel, TypeAdapter, ValidationError

from agents.researchpilot.agent import CITATION, cited_numbers
from servers.paper import Paper

JUDGE_PROMPT = """\
You check whether a paper's abstract supports a claim in a literature review.
Each item has one claim (a sentence from the review) and the cited paper's title and abstract.
- supported: the title or abstract states the claim, or directly implies it. Different wording
  is fine; numbers, direction (better or worse) and scope must match.
- not_supported: the abstract doesn't say it, says something narrower, weaker or different,
  or only shares the topic.
Judge only from the title and abstract, never from what you know about the paper.
When unsure, answer not_supported.
Reply with only a JSON list, one object per item, in order:
[{"item": 1, "verdict": "supported", "reason": "one short sentence"}]
"""

# About 30 pairs per answer: a verdict and a short reason each.
JUDGE_REPLY_TOKENS = 4096
# One more try if the reply isn't the JSON list asked for.
JUDGE_TRIES = 2
# Sentences end at . ! or ? followed by a space; "[3]." stays with its sentence.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class Verdict(BaseModel):
    """The judge's answer for one item."""

    item: int
    verdict: Literal["supported", "not_supported"]
    reason: str = ""


VERDICTS = TypeAdapter(list[Verdict])
Ask = Callable[[str, str], Awaitable[tuple[str, float]]]


def judge_model() -> str:
    """The judge's Bedrock model id, from JUDGE_MODEL in .env."""
    model = os.environ.get("JUDGE_MODEL", "").strip()
    if not model:
        raise RuntimeError("Set JUDGE_MODEL in .env (Amazon Nova 2 Lite).")
    return model


def claim_pairs(answer: dict[str, Any]) -> list[dict[str, Any]]:
    """Every (cited sentence, cited paper) pair in an answer.

    Each pair has the sentence's number, the claim without its [n] markers, the [n] and the
    paper id from the answer's sources. A sentence citing [2, 5] makes two pairs; an [n]
    with no source is skipped (check_draft and read_baseline already report it).
    """
    ids = {source["n"]: source["id"] for source in answer.get("sources") or [] if source.get("id")}
    pairs = []
    for s, sentence in enumerate(SENTENCE_END.split(answer.get("review") or "")):
        claim = " ".join(CITATION.sub("", sentence).split())
        for n in dict.fromkeys(cited_numbers(sentence)):
            if n in ids:
                pairs.append({"sentence": s, "claim": claim, "n": n, "id": ids[n]})
    return pairs


def judge_message(items: list[dict[str, Any]], papers: dict[str, Paper]) -> str:
    """The judge's message: one numbered item per pair, with the paper's title and abstract."""
    blocks = [
        f"Item {i}\nClaim: {pair['claim']}\nPaper: {papers[pair['id']].title}\nAbstract: {papers[pair['id']].abstract}"
        for i, pair in enumerate(items, 1)
    ]
    return "\n\n".join(blocks)


def parse_verdicts(reply: str, count: int) -> list[Verdict]:
    """Read the judge's JSON list, also when it is wrapped in a code fence or prose.

    Raises ValueError unless there is exactly one verdict for each of the `count` items.
    """
    start, end = reply.find("["), reply.rfind("]")
    if start < 0 or end < start:
        raise ValueError("no JSON list in the judge's reply")
    try:
        verdicts = VERDICTS.validate_json(reply[start:end + 1])
    except ValidationError as error:
        raise ValueError(f"the judge's JSON doesn't fit: {error.error_count()} errors") from error
    if sorted(v.item for v in verdicts) != list(range(1, count + 1)):
        raise ValueError(f"expected one verdict for each of {count} items, got {len(verdicts)}")
    return sorted(verdicts, key=lambda v: v.item)


async def ask_judge(system: str, message: str) -> tuple[str, float]:
    """One call to the judge model through LiteLLM, at temperature 0; returns (reply text, cost in $)."""
    response = await litellm.acompletion(
        model=f"bedrock/{judge_model()}",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": message}],
        temperature=0,
        max_tokens=JUDGE_REPLY_TOKENS,
    )
    try:
        cost = litellm.completion_cost(completion_response=response, model=judge_model())
    except Exception:  # noqa: BLE001 - a missing price must not lose the verdicts
        cost = 0.0
    return response.choices[0].message.content or "", cost


async def judge_answer(answer: dict[str, Any], resolved: dict[str, Paper | None], ask: Ask = ask_judge) -> dict[str, Any]:
    """Judge every pair in one answer with one model call, and score it.

    `resolved` is the same {id: Paper or None} lookup score.py uses. Returns the two scores
    (None when nothing could be judged), the counts, each pair's verdict and reason, and the cost.
    """
    pairs = claim_pairs(answer)
    papers = {i: p for i, p in resolved.items() if p is not None}
    items = [pair for pair in pairs if pair["id"] in papers and papers[pair["id"]].abstract]
    cost, verdicts, problem = 0.0, [], None
    if items:
        for _ in range(JUDGE_TRIES):
            reply, spent = await ask(JUDGE_PROMPT, judge_message(items, papers))
            cost += spent
            try:
                verdicts = parse_verdicts(reply, len(items))
                problem = None
                break
            except ValueError as error:
                problem = str(error)
    judged = [pair | {"verdict": v.verdict, "reason": v.reason} for pair, v in zip(items, verdicts, strict=False)]
    supported = [pair for pair in judged if pair["verdict"] == "supported"]
    sentences = {pair["sentence"] for pair in judged}
    backed = {pair["sentence"] for pair in supported}
    return {
        "pairs": len(pairs),
        "judged": len(judged),
        "no_abstract": sum(1 for pair in pairs if pair["id"] in papers and not papers[pair["id"]].abstract),
        "unresolved": sum(1 for pair in pairs if pair["id"] not in papers),
        "citation_accuracy": len(supported) / len(judged) if judged else None,
        "faithfulness": len(backed) / len(sentences) if sentences else None,
        "verdicts": judged,
        "problem": problem,
        "cost_usd": round(cost, 6),
    }


def summary_line(result: dict[str, Any]) -> str:
    """One readable line for a judged answer."""
    acc, faith = result["citation_accuracy"], result["faithfulness"]
    fmt = lambda x: "n/a" if x is None else f"{x:.2f}"
    return (f"accuracy {fmt(acc)}, faithfulness {fmt(faith)} · {result['judged']} of {result['pairs']} pairs judged"
            f" · {result['no_abstract']} without abstract · ${result['cost_usd']}")

