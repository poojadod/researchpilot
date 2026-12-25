"""The LLM judge (step 4.4): does each cited paper's abstract support the claim that cites it?

Python can check that a citation exists (benchmark/score.py), not what a paper says. The
judge (JUDGE_MODEL) reads each claim beside the cited paper's title and abstract, quotes
the abstract's words for each detail, and answers supported or not_supported. It is the
model that agreed best with careful labels in step 4.5 (DeepSeek V3.2), and comes from a
different family than the agents (gpt-oss) and the checker (Claude), so it favours neither.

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

from agents.researchpilot.agent import CITATION, cited_numbers, normalize_citations
from servers.paper import Paper

JUDGE_PROMPT = """\
You check whether a paper's abstract supports a claim in a literature review.
Each item has one claim (a sentence from the review) and the cited paper's title and abstract.
Some sentences also cite other papers; those are listed, and the parts of the sentence about
their work are not this paper's job: judge only the part this paper could support.
For each item:
1. List the claim's specific details that this paper is cited for: each number with what it
   measures, each named method, model, dataset, setting or comparison, each strong word
   ("all", "dominant", "proves", "guarantees").
2. For each detail, copy the abstract's exact words about it, or "" if it has none, and say
   whether they match. A speedup is not a latency reduction; an average is not a maximum;
   "responses" are not "citations".
3. supported only if every detail matches; otherwise not_supported. Only the title and
   abstract count, never what you know about the paper. When unsure, answer not_supported.
Reply with only a JSON list, one object per item, in order:
[{"item": 1, "details": [{"claim": "66% latency reduction", "abstract": "up to 66% speedup", "match": false}],
  "verdict": "not_supported", "reason": "one short sentence"}]
"""

# About 30 pairs per answer: details with quotes, a verdict and a short reason each.
JUDGE_REPLY_TOKENS = 8192
# One more try if the reply isn't the JSON list asked for.
# Pairs per judge call: the size the judge was calibrated with (calibrate.py). A whole
# answer in one call (up to 20 pairs) made long replies, and Bedrock dropped some of them.
JUDGE_BATCH = 10
JUDGE_TRIES = 2
# Retries of the call itself, when Bedrock drops the connection or is busy (found in step 4.6).
JUDGE_CALL_RETRIES = 3
# Seconds one judge call may take. A normal call takes 10-20 s, but Bedrock sometimes never
# answers, and LiteLLM's own default wait is far longer (a full benchmark's scoring hung
# for over 10 minutes on one call), so a hung call is cut off and retried.
JUDGE_CALL_TIMEOUT = 120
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
        raise RuntimeError("Set JUDGE_MODEL in .env (the judge chosen in step 4.5).")
    return model


def claim_pairs(answer: dict[str, Any]) -> list[dict[str, Any]]:
    """Every (cited sentence, cited paper) pair in an answer.

    Each pair has the sentence's number, the claim without its [n] markers, the whole sentence,
    the [n], the paper id from the answer's sources, and the other papers the same sentence
    cites. A sentence with several citation markers is split at them: each paper's claim is
    the text since the previous marker, because a marker follows the words it supports. A sentence citing [2, 5] makes two pairs; an [n]
    with no source is skipped (check_draft and read_baseline already report it).
    """
    ids = {source["n"]: source["id"] for source in answer.get("sources") or [] if source.get("id")}
    pairs = []
    for s, sentence in enumerate(SENTENCE_END.split(normalize_citations(answer.get("review") or ""))):
        full = " ".join(CITATION.sub("", sentence).split())
        markers = list(CITATION.finditer(sentence))
        cited = list(dict.fromkeys(ids[n] for n in cited_numbers(sentence) if n in ids))
        start, seen = 0, set()
        for marker in markers:
            # A citation marker follows the words it supports: with several markers in one
            # sentence, each paper gets the text since the previous marker.
            part = " ".join(CITATION.sub("", sentence[start:marker.start()]).split()).strip(" ,;:—–-")
            claim = part if len(markers) > 1 and part else full
            start = marker.end()
            for n in cited_numbers(marker.group(0)):
                if n in ids and n not in seen:
                    seen.add(n)
                    others = [i for i in cited if i != ids[n]]
                    pairs.append({"sentence": s, "claim": claim, "sentence_text": full, "n": n, "id": ids[n], "others": others})
    return pairs


def judge_message(items: list[dict[str, Any]], papers: dict[str, Paper]) -> str:
    """The judge's message: one numbered item per pair, with the paper's title and abstract.

    When the sentence also cites other papers, their titles are listed, so the judge can
    leave those parts of the claim to them.
    """
    blocks = []
    for i, pair in enumerate(items, 1):
        also = pair.get("also_cites") or [getattr(papers.get(o), "title", o) for o in pair.get("others") or []]
        line = f"\nThe sentence also cites: {'; '.join(also)}" if also else ""
        whole = pair.get("sentence_text") or pair["claim"]
        context = f"\nWhole sentence, for context: {whole}" if whole != pair["claim"] else ""
        blocks.append(f"Item {i}\nClaim: {pair['claim']}{context}{line}\nPaper: {papers[pair['id']].title}\nAbstract: {papers[pair['id']].abstract}")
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
        # A dropped connection or a busy answer from Bedrock is tried again, up to 3 times.
        num_retries=JUDGE_CALL_RETRIES,
        timeout=JUDGE_CALL_TIMEOUT,
    )
    try:
        cost = litellm.completion_cost(completion_response=response, model=judge_model())
    except Exception:  # noqa: BLE001 - a missing price must not lose the verdicts
        cost = 0.0
    return response.choices[0].message.content or "", cost


async def judge_answer(answer: dict[str, Any], resolved: dict[str, Paper | None], ask: Ask = ask_judge) -> dict[str, Any]:
    """Judge every pair in one answer, JUDGE_BATCH pairs per model call, and score it.

    `resolved` is the same {id: Paper or None} lookup score.py uses. Returns the two scores
    (None when nothing could be judged), the counts, each pair's verdict and reason, and the cost.
    A batch whose call fails is left out and named in `problem`; the other batches still count.
    """
    pairs = claim_pairs(answer)
    papers = {i: p for i, p in resolved.items() if p is not None}
    items = [pair for pair in pairs if pair["id"] in papers and papers[pair["id"]].abstract]
    cost, results, problems = 0.0, [], []
    for start in range(0, len(items), JUDGE_BATCH):
        batch, verdicts, problem = items[start:start + JUDGE_BATCH], [], None
        for _ in range(JUDGE_TRIES):
            try:
                reply, spent = await ask(JUDGE_PROMPT, judge_message(batch, papers))
            except Exception as error:  # noqa: BLE001 - one failed call must not stop a whole benchmark
                problem = f"the judge call failed: {type(error).__name__}"
                break
            cost += spent
            try:
                verdicts = parse_verdicts(reply, len(batch))
                problem = None
                break
            except ValueError as error:
                problem = str(error)
        if problem:
            problems.append(f"pairs {start + 1}-{start + len(batch)}: {problem}")
        results += zip(batch, verdicts, strict=False)
    problem = "; ".join(problems) or None
    judged = [{k: pair[k] for k in ("sentence", "claim", "n", "id")} | {"verdict": v.verdict, "reason": v.reason}
              for pair, v in results]
    supported = [pair for pair in judged if pair["verdict"] == "supported"]
    sentences = {pair["sentence"] for pair in judged}
    backed = {pair["sentence"] for pair in supported}
    return {
        "pairs": len(pairs),
        "judged": len(judged),
        # Pairs with an abstract whose batch the judge couldn't answer (see `problem`).
        "unjudged": len(items) - len(judged),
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

