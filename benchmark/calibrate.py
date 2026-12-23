"""Check the judge against your labels (step 4.5).

    uv run --env-file .env python -m benchmark.calibrate pairs [calibration|heldout]   # pick pairs
    uv run --env-file .env python -m benchmark.calibrate score [calibration|heldout|planted]

Three sets, each a pairs file, an abstracts file (local only), labels and a report:
- calibration: from the answers to q05 and q08; used to choose the rubric and the judge.
- heldout: from q11, q19 and q24, never looked at while choosing; scored once, frozen,
  for an honest agreement figure.
- planted: real supported claims with one detail changed on purpose (a number, what it
  measures, the setting, a strong word); every one is not supported, so its score is the
  judge's catch rate.

1. `pairs`: takes the claim-abstract pairs in the saved answers (benchmark/results), keeps
   those whose paper has an abstract, and picks 50, half from each system, with a fixed
   seed. pairs.json (committed) holds claims, paper ids and titles; the abstracts go to
   abstracts.local.json, which stays on your Mac (Semantic Scholar's abstracts can't be public).
2. You label each pair, without seeing the judge's verdict: labels.json, {pair: true/false}.
3. `score`: the judge labels the same pairs, and Python compares: agreement, Cohen's kappa
   (agreement beyond what chance alone would give), and the pairs where you disagree.
   The plan's bar: at least 80% agreement; below it, tighten the rubric and score again.
"""

import asyncio
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from benchmark import judge
from benchmark.run import RESULTS

CALIBRATION = Path(__file__).with_name("calibration")
PAIRS, ABSTRACTS, LABELS, REPORT = (CALIBRATION / n for n in ("pairs.json", "abstracts.local.json", "labels.json", "report.json"))
# Which saved answers each set draws its pairs from, and its files.
SET_QUESTIONS = {"calibration": ("q05", "q08"), "heldout": ("q11", "q19", "q24")}
PREFIX = {"calibration": "", "heldout": "heldout_", "planted": "planted_"}


def set_files(name: str) -> tuple[Path, Path, Path, Path]:
    """The pairs, abstracts, labels and report files of one set."""
    p = PREFIX[name]
    return tuple(CALIBRATION / f"{p}{n}" for n in ("pairs.json", "abstracts.local.json", "labels.json", "report.json"))
HOW_MANY = 50
SEED = 45  # fixed, so the same answers always give the same 50 pairs
JUDGE_BATCH = judge.JUDGE_BATCH  # pairs per judge call


def load_answers(results: Path = RESULTS, questions: tuple[str, ...] | None = None) -> list[tuple[str, str, dict[str, Any]]]:
    """Saved answers as (system, question, answer), sorted by system then question; only `questions` if given."""
    return [(path.parent.name, path.stem, json.loads(path.read_text())["answer"] or {})
            for path in sorted(results.glob("*/*.json")) if questions is None or path.stem in questions]


def sample_pairs(answers: list[tuple[str, str, dict[str, Any]]], abstracts: dict[str, str | None],
                 how_many: int = HOW_MANY, seed: int = SEED) -> list[dict[str, Any]]:
    """Pick `how_many` judgeable pairs, alternating between systems, the same every time.

    A pair is judgeable when its paper has an abstract. A claim citing the same paper twice
    counts once. Pairs are numbered p01, p02, … in the order picked.
    """
    by_system: dict[str, list[dict[str, Any]]] = {}
    seen = set()
    for system, question, answer in answers:
        for pair in judge.claim_pairs(answer):
            key = (pair["claim"], pair["id"])
            if abstracts.get(pair["id"]) and key not in seen:
                seen.add(key)
                by_system.setdefault(system, []).append({"system": system, "question": question} | pair)
    rng = random.Random(seed)
    for pool in by_system.values():
        rng.shuffle(pool)
    picked: list[dict[str, Any]] = []
    pools = [by_system[s] for s in sorted(by_system)]
    while len(picked) < how_many and any(pools):
        for pool in pools:
            if pool and len(picked) < how_many:
                picked.append(pool.pop())
    return [{"pair": f"p{i:02d}"} | {k: p[k] for k in ("system", "question", "claim", "sentence_text", "id", "others")} for i, p in enumerate(picked, 1)]


def agreement(labels: dict[str, bool], verdicts: dict[str, bool]) -> dict[str, Any]:
    """Compare your labels with the judge's on the pairs both labelled.

    Cohen's kappa = (observed agreement - agreement expected by chance) / (1 - chance).
    It is None when chance alone explains everything (both always said the same).
    """
    common = sorted(set(labels) & set(verdicts))
    n = len(common)
    if not n:
        return {"pairs": 0, "agreement": None, "kappa": None, "disagreements": []}
    agree = sum(labels[p] == verdicts[p] for p in common)
    you_yes = sum(labels[p] for p in common) / n
    judge_yes = sum(verdicts[p] for p in common) / n
    chance = you_yes * judge_yes + (1 - you_yes) * (1 - judge_yes)
    observed = agree / n
    return {
        "pairs": n,
        "agreement": observed,
        "kappa": None if chance == 1 else (observed - chance) / (1 - chance),
        "both_supported": sum(labels[p] and verdicts[p] for p in common),
        "both_not": sum(not labels[p] and not verdicts[p] for p in common),
        "you_yes_judge_no": sum(labels[p] and not verdicts[p] for p in common),
        "you_no_judge_yes": sum(not labels[p] and verdicts[p] for p in common),
        "disagreements": [p for p in common if labels[p] != verdicts[p]],
    }


async def judge_pairs(pairs: list[dict[str, Any]], abstracts: dict[str, str | None], titles: dict[str, str],
                      ask: judge.Ask = judge.ask_judge, batch: int = JUDGE_BATCH) -> tuple[dict[str, dict[str, Any]], float]:
    """The judge's verdict and reason for every pair, `batch` pairs per call; returns (verdicts, cost)."""
    # The judge's message needs only each paper's title and abstract.
    papers = {i: SimpleNamespace(title=titles.get(i, ""), abstract=a) for i, a in abstracts.items() if a}
    out, cost = {}, 0.0
    for start in range(0, len(pairs), batch):
        chunk = pairs[start:start + batch]
        for attempt in range(judge.JUDGE_TRIES):
            reply, spent = await ask(judge.JUDGE_PROMPT, judge.judge_message(chunk, papers))
            cost += spent
            try:
                verdicts = judge.parse_verdicts(reply, len(chunk))
                break
            except ValueError:
                if attempt == judge.JUDGE_TRIES - 1:
                    raise
        for pair, verdict in zip(chunk, verdicts, strict=True):
            out[pair["pair"]] = {"supported": verdict.verdict == "supported", "reason": verdict.reason}
    return out, cost


async def make_pairs(name: str = "calibration") -> None:
    """Pick up to 50 pairs from one set's saved answers and write its pairs and abstracts files."""
    from servers.cache import PaperCache
    from servers.scholar_client import ScholarClient

    pairs_file, abstracts_file, _, _ = set_files(name)
    answers = load_answers(questions=SET_QUESTIONS[name])
    ids = list(dict.fromkeys(p["id"] for _, _, a in answers for p in judge.claim_pairs(a)))
    with PaperCache() as cache:
        async with ScholarClient(api_key=os.environ.get("S2_API_KEY"), cache=cache) as client:
            resolved = await client.resolve(ids)
    abstracts = {i: (p.abstract if p else None) for i, p in resolved.items()}
    titles = {i: p.title for i, p in resolved.items() if p}
    pairs = sample_pairs(answers, abstracts)
    for pair in pairs:
        pair["title"] = titles.get(pair["id"], "")
        pair["also_cites"] = [titles.get(o, o) for o in pair.pop("others")]
    CALIBRATION.mkdir(exist_ok=True)
    pairs_file.write_text(json.dumps(pairs, indent=2, ensure_ascii=False) + "\n")
    used = {p["id"] for p in pairs}
    abstracts_file.write_text(json.dumps({i: abstracts[i] for i in used}, indent=2, ensure_ascii=False) + "\n")
    counts = {s: sum(p["system"] == s for p in pairs) for s in sorted({p["system"] for p in pairs})}
    print(f"{len(pairs)} pairs {counts} -> {pairs_file}; abstracts -> {abstracts_file} (stays local)")


async def score(name: str = "calibration") -> None:
    """Judge one set's pairs, compare with its labels, and write its report.

    The planted set has no labels file: every planted claim is not supported, and it uses
    the abstracts of the sets its claims came from.
    """
    pairs_file, abstracts_file, labels_file, report_file = set_files(name)
    pairs = json.loads(pairs_file.read_text())
    if name == "planted":
        abstracts = {}
        for other in ("calibration", "heldout"):
            path = set_files(other)[1]
            if path.exists():
                abstracts |= json.loads(path.read_text())
        labels = {p["pair"]: False for p in pairs}
    else:
        abstracts = json.loads(abstracts_file.read_text())
        labels = {k: bool(v) for k, v in json.loads(labels_file.read_text()).items()}
    titles = {p["id"]: p.get("title", "") for p in pairs}
    verdicts, cost = await judge_pairs(pairs, abstracts, titles)
    result = agreement(labels, {k: v["supported"] for k, v in verdicts.items()})
    report = result | {"judge_model": judge.judge_model(), "cost_usd": round(cost, 6)}
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    # The judge's reasons may quote abstracts, so they stay on this Mac.
    reasons = {p: verdicts[p]["reason"] for p in result["disagreements"]}
    report_file.with_suffix(".local.json").write_text(json.dumps(reasons, indent=2, ensure_ascii=False) + "\n")
    print(f"{name}: agreement {result['agreement']:.0%}, kappa {result['kappa']}, on {result['pairs']} pairs; "
          f"disagreements: {result['disagreements']}; judge cost ${cost:.4f} -> {report_file}")


if __name__ == "__main__":
    commands = {"pairs": make_pairs, "score": score}
    name = sys.argv[2] if len(sys.argv) > 2 else "calibration"
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in commands or name not in PREFIX:
        raise SystemExit("Usage: python -m benchmark.calibrate pairs|score [calibration|heldout|planted]")
    asyncio.run(commands[sys.argv[1]](name))
